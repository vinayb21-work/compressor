"""
Orchestrates all optimization passes on an Anthropic API request body.
"""
from __future__ import annotations

import logging
from typing import Any

from .caching import inject_cache_control
from .compressor import SemanticCompressor
from .context_window import ConversationHistory

logger = logging.getLogger(__name__)


class Optimizer:
    def __init__(
        self,
        enable_caching: bool = True,
        enable_compression: bool = True,
        enable_context_window: bool = True,
        compression_threshold: int = 800,
        context_window_tokens: int = 8000,
    ) -> None:
        self.enable_caching = enable_caching
        self.enable_compression = enable_compression
        self.enable_context_window = enable_context_window

        self._compressor = SemanticCompressor(compression_threshold=compression_threshold) if enable_compression else None
        self._context_window_tokens = context_window_tokens

        # Per-optimizer instance conversation history (used by chat mode).
        # The proxy doesn't maintain state between requests, so this is only
        # meaningful for the chat command which reuses the same Optimizer.
        self._history = ConversationHistory(max_tokens=context_window_tokens) if enable_context_window else None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def optimize_request(self, request_body: dict) -> tuple[dict, dict]:
        """
        Apply all enabled optimizations to an Anthropic /v1/messages request body.

        Returns:
            (optimized_request_body, optimization_metadata)
        """
        body = dict(request_body)
        metadata: dict[str, Any] = {
            "cache_points_added": 0,
            "compression_stats": [],
            "context_window_summarized": False,
        }

        messages: list[dict] = list(body.get("messages", []))
        system: str | list | None = body.get("system")

        # 1. Context windowing (proxy mode: stateless — only shrinks what's passed in)
        if self.enable_context_window and self._history is None:
            # Stateless proxy path: trim if needed without maintaining history
            messages = _stateless_context_trim(messages, self._context_window_tokens)

        # 2. Semantic compression on large messages
        if self.enable_compression and self._compressor is not None:
            try:
                messages, comp_stats = self._compressor.compress_messages(messages)
                metadata["compression_stats"] = comp_stats
            except Exception as exc:
                logger.warning("Compression step failed, skipping: %s", exc)

        # 3. Inject cache_control markers
        if self.enable_caching:
            try:
                messages, system, cache_points = inject_cache_control(messages, system)
                metadata["cache_points_added"] = cache_points
            except Exception as exc:
                logger.warning("Cache injection step failed, skipping: %s", exc)

        body["messages"] = messages
        if system is not None:
            body["system"] = system
        elif "system" in body and system is None:
            # system was originally absent
            pass

        return body, metadata

    def optimize_openai_request(self, request_body: dict) -> tuple[dict, dict]:
        """
        Apply optimizations to an OpenAI /v1/chat/completions request body.

        Differences from Anthropic:
        - System prompt is the first message with role='system', not a separate field.
        - No cache_control injection (OpenAI caches prefix automatically).
        """
        body = dict(request_body)
        metadata: dict[str, Any] = {
            "cache_points_added": 0,
            "compression_stats": [],
            "context_window_summarized": False,
        }

        messages: list[dict] = list(body.get("messages", []))

        # Separate system message(s) — keep them untouched at the front
        system_messages = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]

        # Context windowing on non-system messages
        if self.enable_context_window:
            non_system = _stateless_context_trim(non_system, self._context_window_tokens)
            metadata["context_window_summarized"] = True

        # Semantic compression on large user messages
        if self.enable_compression and self._compressor is not None:
            try:
                non_system, comp_stats = self._compressor.compress_messages(non_system)
                metadata["compression_stats"] = comp_stats
            except Exception as exc:
                logger.warning("Compression step failed, skipping: %s", exc)

        body["messages"] = system_messages + non_system
        return body, metadata

    def optimize_request_with_history(
        self, request_body: dict
    ) -> tuple[dict, dict]:
        """
        Like optimize_request but uses the managed ConversationHistory for context windowing.
        Intended for the `chat` command which owns a single Optimizer instance.
        """
        body = dict(request_body)
        metadata: dict[str, Any] = {
            "cache_points_added": 0,
            "compression_stats": [],
            "context_window_summarized": False,
        }

        messages: list[dict] = list(body.get("messages", []))
        system: str | list | None = body.get("system")

        # 1. Semantic compression
        if self.enable_compression and self._compressor is not None:
            try:
                messages, comp_stats = self._compressor.compress_messages(messages)
                metadata["compression_stats"] = comp_stats
            except Exception as exc:
                logger.warning("Compression step failed, skipping: %s", exc)

        # 2. Inject cache_control
        if self.enable_caching:
            try:
                messages, system, cache_points = inject_cache_control(messages, system)
                metadata["cache_points_added"] = cache_points
            except Exception as exc:
                logger.warning("Cache injection step failed, skipping: %s", exc)

        body["messages"] = messages
        if system is not None:
            body["system"] = system

        return body, metadata


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _estimate_tokens_simple(messages: list[dict]) -> int:
    """Very rough token estimate without importing tiktoken here."""
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += len(content) // 4
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    total += len(block.get("text", "")) // 4
    return total


def _stateless_context_trim(messages: list[dict], max_tokens: int) -> list[dict]:
    """
    If messages exceed max_tokens, drop oldest messages (keeping pairs) until
    we're under budget.  No summarization — used by the stateless proxy.
    Always keep at least the last 4 messages.
    """
    if _estimate_tokens_simple(messages) <= max_tokens:
        return messages

    # Drop from front in pairs until under budget or only 4 remain
    while len(messages) > 4 and _estimate_tokens_simple(messages) > max_tokens:
        # Drop first two messages (a user+assistant pair)
        messages = messages[2:]

    return messages
