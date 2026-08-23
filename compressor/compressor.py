"""
Semantic compression: use a small/cheap model to shorten large text blocks while
preserving meaning. Falls back to an OpenAI-compatible endpoint when no Anthropic
API key is available.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import tiktoken

logger = logging.getLogger(__name__)

_enc = tiktoken.get_encoding("cl100k_base")

ANTHROPIC_COMPRESSION_MODEL = "claude-haiku-4-5-20251001"
OPENAI_COMPRESSION_MODEL = os.environ.get("COMPRESSOR_OPENAI_MODEL", "gpt-4o-mini")

COMPRESSION_SYSTEM = (
    "You are a text compressor. Your task is to compress the given text while "
    "preserving ALL key information, intent, technical details, and meaning. "
    "Target a 40% reduction in length. Output ONLY the compressed text with no "
    "preamble, explanation, or metadata. Do not add phrases like 'Compressed:' or "
    "'Summary:'. Preserve code blocks, commands, and technical terms exactly."
)


def _count_tokens(text: str) -> int:
    return len(_enc.encode(text))


@dataclass
class CompressionStats:
    original_tokens: int
    compressed_tokens: int
    ratio: float  # compressed / original — lower is better


class SemanticCompressor:
    def __init__(self, compression_threshold: int = 800):
        self.threshold = compression_threshold
        self._anthropic_client = None
        self._openai_client = None

    def _get_client(self):
        """Return an Anthropic client if key is available, else an OpenAI-compatible client."""
        if os.environ.get("ANTHROPIC_API_KEY"):
            if self._anthropic_client is None:
                import anthropic
                self._anthropic_client = anthropic.Anthropic()
            return "anthropic", self._anthropic_client
        if os.environ.get("OPENAI_API_KEY"):
            if self._openai_client is None:
                import openai
                base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com").rstrip("/")
                if not base.endswith("/v1"):
                    base = base + "/v1"
                self._openai_client = openai.OpenAI(
                    api_key=os.environ["OPENAI_API_KEY"],
                    base_url=base,
                )
            return "openai", self._openai_client
        raise RuntimeError("No API key set (ANTHROPIC_API_KEY or OPENAI_API_KEY required for compression)")

    def compress_text(self, text: str) -> tuple[str, CompressionStats]:
        """
        Compress text using a small model. Returns original if compression makes things larger.
        """
        original_tokens = _count_tokens(text)

        try:
            provider, client = self._get_client()
        except RuntimeError as exc:
            logger.warning("Compression skipped: %s", exc)
            return text, CompressionStats(original_tokens=original_tokens, compressed_tokens=original_tokens, ratio=1.0)

        try:
            if provider == "anthropic":
                response = client.messages.create(
                    model=ANTHROPIC_COMPRESSION_MODEL,
                    max_tokens=original_tokens,
                    system=COMPRESSION_SYSTEM,
                    messages=[{"role": "user", "content": text}],
                )
                compressed = response.content[0].text.strip()
            else:
                response = client.chat.completions.create(
                    model=OPENAI_COMPRESSION_MODEL,
                    max_tokens=original_tokens,
                    messages=[
                        {"role": "system", "content": COMPRESSION_SYSTEM},
                        {"role": "user", "content": text},
                    ],
                )
                compressed = response.choices[0].message.content.strip()
        except Exception as exc:
            logger.warning("Compression API call failed: %s", exc)
            return text, CompressionStats(
                original_tokens=original_tokens,
                compressed_tokens=original_tokens,
                ratio=1.0,
            )

        compressed_tokens = _count_tokens(compressed)

        # If compression made things bigger, discard it
        if compressed_tokens >= original_tokens:
            return text, CompressionStats(
                original_tokens=original_tokens,
                compressed_tokens=original_tokens,
                ratio=1.0,
            )

        ratio = compressed_tokens / original_tokens
        return compressed, CompressionStats(
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            ratio=ratio,
        )

    def compress_messages(self, messages: list[dict]) -> tuple[list[dict], list[CompressionStats]]:
        """
        Walk all user messages and compress text blocks that exceed the threshold.
        Returns (modified_messages, list_of_stats_for_compressed_blocks).
        """
        all_stats: list[CompressionStats] = []
        new_messages: list[dict] = []

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content")

            if role != "user":
                new_messages.append(msg)
                continue

            if isinstance(content, str):
                if _count_tokens(content) > self.threshold:
                    compressed, stats = self.compress_text(content)
                    all_stats.append(stats)
                    new_msg = dict(msg)
                    new_msg["content"] = compressed
                    new_messages.append(new_msg)
                else:
                    new_messages.append(msg)
                continue

            if not isinstance(content, list):
                new_messages.append(msg)
                continue

            new_blocks = []
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "text":
                    new_blocks.append(block)
                    continue
                text = block.get("text", "")
                if _count_tokens(text) > self.threshold:
                    try:
                        compressed, stats = self.compress_text(text)
                        all_stats.append(stats)
                        new_block = dict(block)
                        new_block["text"] = compressed
                        new_blocks.append(new_block)
                    except Exception as exc:
                        logger.warning("Block compression failed: %s", exc)
                        new_blocks.append(block)
                else:
                    new_blocks.append(block)

            new_msg = dict(msg)
            new_msg["content"] = new_blocks
            new_messages.append(new_msg)

        return new_messages, all_stats
