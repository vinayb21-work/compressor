"""
Conversation history management with automatic summarization when context grows large.
"""
from __future__ import annotations

import logging

import anthropic
import tiktoken

logger = logging.getLogger(__name__)

_enc = tiktoken.get_encoding("cl100k_base")

SUMMARY_MODEL = "claude-haiku-4-5-20251001"

SUMMARY_SYSTEM = (
    "You are a conversation summarizer. Given a portion of a conversation, produce a "
    "concise but complete summary that captures all important context, decisions, code, "
    "and information exchanged. The summary will be used as context for continuing the "
    "conversation, so include all technical details, file paths, variable names, and "
    "specific values that were discussed. Write in third person past tense."
)


def _estimate_tokens(messages: list[dict]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += len(_enc.encode(content))
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    total += len(_enc.encode(block.get("text", "")))
    return total


def _messages_to_text(messages: list[dict]) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        if isinstance(content, str):
            parts.append(f"{role.upper()}: {content}")
        elif isinstance(content, list):
            texts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    texts.append(block.get("text", ""))
            parts.append(f"{role.upper()}: " + " ".join(texts))
    return "\n\n".join(parts)


class ConversationHistory:
    def __init__(self, max_tokens: int = 8000):
        self.max_tokens = max_tokens
        self._messages: list[dict] = []
        self._client: anthropic.Anthropic | None = None

    def _get_client(self) -> anthropic.Anthropic:
        if self._client is None:
            self._client = anthropic.Anthropic()
        return self._client

    def add_message(self, role: str, content: str | list) -> None:
        self._messages.append({"role": role, "content": content})
        self._maybe_summarize()

    def get_messages(self) -> list[dict]:
        return list(self._messages)

    def _maybe_summarize(self) -> None:
        total = _estimate_tokens(self._messages)
        if total <= self.max_tokens:
            return

        # Keep at least the last 4 messages unsummarized
        keep_tail = min(4, len(self._messages))
        summarize_end = len(self._messages) - keep_tail

        # Need at least 2 messages to summarize (keeps pairs intact)
        if summarize_end < 2:
            return

        # Summarize the oldest 50% or up to summarize_end, whichever is smaller
        half = len(self._messages) // 2
        summarize_count = min(half, summarize_end)

        # Make sure summarize_count is even to keep user/assistant pairs
        if summarize_count % 2 != 0:
            summarize_count -= 1

        if summarize_count < 2:
            return

        to_summarize = self._messages[:summarize_count]
        remainder = self._messages[summarize_count:]

        summary_text = self._summarize(to_summarize)

        # Replace summarized messages with a compact pair
        summary_pair = [
            {"role": "user", "content": f"[Earlier conversation summary]: {summary_text}"},
            {"role": "assistant", "content": "Understood, I have the context from our earlier conversation."},
        ]
        self._messages = summary_pair + remainder

    def _summarize(self, messages: list[dict]) -> str:
        conversation_text = _messages_to_text(messages)
        client = self._get_client()
        try:
            response = client.messages.create(
                model=SUMMARY_MODEL,
                max_tokens=1024,
                system=SUMMARY_SYSTEM,
                messages=[
                    {
                        "role": "user",
                        "content": f"Please summarize this conversation:\n\n{conversation_text}",
                    }
                ],
            )
            return response.content[0].text.strip()
        except Exception as exc:
            logger.warning("Summarization failed: %s", exc)
            # Fallback: just return a truncated version of the conversation
            return conversation_text[:2000] + "... [truncated]"
