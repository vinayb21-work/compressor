"""
Prompt caching: inject cache_control markers to reduce repeated-token costs.
"""
from __future__ import annotations

import tiktoken

_enc = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def _has_cache_control(block: dict) -> bool:
    return "cache_control" in block


def _ephemeral() -> dict:
    return {"type": "ephemeral"}


def inject_cache_control(
    messages: list[dict],
    system: str | list[dict] | None = None,
    threshold: int = 500,
) -> tuple[list[dict], str | list[dict] | None, int]:
    """
    Inject cache_control into messages and system prompt where beneficial.

    Returns:
        (modified_messages, modified_system, cache_points_added)
    """
    cache_points = 0

    # --- System prompt ---
    modified_system = system
    if system is not None:
        if isinstance(system, str):
            # Convert string to block list with cache_control
            modified_system = [
                {"type": "text", "text": system, "cache_control": _ephemeral()}
            ]
            cache_points += 1
        elif isinstance(system, list) and len(system) > 0:
            # Mark the last block of the system array
            last = dict(system[-1])
            if not _has_cache_control(last):
                last["cache_control"] = _ephemeral()
                cache_points += 1
            modified_system = system[:-1] + [last]

    # --- Messages ---
    modified_messages: list[dict] = []
    for msg in messages:
        content = msg.get("content")
        role = msg.get("role", "")

        if isinstance(content, str):
            # Plain string — only mark if it's a user message and large enough
            if role == "user" and _count_tokens(content) > threshold:
                new_msg = dict(msg)
                new_msg["content"] = [
                    {"type": "text", "text": content, "cache_control": _ephemeral()}
                ]
                modified_messages.append(new_msg)
                cache_points += 1
            else:
                modified_messages.append(msg)
            continue

        if not isinstance(content, list):
            modified_messages.append(msg)
            continue

        new_blocks = []
        msg_cache_added = 0
        for block in content:
            if not isinstance(block, dict):
                new_blocks.append(block)
                continue

            block_type = block.get("type", "")

            # User text blocks above threshold
            if role == "user" and block_type == "text":
                text = block.get("text", "")
                if _count_tokens(text) > threshold and not _has_cache_control(block):
                    new_block = dict(block)
                    new_block["cache_control"] = _ephemeral()
                    new_blocks.append(new_block)
                    msg_cache_added += 1
                    continue

            # tool_result blocks above threshold
            if block_type == "tool_result":
                inner = block.get("content", "")
                if isinstance(inner, str):
                    token_count = _count_tokens(inner)
                elif isinstance(inner, list):
                    token_count = sum(
                        _count_tokens(b.get("text", ""))
                        for b in inner
                        if isinstance(b, dict) and b.get("type") == "text"
                    )
                else:
                    token_count = 0

                if token_count > threshold and not _has_cache_control(block):
                    new_block = dict(block)
                    new_block["cache_control"] = _ephemeral()
                    new_blocks.append(new_block)
                    msg_cache_added += 1
                    continue

            new_blocks.append(block)

        cache_points += msg_cache_added
        new_msg = dict(msg)
        new_msg["content"] = new_blocks
        modified_messages.append(new_msg)

    return modified_messages, modified_system, cache_points
