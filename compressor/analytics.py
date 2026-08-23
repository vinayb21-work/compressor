"""
Token tracking and savings reporting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from rich.console import Console
from rich.table import Table
from rich import box


@dataclass
class SessionStats:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    @property
    def estimated_savings(self) -> float:
        """Cache reads are ~90% cheaper, so savings = cache_read * 0.9 * (cost_per_token)."""
        # We track savings as equivalent "avoided" input tokens (unit: tokens)
        return self.cache_read_input_tokens * 0.9

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def update(self, usage: dict) -> None:
        self.input_tokens += usage.get("input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)
        self.cache_read_input_tokens += usage.get("cache_read_input_tokens", 0)
        self.cache_creation_input_tokens += usage.get("cache_creation_input_tokens", 0)


class TokenAnalytics:
    def __init__(self) -> None:
        self._stats = SessionStats()
        self._request_count = 0

    def record(self, usage: dict) -> None:
        """Record usage from an Anthropic or OpenAI API response usage object."""
        self._stats.update(_normalize_usage(usage))
        self._request_count += 1

    def format_savings_line(self, usage: dict) -> str:
        """Return a short inline savings string for a single response."""
        u = _normalize_usage(usage)
        inp = u.get("input_tokens", 0)
        out = u.get("output_tokens", 0)
        cache_read = u.get("cache_read_input_tokens", 0)
        cache_create = u.get("cache_creation_input_tokens", 0)
        savings = cache_read * 0.9

        parts = [f"in={inp}", f"out={out}"]
        if cache_read:
            parts.append(f"cache_read={cache_read}")
        if cache_create:
            parts.append(f"cache_write={cache_create}")
        if savings > 0:
            parts.append(f"saved≈{savings:.0f} tokens")

        return "  ".join(parts)

    def report(self, console: Console | None = None) -> None:
        """Print a rich table summarising the session stats."""
        if console is None:
            console = Console()

        s = self._stats
        table = Table(
            title="Compressor Session Analytics",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")

        table.add_row("Requests", str(self._request_count))
        table.add_row("Input tokens", f"{s.input_tokens:,}")
        table.add_row("Output tokens", f"{s.output_tokens:,}")
        table.add_row("Total tokens", f"{s.total_tokens:,}")
        table.add_row("Cache writes (tokens)", f"{s.cache_creation_input_tokens:,}")
        table.add_row("Cache reads (tokens)", f"{s.cache_read_input_tokens:,}")
        table.add_row(
            "[green]Estimated token savings[/green]",
            f"[green]{s.estimated_savings:,.0f}[/green]",
        )

        if s.total_tokens > 0:
            pct = s.estimated_savings / (s.total_tokens + s.estimated_savings) * 100
            table.add_row(
                "[green]Savings %[/green]",
                f"[green]{pct:.1f}%[/green]",
            )

        console.print(table)


def _normalize_usage(usage: dict) -> dict:
    """Normalize OpenAI usage format to Anthropic format for uniform tracking."""
    if "prompt_tokens" in usage:
        # OpenAI format
        prompt_details = usage.get("prompt_tokens_details") or {}
        return {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "cache_read_input_tokens": prompt_details.get("cached_tokens", 0),
            "cache_creation_input_tokens": 0,
        }
    return usage
