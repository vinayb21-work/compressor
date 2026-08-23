"""
CLI entrypoint for the compressor tool.
"""
from __future__ import annotations

import os
import sys

import click
from rich.console import Console
from rich.panel import Panel

console = Console()


@click.group()
@click.version_option(package_name="compressor")
def main() -> None:
    """Anthropic API token optimizer.

    Reduces token usage and API costs without compromising quality through
    prompt caching, semantic compression, and context window management.
    """


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------

@main.command()
@click.option("--port", default=8082, show_default=True, help="Port to listen on.")
@click.option("--no-cache", is_flag=True, default=False, help="Disable prompt caching.")
@click.option("--no-compress", is_flag=True, default=False, help="Disable semantic compression.")
@click.option("--no-context-window", is_flag=True, default=False, help="Disable context window management.")
@click.option("--compression-threshold", default=800, show_default=True, help="Min tokens to trigger compression.")
def serve(port: int, no_cache: bool, no_compress: bool, no_context_window: bool, compression_threshold: int) -> None:
    """Start the Anthropic API proxy on localhost."""
    import uvicorn
    from .optimizer import Optimizer
    from .proxy import create_app, print_startup_panel

    optimizer = Optimizer(
        enable_caching=not no_cache,
        enable_compression=not no_compress,
        enable_context_window=not no_context_window,
        compression_threshold=compression_threshold,
    )

    app = create_app(optimizer)
    print_startup_panel(port, optimizer)

    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------

@main.command()
@click.option(
    "--model",
    default="claude-sonnet-4-6",
    show_default=True,
    help="Model to use for chat.",
)
@click.option("--no-cache", is_flag=True, default=False, help="Disable prompt caching.")
@click.option("--no-compress", is_flag=True, default=False, help="Disable semantic compression.")
@click.option("--no-context-window", is_flag=True, default=False, help="Disable context window management.")
def chat(model: str, no_cache: bool, no_compress: bool, no_context_window: bool) -> None:
    """Start an interactive chat with optimizations applied."""
    import anthropic
    from .optimizer import Optimizer
    from .context_window import ConversationHistory
    from .analytics import TokenAnalytics

    optimizer = Optimizer(
        enable_caching=not no_cache,
        enable_compression=not no_compress,
        enable_context_window=False,  # We manage history ourselves below
    )
    history = ConversationHistory(max_tokens=8000) if not no_context_window else None
    analytics = TokenAnalytics()
    client = anthropic.Anthropic()

    # Print startup panel
    enabled_opts = []
    if not no_cache:
        enabled_opts.append("[green]Caching[/green]")
    if not no_compress:
        enabled_opts.append("[green]Compression[/green]")
    if not no_context_window:
        enabled_opts.append("[green]Context Window Mgmt[/green]")

    opts_str = ", ".join(enabled_opts) if enabled_opts else "[yellow]None[/yellow]"
    console.print(
        Panel(
            f"[bold cyan]Model:[/bold cyan] {model}\n"
            f"[bold]Optimizations:[/bold] {opts_str}\n\n"
            "Type [bold]exit[/bold] or [bold]quit[/bold] to end the session.",
            title="[bold magenta]Compressor Chat[/bold magenta]",
            expand=False,
        )
    )

    while True:
        try:
            user_input = console.input("[bold green]You>[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            console.print("[dim]Goodbye![/dim]")
            break

        # Add message to history
        if history is not None:
            history.add_message("user", user_input)
            messages = history.get_messages()
        else:
            messages = [{"role": "user", "content": user_input}]

        # Build request body
        request_body: dict = {"model": model, "max_tokens": 4096, "messages": messages}

        # Apply optimizations
        try:
            request_body, metadata = optimizer.optimize_request(request_body)
        except Exception as exc:
            console.print(f"[yellow]Optimizer warning: {exc}[/yellow]")

        try:
            response = client.messages.create(
                model=request_body["model"],
                max_tokens=request_body["max_tokens"],
                messages=request_body["messages"],
                **({"system": request_body["system"]} if "system" in request_body else {}),
            )
        except anthropic.APIError as exc:
            console.print(f"[red]API error: {exc}[/red]")
            continue
        except Exception as exc:
            console.print(f"[red]Unexpected error: {exc}[/red]")
            continue

        # Extract assistant reply
        assistant_text = ""
        for block in response.content:
            if hasattr(block, "text"):
                assistant_text += block.text

        console.print(f"\n[bold blue]Assistant>[/bold blue] {assistant_text}\n")

        # Record usage
        usage_dict: dict = {}
        if response.usage:
            usage_dict = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "cache_read_input_tokens": getattr(response.usage, "cache_read_input_tokens", 0) or 0,
                "cache_creation_input_tokens": getattr(response.usage, "cache_creation_input_tokens", 0) or 0,
            }
            analytics.record(usage_dict)
            savings_line = analytics.format_savings_line(usage_dict)
            console.print(f"[dim]  {savings_line}[/dim]\n")

        # Add assistant reply to history
        if history is not None:
            history.add_message("assistant", assistant_text)

    # Print session analytics at end
    console.print()
    analytics.report(console)


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------

@main.command()
def stats() -> None:
    """Show session analytics (when running in proxy mode, check proxy logs)."""
    console.print(
        "[yellow]Stats are displayed inline during chat sessions and in proxy logs.[/yellow]\n"
        "Start a chat session with [bold]compressor chat[/bold] to see live token analytics."
    )


if __name__ == "__main__":
    main()
