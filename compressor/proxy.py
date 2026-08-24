"""
FastAPI proxy server: intercepts Anthropic API calls, applies optimizations,
then forwards to the real Anthropic API.
"""
from __future__ import annotations

import json
import logging
import os
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from rich.console import Console
from rich.panel import Panel

from .analytics import TokenAnalytics
from .optimizer import Optimizer

logger = logging.getLogger(__name__)

ANTHROPIC_API_BASE = "https://api.anthropic.com"
OPENAI_API_BASE = "https://api.openai.com"

console = Console()
analytics = TokenAnalytics()

# Optimizer will be set by the serve command before app starts
_optimizer: Optimizer | None = None


def create_app(optimizer: Optimizer) -> FastAPI:
    global _optimizer
    _optimizer = optimizer

    app = FastAPI(title="Compressor Proxy", version="0.1.0")

    @app.post("/v1/messages")
    async def proxy_messages(request: Request) -> Response:
        return await _handle_messages(request)

    @app.post("/v1/chat/completions")
    async def proxy_chat_completions(request: Request) -> Response:
        return await _handle_chat_completions(request)

    # Forward any other path through unchanged (e.g. /v1/models)
    @app.api_route(
        "/{path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
    )
    async def proxy_passthrough(path: str, request: Request) -> Response:
        return await _passthrough_openai(path, request)

    return app


def _openai_base() -> str:
    return os.environ.get("OPENAI_BASE_URL", OPENAI_API_BASE).rstrip("/")


async def _build_anthropic_headers(request: Request) -> dict[str, str]:
    """Headers for forwarding to Anthropic, injecting API key if needed."""
    skip = {"host", "content-length", "transfer-encoding", "accept-encoding"}
    headers = {k.lower(): v for k, v in request.headers.items() if k.lower() not in skip}
    if "x-api-key" not in headers:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if api_key:
            headers["x-api-key"] = api_key
    return headers


async def _build_openai_headers(request: Request) -> dict[str, str]:
    """Headers for forwarding to OpenAI-compatible endpoint."""
    skip = {"host", "content-length", "transfer-encoding", "accept-encoding"}
    headers = {k.lower(): v for k, v in request.headers.items() if k.lower() not in skip}
    if "authorization" not in headers:
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"
    return headers


async def _handle_messages(request: Request) -> Response:
    """Anthropic /v1/messages handler."""
    body_bytes = await request.body()
    try:
        body = json.loads(body_bytes)
    except json.JSONDecodeError:
        body = {}

    opt = _optimizer
    if opt is not None:
        try:
            body, metadata = opt.optimize_request(body)
            cache_pts = metadata.get("cache_points_added", 0)
            comp_stats = metadata.get("compression_stats", [])
            if cache_pts or comp_stats:
                logger.debug("Anthropic optimized: cache_points=%d, compressions=%d", cache_pts, len(comp_stats))
        except Exception as exc:
            logger.warning("Optimizer failed, forwarding original: %s", exc)

    optimized_bytes = json.dumps(body).encode()
    headers = await _build_anthropic_headers(request)
    headers["content-length"] = str(len(optimized_bytes))
    url = f"{ANTHROPIC_API_BASE}/v1/messages"

    if body.get("stream", False):
        return await _stream_response(url, headers, optimized_bytes)
    return await _non_stream_response(url, headers, optimized_bytes)


async def _handle_chat_completions(request: Request) -> Response:
    """OpenAI /v1/chat/completions handler."""
    body_bytes = await request.body()
    try:
        body = json.loads(body_bytes)
    except json.JSONDecodeError:
        body = {}

    opt = _optimizer
    if opt is not None:
        try:
            body, metadata = opt.optimize_openai_request(body)
            comp_stats = metadata.get("compression_stats", [])
            if comp_stats:
                logger.debug("OpenAI optimized: compressions=%d", len(comp_stats))
        except Exception as exc:
            logger.warning("OpenAI optimizer failed, forwarding original: %s", exc)

    optimized_bytes = json.dumps(body).encode()
    headers = await _build_openai_headers(request)
    headers["content-length"] = str(len(optimized_bytes))
    url = f"{_openai_base()}/v1/chat/completions"

    if body.get("stream", False):
        return await _stream_response(url, headers, optimized_bytes)
    return await _non_stream_response(url, headers, optimized_bytes)


async def _stream_response(url: str, headers: dict, body: bytes) -> StreamingResponse:
    async def generator() -> AsyncIterator[bytes]:
        async with httpx.AsyncClient(timeout=300.0) as client:
            async with client.stream("POST", url, content=body, headers=headers) as resp:
                async for chunk in resp.aiter_bytes():
                    yield chunk

    return StreamingResponse(generator(), media_type="text/event-stream")


async def _non_stream_response(url: str, headers: dict, body: bytes) -> Response:
    async with httpx.AsyncClient(timeout=300.0) as client:
        resp = await client.post(url, content=body, headers=headers)

    # Try to extract usage for analytics
    try:
        resp_body = resp.json()
        usage = resp_body.get("usage", {})
        if usage:
            analytics.record(usage)
            savings_line = analytics.format_savings_line(usage)
            logger.info("Usage: %s", savings_line)
    except Exception:
        resp_body = None

    response_headers = dict(resp.headers)
    # Remove hop-by-hop headers
    for h in ("transfer-encoding", "content-encoding", "content-length"):
        response_headers.pop(h, None)

    if resp_body is not None:
        content = json.dumps(resp_body).encode()
        response_headers["x-compressor-savings"] = analytics.format_savings_line(
            resp_body.get("usage", {})
        )
        return Response(
            content=content,
            status_code=resp.status_code,
            headers=response_headers,
            media_type="application/json",
        )

    return Response(
        content=resp.content,
        status_code=resp.status_code,
        headers=response_headers,
    )


async def _passthrough_openai(path: str, request: Request) -> Response:
    """Route unknown paths to OpenAI base if OPENAI_API_KEY is set, else Anthropic."""
    body_bytes = await request.body()
    if os.environ.get("OPENAI_API_KEY"):
        headers = await _build_openai_headers(request)
        base = _openai_base()
    else:
        headers = await _build_anthropic_headers(request)
        base = ANTHROPIC_API_BASE
    if body_bytes:
        headers["content-length"] = str(len(body_bytes))

    url = f"{base}/{path}"
    method = request.method.upper()

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.request(method, url, content=body_bytes, headers=headers)

    response_headers = dict(resp.headers)
    for h in ("transfer-encoding", "content-encoding", "content-length"):
        response_headers.pop(h, None)

    return Response(content=resp.content, status_code=resp.status_code, headers=response_headers)


def print_startup_panel(port: int, optimizer: Optimizer) -> None:
    enabled = []
    if optimizer.enable_caching:
        enabled.append("[green]Prompt Caching[/green]")
    if optimizer.enable_compression:
        enabled.append("[green]Semantic Compression[/green]")
    if optimizer.enable_context_window:
        enabled.append("[green]Context Window Management[/green]")
    if not enabled:
        enabled.append("[yellow]None (all optimizations disabled)[/yellow]")

    opts_str = ", ".join(enabled)
    openai_base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com")
    text = (
        f"[bold cyan]Proxy URL:[/bold cyan]  http://localhost:{port}\n\n"
        f"[bold]Optimizations:[/bold]  {opts_str}\n\n"
        "[bold dim]── Anthropic ──[/bold dim]\n"
        f"  export ANTHROPIC_BASE_URL=http://localhost:{port}\n"
        f"  ANTHROPIC_BASE_URL=http://localhost:{port} claude\n\n"
        "[bold dim]── OpenAI / compatible ──[/bold dim]\n"
        f"  export OPENAI_BASE_URL=http://localhost:{port}\n"
        f"  [dim](forwarding to {openai_base})[/dim]\n\n"
        "[bold]Python SDKs:[/bold]\n"
        f"  anthropic.Anthropic(base_url='http://localhost:{port}')\n"
        f"  openai.OpenAI(base_url='http://localhost:{port}/v1')"
    )
    console.print(
        Panel(text, title="[bold magenta]Compressor Proxy[/bold magenta]", expand=False)
    )
