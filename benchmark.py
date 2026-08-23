#!/usr/bin/env python3
"""
benchmark.py — Compare direct Anthropic API vs compressor-optimized calls.

Usage:
    python3 benchmark.py --dry-run                         # No API key needed
    python3 benchmark.py --model claude-haiku-4-5-20251001 # Full mode
    python3 benchmark.py --scenarios 1,3,5                 # Specific scenarios
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import tiktoken
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# ---------------------------------------------------------------------------
# Optional: sklearn for cosine similarity; fallback to Jaccard
# ---------------------------------------------------------------------------
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as _cosine_sim
    _SKLEARN = True
except ImportError:
    _SKLEARN = False

# ---------------------------------------------------------------------------
# Compressor imports
# ---------------------------------------------------------------------------
from compressor.optimizer import Optimizer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_MODEL = "claude-haiku-4-5-20251001"
_enc = tiktoken.get_encoding("cl100k_base")

console = Console()

# ---------------------------------------------------------------------------
# Test-data helpers
# ---------------------------------------------------------------------------

LARGE_SYSTEM_PROMPT = """\
You are an expert software engineering assistant specializing in distributed systems,
cloud architecture, and production-grade Python development. Your goal is to provide
accurate, well-reasoned, and actionable guidance.

Guidelines for all responses:
1. Prioritize correctness and reliability over brevity.
2. When suggesting code, ensure it follows PEP 8 and includes type hints.
3. Always consider edge cases, error handling, and observability (logging, metrics,
   tracing) in your recommendations.
4. When discussing architecture, consider scalability, maintainability, fault
   tolerance, and operational complexity.
5. Cite relevant RFCs, PEPs, or established patterns when applicable.
6. If a question is ambiguous, ask a clarifying question before answering.
7. Break complex answers into numbered steps or sections with headers.
8. When reviewing code, flag security issues (injection, auth bypass, secrets
   exposure) before style concerns.
9. Default to async-first Python (asyncio, httpx, aiofiles) for I/O-bound work.
10. Prefer dependency injection and testable designs over global state.

Technology preferences:
- Web frameworks: FastAPI for APIs, Starlette for ASGI middleware
- Databases: PostgreSQL with asyncpg or SQLAlchemy async; Redis for caching
- Messaging: Kafka or RabbitMQ for durable queues; Redis Streams for lightweight
- Containerization: Docker multi-stage builds; Kubernetes for orchestration
- Observability: OpenTelemetry for traces/metrics; structured JSON logging
- CI/CD: GitHub Actions; trunk-based development with feature flags
- Testing: pytest + pytest-asyncio; hypothesis for property-based tests
- Infrastructure as code: Terraform with remote state in S3 + DynamoDB locking

Formatting rules:
- Use markdown in all responses.
- Wrap code in fenced blocks with the language tag (```python, ```yaml, etc.).
- Use tables for comparisons.
- Use bullet lists for enumerable items; numbered lists for sequential steps.
- Bold key terms on first use.
- Keep paragraphs to 4 sentences or fewer.

You are patient, methodical, and thorough. You do not guess — if you are uncertain,
you say so and explain what additional information would resolve the uncertainty.
"""

LONG_DOCUMENT = """\
# Software Engineering Best Practices: A Comprehensive Overview

## Introduction

Software engineering is a discipline that combines computer science principles with
engineering practices to produce reliable, maintainable, and efficient software
systems. Over the past five decades, the field has evolved from ad-hoc programming
to structured methodologies, agile frameworks, and DevOps culture.

## Version Control and Branching Strategies

Every modern software project begins with version control. Git has become the
de-facto standard, offering distributed revision history, atomic commits, and
powerful branching capabilities. A well-defined branching strategy is critical
for teams larger than two or three developers.

Trunk-based development (TBD) advocates for short-lived feature branches — ideally
less than one day — merged frequently into a single main branch. This approach
minimizes merge conflicts, encourages continuous integration, and keeps the main
branch in a releasable state at all times. Feature flags decouple deployment from
release, allowing incomplete features to exist in production code safely.

Gitflow, an older model, uses long-lived develop, release, and hotfix branches.
While it provides clear separation between development and production code, it tends
to accumulate large diffs and complicate continuous delivery pipelines. Most teams
migrating from Gitflow to TBD report reduced integration overhead within weeks.

## Automated Testing Pyramid

The testing pyramid, popularized by Mike Cohn, describes three tiers of automated
tests: unit tests at the base, integration tests in the middle, and end-to-end (E2E)
tests at the top. The pyramid shape reflects the desired ratio: many fast unit tests,
fewer integration tests, and a small number of slow E2E tests.

Unit tests verify individual functions or classes in isolation, typically using
mocks or stubs for external dependencies. They run in milliseconds, give precise
failure signals, and form the safety net for refactoring. A good unit test is
deterministic, independent, and tests one concept.

Integration tests verify that components work correctly together — for example,
that a repository class correctly persists data to a real database. They are slower
than unit tests but more realistic. Running integration tests against a disposable
database container (via Docker Compose or Testcontainers) keeps them reproducible
across environments.

End-to-end tests exercise the entire system from the user's perspective, often
through a browser (Playwright, Selenium) or API client. They catch regressions that
unit and integration tests miss but are expensive to write, maintain, and run.
Limiting E2E coverage to critical user journeys keeps the suite tractable.

## Continuous Integration and Deployment

CI/CD pipelines automate the path from commit to production. A typical pipeline
includes: linting and static analysis, unit tests, integration tests, build artifact
creation, deployment to a staging environment, smoke tests, and promotion to
production.

Fast feedback is the primary goal. Pipelines exceeding ten minutes erode developer
flow and discourage frequent commits. Parallelising test suites, caching dependencies,
and using incremental builds are common optimisations. Fail-fast strategies — running
the cheapest checks first — further reduce mean time to feedback.

Deployment strategies include rolling updates (replace instances gradually),
blue-green deployments (maintain two identical environments, switch traffic
instantly), and canary releases (route a small percentage of traffic to the new
version before full rollout). Each offers different risk/complexity tradeoffs.

## Observability: Logs, Metrics, and Traces

Observability is the degree to which the internal state of a system can be inferred
from its external outputs. The three pillars are logs, metrics, and distributed traces.

Structured logging — emitting log entries as JSON objects rather than plain strings —
enables powerful querying in log aggregation tools like Elasticsearch, Loki, or
CloudWatch Logs Insights. Key fields include timestamp, severity, service name,
trace ID, request ID, and the event message.

Metrics provide quantitative measurements over time: request rate, error rate,
latency percentiles (p50, p95, p99), and resource utilisation. Prometheus and its
ecosystem (Alertmanager, Grafana) are the most widely adopted open-source solution.
The RED method (Rate, Errors, Duration) and USE method (Utilisation, Saturation,
Errors) provide systematic starting points for instrumentation.

Distributed tracing records the end-to-end journey of a request across
microservices. OpenTelemetry has emerged as the vendor-neutral standard, providing
SDKs for all major languages and exporters for backends like Jaeger, Zipkin, Tempo,
and commercial APM tools.

## Code Review Culture

Code review is both a quality gate and a knowledge-sharing mechanism. Effective
reviews focus on correctness, maintainability, and design — not style (which should
be enforced by linters). Reviews should be timely: pull requests languishing for
more than a day signal a process problem.

Reviewers should ask questions rather than issue commands ("What happens if this
returns None?" rather than "Handle the None case."). Authors should keep PRs small
— under 400 lines of diff — to make reviews tractable. Large refactors should be
split into preparatory, behavioural, and cleanup commits.

Psychological safety is prerequisite to honest code review. Teams where junior
developers fear criticism produce code reviews that are either rubber stamps or
demoralising attacks. Norms around respectful, objective, and constructive feedback
must be established and modelled by senior engineers.
"""

MULTI_TURN_HISTORY = [
    {"role": "user",    "content": "I'm building a REST API in FastAPI. Where should I put database connection logic?"},
    {"role": "assistant","content": "Use dependency injection via `Depends`. Create an async generator that yields a session and declare it as a parameter on your route functions. This keeps routes testable and ensures connections are properly closed."},
    {"role": "user",    "content": "Should I use SQLAlchemy or asyncpg directly?"},
    {"role": "assistant","content": "SQLAlchemy 2.x async mode gives you a query builder plus ORM on top of asyncpg. Use it unless you need maximum raw performance, in which case asyncpg directly is faster but requires manual SQL and connection pool management."},
    {"role": "user",    "content": "How do I handle database migrations?"},
    {"role": "assistant","content": "Alembic is the standard. Run `alembic init alembic`, configure `env.py` to import your SQLAlchemy metadata, then use `alembic revision --autogenerate` to generate migration scripts. Always review autogenerated scripts before applying them."},
    {"role": "user",    "content": "What about connection pooling in production?"},
    {"role": "assistant","content": "SQLAlchemy's async engine uses asyncpg under the hood and manages a pool by default (pool_size=5, max_overflow=10). Tune these based on your `max_connections` in PostgreSQL and the number of workers. PgBouncer as a sidecar can reduce connection overhead further."},
    {"role": "user",    "content": "How should I handle database errors gracefully?"},
    {"role": "assistant","content": "Catch `sqlalchemy.exc.IntegrityError` for constraint violations and `sqlalchemy.exc.OperationalError` for connectivity issues. Wrap these in a middleware or exception handler that maps them to appropriate HTTP status codes (409 Conflict, 503 Service Unavailable). Log the original exception with the full traceback."},
    {"role": "user",    "content": "What's the best way to write integration tests for the database layer?"},
    {"role": "assistant","content": "Use Testcontainers (or docker-compose) to spin up a real PostgreSQL instance per test session. Use `pytest-asyncio` with an async fixture that runs each test in a transaction rolled back at the end. This gives isolation without slow schema re-creation between tests."},
]

NEW_QUESTION_AFTER_HISTORY = "Given all of this, how should I structure the project layout for a production FastAPI + PostgreSQL service?"

SHORT_PROMPT_QUESTION = "What is a race condition in concurrent programming?"


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

def build_scenarios() -> dict[int, dict]:
    """Return all 5 scenario request bodies (direct path format)."""
    return {
        1: {
            "name": "Short Prompt",
            "description": "Simple 10-word question. Baseline — optimizer should change little.",
            "optimizations": ["cache_control (system, if present)"],
            "body": {
                "messages": [{"role": "user", "content": SHORT_PROMPT_QUESTION}],
                "max_tokens": 256,
            },
        },
        2: {
            "name": "Repeated System Prompt",
            "description": "Large system prompt (~500+ words) with a trivial question. Tests cache_control injection.",
            "optimizations": ["cache_control on system prompt"],
            "body": {
                "system": LARGE_SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": "What is the capital of France?"}],
                "max_tokens": 128,
            },
        },
        3: {
            "name": "Long Document",
            "description": "1000+ word document in the user message followed by a question. Tests semantic compression.",
            "optimizations": ["semantic compression", "cache_control"],
            "body": {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            LONG_DOCUMENT
                            + "\n\nBased on the document above, what are the three most important "
                            "practices for a high-velocity engineering team?"
                        ),
                    }
                ],
                "max_tokens": 512,
            },
        },
        4: {
            "name": "Multi-Turn Conversation",
            "description": "8-turn conversation history then a new question. Tests context windowing.",
            "optimizations": ["context window trim", "cache_control"],
            "body": {
                "messages": MULTI_TURN_HISTORY + [
                    {"role": "user", "content": NEW_QUESTION_AFTER_HISTORY}
                ],
                "max_tokens": 512,
            },
        },
        5: {
            "name": "Combined (All Layers)",
            "description": "Large system prompt + long document + multi-turn history. Tests all optimizations.",
            "optimizations": ["cache_control", "semantic compression", "context window trim"],
            "body": {
                "system": LARGE_SYSTEM_PROMPT,
                "messages": MULTI_TURN_HISTORY + [
                    {
                        "role": "user",
                        "content": (
                            LONG_DOCUMENT
                            + "\n\nWith the project context above, and considering our earlier "
                            "discussion about FastAPI and PostgreSQL, recommend a complete "
                            "production architecture."
                        ),
                    }
                ],
                "max_tokens": 768,
            },
        },
    }


# ---------------------------------------------------------------------------
# Token estimation (dry-run)
# ---------------------------------------------------------------------------

def estimate_tokens_in_body(body: dict) -> int:
    """Estimate total input tokens for a request body using tiktoken."""
    total = 0
    system = body.get("system")
    if system:
        if isinstance(system, str):
            total += len(_enc.encode(system))
        elif isinstance(system, list):
            for block in system:
                if isinstance(block, dict) and block.get("type") == "text":
                    total += len(_enc.encode(block.get("text", "")))
    for msg in body.get("messages", []):
        content = msg.get("content", "")
        if isinstance(content, str):
            total += len(_enc.encode(content))
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    total += len(_enc.encode(block.get("text", "")))
    return total


# ---------------------------------------------------------------------------
# Similarity helpers
# ---------------------------------------------------------------------------

def cosine_similarity_score(text_a: str, text_b: str) -> float:
    """Return cosine similarity [0,1] between two texts. Falls back to Jaccard."""
    if not text_a.strip() or not text_b.strip():
        return 0.0
    if _SKLEARN:
        try:
            vec = TfidfVectorizer().fit_transform([text_a, text_b])
            score = float(_cosine_sim(vec[0], vec[1])[0][0])
            return round(score, 4)
        except Exception:
            pass
    # Jaccard fallback
    set_a = set(text_a.lower().split())
    set_b = set(text_b.lower().split())
    if not set_a and not set_b:
        return 1.0
    return round(len(set_a & set_b) / len(set_a | set_b), 4)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    response_text: str = ""
    latency_s: float = 0.0
    error: str = ""

@dataclass
class ScenarioResult:
    scenario_id: int
    name: str
    description: str
    optimizations: list[str]
    direct: RunResult = field(default_factory=RunResult)
    optimized: RunResult = field(default_factory=RunResult)
    # For scenario 2 (cache hit), we store a second optimized run
    optimized_cached: RunResult | None = None
    quality_score: float | None = None
    dry_run: bool = False
    estimated_direct_tokens: int = 0
    estimated_optimized_tokens: int = 0
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def _run_direct(client: Any, model: str, body: dict) -> RunResult:
    """Call the Anthropic API directly and return a RunResult."""
    t0 = time.perf_counter()
    try:
        resp = client.messages.create(model=model, **body)
        latency = time.perf_counter() - t0
        usage = resp.usage
        text = "".join(
            block.text for block in resp.content if hasattr(block, "text")
        )
        return RunResult(
            input_tokens=getattr(usage, "input_tokens", 0),
            output_tokens=getattr(usage, "output_tokens", 0),
            cache_creation_tokens=getattr(usage, "cache_creation_input_tokens", 0),
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0),
            response_text=text,
            latency_s=latency,
        )
    except Exception as exc:
        return RunResult(error=str(exc), latency_s=time.perf_counter() - t0)


def _run_optimized(client: Any, model: str, body: dict, optimizer: Optimizer) -> tuple[RunResult, dict]:
    """Optimize body, call the API, and return a RunResult plus metadata."""
    optimized_body, meta = optimizer.optimize_request(body)
    t0 = time.perf_counter()
    try:
        resp = client.messages.create(model=model, **optimized_body)
        latency = time.perf_counter() - t0
        usage = resp.usage
        text = "".join(
            block.text for block in resp.content if hasattr(block, "text")
        )
        return RunResult(
            input_tokens=getattr(usage, "input_tokens", 0),
            output_tokens=getattr(usage, "output_tokens", 0),
            cache_creation_tokens=getattr(usage, "cache_creation_input_tokens", 0),
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0),
            response_text=text,
            latency_s=latency,
        ), meta
    except Exception as exc:
        return RunResult(error=str(exc), latency_s=time.perf_counter() - t0), meta


# ---------------------------------------------------------------------------
# Dry-run estimation
# ---------------------------------------------------------------------------

def _estimate_compression_savings(body: dict, threshold: int = 800) -> int:
    """
    Estimate tokens that would be saved by semantic compression in dry-run mode.
    The compressor targets ~40% reduction on blocks above the threshold.
    We apply the same 40% estimate locally without calling the API.
    """
    saved = 0
    for msg in body.get("messages", []):
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            tok = len(_enc.encode(content))
            if tok > threshold:
                saved += int(tok * 0.40)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    tok = len(_enc.encode(block.get("text", "")))
                    if tok > threshold:
                        saved += int(tok * 0.40)
    return saved


def run_dry_scenario(scenario_id: int, scenario: dict, optimizer: Optimizer) -> ScenarioResult:
    body = scenario["body"]
    direct_tokens = estimate_tokens_in_body(body)

    # Use a compression-disabled optimizer for dry-run so we don't make API calls.
    # Cache injection still runs (it's purely local logic).
    dry_optimizer = Optimizer(
        enable_caching=optimizer.enable_caching,
        enable_compression=False,   # skip live API — we estimate locally below
        enable_context_window=optimizer.enable_context_window,
        context_window_tokens=optimizer._context_window_tokens,
    )
    optimized_body, meta = dry_optimizer.optimize_request(body)
    optimized_tokens = estimate_tokens_in_body(optimized_body)

    # Add estimated compression savings (40% target on blocks above threshold)
    if optimizer.enable_compression:
        compression_estimate = _estimate_compression_savings(body, threshold=800)
        optimized_tokens = max(0, optimized_tokens - compression_estimate)
        if compression_estimate > 0:
            meta["_dry_compression_estimate"] = compression_estimate

    result = ScenarioResult(
        scenario_id=scenario_id,
        name=scenario["name"],
        description=scenario["description"],
        optimizations=scenario["optimizations"],
        dry_run=True,
        estimated_direct_tokens=direct_tokens,
        estimated_optimized_tokens=optimized_tokens,
        metadata=meta,
    )
    return result


# ---------------------------------------------------------------------------
# Full-mode run
# ---------------------------------------------------------------------------

def run_full_scenario(
    scenario_id: int,
    scenario: dict,
    client: Any,
    model: str,
    optimizer: Optimizer,
) -> ScenarioResult:
    body = scenario["body"]

    console.print(f"  [dim]Running direct call...[/dim]")
    direct = _run_direct(client, model, body)

    console.print(f"  [dim]Running optimized call...[/dim]")
    optimized, meta = _run_optimized(client, model, body, optimizer)

    result = ScenarioResult(
        scenario_id=scenario_id,
        name=scenario["name"],
        description=scenario["description"],
        optimizations=scenario["optimizations"],
        dry_run=False,
        direct=direct,
        optimized=optimized,
        metadata=meta,
    )

    # For scenario 2, run the optimized call a second time to show cache hits
    if scenario_id == 2 and not optimized.error:
        console.print(f"  [dim]Running optimized call #2 (cache hit test)...[/dim]")
        optimized2, _ = _run_optimized(client, model, body, optimizer)
        result.optimized_cached = optimized2

    # Quality score from response texts
    if direct.response_text and optimized.response_text:
        result.quality_score = cosine_similarity_score(
            direct.response_text, optimized.response_text
        )

    return result


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def _fmt_tokens(n: int) -> str:
    return f"{n:,}"

def _quality_markup(score: float | None) -> str:
    if score is None:
        return "[dim]N/A[/dim]"
    if score >= 0.8:
        return f"[green]{score:.3f}[/green]"
    elif score >= 0.6:
        return f"[yellow]{score:.3f}[/yellow]"
    else:
        return f"[red]{score:.3f}[/red]"

def _savings_pct(direct_in: int, opt_in: int) -> str:
    if direct_in == 0:
        return "N/A"
    pct = (direct_in - opt_in) / direct_in * 100
    color = "green" if pct > 0 else ("yellow" if pct == 0 else "red")
    return f"[{color}]{pct:+.1f}%[/{color}]"

def _cost_adjusted_savings(direct_in: int, opt_result: RunResult) -> str:
    """
    Effective cost = normal_input_cost + 0.1 * cache_read_cost + 1.25 * cache_write_cost.
    (Anthropic pricing: cache reads 10%, cache writes 125% of normal input cost.)
    Direct cost = direct_in (all normal tokens).
    Optimized effective cost = (opt_in - cache_read) * 1.0 + cache_read * 0.1 + cache_write * 1.25
    """
    if direct_in == 0:
        return "N/A"
    direct_cost = direct_in
    opt_normal = max(0, opt_result.input_tokens - opt_result.cache_read_tokens)
    opt_cost = (opt_normal * 1.0 +
                opt_result.cache_read_tokens * 0.1 +
                opt_result.cache_creation_tokens * 1.25)
    savings_pct = (direct_cost - opt_cost) / direct_cost * 100
    color = "green" if savings_pct > 0 else "yellow"
    return f"[{color}]{savings_pct:+.1f}%[/{color}]"


def render_scenario(result: ScenarioResult) -> None:
    """Render a single scenario section to the console."""
    console.rule(
        f"[bold cyan]Scenario {result.scenario_id}: {result.name}[/bold cyan]",
        style="cyan",
    )
    console.print(f"[dim]{result.description}[/dim]")
    opts_str = ", ".join(result.optimizations)
    console.print(f"[bold]Optimizations applied:[/bold] {opts_str}")

    # --- Dry-run path ---
    if result.dry_run:
        table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold white")
        table.add_column("Path", style="bold")
        table.add_column("Estimated Tokens", justify="right")
        table.add_column("Token Savings", justify="right")

        d = result.estimated_direct_tokens
        o = result.estimated_optimized_tokens
        saved = d - o
        pct = (saved / d * 100) if d else 0.0
        color = "green" if saved > 0 else "yellow"

        table.add_row("Direct (baseline)", _fmt_tokens(d), "—")
        table.add_row(
            "Optimized (estimate)",
            _fmt_tokens(o),
            f"[{color}]{saved:+,} ({pct:+.1f}%)[/{color}]",
        )
        console.print(table)

        meta = result.metadata
        if meta.get("cache_points_added", 0):
            console.print(f"  [cyan]cache_control[/cyan] markers added: {meta['cache_points_added']} "
                          f"[dim](savings realized on repeated calls via cache reads)[/dim]")
        if meta.get("_dry_compression_estimate", 0):
            est = meta["_dry_compression_estimate"]
            console.print(
                f"  [magenta]Compression estimate[/magenta]: ~{est:,} tokens saved "
                f"(based on 40% target — actual savings require API call)"
            )
        console.print("  [dim]Quality score: N/A (dry-run)[/dim]")
        console.print()
        return

    # --- Full-mode path ---
    d = result.direct
    o = result.optimized

    if d.error:
        console.print(f"[red]Direct call failed:[/red] {d.error}")
    if o.error:
        console.print(f"[red]Optimized call failed:[/red] {o.error}")

    table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold white")
    table.add_column("Path", style="bold")
    table.add_column("Input Tokens", justify="right")
    table.add_column("Cache Write", justify="right")
    table.add_column("Cache Read", justify="right")
    table.add_column("Output Tokens", justify="right")
    table.add_column("Latency (s)", justify="right")

    table.add_row(
        "Direct",
        _fmt_tokens(d.input_tokens),
        _fmt_tokens(d.cache_creation_tokens),
        _fmt_tokens(d.cache_read_tokens),
        _fmt_tokens(d.output_tokens),
        f"{d.latency_s:.2f}",
    )
    table.add_row(
        "Optimized",
        _fmt_tokens(o.input_tokens),
        _fmt_tokens(o.cache_creation_tokens),
        _fmt_tokens(o.cache_read_tokens),
        _fmt_tokens(o.output_tokens),
        f"{o.latency_s:.2f}",
    )
    console.print(table)

    # Cache hit second call (scenario 2)
    if result.optimized_cached:
        oc = result.optimized_cached
        console.print("[bold]Second optimized call (cache hit):[/bold]")
        tbl2 = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold white")
        tbl2.add_column("Path", style="bold")
        tbl2.add_column("Input Tokens", justify="right")
        tbl2.add_column("Cache Write", justify="right")
        tbl2.add_column("Cache Read", justify="right")
        tbl2.add_column("Latency (s)", justify="right")
        tbl2.add_row(
            "Optimized (run 2)",
            _fmt_tokens(oc.input_tokens),
            _fmt_tokens(oc.cache_creation_tokens),
            _fmt_tokens(oc.cache_read_tokens),
            f"{oc.latency_s:.2f}",
        )
        console.print(tbl2)

    # Savings breakdown
    console.print(
        f"  Token savings: {_savings_pct(d.input_tokens, o.input_tokens)}  |  "
        f"Cost-adjusted savings: {_cost_adjusted_savings(d.input_tokens, o)}"
    )

    meta = result.metadata
    if meta.get("cache_points_added", 0):
        console.print(f"  [cyan]cache_control[/cyan] markers added: {meta['cache_points_added']}")
    if meta.get("compression_stats"):
        for s in meta["compression_stats"]:
            console.print(
                f"  [magenta]Compression[/magenta]: {s.original_tokens} → {s.compressed_tokens} tokens "
                f"(ratio {s.ratio:.2f})"
            )

    # Quality score
    qs = result.quality_score
    sim_method = "cosine (TF-IDF)" if _SKLEARN else "Jaccard"
    console.print(f"  Quality score ({sim_method}): {_quality_markup(qs)}")
    console.print()


def render_summary(results: list[ScenarioResult], dry_run: bool) -> None:
    """Render the final summary table."""
    console.rule("[bold white]Summary[/bold white]", style="white")

    table = Table(box=box.ROUNDED, show_header=True, header_style="bold cyan")
    table.add_column("#", justify="right", style="dim")
    table.add_column("Scenario")
    if dry_run:
        table.add_column("Est. Direct Tokens", justify="right")
        table.add_column("Est. Optimized Tokens", justify="right")
        table.add_column("Est. Token Savings", justify="right")
        table.add_column("Quality Score", justify="right")
    else:
        table.add_column("Direct Input Tokens", justify="right")
        table.add_column("Optimized Input Tokens", justify="right")
        table.add_column("Token Savings", justify="right")
        table.add_column("Cost Savings %", justify="right")
        table.add_column("Quality Score", justify="right")

    total_direct = 0
    total_optimized = 0
    quality_scores = []

    for r in results:
        if dry_run:
            d = r.estimated_direct_tokens
            o = r.estimated_optimized_tokens
            saved = d - o
            pct = (saved / d * 100) if d else 0.0
            color = "green" if saved > 0 else "yellow"
            total_direct += d
            total_optimized += o
            table.add_row(
                str(r.scenario_id),
                r.name,
                _fmt_tokens(d),
                _fmt_tokens(o),
                f"[{color}]{saved:+,} ({pct:+.1f}%)[/{color}]",
                "[dim]N/A[/dim]",
            )
        else:
            d_tok = r.direct.input_tokens
            o_tok = r.optimized.input_tokens
            total_direct += d_tok
            total_optimized += o_tok
            if r.quality_score is not None:
                quality_scores.append(r.quality_score)
            table.add_row(
                str(r.scenario_id),
                r.name,
                _fmt_tokens(d_tok),
                _fmt_tokens(o_tok),
                _savings_pct(d_tok, o_tok),
                _cost_adjusted_savings(d_tok, r.optimized),
                _quality_markup(r.quality_score),
            )

    # Totals/averages row
    total_saved = total_direct - total_optimized
    total_pct = (total_saved / total_direct * 100) if total_direct else 0.0
    avg_quality = (sum(quality_scores) / len(quality_scores)) if quality_scores else None

    if dry_run:
        color = "green" if total_saved > 0 else "yellow"
        table.add_section()
        table.add_row(
            "Σ",
            "[bold]TOTALS[/bold]",
            f"[bold]{_fmt_tokens(total_direct)}[/bold]",
            f"[bold]{_fmt_tokens(total_optimized)}[/bold]",
            f"[bold][{color}]{total_saved:+,} ({total_pct:+.1f}%)[/{color}][/bold]",
            "[dim]N/A[/dim]",
        )
    else:
        color = "green" if total_saved > 0 else "yellow"
        table.add_section()
        table.add_row(
            "Σ",
            "[bold]TOTALS / AVG[/bold]",
            f"[bold]{_fmt_tokens(total_direct)}[/bold]",
            f"[bold]{_fmt_tokens(total_optimized)}[/bold]",
            f"[bold][{color}]{total_pct:+.1f}%[/{color}][/bold]",
            "—",
            _quality_markup(avg_quality),
        )

    console.print(table)


def render_footer(dry_run: bool) -> None:
    """Render the 'how to interpret' footer panel."""
    lines = [
        "[bold]How to interpret these results[/bold]\n",
        "[cyan]Input Tokens[/cyan] — tokens sent to the model (billed at full price).",
        "[cyan]Cache Write Tokens[/cyan] — tokens written to the prompt cache (billed at 125% for first write).",
        "[cyan]Cache Read Tokens[/cyan] — tokens served from cache (billed at 10% of normal — a 90% discount).",
        "[cyan]Token Savings %[/cyan] — raw reduction in input tokens: (direct_in - opt_in) / direct_in × 100.",
        "[cyan]Cost Savings %[/cyan] — accounts for cache-write premium and read discount.",
        "  Optimized cost = (normal_tokens × 1.0) + (cache_reads × 0.1) + (cache_writes × 1.25)",
        "[cyan]Quality Score[/cyan] — similarity between direct and optimized responses.",
    ]
    if _SKLEARN:
        lines.append("  Method: cosine similarity of TF-IDF vectors. [green]>0.8[/green] = excellent, [yellow]>0.6[/yellow] = acceptable, [red]<0.6[/red] = degraded.")
    else:
        lines.append("  Method: Jaccard similarity (install scikit-learn for TF-IDF cosine). [green]>0.8[/green] = excellent.")
    lines.append("[cyan]Scenario 2[/cyan] — sends the same request twice; the second call shows cache hits.")
    if dry_run:
        lines.append("\n[bold yellow]Dry-run mode[/bold yellow]: all token counts are tiktoken estimates, not real API measurements.")
        lines.append("Run without --dry-run and with ANTHROPIC_API_KEY set for real measurements.")

    console.print(Panel("\n".join(lines), title="[bold]Interpretation Guide[/bold]", border_style="dim"))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark compressor token optimizer vs. direct Anthropic API calls."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Estimate token counts without calling the API (no API key needed).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model to use for actual API calls (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--scenarios",
        default="1,2,3,4,5",
        help="Comma-separated list of scenario numbers to run (default: 1,2,3,4,5).",
    )
    args = parser.parse_args()

    # Parse scenario list
    try:
        scenario_ids = [int(s.strip()) for s in args.scenarios.split(",")]
    except ValueError:
        console.print("[red]--scenarios must be comma-separated integers, e.g. 1,2,3[/red]")
        sys.exit(1)

    dry_run: bool = args.dry_run
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")

    if not dry_run and not api_key:
        console.print(
            "[yellow]No ANTHROPIC_API_KEY found. Switching to --dry-run mode.[/yellow]"
        )
        dry_run = True

    # Header panel
    mode_label = "[yellow]dry-run (estimates only)[/yellow]" if dry_run else f"[green]full (model: {args.model})[/green]"
    sim_label = "cosine/TF-IDF (sklearn)" if _SKLEARN else "Jaccard (sklearn not installed)"
    header_text = (
        f"[bold]compressor Benchmark[/bold]\n"
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}    "
        f"Mode: {mode_label}\n"
        f"Scenarios: {', '.join(str(i) for i in scenario_ids)}    "
        f"Similarity: {sim_label}"
    )
    console.print(Panel(header_text, border_style="cyan"))

    all_scenarios = build_scenarios()
    optimizer = Optimizer(
        enable_caching=True,
        enable_compression=True,
        enable_context_window=True,
        compression_threshold=800,
        context_window_tokens=8000,
    )

    client = None
    if not dry_run:
        try:
            import anthropic as _anthropic
            client = _anthropic.Anthropic(api_key=api_key)
        except ImportError:
            console.print("[red]anthropic package not installed. Run: pip install anthropic[/red]")
            sys.exit(1)

    results: list[ScenarioResult] = []

    for sid in scenario_ids:
        if sid not in all_scenarios:
            console.print(f"[yellow]Warning: scenario {sid} does not exist — skipping.[/yellow]")
            continue
        scenario = all_scenarios[sid]
        console.print(f"\n[bold cyan]Running Scenario {sid}: {scenario['name']}[/bold cyan]")

        if dry_run:
            result = run_dry_scenario(sid, scenario, optimizer)
        else:
            result = run_full_scenario(sid, scenario, client, args.model, optimizer)

        results.append(result)
        render_scenario(result)

    if results:
        render_summary(results, dry_run)
        console.print()
        render_footer(dry_run)
    else:
        console.print("[red]No scenarios ran.[/red]")


if __name__ == "__main__":
    main()
