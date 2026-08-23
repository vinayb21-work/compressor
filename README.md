# compressor

A CLI tool and local proxy that reduces LLM token usage without compromising response quality. Works with Anthropic (Claude) and any OpenAI-compatible endpoint.

## How it works

Every request passes through up to three optimization layers before reaching the model:

| Layer | What it does | When it fires |
|---|---|---|
| **Prompt caching** | Injects `cache_control` markers on system prompts and large content blocks so repeated tokens are billed at 10% of normal cost | Anthropic requests only — always on |
| **Semantic compression** | Uses a cheap model (Haiku / gpt-4o-mini) to compress large user messages before sending to the primary model | Input exceeds token threshold (default: 800) |
| **Context windowing** | Summarises old conversation turns instead of re-sending full history every time | Conversation history exceeds 8,000 tokens |

## Installation

Requires Python 3.11+.

```bash
cd compressor
pip install -e .
```

The `compressor` binary is installed to your Python bin directory. Add it to your PATH if needed:

```bash
# macOS (Homebrew Python or framework Python)
export PATH="/Library/Frameworks/Python.framework/Versions/3.12/bin:$PATH"
```

## Usage

### Proxy mode (transparent — works with any client)

Start the proxy once, then point your LLM client at it. All optimizations are applied transparently.

```bash
# Anthropic
ANTHROPIC_API_KEY=sk-ant-... compressor serve

# OpenAI / compatible gateway
OPENAI_API_KEY=sk-... \
OPENAI_BASE_URL=https://your-gateway.example.com \
compressor serve
```

Then configure your client:

```bash
# Claude Code CLI
ANTHROPIC_BASE_URL=http://localhost:8082 claude

# OpenAI SDK
export OPENAI_BASE_URL=http://localhost:8082
```

```python
import anthropic
client = anthropic.Anthropic(base_url="http://localhost:8082")

import openai
client = openai.OpenAI(base_url="http://localhost:8082/v1")
```

### Chat mode (built-in interactive REPL)

```bash
ANTHROPIC_API_KEY=sk-ant-... compressor chat
compressor chat --model claude-opus-4-7
```

### Options

```
compressor serve [OPTIONS]
  --port INTEGER              Port to listen on (default: 8082)
  --compression-threshold INT Min tokens to trigger compression (default: 800)
  --no-cache                  Disable prompt caching
  --no-compress               Disable semantic compression
  --no-context-window         Disable context window management

compressor chat [OPTIONS]
  --model TEXT                Model to use (default: claude-sonnet-4-6)
  --no-cache / --no-compress / --no-context-window
```

## Benchmark

Run a comparison of direct vs optimized token usage:

```bash
# Dry run — estimates only, no API calls needed
python3 benchmark.py --dry-run

# Full run with real API measurements
ANTHROPIC_API_KEY=sk-ant-... python3 benchmark.py --model claude-haiku-4-5-20251001

# OpenAI endpoint
OPENAI_API_KEY=sk-... OPENAI_BASE_URL=https://your-gateway python3 benchmark.py
```

Sample results against an OpenAI-compatible gateway:

| Scenario | Direct tokens | Proxy tokens | Saving |
|---|---|---|---|
| Short prompt | 18 | 18 | 0% |
| Long document | 550 | 109 | **80%** |
| Large system prompt | 421 | 421 | 0%* |
| Multi-turn (10 turns) | 202 | 202 | 0%* |

*Context windowing and system-prompt caching savings compound in longer sessions.

## Environment variables

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Anthropic API key (for Anthropic requests and Haiku compression) |
| `OPENAI_API_KEY` | OpenAI / compatible gateway key |
| `OPENAI_BASE_URL` | Custom OpenAI-compatible endpoint (default: `https://api.openai.com`) |
| `COMPRESSOR_OPENAI_MODEL` | Model used for OpenAI-path compression (default: `gpt-4o-mini`) |

## Architecture

```
compressor/
├── cli.py            # click CLI — serve, chat, stats commands
├── proxy.py          # FastAPI proxy — intercepts /v1/messages and /v1/chat/completions
├── optimizer.py      # Orchestrates all optimization passes
├── caching.py        # cache_control injection for Anthropic requests
├── compressor.py     # Semantic compression via Haiku or gpt-4o-mini
├── context_window.py # Conversation history summarization
└── analytics.py      # Token tracking and savings reporting
```

The proxy supports both providers in a single process — Anthropic requests go to `/v1/messages`, OpenAI requests go to `/v1/chat/completions`, and each is routed to the appropriate backend with the correct auth headers.
