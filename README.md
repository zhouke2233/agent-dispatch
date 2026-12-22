# agent-dispatch

A guardrailed dispatcher for delegating tasks to multiple AI coding
agents and model APIs from one CLI.

## Why

Running several agents (Claude Code, Codex, Gemini, Manus) side by
side needs one place for the rules that keep delegation safe and
auditable:

- Model allowlists with approval gates for expensive tiers
- Read-only by default, writes only in isolated copies, results
  delivered as diffs instead of auto-merged
- Symlink-escape scanning before any write task
- Per-backend timeouts and prompt-size limits
- Usage accounting (tokens, seconds, estimated cost) in JSONL
- Parallel read-only runs for independent second opinions

## Usage

```bash
python3 dispatch.py claude "review this module" --dir ./src
python3 dispatch.py parallel --backends claude,codex "audit the diff"
python3 dispatch.py usage --today
```

Configuration lives in `config.json`: verified models, approval
patterns, limits, and an optional price table. A missing or broken
config is a hard error, never a silent default.

## Tests

```bash
python3 tests/test_guardrails.py
```

25 guardrail tests, all rejecting before any model is called, so
they run at zero API cost.
