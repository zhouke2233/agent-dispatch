#!/usr/bin/env python3
"""Guarded multi-agent dispatch wrapper (Muse remains final reviewer).

Layout (single file, sections):
  1. Config loading (config.json beside this file; DISPATCH_CONFIG and
     DISPATCH_LOG_DIR env overrides exist for tests)
  2. Common layer: validation, model gate, usage record/log, diff saving,
     result emission -- written once, shared by all backends
  3. Backends: codex / claude / gemini / manus (call mechanics only)
  4. Commands: backends / usage / parallel + per-backend dispatch

Backends:
  codex   Muse CLI in this VM, bound per-run via the custom.openai
          surrogate in a temporary CODEX_HOME (deleted after). The real
          API key never touches disk.
  claude  Claude Code CLI in ~/workspace/tools/claude-code, bound per-run
          via the custom.claude surrogate in the child env only (temp
          HOME/CLAUDE_CONFIG_DIR, deleted after). No Bash (no OS sandbox).
  gemini  Single-question Q&A via custom.gemini (free) / custom.gemini-pro
          (paid, explicit opt-in). Read-only; --dir is a file listing only.
  manus   Lite profile via custom.manus. Credits checked before dispatch,
          project instruction pushed, credits delta logged. --dir recorded
          only; task text must be self-contained.

Guardrails (all backends, values in config.json):
  - Model allowlist per backend. Unverified models need
    --allow-unverified-model (price checked first); expensive tiers
    (codex *-pro, claude *opus*) also need --user-approved; gemini paid
    Pro needs --allow-unverified-model as explicit opt-in.
  - Read-only by default. --write (codex/claude only) requires a clean
    Git tree; diff saved to logs/diff/YYYY-MM/, nothing auto-merged.
  - Timeout/prompt caps from config. Every run appends one JSON line
    (no prompt content) to logs/usage.jsonl.
  - parallel is read-only only: parallel --write is refused (same-dir
    write conflict); run writes sequentially or in isolated copies.

Usage:
  dispatch.py backends
  dispatch.py codex|claude --dir PATH --task "..." [--write] [options]
  dispatch.py gemini --dir PATH --task "..."
  dispatch.py manus --task "..."
  dispatch.py parallel --backends claude,codex --dir PATH --task "..."
  dispatch.py usage [--today | --days N]
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")

BASE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.environ.get("DISPATCH_CONFIG") or os.path.join(BASE, "config.json")
LOG_DIR = os.environ.get("DISPATCH_LOG_DIR") or os.path.join(BASE, "logs")
USAGE_LOG = os.path.join(LOG_DIR, "usage.jsonl")

CLAUDE_BIN = os.path.expanduser(
    "~/workspace/tools/claude-code/node_modules/.bin/claude")
GEMINI_ASK = os.path.expanduser(
    "~/workspace/custom-connectors/custom.gemini/bin/ask.py")
GEMINI_PRO_ASK = os.path.expanduser(
    "~/workspace/custom-connectors/custom.gemini-pro/bin/ask.py")
MANUS_ASK = os.path.expanduser(
    "~/workspace/custom-connectors/custom.manus/bin/ask.py")
MANUS_INSTRUCTION = os.path.expanduser(
    "~/workspace/custom-connectors/custom.manus/project-instruction.md")

BACKENDS = {
    "codex": "implemented: Muse CLI, per-run surrogate login",
    "claude": "implemented: Claude Code CLI, per-run surrogate env",
    "gemini": "implemented: Q&A via custom.gemini / custom.gemini-pro",
    "manus": "implemented: lite dispatch via custom.manus, credits-gated",
}

_LOG_LOCK = threading.Lock()


class DispatchError(Exception):
    """Pre-flight/guardrail failure; CLI prints it and exits 2."""


def fail(msg):
    raise DispatchError(msg)


# ---------------------------------------------------------------- config
def load_config():
    """Load and validate config.json. Missing/corrupt config is a hard
    error -- never silently fall back to built-in defaults, which could
    bypass a tightened gate."""
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            cfg = json.load(f)
    except FileNotFoundError:
        fail(f"config not found: {CONFIG_PATH} (refusing to run without it)")
    except (OSError, ValueError) as e:
        fail(f"config unreadable/corrupt: {CONFIG_PATH}: {e}")
    problems = []
    limits = cfg.get("limits") or {}
    for key in ("max_timeout_seconds", "default_timeout_seconds",
                "max_prompt_chars"):
        if not isinstance(limits.get(key), int) or limits[key] <= 0:
            problems.append(f"limits.{key} must be a positive int")
    if not isinstance((cfg.get("manus") or {}).get("min_credits"), int):
        problems.append("manus.min_credits must be an int")
    backends = cfg.get("backends") or {}
    for name in BACKENDS:
        entry = backends.get(name) or {}
        if not entry.get("default_model"):
            problems.append(f"backends.{name}.default_model missing")
        if not isinstance(entry.get("verified_models"), list):
            problems.append(f"backends.{name}.verified_models must be a list")
    if problems:
        fail("config invalid: " + "; ".join(problems))
    return cfg


def backend_cfg(cfg, backend):
    return cfg["backends"][backend]


# ------------------------------------------------------------- common layer
def git(dirpath, *args):
    return subprocess.run(
        ["git", "-C", dirpath, *args], capture_output=True, text=True, timeout=60
    )


def is_expensive(cfg, backend, model):
    entry = backend_cfg(cfg, backend)
    return (any(model.endswith(s) for s in entry.get("approval_suffixes", []))
            or any(s in model for s in entry.get("approval_contains", [])))


def is_paid_gemini(cfg, model):
    return any(s in model
               for s in backend_cfg(cfg, "gemini").get("paid_contains", []))


def check_model(cfg, backend, model, allow_unverified, user_approved):
    """One model gate for all backends (gemini paid-Pro rule included)."""
    verified = model in backend_cfg(cfg, backend)["verified_models"]
    if backend == "gemini" and is_paid_gemini(cfg, model):
        if not allow_unverified:
            fail(f"model {model} is paid Pro (prepaid credits, slow); "
                 "pass --allow-unverified-model to opt in explicitly")
        return
    if verified:
        return
    if not allow_unverified:
        fail(f"model {model} is not price-verified; check price first, then "
             "pass --allow-unverified-model")
    if is_expensive(cfg, backend, model) and not user_approved:
        fail(f"model {model} is an expensive tier; needs the user's "
             "approval (--user-approved) for this task")


def validate_task(cfg, args):
    """Shared pre-flight; returns (workdir, is_git)."""
    limits = cfg["limits"]
    workdir = os.path.abspath(os.path.expanduser(args.dir))
    if not os.path.isdir(workdir):
        fail(f"directory does not exist: {workdir}")
    if len(args.task) > limits["max_prompt_chars"]:
        fail(f"task too long: {len(args.task)} > "
             f"{limits['max_prompt_chars']} chars")
    if args.timeout <= 0 or args.timeout > limits["max_timeout_seconds"]:
        fail(f"timeout must be 1..{limits['max_timeout_seconds']}s")
    is_git = git(workdir, "rev-parse", "--is-inside-work-tree").returncode == 0
    if args.write:
        if not is_git:
            fail("--write requires a Git repository (diff must be reviewable)")
        dirty = git(workdir, "status", "--porcelain").stdout.strip()
        if dirty:
            fail("--write requires a clean Git tree; commit/stash first:\n"
                 + dirty)
    return workdir, is_git


def base_record(cfg, backend, args, workdir, stamp):
    record = {
        "ts": stamp,
        "backend": backend,
        "model": getattr(args, "model", None),
        "mode": "write" if args.write else "read-only",
        "dir": workdir,
        "task_len": len(args.task),
        "task_sha256": hashlib.sha256(args.task.encode()).hexdigest()[:16],
    }
    if backend != "manus":
        record["unverified_model"] = (
            record["model"]
            not in backend_cfg(cfg, backend)["verified_models"])
    record["user_approved"] = bool(getattr(args, "user_approved", False))
    return record


def log_usage(record):
    with _LOG_LOCK:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(USAGE_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_diff(workdir, stamp, surrogate):
    """Save full diff incl. untracked contents, surrogate redacted, to
    logs/diff/YYYY-MM/. Never follows untracked symlinks out of the repo."""
    diff = git(workdir, "diff", "HEAD").stdout
    status = git(workdir, "status", "--porcelain").stdout.strip()
    for line in status.splitlines():
        if line.startswith("?? "):
            rel = line[3:].strip().strip('"')
            if os.path.islink(os.path.join(workdir, rel)):
                diff += f"\n# skipped untracked symlink: {rel}\n"
                continue
            r = subprocess.run(
                ["git", "-C", workdir, "diff", "--no-index",
                 "--", "/dev/null", rel],
                capture_output=True, text=True, timeout=60,
            )
            diff += r.stdout
    if not (diff or status):
        return None
    month_dir = os.path.join(LOG_DIR, "diff", f"{stamp[:4]}-{stamp[4:6]}")
    os.makedirs(month_dir, exist_ok=True)
    diff_path = os.path.join(
        month_dir, f"diff-{stamp}-{os.getpid()}-{os.urandom(3).hex()}.patch")
    with open(diff_path, "x", encoding="utf-8") as f:
        f.write(diff.replace(surrogate, "[redacted]"))
        if status:
            f.write("\n# git status --porcelain after run:\n")
            for line in status.splitlines():
                f.write("# " + line + "\n")
    return diff_path


def redact(text, surrogate):
    return str(text).replace(surrogate, "[redacted]") if surrogate else str(text)


def finish(record, answer, summary, exit_code, stderr_tail=""):
    """Log the run and return a result dict (CLI/parallel print it)."""
    log_usage(record)
    return {"backend": record["backend"], "model": record.get("model"),
            "exit": exit_code, "secs": record.get("secs"),
            "answer": answer, "summary": summary,
            "stderr_tail": stderr_tail,
            "diff_file": record.get("diff_file")}


def emit(result):
    if result["answer"]:
        print(result["answer"].rstrip())
    print("\n" + result["summary"], file=sys.stderr)
    if result["exit"] != 0 and result["stderr_tail"]:
        print("[dispatch] stderr tail:\n" + result["stderr_tail"],
              file=sys.stderr)
    return result["exit"]


def get_surrogate(provider):
    from dynamic_credentials import dynamic_credential_entry
    entry = dynamic_credential_entry(provider)
    surrogate = str(entry["surrogate"]).strip()
    if not surrogate.startswith("hsurr:"):
        fail("refusing to run: credential is not a surrogate")
    return surrogate


def clean_env(*prefixes):
    return {k: v for k, v in os.environ.items()
            if not k.startswith(prefixes)}


def run_child(cmd, timeout, env=None, cwd=None, input_text=None):
    """Run a child with stdin DEVNULL unless input is given (codex exec
    hung 300s waiting for piped stdin EOF, 2026-12-21). Returns
    (exit_code, stdout, stderr); timeout -> 124."""
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, env=env,
            cwd=cwd, input=input_text,
            stdin=None if input_text is not None else subprocess.DEVNULL,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired as e:
        stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
        return 124, stdout, stderr + f"\ndispatch: timed out after {timeout}s"


def now_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# ----------------------------------------------------------------- backends
def run_codex(cfg, args):
    workdir, is_git = validate_task(cfg, args)
    check_model(cfg, "codex", args.model, args.allow_unverified_model,
                args.user_approved)
    surrogate = get_surrogate("custom.openai")
    started = time.time()
    stamp = now_stamp()
    record = base_record(cfg, "codex", args, workdir, stamp)
    os.makedirs(os.path.join(BASE, "tmp"), exist_ok=True)
    with tempfile.TemporaryDirectory(
            prefix="codex-dispatch-", dir=os.path.join(BASE, "tmp")) as td:
        env = clean_env("OPENAI_", "CODEX_", "ANTHROPIC_", "GEMINI_")
        env["CODEX_HOME"] = td
        env["HOME"] = td
        login = subprocess.run(
            ["codex", "login", "--with-api-key"], input=surrogate,
            capture_output=True, text=True, timeout=60, env=env, cwd=td)
        if login.returncode != 0:
            fail("codex login failed: "
                 + redact((login.stderr or "")[-500:], surrogate))
        # Force HTTPS: VM proxy strips WebSocket upgrade headers and codex
        # otherwise retries wss 5x before falling back (~10s).
        with open(os.path.join(td, "config.toml"), "w", encoding="utf-8") as f:
            f.write(
                'model_provider = "openai_https"\n'
                "[model_providers.openai_https]\n"
                'name = "OpenAI HTTPS"\n'
                'base_url = "https://api.openai.com/v1"\n'
                'wire_api = "responses"\n'
                "requires_openai_auth = true\n"
                "supports_websockets = false\n")
        last_msg = os.path.join(td, "last.txt")
        cmd = ["codex", "exec",
               "--sandbox", "workspace-write" if args.write else "read-only",
               "--ephemeral", "--color", "never",
               "-C", workdir, "-m", args.model, "-o", last_msg]
        if not is_git:
            cmd.append("--skip-git-repo-check")
        cmd.append(args.task)
        exit_code, stdout, stderr = run_child(
            cmd, args.timeout, env=env, cwd=workdir)
        answer = ""
        if os.path.exists(last_msg):
            with open(last_msg, encoding="utf-8", errors="replace") as f:
                answer = f.read()
        if not answer:
            answer = stdout
    secs = round(time.time() - started, 1)
    m = re.search(r"tokens used\s*\n?\s*([\d,]+)", stderr)
    tokens = int(m.group(1).replace(",", "")) if m else None
    record.update({"secs": secs, "exit": exit_code, "tokens": tokens})
    diff_path = None
    if args.write and is_git:
        diff_path = save_diff(workdir, stamp, surrogate)
        if diff_path:
            record["diff_file"] = diff_path
    summary = (f"[dispatch] backend=codex model={args.model} "
               f"mode={record['mode']} exit={exit_code} secs={secs} "
               f"tokens={tokens if tokens is not None else 'unknown'}"
               + (f" diff={diff_path}" if diff_path else ""))
    return finish(record, redact(answer, surrogate), summary, exit_code,
                  redact(stderr, surrogate)[-1500:] if exit_code else "")


def run_claude(cfg, args):
    workdir, is_git = validate_task(cfg, args)
    check_model(cfg, "claude", args.model, args.allow_unverified_model,
                args.user_approved)
    if not os.path.isfile(CLAUDE_BIN):
        fail(f"Claude Code not installed at {CLAUDE_BIN}")
    # No OS sandbox: refuse dirs containing symlinks that resolve outside
    # workdir, else Read/Grep could exfiltrate host files (review 2026-12-22).
    real_root = os.path.realpath(workdir)
    for root, dirs, files in os.walk(workdir):
        dirs[:] = [d for d in dirs if d != ".git"]
        for name in dirs + files:
            path = os.path.join(root, name)
            if os.path.islink(path):
                target = os.path.realpath(path)
                if target != real_root and not target.startswith(
                        real_root + os.sep):
                    fail(f"symlink escapes --dir: {path} -> {target}; "
                         "remove it or use the codex backend (sandboxed)")
    surrogate = get_surrogate("custom.claude")
    started = time.time()
    stamp = now_stamp()
    record = base_record(cfg, "claude", args, workdir, stamp)
    # Tool whitelist is the confinement: Bash is never granted.
    tools = "Read,Grep,Glob,Edit,Write" if args.write else "Read,Grep,Glob"
    os.makedirs(os.path.join(BASE, "tmp"), exist_ok=True)
    with tempfile.TemporaryDirectory(
            prefix="claude-dispatch-", dir=os.path.join(BASE, "tmp")) as td:
        env = clean_env("OPENAI_", "CODEX_", "ANTHROPIC_", "CLAUDE_",
                        "GEMINI_")
        env["HOME"] = td
        env["CLAUDE_CONFIG_DIR"] = td
        # Surrogate only in child env; --bare = strict API-key auth.
        env["ANTHROPIC_API_KEY"] = surrogate
        cmd = [CLAUDE_BIN, "--bare", "-p", args.task,
               "--model", args.model, "--output-format", "json",
               "--tools", tools,
               "--permission-mode",
               "acceptEdits" if args.write else "dontAsk"]
        exit_code, stdout, stderr = run_child(
            cmd, args.timeout, env=env, cwd=workdir)
    secs = round(time.time() - started, 1)
    answer, tokens, cost = stdout, None, None
    try:
        data = json.loads(stdout)
        answer = data.get("result") or stdout
        usage = data.get("usage") or {}
        tokens = sum(usage.get(k, 0) for k in (
            "input_tokens", "cache_creation_input_tokens",
            "cache_read_input_tokens", "output_tokens"))
        cost = data.get("total_cost_usd")
        if data.get("is_error") and exit_code == 0:
            exit_code = 1
    except (ValueError, AttributeError):
        pass
    record.update({"secs": secs, "exit": exit_code, "tokens": tokens,
                   "cost_usd": cost})
    diff_path = None
    if args.write and is_git:
        diff_path = save_diff(workdir, stamp, surrogate)
        if diff_path:
            record["diff_file"] = diff_path
    summary = (f"[dispatch] backend=claude model={args.model} "
               f"mode={record['mode']} exit={exit_code} secs={secs} "
               f"tokens={tokens if tokens is not None else 'unknown'} "
               f"cost_usd={cost if cost is not None else 'unknown'}"
               + (f" diff={diff_path}" if diff_path else ""))
    return finish(record, redact(answer, surrogate), summary, exit_code,
                  redact(stderr, surrogate)[-1500:] if exit_code else "")


def run_gemini(cfg, args):
    if args.write:
        fail("gemini backend is read-only Q&A; --write not supported")
    workdir, _ = validate_task(cfg, args)
    check_model(cfg, "gemini", args.model, args.allow_unverified_model,
                args.user_approved)
    paid = is_paid_gemini(cfg, args.model)
    # --dir contributes a capped file listing only; contents never read.
    listing = []
    for root, dirs, files in os.walk(workdir):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__",
                                                "node_modules")]
        for name in sorted(files):
            path = os.path.join(root, name)
            try:
                listing.append(f"{os.path.relpath(path, workdir)} "
                               f"({os.path.getsize(path)}B)")
            except OSError:
                pass
            if len(listing) >= 200:
                break
        if len(listing) >= 200:
            break
    prompt = args.task
    if listing:
        prompt += ("\n\n[File listing of the working directory "
                   "(names+sizes only, contents not included):\n"
                   + "\n".join(listing) + "]")
    if len(prompt) > cfg["limits"]["max_prompt_chars"]:
        fail(f"task+listing too long: {len(prompt)} > "
             f"{cfg['limits']['max_prompt_chars']} chars")
    record = base_record(cfg, "gemini", args, workdir, now_stamp())
    record["paid"] = paid
    helper = GEMINI_PRO_ASK if paid else GEMINI_ASK
    started = time.time()
    exit_code, answer, stderr = run_child(
        [sys.executable, helper, "--model", args.model], args.timeout,
        cwd=workdir, input_text=prompt)
    if exit_code == 124:
        stderr = "dispatch: timed out"
    secs = round(time.time() - started, 1)
    m = re.search(r"'totalTokenCount':\s*(\d+)", stderr or "")
    tokens = int(m.group(1)) if m else None
    record.update({"secs": secs, "exit": exit_code, "tokens": tokens})
    summary = (f"[dispatch] backend=gemini model={args.model} paid={paid} "
               f"exit={exit_code} secs={secs} "
               f"tokens={tokens if tokens is not None else 'unknown'}")
    return finish(record, answer, summary, exit_code,
                  (stderr or "")[-1000:] if exit_code else "")


def manus_call(*argv, timeout=120):
    proc = subprocess.run(
        [sys.executable, MANUS_ASK, *argv],
        capture_output=True, text=True, stdin=subprocess.DEVNULL,
        timeout=timeout)
    try:
        return proc.returncode, json.loads(proc.stdout)
    except ValueError:
        return proc.returncode, {"ok": False, "raw": proc.stdout[:1000],
                                  "stderr": proc.stderr[:500]}


def manus_credits():
    _, out = manus_call("credits")
    return out.get("total_credits")


def run_manus(cfg, args):
    if args.write:
        fail("manus backend has no local write access; --write not supported")
    workdir, _ = validate_task(cfg, args)
    args.model = cfg["manus"].get("profile", "lite")
    record = base_record(cfg, "manus", args, workdir, now_stamp())
    started = time.time()
    min_credits = cfg["manus"]["min_credits"]
    credits_before = manus_credits()
    record["credits_before"] = credits_before
    if credits_before is None:
        record.update({"secs": 0, "exit": 2})
        log_usage(record)
        fail("could not read Manus credits; not dispatching")
    if credits_before < min_credits:
        record.update({"secs": 0, "exit": 2})
        log_usage(record)
        fail(f"Manus credits {credits_before} < {min_credits}; "
             "not dispatching, tell the user")
    # Push current project instruction; warn+log if rules files are newer
    # (editorial sync may be stale).
    stale = False
    try:
        instr_mtime = os.path.getmtime(MANUS_INSTRUCTION)
        for path in ("~/AGENTS.md", "~/MEMORY.md"):
            if os.path.getmtime(os.path.expanduser(path)) > instr_mtime:
                stale = True
    except OSError:
        pass
    rc, out = manus_call("project-update", MANUS_INSTRUCTION)
    record["instruction_pushed"] = bool(out.get("ok", rc == 0))
    record["rules_maybe_stale"] = stale
    if stale:
        print("[dispatch] warning: AGENTS.md/MEMORY.md newer than Manus "
              "project-instruction.md; pushed current file, editorial "
              "sync may be needed", file=sys.stderr)
    rc, out = manus_call("create", args.task, args.model)
    task_id = (out.get("task_id") or out.get("id")
               or (out.get("task") or {}).get("id")
               or (out.get("data") or {}).get("task_id"))
    record["manus_task_id"] = task_id
    if not task_id:
        record.update({"secs": round(time.time() - started, 1), "exit": 1})
        log_usage(record)
        print(json.dumps(out, ensure_ascii=False)[:2000])
        fail("Manus create returned no task id (see above)")
    rc, out = manus_call("wait", str(task_id), str(args.timeout),
                         timeout=args.timeout + 120)
    timed_out = bool(out.get("timeout"))
    status = str(out.get("status") or (out.get("task") or {}).get("status")
                 or ("timeout" if timed_out else "unknown"))
    record["manus_status"] = status
    answer = ""
    if not timed_out:
        _, msgs = manus_call("messages", str(task_id))
        for item in msgs.get("messages") or msgs.get("data") or []:
            # Real shape (verified 2026-12-22): type=assistant_message
            # with assistant_message.content.
            if item.get("type") == "assistant_message":
                content = (item.get("assistant_message") or {}).get("content")
                if content:
                    answer = content if isinstance(content, str) else \
                        json.dumps(content, ensure_ascii=False)
                    break
    credits_after = manus_credits()
    record["credits_after"] = credits_after
    record["credits_used"] = (credits_before - credits_after
                              if credits_after is not None else None)
    secs = round(time.time() - started, 1)
    exit_code = 124 if timed_out else (0 if status.lower() in
                                       ("completed", "stopped") else 1)
    record.update({"secs": secs, "exit": exit_code, "tokens": None})
    if not answer:
        answer = (f"Manus task {task_id} still running after "
                  f"{args.timeout}s; status={status}. Check later: "
                  f"ask.py detail {task_id}") if timed_out else \
            json.dumps(out, ensure_ascii=False)[:2000]
    summary = (f"[dispatch] backend=manus task={task_id} status={status} "
               f"exit={exit_code} secs={secs} credits {credits_before}->"
               f"{credits_after} (used {record['credits_used']})")
    return finish(record, answer, summary, exit_code)


RUNNERS = {"codex": run_codex, "claude": run_claude,
           "gemini": run_gemini, "manus": run_manus}


# ----------------------------------------------------------------- commands
def cmd_usage(cfg, args):
    """Summarize logs/usage.jsonl by backend+model. --today = current UTC
    day; --days N = last N days incl. today; default = all records.
    Old records (pre-refactor) read the same way."""
    cutoff = None
    if args.today:
        cutoff = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0)
    elif args.days:
        cutoff = (datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0)
            - timedelta(days=args.days - 1))
    groups = {}
    total = 0
    if os.path.isfile(USAGE_LOG):
        with open(USAGE_LOG, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    ts = datetime.strptime(
                        rec["ts"], "%Y%m%dT%H%M%SZ").replace(
                        tzinfo=timezone.utc)
                except (ValueError, KeyError, TypeError):
                    continue
                if cutoff and ts < cutoff:
                    continue
                total += 1
                key = (rec.get("backend"), rec.get("model"))
                g = groups.setdefault(key, {"runs": 0, "failures": 0,
                                            "tokens": 0, "cost_usd": 0.0,
                                            "credits_used": 0, "secs": 0.0})
                g["runs"] += 1
                if rec.get("exit"):
                    g["failures"] += 1
                g["tokens"] += rec.get("tokens") or 0
                cost = rec.get("cost_usd")
                if cost is None:
                    price = (cfg.get("prices_usd_per_1k_tokens") or {}).get(
                        rec.get("model"))
                    if price and rec.get("tokens"):
                        cost = rec["tokens"] / 1000 * price
                g["cost_usd"] += cost or 0.0
                g["credits_used"] += rec.get("credits_used") or 0
                g["secs"] += rec.get("secs") or 0
    scope = ("today (UTC)" if args.today else
             f"last {args.days} days" if args.days else "all time")
    print(f"usage {scope}: {total} runs")
    for (backend, model), g in sorted(groups.items()):
        print(f"{backend}/{model}: runs={g['runs']} "
              f"failures={g['failures']} tokens={g['tokens']} "
              f"cost_usd={g['cost_usd']:.4f} "
              f"credits_used={g['credits_used']} secs={g['secs']:.1f}")
    return 0


def cmd_parallel(cfg, args):
    """Same task to several backends concurrently, read-only only.
    Parallel --write is refused: two writers in one directory conflict;
    run writes sequentially or point each at its own isolated copy."""
    names = [n.strip() for n in args.backends.split(",") if n.strip()]
    if len(names) < 2:
        fail("parallel needs at least two backends, e.g. --backends claude,codex")
    if len(set(names)) != len(names):
        fail("parallel backends must be distinct")
    for name in names:
        if name not in RUNNERS:
            fail(f"unknown backend: {name} (have {', '.join(RUNNERS)})")
    if args.write:
        fail("parallel --write refused (same-dir write conflict); "
             "run writes sequentially or in isolated copies")
    models = {}
    if args.models:
        for pair in args.models.split(","):
            if "=" not in pair:
                fail(f"--models entry must be backend=model: {pair}")
            k, v = pair.split("=", 1)
            models[k.strip()] = v.strip()

    def one(name):
        sub = argparse.Namespace(
            dir=args.dir, task=args.task, write=False,
            model=models.get(name, backend_cfg(cfg, name)["default_model"]),
            timeout=args.timeout,
            allow_unverified_model=args.allow_unverified_model,
            user_approved=args.user_approved)
        try:
            return RUNNERS[name](cfg, sub)
        except DispatchError as e:
            return {"backend": name, "model": sub.model, "exit": 2,
                    "secs": None, "answer": "",
                    "summary": f"[dispatch] backend={name} refused: {e}",
                    "stderr_tail": "", "diff_file": None}

    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        results = list(pool.map(one, names))
    for result in results:
        print(f"=== {result['backend']} ({result['model']}) "
              f"exit={result['exit']} secs={result['secs']} ===")
        if result["answer"]:
            print(result["answer"].rstrip())
        print()
        print(result["summary"], file=sys.stderr)
        if result["exit"] != 0 and result["stderr_tail"]:
            print("[dispatch] stderr tail:\n" + result["stderr_tail"],
                  file=sys.stderr)
    return 0 if all(r["exit"] == 0 for r in results) else 1


def add_task_args(p, cfg, backend, dir_required=True, write_help=None):
    p.add_argument("--dir", required=dir_required,
                   default=None if dir_required else ".",
                   help="working directory (scope)")
    p.add_argument("--task", required=True, help="task text")
    p.add_argument("--write", action="store_true", help=write_help)
    if backend != "manus":
        p.add_argument("--model",
                       default=backend_cfg(cfg, backend)["default_model"])
        p.add_argument("--allow-unverified-model", action="store_true")
    p.add_argument("--timeout", type=int,
                   default=cfg["limits"]["default_timeout_seconds"])
    p.add_argument("--user-approved", action="store_true",
                   help="user approved an expensive-tier model for this task")


def main(argv=None):
    try:
        cfg = load_config()
    except DispatchError as e:
        print(f"dispatch: {e}", file=sys.stderr)
        return 2
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="backend", required=True)
    sub.add_parser("backends", help="list backends and status")
    add_task_args(sub.add_parser("codex", help="dispatch to Muse CLI"),
                  cfg, "codex",
                  write_help="workspace-write sandbox; clean Git tree")
    add_task_args(sub.add_parser("claude", help="dispatch to Claude Code"),
                  cfg, "claude",
                  write_help="allow Edit/Write tools; clean Git tree")
    add_task_args(sub.add_parser("gemini", help="Q&A via Gemini (read-only)"),
                  cfg, "gemini", dir_required=False,
                  write_help="unsupported; errors out")
    add_task_args(sub.add_parser("manus", help="dispatch lite task to Manus"),
                  cfg, "manus", dir_required=False,
                  write_help="unsupported; errors out")
    pp = sub.add_parser("parallel", help="same task, several backends")
    pp.add_argument("--backends", required=True,
                    help="comma list, e.g. claude,codex")
    pp.add_argument("--models", help="per-backend models, e.g. codex=gpt-5.3-codex")
    pp.add_argument("--dir", default=".", help="working directory (scope)")
    pp.add_argument("--task", required=True, help="task text")
    pp.add_argument("--write", action="store_true",
                    help="refused in parallel (write conflict)")
    pp.add_argument("--timeout", type=int,
                    default=cfg["limits"]["default_timeout_seconds"])
    pp.add_argument("--allow-unverified-model", action="store_true")
    pp.add_argument("--user-approved", action="store_true")
    pu = sub.add_parser("usage", help="summarize usage log")
    pu.add_argument("--today", action="store_true", help="current UTC day")
    pu.add_argument("--days", type=int, help="last N days incl. today")
    args = parser.parse_args(argv)
    try:
        if args.backend == "backends":
            for name, desc in BACKENDS.items():
                print(f"{name}: {desc}")
            return 0
        if args.backend == "usage":
            if args.days is not None and args.days <= 0:
                fail("--days must be positive")
            return cmd_usage(cfg, args)
        if args.backend == "parallel":
            return cmd_parallel(cfg, args)
        return emit(RUNNERS[args.backend](cfg, args))
    except DispatchError as e:
        print(f"dispatch: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
