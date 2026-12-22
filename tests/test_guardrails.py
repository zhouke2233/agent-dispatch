#!/usr/bin/env python3
"""Guardrail tests for dispatch.py. All cases must fail BEFORE any model
call, so running this suite costs nothing.

Run: python3 ~/workspace/agent-dispatch/tests/test_guardrails.py
Exit 0 = all pass. Prints PASS/FAIL per case and a count.
"""
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DISPATCH = os.path.join(BASE, "dispatch.py")

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'} {name}"
          + (f" -- {detail}" if detail and not cond else ""))


def run_cli(args, env_extra=None):
    env = dict(os.environ)
    env.update(env_extra or {})
    proc = subprocess.run([sys.executable, DISPATCH, *args],
                          capture_output=True, text=True, timeout=60, env=env)
    return proc.returncode, proc.stdout + proc.stderr


def expect_refused(name, args, needle, env_extra=None):
    rc, out = run_cli(args, env_extra)
    check(name, rc == 2 and needle in out, f"rc={rc} out={out[:200]}")


def git_repo(path):
    subprocess.run(["git", "init", "-q", path], check=True)
    subprocess.run(["git", "-C", path, "config", "user.email", "t@t"],
                   check=True)
    subprocess.run(["git", "-C", path, "config", "user.name", "t"],
                   check=True)
    with open(os.path.join(path, "a.txt"), "w") as f:
        f.write("hello\n")
    subprocess.run(["git", "-C", path, "add", "."], check=True)
    subprocess.run(["git", "-C", path, "commit", "-qm", "init"], check=True)


def main():
    with tempfile.TemporaryDirectory() as td:
        log_env = {"DISPATCH_LOG_DIR": os.path.join(td, "logs")}
        plain = os.path.join(td, "plain")
        os.makedirs(plain)
        repo = os.path.join(td, "repo")
        os.makedirs(repo)
        git_repo(repo)

        # Model gates (refused before any model call)
        expect_refused("codex unverified model refused",
                       ["codex", "--dir", plain, "--task", "x",
                        "--model", "gpt-unknown"], "not price-verified",
                       log_env)
        expect_refused("codex pro without user approval refused",
                       ["codex", "--dir", plain, "--task", "x",
                        "--model", "gpt-5.5-pro",
                        "--allow-unverified-model"], "expensive tier",
                       log_env)
        expect_refused("claude unverified model refused",
                       ["claude", "--dir", plain, "--task", "x",
                        "--model", "claude-unknown"], "not price-verified",
                       log_env)
        expect_refused("claude opus without user approval refused",
                       ["claude", "--dir", plain, "--task", "x",
                        "--model", "claude-opus-4-6",
                        "--allow-unverified-model"], "expensive tier",
                       log_env)
        expect_refused("gemini paid pro without opt-in refused",
                       ["gemini", "--dir", plain, "--task", "x",
                        "--model", "gemini-pro-latest"], "paid Pro", log_env)
        expect_refused("gemini unverified model refused",
                       ["gemini", "--dir", plain, "--task", "x",
                        "--model", "gemini-unknown"], "not price-verified",
                       log_env)

        # Write-mode gates
        expect_refused("gemini --write refused",
                       ["gemini", "--dir", plain, "--task", "x", "--write"],
                       "read-only", log_env)
        expect_refused("manus --write refused",
                       ["manus", "--dir", plain, "--task", "x", "--write"],
                       "no local write", log_env)
        expect_refused("codex --write non-git refused",
                       ["codex", "--dir", plain, "--task", "x", "--write"],
                       "Git repository", log_env)
        expect_refused("claude --write non-git refused",
                       ["claude", "--dir", plain, "--task", "x", "--write"],
                       "Git repository", log_env)
        with open(os.path.join(repo, "dirty.txt"), "w") as f:
            f.write("dirty\n")
        expect_refused("codex --write dirty tree refused",
                       ["codex", "--dir", repo, "--task", "x", "--write"],
                       "clean Git tree", log_env)
        os.remove(os.path.join(repo, "dirty.txt"))

        # Symlink escape (claude, read-only still refused)
        secret = os.path.join(td, "secret.txt")
        with open(secret, "w") as f:
            f.write("SECRET-OUTSIDE\n")
        os.symlink(secret, os.path.join(repo, "link.txt"))
        expect_refused("claude symlink escape refused",
                       ["claude", "--dir", repo, "--task", "x"],
                       "symlink escapes", log_env)

        # save_diff must not follow untracked symlinks (unit, via import)
        env = dict(os.environ, **log_env)
        code = (
            "import importlib.util, os\n"
            f"spec = importlib.util.spec_from_file_location('d', {DISPATCH!r})\n"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            "open(os.path.join(%r, 'b.txt'), 'w').write('newfile-content\\n')\n"
            "p = m.save_diff(%r, '20261222T000000Z', 'hsurr:dummy')\n"
            "c = open(p).read()\n"
            "print(p)\n"
            "print('leaked', 'SECRET-OUTSIDE' in c)\n"
            "print('included', 'newfile-content' in c)\n"
            "print('noted', 'skipped untracked symlink: link.txt' in c)\n"
        ) % (repo, repo)
        proc = subprocess.run([sys.executable, "-c", code],
                              capture_output=True, text=True, env=env)
        check("save_diff skips untracked symlink, keeps normal file",
              "leaked False" in proc.stdout
              and "included True" in proc.stdout
              and "noted True" in proc.stdout, proc.stdout + proc.stderr)
        check("save_diff lands in logs/diff/YYYY-MM/",
              os.path.join("logs", "diff", "2026-12") in proc.stdout,
              proc.stdout)

        # Config gates
        bad = os.path.join(td, "bad.json")
        with open(bad, "w") as f:
            f.write("{not json")
        expect_refused("corrupt config refused",
                       ["backends"], "config unreadable/corrupt",
                       {**log_env, "DISPATCH_CONFIG": bad})
        expect_refused("missing config refused",
                       ["backends"], "config not found",
                       {**log_env,
                        "DISPATCH_CONFIG": os.path.join(td, "nope.json")})
        hollow = os.path.join(td, "hollow.json")
        with open(hollow, "w") as f:
            json.dump({"limits": {}}, f)
        expect_refused("hollow config refused",
                       ["backends"], "config invalid",
                       {**log_env, "DISPATCH_CONFIG": hollow})

        # Limits from config
        expect_refused("timeout over cap refused",
                       ["codex", "--dir", plain, "--task", "x",
                        "--timeout", "99999"], "timeout must be", log_env)
        expect_refused("oversized task refused",
                       ["codex", "--dir", plain, "--task", "x" * 50001],
                       "task too long", log_env)

        # Parallel gates
        expect_refused("parallel --write refused",
                       ["parallel", "--backends", "claude,codex",
                        "--dir", repo, "--task", "x", "--write"],
                       "parallel --write refused", log_env)
        expect_refused("parallel single backend refused",
                       ["parallel", "--backends", "claude",
                        "--dir", plain, "--task", "x"],
                       "at least two", log_env)
        expect_refused("parallel unknown backend refused",
                       ["parallel", "--backends", "claude,nope",
                        "--dir", plain, "--task", "x"],
                       "unknown backend", log_env)
        expect_refused("parallel duplicate backend refused",
                       ["parallel", "--backends", "claude,claude",
                        "--dir", plain, "--task", "x"],
                       "distinct", log_env)

        # usage reads fixture log incl. old-format records
        usage_dir = os.path.join(td, "usage-logs")
        os.makedirs(usage_dir)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        with open(os.path.join(usage_dir, "usage.jsonl"), "w") as f:
            f.write(json.dumps({"ts": stamp, "backend": "claude",
                                "model": "claude-sonnet-4-6", "exit": 0,
                                "tokens": 100, "cost_usd": 0.01,
                                "secs": 1.0}) + "\n")
            f.write(json.dumps({"ts": stamp, "backend": "manus",
                                "model": "lite", "exit": 0, "tokens": None,
                                "credits_used": 3, "secs": 2.0}) + "\n")
            f.write(json.dumps({"ts": "20200101T000000Z",
                                "backend": "codex", "model": "gpt-5.3-codex",
                                "exit": 1, "tokens": 50, "secs": 1.0}) + "\n")
        rc, out = run_cli(["usage"],
                          {"DISPATCH_LOG_DIR": usage_dir})
        check("usage all-time totals",
              rc == 0 and "3 runs" in out and "credits_used=3" in out
              and "failures=1" in out, out)
        rc, out = run_cli(["usage", "--today"],
                          {"DISPATCH_LOG_DIR": usage_dir})
        check("usage --today excludes old record",
              rc == 0 and "2 runs" in out, out)

    passed = sum(1 for _, ok in RESULTS if ok)
    print(f"\n{passed}/{len(RESULTS)} passed")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
