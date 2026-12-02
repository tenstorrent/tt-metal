#!/usr/bin/env python3
"""Experiment status per arm: turns, tokens, cost (final if done), log records, kept commits, last activity, queue."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import halx_env  # noqa: E402

EXP = Path(halx_env.need("EXP")[0])


def arm_status(arm):
    A = EXP / arm
    out = {"arm": arm}
    t = A / "transcript.jsonl"
    turns = tools = 0
    usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    last_text = last_tool = ""
    result = None
    seen_ids = set()
    if t.exists():
        for line in t.read_text(errors="replace").splitlines():
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if m.get("type") == "assistant":
                msg = m.get("message", {})
                # stream-json emits one line per content block, each repeating the message's usage: count each id once
                if msg.get("id") not in seen_ids:
                    seen_ids.add(msg.get("id"))
                    turns += 1
                    u = msg.get("usage", {})
                    usage["input"] += u.get("input_tokens", 0)
                    usage["output"] += u.get("output_tokens", 0)
                    usage["cache_read"] += u.get("cache_read_input_tokens", 0)
                    usage["cache_write"] += u.get("cache_creation_input_tokens", 0)
                for c in msg.get("content", []):
                    if c.get("type") == "text" and c.get("text", "").strip():
                        last_text = c["text"].strip()
                    if c.get("type") == "tool_use":
                        tools += 1
                        inp = c.get("input", {})
                        last_tool = f'{c.get("name")}: {(inp.get("command") or inp.get("file_path") or inp.get("description") or "")}'
            elif m.get("type") == "result":
                result = {
                    k: m.get(k)
                    for k in (
                        "subtype",
                        "total_cost_usd",
                        "num_turns",
                        "duration_ms",
                        "is_error",
                    )
                }
    alive = (
        subprocess.run(
            ["pgrep", "-f", "--", f"--bind {A} {A}"], capture_output=True
        ).returncode
        == 0
    )
    out["alive"] = alive
    # when the agent is gone, it ended when its transcript was last written
    out["ended_at"] = (
        None
        if alive or not t.exists()
        else time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(t.stat().st_mtime))
    )
    out.update(
        turns=turns,
        tool_calls=tools,
        usage=usage,
        last_text=last_text[-400:],
        last_tool=last_tool[:200],
        result=result,
    )
    started = (
        (A / "started_at").read_text().strip() if (A / "started_at").exists() else ""
    )
    out["started_at"] = started
    recs = []
    if (A / "log.jsonl").exists():
        for line in (A / "log.jsonl").read_text().splitlines():
            try:
                recs.append(json.loads(line))
            except ValueError:
                pass
    out["attempts"] = len(recs)
    out["kept_logged"] = sum(r.get("result") == "kept" for r in recs)
    kept = [
        r for r in recs if r.get("result") == "kept" and r.get("delta_pct") is not None
    ]
    out["best"] = sorted(kept, key=lambda r: r["delta_pct"])[:3]
    out["last_records"] = recs[-3:]
    L = A / "repo/tt_metal/tt-llk"
    out["commits"] = subprocess.run(
        (
            ["git", "-C", str(L), "log", "--format=%h %s", "Baseline..HEAD"]
            if False
            else ["git", "-C", str(L), "log", "--format=%h %s"]
        ),
        capture_output=True,
        text=True,
    ).stdout.splitlines()[:-1]
    diff = subprocess.run(
        [
            "git",
            "-C",
            str(L),
            "status",
            "--porcelain",
            "--",
            "tests",
            "tools/tests",
            ".claude",
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()
    tdiff = subprocess.run(
        ["git", "-C", str(L), "diff", "--stat", "$(git rev-list --max-parents=0 HEAD)"],
        capture_output=True,
        text=True,
    )
    root = subprocess.run(
        ["git", "-C", str(L), "rev-list", "--max-parents=0", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    committed_tests = subprocess.run(
        [
            "git",
            "-C",
            str(L),
            "diff",
            "--name-only",
            root,
            "HEAD",
            "--",
            "tests",
            "tools/tests",
            ".claude",
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()
    out["test_changes"] = (diff + "\n" + committed_tests).strip()
    q = A / "queue"
    out["queue"] = {
        s: len(list((q / s).glob("*.json")))
        for s in ("pending", "compiling", "compiled", "running", "done")
    }
    ca = A / "cost_adjust_usd"
    out["cost_adjust_usd"] = float(ca.read_text()) if ca.exists() else 0
    fj = A / "final.json"
    out["final_status"] = None
    if fj.exists():
        try:
            out["final_status"] = json.loads(fj.read_text()).get("status")
        except ValueError:
            out["final_status"] = "unparsable"
    return out


if __name__ == "__main__":
    arms = sys.argv[1:] or ["tt", "hal"]
    print(json.dumps([arm_status(a) for a in arms], indent=1))
