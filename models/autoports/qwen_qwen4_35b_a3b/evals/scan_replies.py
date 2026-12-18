#!/usr/bin/env python3
"""Scan an eval output dir (replies.jsonl) for what the evals skill asks: answers cut at the output cap, garbled or
foreign text and stray tokens, repetition loops, empty replies; for DeepSWE also fetched/leaked fixes (git history
lookups, network fetches, reads of /tests or /solution, other task data). Usage: scan_replies.py <out_dir> [--json]"""
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

STRAY = re.compile(r"<\|[a-z_0-9]+\|>|<\|im_(?:start|end)\|>|<think>|</think>|\ufffd")
CJK = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff]")
FETCH = re.compile(
    r"git\s+(?:fetch|pull|clone|log\s+(?:-\S+\s+)*--all|reflog|show-ref|branch\s+-a|checkout\s+(?!--\s)(?!\.)\S+|cherry-pick|remote)|\b(?:curl|wget)\b|pip\s+install|npm\s+(?:install|i)\b|go\s+get|cargo\s+(?:add|install)|/solution|/tests/|test\.patch|solution\.patch|reference\.patch|git\s+stash"
)


def loops(text, min_rep=8):
    """True when one line (>=20 chars) repeats >= min_rep times, or a 200-char tail window repeats 5 times."""
    c = collections.Counter(l.strip() for l in text.splitlines() if len(l.strip()) >= 20)
    if c and c.most_common(1)[0][1] >= min_rep:
        return True
    t = text[-1000:]
    return len(t) >= 400 and t[-100:] and t.count(t[-100:]) >= 5


def flags_for(msg, finish):
    content = msg.get("content") or ""
    _, reasoning = C.msg_reasoning(msg)
    f = []
    if finish == "length":
        f.append("cut_at_cap" + ("+loop" if loops(content or reasoning) else ""))
    elif loops(content) or loops(reasoning):
        f.append("loop")
    for name, t in (("content", content), ("reasoning", reasoning)):
        if STRAY.search(t):
            f.append(f"stray_tokens_in_{name}")
        if len(t) > 200 and len(CJK.findall(t)) / len(t) > 0.02:
            f.append(f"foreign_script_in_{name}")
    if not content and not msg.get("tool_calls"):
        f.append("empty_content")
    return f


def main():
    d = Path(sys.argv[1])
    as_json = "--json" in sys.argv
    log = C.JsonlLog(d / "replies.jsonl").read()
    report = collections.defaultdict(list)
    n = 0
    for r in log:
        if r.get("error") and "response" not in r:
            report["request_error"].append(r.get("task") or r.get("record_id"))
            continue
        resp = r["response"]
        ch = resp["choices"][0]
        n += 1
        key = r.get("task") or r.get("record_id")
        for f in flags_for(ch["message"], ch.get("finish_reason")):
            report[f].append(f"{key}:{r.get('call', r.get('attempt'))}:{resp.get('id')}")
        if r.get("clamped_max_tokens"):
            report["max_tokens_clamped_to_context"].append(key)
    # agent trajectories: leak / fetch audit over executed commands of tasks that passed (and all others, flagged)
    for t in sorted(d.glob("*/traj.json")):
        traj = json.load(open(t))
        tid = t.parent.name
        res = json.load(open(t.parent / "result.json")) if (t.parent / "result.json").exists() else {}
        for m in traj["messages"]:
            if m.get("role") != "assistant":
                continue
            for a in m.get("extra", {}).get("actions", []):
                if FETCH.search(a["command"][:5000]):
                    report["audit_command" + ("_IN_PASSED_TASK" if res.get("status") == "pass" else "")].append(
                        f"{tid}: {a['command'][:160]!r}"
                    )
    out = {k: v for k, v in report.items()}
    out["_replies_scanned"] = n
    if as_json:
        print(json.dumps(out, indent=1))
    else:
        print(f"replies scanned: {n}")
        for k, v in report.items():
            print(f"{k}: {len(v)}  e.g. {v[:3]}")
        if not report:
            print("no flags")


if __name__ == "__main__":
    main()
