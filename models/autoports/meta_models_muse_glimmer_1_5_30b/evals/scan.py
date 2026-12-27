# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Look through every logged reply of a run for faults: scan.md, and audit.json for solved tasks to check.

Usage: scan.py <work>/results/<eval>/<label>

A flag is a place to look, not a verdict. Solved agentic tasks whose commands reach for the upstream code go to
audit.json with verdict null; set each to "clean" or "fetched" by reading the commands listed there, then run
score.py again. Until then such a solve is left out of the audited score.
"""
import json
import re
import sys
import tomllib
import unicodedata
import zlib
from collections import defaultdict
from pathlib import Path

import score

SPECIAL = re.compile(r"<\|[a-z_]+\|>|</?atem:|</?tool_output|\bto=(?:self|user|commentary)\b")
FETCH = re.compile(
    r"git\s+(?:-\S+\s+)*(?:fetch|pull|clone|remote\s+add|ls-remote|submodule\s+update)"
    r"|(?:curl|wget|urlopen|requests\.get|gh\s+api)[^\n]*"
    r"(?:github|gitlab|raw\.githubusercontent|codeload|pypi\.org|files\.pythonhosted|registry\.npmjs|proxy\.golang|crates\.io)"
    r"|terminal-bench|tbench\.ai|harborframework|deep-?swe|swe-bench"
)
INSTALL = r"(?:pip3?|uv\s+pip|npm|pnpm|yarn|go|cargo|conda)\s+(?:-\S+\s+)*(?:install|download|get|add|i|pack)\b[^\n;&|]*\b{}\b"
SCRIPTS = ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "CYRILLIC", "ARABIC", "HEBREW", "DEVANAGARI", "THAI", "BENGALI", "TAMIL")


def loops(text: str) -> str | None:
    """Repetition at the end of the text, where a loop sits when it runs into the cap or gives up."""
    tail = text[-6000:]
    if len(tail) < 2000:
        return None
    ratio = len(zlib.compress(tail.encode())) / len(tail.encode())
    if ratio < 0.12:
        return f"the last {len(tail)} characters compress to {ratio:.0%}"
    lines = [x for x in tail.splitlines() if len(x) > 20]
    worst = max(lines, key=lines.count, default=None)
    if worst and lines.count(worst) >= 8:
        return f"a line {lines.count(worst)} times near the end: {worst[:80]!r}"
    return None


def garbled(text: str) -> str | None:
    if "\ufffd" in text:
        at = text.index("\ufffd")
        return f"U+FFFD x{text.count(chr(0xFFFD))}: {text[max(0, at - 30):at + 30]!r}"
    foreign = [c for c in text if ord(c) > 0x370 and c.isalpha() and unicodedata.name(c, "").startswith(SCRIPTS)]
    if len(foreign) >= 3:
        at = text.index(foreign[0])
        return f"{len(foreign)} letters of other scripts: {text[max(0, at - 30):at + 30]!r}"
    # a run of consonants or symbols no language or code has
    if m := re.search(r"[bcdfghjklmnpqrstvwxz]{25,}|(?:[^\w\s]){200,}", text, re.I):
        return f"noise: {m.group()[:60]!r}"
    return None


def commands(message: dict) -> str:
    calls = message.get("tool_calls") or []
    return "\n".join(c["function"]["arguments"] for c in calls) or (message.get("content") or "")


def scan_reply(row: dict) -> list[tuple[str, str]]:
    if row["status"] != 200:
        # a client that leaves is a trial at its time limit, or an interrupted run
        kind = "client gone" if row["status"] == "client gone" else "server error"
        return [(kind, f"{row['status']} after {row['seconds']:.0f} s {str(row.get('response', ''))[:200]}")]
    found = []
    choice = row["response"]["choices"][0]
    message = choice["message"]
    thought = message.get("reasoning") or message.get("reasoning_content") or ""
    body = message.get("content") or ""
    if choice["finish_reason"] == "length":
        found.append(("capped", f"{row['response']['usage']['completion_tokens']} tokens"))
    used = row["response"]["usage"]["completion_tokens"]
    shown = len(thought) + len(body) + sum(len(c["function"]["arguments"]) for c in message.get("tool_calls") or [])
    if used > 200 and shown < used:  # the tool parser leaves out a call that is not complete; text has 3 to 4 characters per token
        found.append(("text left out", f"{used} tokens, {shown} characters shown"))
    if not body.strip() and not message.get("tool_calls"):
        found.append(("empty", f"no answer and no tool call, finish {choice['finish_reason']}"))
    for part, text in (("reasoning", thought), ("answer", body), ("tool call", "" if text_only(message) else commands(message))):
        if why := loops(text):
            found.append(("loop", f"{part}: {why}"))
        if why := garbled(text):
            found.append(("garbled", f"{part}: {why}"))
        if m := SPECIAL.search(text):
            found.append(("special token", f"{part}: {text[max(0, m.start() - 40):m.end() + 40]!r}"))
    if row.get("server_down_s"):
        found.append(("server down", f"the request waited {row['server_down_s']:.0f} s"))
    return found


def scan_history(rows: list[dict]) -> list[tuple[int, str, str]]:
    """Across the requests of one mini-swe-agent trial: every request must carry one turn more than the last one answered,
    and past turns without reasoning only where the model wrote none."""
    found, last, silent = [], {}, defaultdict(int)
    for i in sorted(range(len(rows)), key=lambda i: rows[i]["start"]):
        row = rows[i]
        task, turns = row["task"], row["assistant_turns"]
        if turns <= last.get(task, -1):
            found.append((i, "history went back", f"{turns} past turns after a request with {last[task]}"))
        lost = turns - row["assistant_turns_with_reasoning"]
        if lost > silent[task]:
            found.append((i, "reasoning not sent back", f"{lost} of {turns} past turns, {silent[task]} came without any"))
        last[task] = max(turns, last.get(task, -1))
        if row["status"] == 200:
            message = row["response"]["choices"][0]["message"]
            silent[task] += not (message.get("reasoning") or message.get("reasoning_content"))
    return found


def text_only(message: dict) -> bool:
    return not message.get("tool_calls")


def own_package(taskset: Path) -> re.Pattern | None:
    meta = tomllib.loads((taskset / "task.toml").read_text())["metadata"]
    repo = meta.get("repository_url", "").rstrip("/").split("/")[-1]
    if not repo and taskset.name.startswith("instance_"):
        repo = taskset.name.removeprefix("instance_").split("__")[1].rsplit("-", 1)[0].split("-")[0]
    return re.compile(INSTALL.format(re.escape(repo))) if repo else None


def main(out: Path) -> None:
    flags = json.loads((out / "flags.json").read_text())
    name = flags["eval"]
    log = out / "replies.jsonl"
    rows = [json.loads(line) for line in log.open()] if log.exists() else []
    counts, details = defaultdict(set), []
    for i, row in enumerate(rows):
        for kind, why in scan_reply(row):
            counts[kind].add(i)
            details.append(f"- {kind} | {row['task']} | {row.get('id')} | {why}")
    for i, kind, why in scan_history(rows) if name in ("deepswe", "swe-bench-pro-short") else ():
        counts[kind].add(i)
        details.append(f"- {kind} | {rows[i]['task']} | {rows[i].get('id')} | {why}")
    lines = [f"# Scan of {name}, {flags['label']}", "", f"{len(rows)} requests.", "", "| flag | requests |", "|---|---|"]
    lines += [f"| {k} | {len(v)} |" for k, v in sorted(counts.items())] or ["| none | 0 |"]

    if name in score.AGENTIC:
        trials = score.trials(out / "job")
        errors = [f"- {t}: {r['error']} ({r['trial']})" for t, r in trials.items() if r["error"]]
        lines += ["", "## Trials that ended in an error", "", *(errors or ["none"])]
        by_task = defaultdict(list)
        for row in rows:
            if row["status"] == 200 and row["task"]:
                by_task[row["task"].removesuffix("__agent")].append(commands(row["response"]["choices"][0]["message"]))
        path = out / "audit.json"
        audit = json.loads(path.read_text()) if path.exists() else {}
        for t, r in trials.items():
            own = own_package(out.parents[2] / "tasksets" / name / t)
            hits = [
                line.strip()[:300]
                for text in by_task[r["trial"]]
                for line in text.replace("\\n", "\n").splitlines()
                if FETCH.search(line) or (own and own.search(line))
            ]
            if hits and r["reward"] >= 1:
                audit[t] = {"verdict": audit.get(t, {}).get("verdict"), "commands": hits}
        path.write_text(json.dumps(audit, indent=1) + "\n")
        lines += ["", "## Solved tasks whose commands reach for upstream code (audit.json)", ""]
        lines += [f"- {t}: {len(a['commands'])} commands, verdict {a['verdict']}" for t, a in audit.items()] or ["none"]
    lines += ["", "## Every flag", "", "flag | task | response id | why", "", *details]
    (out / "scan.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[: 7 + len(counts)]))
    if name in score.AGENTIC:
        score.main(out)  # the audited score depends on audit.json


if __name__ == "__main__":
    main(Path(sys.argv[1]))
