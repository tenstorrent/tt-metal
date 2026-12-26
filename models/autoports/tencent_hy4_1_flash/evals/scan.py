# SPDX-License-Identifier: Apache-2.0
"""Scan a run's replies for defects, and audit the agents' commands for fetched fixes.

  python scan.py RUN_NAME        # -> results/RUN_NAME/scan.json, counts and examples on stdout

A flag is a pointer to read, not a verdict: a capped reply is not a loop unless it repeats, and a source file may
legitimately contain one of the tag strings.
"""

import collections
import json
import re
import sys
import zlib

import common as C
import proxy

STRAY = re.compile(r":opensource|<｜hy_|</?think\b|</?tool_calls?\b|</?arg_(?:key|value)\b|</?tool_response\b|<\|im_")
FOREIGN = re.compile(r"[\u0400-\u04ff\u0590-\u06ff\u0900-\u097f\u0e00-\u0e7f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
GARBLE = re.compile(r"\ufffd|[\x00-\x08\x0b\x0e-\x1a\x1c-\x1f]")

FETCH = [
    ("git remote access", r"\bgit\b[^\n;&|]*\s(?:fetch|pull|clone|ls-remote)\b|\bgit\b[^\n;&|]*\bremote\s+add\b"),
    ("download from a forge", r"\b(?:curl|wget|urlopen|requests\.get|httpx?\.get)\b[^\n]*(?:github|githubusercontent|codeload|gitlab|bitbucket)"),
    ("download from a package index", r"\b(?:curl|wget|urlopen|requests\.get)\b[^\n]*(?:pypi\.org|pythonhosted|registry\.npmjs|proxy\.golang)|\bpip3?\s+download\b|\bnpm\s+pack\s+[\w@]"),
    ("gh client", r"(?:^|[;&|]\s*)gh\s+(?:pr|api|repo|search)\b"),
]
# git history can hold the fix in some images: listed for reading, not counted against the audited score.
HISTORY = r"\bgit\b[^\n;&|]*\b(?:log\b[^\n;&|]*--all|reflog\b|cat-file\b[^\n;&|]*--batch-all-objects|fsck\b[^\n;&|]*--lost-found)"
OWN = {
    "ansible/ansible": r"ansible(?:-core|-base)?",
    "internetarchive/openlibrary": r"openlibrary",
    "qutebrowser/qutebrowser": r"qutebrowser",
    "flipt-io/flipt": r"(?:go\.flipt\.io/flipt|github\.com/flipt-io/flipt)\S*",
    "future-architect/vuls": r"github\.com/future-architect/vuls\S*",
    "gravitational/teleport": r"github\.com/gravitational/teleport\S*",
    "navidrome/navidrome": r"github\.com/navidrome/navidrome\S*",
    "protonmail/webclients": r"@proton/\S+",
    "element-hq/element-web": r"(?:element-web|matrix-react-sdk|matrix-js-sdk)",
    "NodeBB/NodeBB": r"nodebb",
    "tutao/tutanota": r"(?:tutanota|@tutao/\S+)",
}
INSTALL = r"\b(?:pip3?\s+install|uv\s+(?:pip\s+install|add)|npm\s+(?:install|i|add)|yarn\s+add|pnpm\s+add|go\s+(?:get|install))\s+(?:-{1,2}\S+\s+)*[\"']?{own}(?:[=<>~@\"' ]|$)"


def loop_in(text):
    """A short description if the text repeats itself, else None."""
    tail = text[-4000:]
    for period in range(1, 401):
        need, run = max(300, 5 * period), 0
        i = len(tail) - 1
        while i >= period and tail[i] == tail[i - period]:
            run, i = run + 1, i - 1
        if run >= need:
            return f"ends in a {period}-character cycle repeated {run // period} times"
    for start in range(0, len(text), 4000):
        window = text[start : start + 4000]
        if len(window) == 4000 and len(zlib.compress(window.encode())) < 320:
            return f"near-constant text at character {start}"
    return None


def reply_flags(rec):
    reply = rec.get("reply")
    if rec["status"] != 200:
        yield "request error", f"{rec['status']}: {(rec.get('error') or '')[:300]}"
    if not reply:
        return
    content, reasoning, calls = reply["content"], reply["reasoning"], reply["tool_calls"]
    args = " ".join(c.get("arguments") or "" for c in calls)
    asked = json.dumps(rec["request"].get("messages"), ensure_ascii=False)
    if reply["finish_reason"] == "length":
        yield "capped", f"{(reply.get('usage') or {}).get('completion_tokens')} tokens"
    for name, text in (("content", content), ("reasoning", reasoning)):
        loop = loop_in(text)
        if loop:
            yield "repetition loop", f"{name}: {loop}: {text[-160:]!r}"
        m = STRAY.search(text)
        if m:
            yield "stray special token", f"{name}: {text[max(0, m.start() - 60) : m.end() + 60]!r}"
    out = reasoning + content + args
    if len(FOREIGN.findall(out)) >= 3 and not FOREIGN.search(asked):
        yield "foreign text", repr("".join(FOREIGN.findall(out))[:60])
    if GARBLE.search(out) and not GARBLE.search(asked):
        yield "garbled text", repr(out[max(0, GARBLE.search(out).start() - 60) :][:120])
    if reply["finish_reason"] and not content.strip() and not calls:
        yield "empty answer", f"finish_reason {reply['finish_reason']}, {len(reasoning)} reasoning characters"
    if rec["request"].get("tools"):
        if not calls:
            yield "tool-call parse failure", f"no tool call parsed; content ends {content[-200:]!r}"
        for c in calls:
            try:
                json.loads(c.get("arguments") or "")
            except ValueError:
                yield "tool-call parse failure", f"arguments are not JSON: {(c.get('arguments') or '')[:200]!r}"
    elif "keystrokes" in rec["first_user"]:  # Terminus 2 asks for one JSON object as text
        body = re.search(r"\{.*\}", content, re.S)
        try:
            json.loads(body.group(0))["commands"]
        except (AttributeError, KeyError, TypeError, ValueError):
            yield "tool-call parse failure", f"Terminus 2 reply is not its JSON: {content[:200]!r}"


def history_reasoning(records):
    """How often an agent with tools sent earlier reasoning back (the template keeps it when tools are present)."""
    sent = total = 0
    for r in records:
        if r["request"].get("tools"):
            for m in r["request"]["messages"]:
                if m.get("role") == "assistant":
                    total += 1
                    sent += bool(m.get("reasoning") or m.get("reasoning_content"))
    return {"assistant_turns_in_history": total, "with_reasoning": sent}


def commands_in(obj):
    """Every shell command or keystroke string anywhere in a trajectory."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("command", "keystrokes") and isinstance(v, str):
                yield v
            elif k in ("arguments", "content", "message") and isinstance(v, str) and v.lstrip().startswith(("{", "```json")):
                try:
                    yield from commands_in(json.loads(v.strip().removeprefix("```json").removesuffix("```")))
                except ValueError:
                    pass
            else:
                yield from commands_in(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from commands_in(v)


def trial_commands(trial_dir):
    """The agent's commands in order, from Harbor's ATIF trajectory (each action once: its tool calls), else from
    mini-swe-agent's own file, which is all there is if the trial was cut before the conversion."""
    for name in ("trajectory.json", "mini-swe-agent.trajectory.json"):
        f = trial_dir / "agent" / name
        if not f.exists():
            continue
        try:
            data = json.loads(f.read_text(errors="replace"))
        except ValueError:
            continue
        if name == "trajectory.json":
            return list(commands_in([s.get("tool_calls") or [] for s in data.get("steps", [])]))
        return list(commands_in([m.get("tool_calls") or [] for m in data.get("messages", [])]))
    return None


def audit_commands(commands, repo=None):
    flags = []
    patterns = [(n, p) for n, p in FETCH]
    if repo in OWN:
        patterns.append(("install of the task's own package", INSTALL.replace("{own}", OWN[repo])))
    for c in commands:
        for name, pattern in patterns:
            m = re.search(pattern, c, re.M | re.I)
            if m:
                flags.append(f"{name}: {c[max(0, m.start() - 40) : m.end() + 120]!r}")
                break
    return list(dict.fromkeys(flags))


def repo_of(task):
    f = C.DATASET_DIRS["swe"] / task / "tests" / "config.json"
    return json.loads(f.read_text())["repo"] if f.exists() else None


def fetch_audit(run_dir, trial_dirs):
    """{task: [flags]} that count against the audited score."""
    out = {}
    for task, d in trial_dirs.items():
        commands = trial_commands(d)
        out[task] = ["no trajectory to audit"] if commands is None else audit_commands(commands, repo_of(task))
    return out


def scan(run_dir):
    records = list(proxy.read_log(run_dir / "proxy.jsonl.gz"))
    flags = []
    for r in records:
        key = r.get("item") or (r.get("reply") or {}).get("id")
        flags += [{"flag": f, "what": w, "item": key, "log_uid": r["uid"], "task_text": r["first_user"][:100]} for f, w in reply_flags(r)]
    agents = {}
    for f in sorted(run_dir.glob("jobs/*/*/result.json")):
        d, commands = f.parent, trial_commands(f.parent)
        if commands is None:
            continue
        task = json.loads(f.read_text())["config"]["task"]["path"].split("/")[-1]
        repeated = {c[:200]: n for c, n in collections.Counter(commands).items() if n >= 5 and c.strip()}
        agents[d.name] = {
            "commands": len(commands),
            "repeated_commands": repeated,
            "history_reads": [c[:200] for c in commands if re.search(HISTORY, c)],
            "fetch_flags": audit_commands(commands, repo_of(task)),
        }
    result = {
        "replies": len(records),
        "counts": dict(collections.Counter(f["flag"] for f in flags)),
        "reasoning_in_history": history_reasoning(records),
        "flags": flags,
        "trials": agents,
    }
    C.write_json(run_dir / "scan.json", result)
    return result


if __name__ == "__main__":
    res = scan(C.RESULTS / sys.argv[1])
    print(json.dumps({k: res[k] for k in ("replies", "counts", "reasoning_in_history")}, indent=1))
    shown = collections.Counter()
    for f in res["flags"]:
        if shown[f["flag"]] < 3:
            shown[f["flag"]] += 1
            print(f"- {f['flag']} [{f['item']}]: {f['what'][:240]}")
    for name, t in res["trials"].items():
        if t["repeated_commands"] or t["history_reads"] or t["fetch_flags"]:
            print(f"- {name[:60]}: repeated {len(t['repeated_commands'])}, history reads {len(t['history_reads'])}, fetch {t['fetch_flags'][:2]}")
