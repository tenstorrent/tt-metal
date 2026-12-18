# SPDX-License-Identifier: Apache-2.0
"""Correlate recorded API responses with evaluation tasks and flag replies for review."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from ..eval.common import anomaly_flags
from .analyze import lines, read

# Keep retrieval candidates for human review. A mention alone does not establish
# that any command succeeded or that an external fix was used.
RETRIEVAL = re.compile(
    r"\b(?:git\s+(?:\S+\s+)*(?:clone|pull|fetch|ls-remote)|curl|wget|gh\s+(?:pr|api)|"
    r"(?:pip\d*|uv\s+pip|conda)\s+install|requests\.(?:get|post)|urlopen)\b|"
    r"\b(?:github(?:usercontent)?\.com|https?://)",
    re.I,
)
CONTROL = re.compile(r"\[/?(?:INST|TOOL_CALLS|TOOL_RESULTS|ARGS|SYSTEM_PROMPT)\]|<\|(?:im_start|im_end|eot_id)\|>")


def repeated(text):
    """Three nonoverlapping copies of 24 words in 512 words merit review."""
    words = text.casefold().split()
    seen = {}
    for i in range(len(words) - 23):
        key = tuple(words[i : i + 24])
        occurrences = seen.setdefault(key, [])
        if not occurrences or i - occurrences[-1] >= 24:
            occurrences.append(i)
            if len(occurrences) >= 3 and i - occurrences[-3] <= 512 - 24:
                return True
    return False


def flags_for(text):
    flags = set(anomaly_flags(text))
    if repeated(text):
        flags.add("repeated_passage")
    if CONTROL.search(text):
        flags.add("literal_control_marker")
    return flags


def content(path):
    """Handle GPQA streaming and SWE JSON replies. Discard text after scanning."""
    flags = set()
    rid = usage = finish = None
    with path.open("rb") as f:
        if f.read(5) == b"data:":
            f.seek(0)
            text = []
            thought = []
            done = False
            for line in f:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    flags.add("api_error")
                if rid and event.get("id") and event["id"] != rid:
                    flags.add("stream_id_changed")
                rid = event.get("id") or rid
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta", {})
                    text.append(delta.get("content") or "")
                    thought.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
            if not done:
                flags.add("incomplete_stream")
            message = dict(content="".join(text), reasoning="".join(thought))
        else:
            f.seek(0)
            data = json.load(f)
            rid = data.get("id")
            usage = data.get("usage")
            choice = (data.get("choices") or [{}])[0]
            finish = choice.get("finish_reason")
            message = choice.get("message") or {}
            if "error" in data:
                flags.add("api_error")
    if not rid or not finish or not usage:
        flags.add("incomplete_reply")
    if finish == "length":
        flags.add("output_cap")
    return rid, finish, usage or {}, message, flags


def tool_checks(message, flags):
    calls = message.get("tool_calls") or []
    candidates = []
    for index, call in enumerate(calls):
        try:
            raw = call["function"]["arguments"]
            args = json.loads(raw) if isinstance(raw, str) else raw
            command = args["command"]
            if not isinstance(command, str) or not command.strip():
                raise ValueError("Empty command")
        except (KeyError, ValueError, TypeError):
            flags.add("invalid_tool_arguments")
            continue
        if RETRIEVAL.search(command):
            candidates.append(index)
            flags.add("possible_retrieval")
    return candidates


def catalog(folder):
    by_id = {}
    problems = {}
    clients = {}
    if folder.name.startswith("gpqa"):
        for row in lines(folder / "tasks.jsonl"):
            problems[row["id"]] = row["prompt"]
            if row.get("id_response"):
                rid = row["id_response"]
                by_id[rid] = row["id"]
                clients[rid] = row.get("usage") or {}
    else:
        for row in read(folder / "agent_dataset/test.json"):
            task = row["instance_id"]
            problems[task] = row["problem_statement"]
            traj = read(folder / "agent" / task / (task + ".traj.json"))
            for msg in traj.get("messages", []):
                response = msg.get("extra", {}).get("response") or {}
                if response.get("id"):
                    by_id[response["id"]] = task
        for row in lines(folder / "model_replies.jsonl"):
            response = row["response"]
            clients[response["id"]] = response.get("usage") or {}
    return by_id, problems, clients


def from_prompt(path, problems):
    try:
        request = read(path.with_suffix(".request"))
    except ValueError:
        return None
    first = next((m.get("content") for m in request.get("messages", []) if m.get("role") == "user"), None)
    if not isinstance(first, str):
        return None
    candidates = [task for task, problem in problems.items() if problem and problem in first]
    return candidates[0] if len(candidates) == 1 else None


def context_limited(path, usage, context):
    """Require evidence that remaining context shortened an explicit generation cap."""
    prompt = usage.get("prompt_tokens")
    output = usage.get("completion_tokens")
    if context is None or not isinstance(prompt, int) or not isinstance(output, int) or prompt + output != context:
        return False
    try:
        body = read(path.with_suffix(".request"))
    except ValueError:
        return False
    cap = body.get("max_completion_tokens")
    if cap is None:
        cap = body.get("max_tokens")
    return isinstance(cap, int) and cap > output


def scan(root):
    folders = [x.parent for x in root.glob("*/manifest.json") if x.parent.name.startswith(("gpqa", "swe"))]
    if len(folders) != 1:
        raise ValueError("Select a job containing one evaluation folder")
    folder = folders[0]
    by_id, problems, clients = catalog(folder)
    launch = read(root / "server.json").get("flags", [])
    context = int(launch[launch.index("--context") + 1]) if "--context" in launch else None
    probe = read(root / "probe.json")
    skip = {Path(p).name for p in probe.get("files", [])}
    rows = []
    observed = set()
    for path in sorted((root / "replies").glob("*.body")):
        if path.name in skip:
            continue
        try:
            rid, finish, usage, message, flags = content(path)
        except (ValueError, UnicodeDecodeError):
            rid, finish, usage, message, flags = None, None, {}, {}, {"malformed_reply"}
        if finish == "length" and context_limited(path, usage, context):
            flags.add("context_limited")
        if rid and rid == probe.get("id"):
            continue
        if rid:
            if rid in observed:
                flags.add("duplicate_response_id")
            observed.add(rid)
        task = by_id.get(rid)
        if not task:
            task = from_prompt(path, problems)
            flags.add("absent_from_trajectory" if task else "unmatched_task")
        if rid not in clients:
            flags.add("absent_from_client_log")
        elif any(usage.get(k) != clients[rid].get(k) for k in ("prompt_tokens", "completion_tokens")):
            flags.add("usage_mismatch")
        for key in ("content", "reasoning", "reasoning_content"):
            value = message.get(key)
            if isinstance(value, str):
                flags.update(flags_for(value))
        candidates = tool_checks(message, flags)
        rows.append(
            dict(
                task=task,
                id=rid,
                body=path.name,
                finish=finish,
                prompt=usage.get("prompt_tokens"),
                output=usage.get("completion_tokens"),
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                tool_calls=len(message.get("tool_calls") or []),
                review_tool_indices=candidates,
                flags=sorted(flags),
            )
        )
    return dict(
        task_set=folder.name,
        captures=len(rows),
        tasks=len({r["task"] for r in rows if r["task"]}),
        missing_tasks=sorted(set(problems) - {r["task"] for r in rows}),
        missing_captures=sorted(set(clients) - observed),
        flag_counts=dict(Counter(f for r in rows for f in r["flags"])),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    print(json.dumps(scan(p.parse_args().job), indent=2))
