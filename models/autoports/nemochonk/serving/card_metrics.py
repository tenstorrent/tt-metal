# SPDX-License-Identifier: Apache-2.0
"""Reconcile local card eval responses, timing, sampling placement and abnormal replies."""

import argparse
import json
from collections import Counter
from pathlib import Path

from ..eval.common import SAMPLING, token_counts
from .analyze import client, lines, metrics, read, stats
from .scan import content, flags_for


def stream_tools(path):
    """Assemble interleaved partial arguments before checking their JSON."""
    calls = {}
    with path.open("rb") as f:
        for line in f:
            if not line.startswith(b"data:"):
                continue
            event = line[5:].strip()
            if event == b"[DONE]":
                break
            for choice in json.loads(event).get("choices", []):
                delta = choice.get("delta") or {}
                for i, item in enumerate(delta.get("tool_calls") or []):
                    fn = calls.setdefault(item.get("index", i), dict(name="", arguments=""))
                    for field in fn:
                        fn[field] += (item.get("function") or {}).get(field) or ""
    return [dict(function=fn) for fn in calls.values()]


def responses(job):
    """The probe runs before accounting. Require every other reply to be inside that interval."""
    probe = read(job / "probe.json")
    config = read(job / "server.json")
    accounting = read(job / "accounting.json")
    seen = set()
    for path in sorted((job / "replies").glob("*.body")):
        rid, finish, usage, message, flags = content(path)
        if rid == probe["id"]:
            continue
        if not rid or rid in seen or not finish or not usage or flags - {"output_cap"}:
            raise ValueError(f"Incomplete or duplicate response at {path}")
        seen.add(rid)
        payload = read(path.with_suffix(".request"))
        if payload["model"] != config["model"] or any(payload.get(k) != v for k, v in SAMPLING.items()):
            raise ValueError(f"Unexpected model or sampling at {path}")
        timing = read(path.with_suffix(".timing"))
        if not accounting["start_ns"] <= timing["start_ns"] <= timing["end_ns"] <= accounting["end_ns"]:
            raise ValueError(f"Out-of-window request at {path}")
        if payload.get("stream") and payload.get("tools"):
            message["tool_calls"] = stream_tools(path)
        words = message.get("content") or ""
        thought = message.get("reasoning") or message.get("reasoning_content") or ""
        if not words.strip() and not message.get("tool_calls"):
            flags.add("no_visible_answer")
        for text in (words, thought):
            if text:
                flags.update(flags_for(text))
        for call in message.get("tool_calls") or []:
            if not call["function"].get("name"):
                flags.add("missing_tool_name")
            args = call["function"].get("arguments")
            try:
                if not isinstance(json.loads(args) if isinstance(args, str) else args, dict):
                    flags.add("invalid_arguments")
            except ValueError:
                flags.add("invalid_arguments")
        yield rid, finish, usage, flags


def analyze(job):
    counts = read(job / "accounting.json")
    task = counts["task"]
    wall = (counts["end_ns"] - counts["start_ns"]) / 1e9
    entries = list(responses(job))
    if not entries or wall <= 0 or not 0 <= counts["host_steps"] <= counts["decode_steps"]:
        raise ValueError("Missing measurement")
    calls = {rid: u for rid, _, u, _ in entries}
    usage = token_counts(calls.values())
    risks = {rid: sorted(flags) for rid, _, _, flags in entries if flags}
    latency = {}
    if (job / task / "tasks.jsonl").exists():
        for rid, r in client(job / task, True).items():
            if calls[rid]["completion_tokens"] != r["output"] or calls[rid]["prompt_tokens"] != r["prompt"]:
                raise ValueError(f"Client/server mismatch on {rid}")
            latency[rid] = (r["ttft_s"], r["rate"])
        if task == "omniscience" and len(latency) != 300:
            raise ValueError("Missing Omniscience replies")
        ids = [r["id_response"] for r in lines(job / task / "tasks.jsonl")]
        if len(ids) != len(latency) or any(not rid for rid in ids):
            raise ValueError("Repeated or missing response ID")
    else:
        for row in lines(job / "request-metrics.jsonl"):
            rid = row["id"]
            if row["corrupted"] or rid in latency:
                raise ValueError(f"Corrupt or repeated engine output {rid}")
            n = calls[rid]["completion_tokens"] - 1
            latency[rid] = (row["ttft_s"], n / row["decode_s"] if n > 0 and row["decode_s"] > 0 else None)
    if latency.keys() != calls.keys():
        raise ValueError("Missing response timing")
    sampled = counts["host_steps"]
    steps = counts["decode_steps"]
    return dict(
        task=task,
        requests=len(entries),
        wall_s=wall,
        **usage,
        ttft_s=stats(v[0] for v in latency.values()),
        per_user_tokens_s=stats(v[1] for v in latency.values()),
        total_tokens_s=usage["output_tokens"] / wall,
        server_means=metrics(job)[1],
        finish=Counter(f for _, f, _, _ in entries),
        review=risks,
        flags=Counter(x for flags in risks.values() for x in flags),
        host_steps=sampled,
        decode_steps=steps,
        host_fraction=sampled / steps,
        host_first=counts["host_first_tokens"],
        device_first=counts["device_first_tokens"],
        prompt_computed=counts["computed_prompt_tokens"],
        prompt_restored=counts["restored_prompt_tokens"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    print(json.dumps(analyze(p.parse_args().job), indent=2))
