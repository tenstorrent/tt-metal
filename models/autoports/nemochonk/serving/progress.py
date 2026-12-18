# SPDX-License-Identifier: Apache-2.0
"""Read a point-in-time GPQA or SWE serving summary without opening reply bodies."""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

from .analyze import NS, ratio, stats


def optional(path):
    # A manifest, probe or prediction index can be between open and close.
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        return {}


def records(path, last=None):
    """Read only newline-terminated JSON records. Bound step-log reads from EOF."""
    if not path.exists():
        return
    with path.open("rb") as stream:
        if last is not None:
            end = stream.seek(0, 2)
            count = 0
            while end and count <= last:
                start = max(0, end - 65536)
                stream.seek(start)
                count += stream.read(end - start).count(b"\n")
                end = start
            stream.seek(end)
            if end:
                stream.readline()
            data = stream.read().split(b"\n")[:-1][-last:]
            yield from map(json.loads, data)
            return
        for line in stream:
            if line.endswith(b"\n"):
                yield json.loads(line)


def completed(folder, context):
    """Summarize the client's successfully flushed records, including dropped SWE turns."""
    gpqa = folder.name.startswith("gpqa")
    requests = folder / ("tasks.jsonl" if gpqa else "model_replies.jsonl")
    manifest = optional(folder / "manifest.json")
    tasks = manifest.get("task_ids" if gpqa else "tasks", [])
    cap = (
        manifest.get("max_tokens")
        if gpqa
        else manifest.get("agent_config", {}).get("model", {}).get("model_kwargs", {}).get("max_tokens")
    )
    done = set(optional(folder / "agent/preds.json")) if not gpqa else set()
    calls = errors = prompt = output = cached = missing_cache = longest = 0
    finishes = Counter()
    first_token = []
    for row in records(requests):
        calls += 1
        if gpqa:
            done.add(row["id"])
            errors += row.get("error") is not None
            usage = row.get("usage") or {}
            finish = row.get("finish_reason")
            first_token.append(row.get("ttft_s"))
        else:
            response = row["response"]
            usage = response.get("usage") or {}
            finish = (response.get("choices") or [{}])[0].get("finish_reason")
        finishes[finish or "missing"] += 1
        n = usage.get("prompt_tokens") or 0
        prompt += n
        longest = max(longest, n)
        output += usage.get("completion_tokens") or 0
        hit = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        missing_cache += hit is None
        cached += hit or 0
    return dict(
        tasks=len(tasks),
        tasks_logged=len(done),
        calls=calls,
        client_errors=errors if gpqa else None,
        stream_ttft_s=stats(first_token) if gpqa else None,
        finishes=dict(finishes),
        prompt=prompt,
        output=output,
        longest_prompt=longest,
        max_tokens=cap,
        remaining_at_longest=context - longest if context and longest else None,
        cached=cached if not missing_cache else None,
        hit_fraction=ratio(cached, prompt) if not missing_cache else None,
    )


def recent(rows):
    """Rates apply to adapter submissions. Use active rows, including in-flight work."""
    buckets, active = Counter(), Counter()
    prefill = prompt = saved = skipped = reused = host = host_first = first = 0
    for row in rows:
        if row["step"] == "decode":
            buckets[row["bucket"]] += 1
            if "active" in row:
                active[row["active"]] += 1
            host += row["host"]
        elif row["step"] == "prefill":
            prefill += 1
            count = sum(row["final"])
            first += count
            host_first += count - row.get("device_first_tokens", 0)
            prompt += sum(end - start for start, end in zip(row["starts"], row["ends"], strict=True))
            saved += row.get("saved", 0)
            skipped += row.get("skipped", 0)
            reused += row.get("reused", 0)
    span = (rows[-1]["end_ns"] - rows[0]["start_ns"]) / NS if rows else 0
    decode_rows = sum(n * count for n, count in active.items()) if active.total() == buckets.total() else None
    return dict(
        steps=len(rows),
        span_s=span,
        decode_buckets=dict(buckets),
        active_users=dict(active),
        decode_rows=decode_rows,
        decode_rows_s=ratio(decode_rows, span) if len(rows) > 1 and decode_rows is not None else None,
        host_steps=host,
        prefill_steps=prefill,
        computed_prompt=prompt,
        restored_prompt=reused,
        saved_snapshots=saved,
        skipped_snapshots=skipped,
        first_tokens=first,
        host_first_tokens=host_first,
        last=rows[-1]["step"] if rows else None,
    )


def progress(root, *, steps=4096, stale=120, now_ns=None):
    if steps < 1 or not math.isfinite(stale) or stale <= 0:
        raise ValueError("Use a positive number of steps and finite positive stale interval")
    folders = [p.parent for p in root.glob("*/manifest.json") if p.parent.name.startswith(("swe", "gpqa"))]
    if not folders:
        return dict(job=root.name, status="waiting for evaluation manifest")
    if len(folders) != 1:
        raise ValueError("Select one evaluation job")
    folder = folders[0]
    account = optional(root / "accounting.json")
    probe = optional(root / "probe.json")
    skip = {Path(v).name for v in probe.get("files", [])}
    flags = optional(root / "server.json").get("flags", [])
    context = int(flags[flags.index("--context") + 1]) if "--context" in flags else None
    clients = completed(folder, context)
    timings = [r for r in records(root / "request-metrics.jsonl") if r["id"] != probe.get("id")]
    metrics = dict(
        calls=len(timings),
        preemptions=sum(r["preemptions"] for r in timings) if timings else None,
        corrupted=sum(r["corrupted"] for r in timings) if timings else None,
        ttft_s=stats(r["ttft_s"] for r in timings),
    )
    paths = {p.name for p in (root / "replies").iterdir()} if (root / "replies").is_dir() else set()
    requests = {p: int(p.split("-")[0]) for p in paths - skip if p.endswith(".body") and p.split("-")[0].isdigit()}
    pending = [stamp for p, stamp in requests.items() if p[:-5] + ".timing" not in paths]
    first = account.get("start_ns", min(requests.values(), default=None))
    rows = [r for r in records(root / "steps.jsonl", steps) if first is not None and r["start_ns"] >= first]
    now = time.time_ns() if now_ns is None else now_ns
    last = rows[-1]["end_ns"] if rows else None
    age = max(0, (now - last) / NS) if last is not None else None
    oldest = max(0, (now - min(pending)) / NS) if pending else None
    warnings = []
    if not account and pending and oldest >= stale and (age is None or age >= stale):
        warnings.append("open request with no recent adapter return")
    if metrics["corrupted"]:
        warnings.append("corrupted request metric")
    if clients["client_errors"]:
        warnings.append("client error")
    return dict(
        job=root.name,
        task=folder.name,
        context=context,
        status="accounting written" if account else "accounting pending",
        clients=clients,
        server=metrics,
        recent=recent(rows),
        open_replies=len(pending),
        oldest_open_s=oldest,
        last_step_age_s=age,
        warnings=warnings,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument(
        "--stale",
        type=float,
        default=120,
        help="Warn when both oldest open reply and last step exceed this many seconds",
    )
    args = p.parse_args()
    if not args.job.is_dir():
        p.error("Select an existing job directory")
    print(json.dumps(progress(args.job, steps=args.steps, stale=args.stale), indent=2))
