# SPDX-License-Identifier: Apache-2.0
"""Queued long concurrency, cold-versus-session, agent replay and build-to-build check."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

from ..eval.common import dump
from ..tt.cache_size import feature_flags, prefix_features, service_pool
from .analyze import lines
from .check_prefix import reset
from .check_server import server
from .launch import NAME
from .sweep import flags, settings, step_counts
from .trajectory import digest, load_turns, options, overlap


def schedule(source, users, length, count):
    if len(source) < 512 or length < 96 or not length % 32 or count < 32:
        raise ValueError("Need a 512+ token source, a ragged session of at least 96 tokens and 32+ outputs")
    if not 1 <= users <= 16:
        raise ValueError("Expected 1 to 16 concurrent requests")
    if length > len(source):
        raise ValueError("Use long_32768 goldens or shorten --long-prompt")
    lengths = (127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025)
    jobs = []
    heads = set()
    for i in range(users):
        n = min(lengths[i % len(lengths)], len(source))
        # Distinct first blocks keep concurrent prompts independent of APC.
        start = i * 31 % len(source)
        rotated = source[start:] + source[:start]
        prompt = rotated[:n]
        key = tuple(prompt[:32])
        if key in heads:
            raise ValueError("Repeated first block in concurrency source")
        heads.add(key)
        size = count if i == 0 else count - 13 if i == 1 else max(8, count * (users - i) // (4 * users))
        jobs.append((prompt, size))
    return jobs


def request(base, prompt, count, timeout):
    payload = dict(
        model=NAME,
        prompt=prompt,
        max_tokens=count,
        temperature=0.0,
        min_p=0.0,
        top_p=1.0,
        ignore_eos=True,
        return_token_ids=True,
    )
    req = Request(base + "/v1/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    start = time.time_ns()
    try:
        with urlopen(req, timeout=timeout) as response:
            data = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(exc.read().decode(errors="replace")) from exc
    row = data["choices"][0]
    usage = data["usage"]
    if row["prompt_token_ids"] != prompt or len(row["token_ids"]) != count or usage["completion_tokens"] != count:
        raise AssertionError("Changed prompt or truncated output")
    return dict(
        tokens=row["token_ids"],
        id=data["id"],
        prompt_sha256=digest(prompt),
        prompt_length=len(prompt),
        cached=usage["prompt_tokens_details"]["cached_tokens"],
        start_ns=start,
        end_ns=time.time_ns(),
    )


def difference(a, b):
    if a["prompt_sha256"] != b["prompt_sha256"]:
        return "different prompt"
    if len(a["tokens"]) != len(b["tokens"]):
        return "different length"
    for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])):
        if x != y:
            return f"token {i}, observed {x}, expected {y}"
    return None


def probe(base, args, source, turns, path=Path("long.json")):
    accepted = {}
    if args.compare:
        location = args.compare / "long.json" if args.compare.is_dir() else args.compare
        accepted = json.loads(location.read_text())["rows"]
        if not accepted:
            raise ValueError("Empty accepted build")
    records = {}
    mismatches = []

    def record(key, row, other=None, cached=None):
        records[key] = row
        if cached is not None and cached != row["cached"]:
            mismatches.append((key, "cache", row["cached"], cached))
        for kind, expected in (("same build", records.get(other)), ("accepted", accepted.get(key))):
            if expected is not None:
                delta = difference(row, expected)
                if delta:
                    mismatches.append((key, kind, delta))
        dump(path, dict(rows=records, mismatches=mismatches))
        print(
            key,
            row["prompt_length"],
            len(row["tokens"]),
            "cached",
            row["cached"],
            "elapsed_s",
            round((row["end_ns"] - row["start_ns"]) / 1e9, 3),
            flush=True,
        )
        return row

    def send(prompt, count):
        if len(prompt) + count > args.context:
            raise ValueError("Increase --context for this case")
        return request(base, prompt, count, args.request_timeout)

    if not args.replay_only:
        jobs = schedule(source, args.users, args.long_prompt, args.long_output)
        gate = Barrier(args.users, timeout=30)

        def stagger(i):
            gate.wait()
            time.sleep(i * args.stagger_ms / 1000)
            return send(*jobs[i])

        with ThreadPoolExecutor(args.users) as pool:
            for i, row in enumerate(pool.map(stagger, range(args.users))):
                record(f"batch_{i}", row, cached=0)
        reset(base)
        for i, job in enumerate(jobs):
            record(f"solo_{i}", send(*job), other=f"batch_{i}", cached=0)
        reset(base)
        prime = source[: args.long_prompt]
        first = record("prime", send(prime, args.session_output), cached=0)
        # Include the actual preceding model output. Each continuation has
        # the same input on the cold and warm calls, including tool context.
        extension = prime + first["tokens"] + source[-43:]
        consumed = prime + first["tokens"][:-1] if getattr(args, "prefix_generated", False) else prime
        restored = overlap(consumed, extension)
        record("extension", send(extension, args.session_output), cached=restored)
        reset(base)
        record("extension_cold", send(extension, args.session_output), other="extension", cached=0)
    if turns:
        reset(base)
        previous = []
        generated = []
        for i, turn in enumerate(turns):
            prompt = turn["prompt"]
            # Never reconstruct a prompt from chat text or greedy replay.
            # Teacher forcing of each generated token is in serving.accuracy.
            anchor = (len(previous) - int(getattr(args, "prefix_tail", False) and len(previous) >= 32768)) // 32 * 32
            expected = anchor if overlap(previous, prompt) >= anchor else None
            if generated:
                consumed = previous + generated[:-1]
                gen_end = len(consumed) // 32 * 32
                if gen_end > len(previous) // 32 * 32 and overlap(consumed, prompt) >= gen_end:
                    expected = gen_end
            row = send(prompt, min(len(turn["output"]), args.session_output))
            row.update(original_id=turn["id"], teacher_sha256=digest(turn["output"]))
            record(f"turn_{i}", row, cached=expected)
            previous = prompt
            generated = row["tokens"] if getattr(args, "prefix_generated", False) else []
        if getattr(args, "prefix_generated", False):
            # Independently exercise a real generated continuation. The
            # recorded trajectory above always uses original prompt IDs.
            extension = previous + generated
            target = (len(extension) - 1) // 32 * 32
            if target <= len(previous):
                raise ValueError("Use a final replay output long enough to close a generated page")
            record("generated", send(extension, min(args.session_output, 8)), cached=target)
            reset(base)
            record("generated_cold", send(extension, min(args.session_output, 8)), other="generated", cached=0)
        for i, turn in enumerate(turns):
            reset(base)
            row = send(turn["prompt"], min(len(turn["output"]), args.session_output))
            record(f"turn_{i}_cold", row, other=f"turn_{i}", cached=0)
        if not any(records[f"turn_{i}"]["cached"] for i in range(len(turns))):
            mismatches.append(("agent", "no session restored"))
    if accepted and set(accepted) != set(records):
        mismatches.append(("accepted", "case list changed"))
    dump(path, dict(rows=records, mismatches=mismatches))
    if mismatches:
        raise AssertionError(mismatches)
    return sum(r["cached"] for r in records.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p, users=10, context=65536)
    options(p)
    prefix_features(p, served=True)
    p.add_argument("--prefix-slots", type=int, default=16, choices=(16, 32))
    p.add_argument("goldens", type=Path, nargs="?", help="Long reference directory with tokens.pt")
    p.add_argument("--compare", type=Path, help="Accepted long.json or its job directory")
    p.add_argument("--replay-only", action="store_true")
    p.add_argument("--long-prompt", type=int, default=30771)
    p.add_argument("--long-output", type=int, default=10241)
    p.add_argument("--session-output", type=int, default=128)
    p.add_argument("--stagger-ms", type=int, default=50)
    p.add_argument("--request-timeout", type=int, default=1800)
    p.set_defaults(chunk=2048, kv_tokens=524288)
    a = p.parse_args()
    if a.kv_tokens < a.context or a.stagger_ms < 0 or a.session_output < 1:
        p.error("Check KV, stagger and output settings")
    service_pool(a).check_prefix(a.prefix_slots, a.chunk)
    turns = load_turns(a.load_log, a.task_id, a.turn_count) if a.load_log else []
    if a.load_log and len(turns) < 2:
        p.error("A session needs at least two turns")
    if a.replay_only and not turns:
        p.error("--replay-only requires --load-log")
    if not a.replay_only and not a.goldens:
        p.error("Use the reference/_local/long_32768 directory")
    source = (
        []
        if a.replay_only
        else torch.load(a.goldens / "tokens.pt", map_location="cpu", weights_only=True)["input_ids"].tolist()
    )
    if source:
        schedule(source, a.users, a.long_prompt, a.long_output)
    path = Path("steps.jsonl")
    with server(
        [*flags(a), *feature_flags(a), "--dev-mode", "--prefix-slots", str(a.prefix_slots)],
        ready_timeout=a.ready_timeout,
        stats=path,
    ) as base:
        cached = probe(base, a, source, turns)
    summary = step_counts(path)
    peak = max((r.get("active", 0) for r in lines(path)), default=0)
    summary["peak_active"] = peak
    dump(Path("long-stats.json"), summary)
    print("checks", summary, flush=True)
    assert summary["restored_prompt_tokens"] == cached and summary["host_steps"] == 0
    if not a.replay_only:
        assert peak >= min(5, a.users) and summary["resident_steps"] > 0


if __name__ == "__main__":
    main()
