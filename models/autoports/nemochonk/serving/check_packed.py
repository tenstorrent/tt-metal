# SPDX-License-Identifier: Apache-2.0
"""Run the standard B1/B16 short sweep and compare concurrent token IDs against serial cold requests."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import torch

from ..tt.cache_size import CacheSize
from ..tt.dispatch import WIDE_TRACE_BYTES, ring_option, service_options
from .check_model import GREEDY, complete
from .check_server import server
from .launch import interleave_options, options, sampling_options
from .spec_sweep import intervals, memory, plan
from .sweep import flags, make_prompt, run, step_counts

# Keep both waves within the standard 2048-token scheduler slice.
MIXED = (
    [128] * 7 + [129] + [128] * 7 + [127],
    [128, 129, 128, 130, 128, 131, 128, 132, 128, 133, 128, 134, 128, 135, 128, 64],
)


def crossed_rows(row):
    """Count eligible rows only if a single group spanned at least one long row."""
    if row.get("packed_groups") != 1 or row.get("packed_rows", 0) < 9:
        return 0
    if any(row["starts"]) or not all(row.get("final", [])):
        return 0
    lengths = row.get("ends", [])
    if len(lengths) != len(row["starts"]) or len(lengths) != len(row.get("final", [])):
        return 0
    selected = [i for i, n in enumerate(lengths) if 4 < n <= 128]
    if len(selected) != row["packed_rows"]:
        return 0
    return len(selected) if max(lengths[selected[0] : selected[-1] + 1]) > 128 else 0


def groups(stats, offset):
    with stats.open() as stream:
        stream.seek(offset)
        rows = [r for r in map(json.loads, stream) if r["step"] == "prefill"]
    return dict(
        prompt_groups=[len(r["starts"]) for r in rows],
        mixed_rows=max(map(crossed_rows, rows), default=0),
        packed_groups=sum(r.get("packed_groups", 0) for r in rows),
        eight_groups=sum(r.get("packed_groups") == 1 and 6 <= r.get("packed_rows", 0) <= 8 for r in rows),
        wide_groups=sum(r.get("packed_groups") == 1 and r.get("packed_rows", 0) >= 14 for r in rows),
    )


def compare(base, args, ids, stats, seeded, *, lengths=None, control=None):
    users = 8 if args.pack_prefill == 8 else args.users
    mixed = lengths is not None
    lengths = lengths if mixed else [args.generate] * users
    assert len(lengths) == users
    prompts = [make_prompt(ids, n, 1, i) for i, n in enumerate(lengths)]
    short = sum(n <= 128 for n in lengths)
    leader = 1 if short == 9 else 0
    barrier = Barrier(users, timeout=60)

    def ask(i, parallel=True):
        if parallel:
            barrier.wait()
            # If the first wave fragmented, submit one request early and
            # stagger the rest during its prefill. Preserve all ID checks.
            if mixed and attempt and i != leader:
                time.sleep(0.012 * attempt + 0.001 * i)
        policy = dict(temperature=1.0, top_p=1.0, min_p=0.005, seed=1731 + i) if seeded else GREEDY
        return complete(base, prompts[i], args.generate, args.timeout, **policy)

    start = stats.stat().st_size
    # The original solo control used the same policy and per-index seed.
    # Only reuse an identical input at that same index.
    serial = [
        control[1][i] if control is not None and control[0][i] == prompts[i] else ask(i, False) for i in range(users)
    ]
    if groups(stats, start)["packed_groups"]:
        raise AssertionError("A single request used the packed path")
    # Arrival order is external. Verify every ID even when fragmentation
    # forces a fallback. Require a real large trace for each policy.
    name = "seeded" if seeded else "greedy"
    if mixed:
        name += f"-mixed-{short}"
    metric = {8: "eight_groups", 16: "wide_groups"}.get(args.pack_prefill)
    attempts = 3 if metric else 1
    for attempt in range(attempts):
        offset = stats.stat().st_size
        with ThreadPoolExecutor(users) as pool:
            concurrent = list(pool.map(ask, range(users)))
        counters = {**groups(stats, offset), **step_counts(stats, offset)}
        covered = metric is None or counters[metric]
        if mixed:
            covered = counters["mixed_rows"] >= min(short, 14)
        suffix = "" if covered else f"-fallback-{attempt}"
        Path(f"cold-{name}{suffix}.json").write_text(
            json.dumps(dict(prompts=prompts, serial=serial, concurrent=concurrent, **counters)) + "\n"
        )
        print("comparison", name, counters, flush=True)
        if bool(counters["packed_groups"]) != bool(args.pack_prefill):
            raise RuntimeError("Did not exercise the selected prefill mode")
        if counters["host_steps"] or counters["computed_prompt_tokens"] != sum(lengths):
            raise RuntimeError("Unexpected sampling or prompt fallback")
        if serial != concurrent:
            changes = [
                (i, k, x, y)
                for i, (a, b) in enumerate(zip(serial, concurrent))
                for k, (x, y) in enumerate(zip(a, b))
                if x != y
            ]
            raise AssertionError((name, "first token differences", changes[:4]))
        if covered:
            return prompts, serial
    raise RuntimeError(f"No request wave reached the width-{args.pack_prefill} trace")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path)
    p.add_argument("--cache", type=Path)
    service_options(p)
    p.set_defaults(pack_prefill=4)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--ready-timeout", type=int, default=1800)
    p.add_argument("--dry-run", action="store_true")
    ring_option(p)
    sampling_options(p)
    interleave_options(p)
    args = p.parse_args()
    if (
        args.trace_bytes is None
        and not (args.prefill_256 or args.prefill_1024 or args.prefill_4096)
        and args.chunk < 4096
    ):
        args.trace_bytes = WIDE_TRACE_BYTES if args.pack_prefill == 16 else 128000000
    profile = plan("standard", dual=bool(args.dual), shadow_v=bool(args.shadow_v))
    profile["points"] = [point for point in profile["points"] if point["length"] == 128]
    if args.pack_prefill == 8:
        # Keep the full B16 server, context and KV pool. Add the middle
        # throughput point with the same launch and three repeats.
        minimum = CacheSize(8 * (128 + 128), 8)
        profile["points"].insert(
            1,
            dict(
                profile["points"][-1],
                users=8,
                minimum_slots_with_guards=minimum.slots,
                minimum_kv_bytes_per_chip=minimum.kv_bytes,
            ),
        )
    args.users = profile["users"]
    args.context = profile["context"]
    args.kv_tokens = profile["kv_tokens"]
    args.generate = 128
    args.lengths = [128]
    resolved = options(flags(args))
    args.prefill_4096 = resolved.prefill_4096
    args.coalesce_ms = resolved.coalesce_ms
    args.trace_bytes = resolved.trace_bytes
    if args.pack_gdp and args.pack_mixed:
        if args.pack_prefill != 16:
            p.error("The mixed length probe requires --pack-prefill 16")
        if args.chunk < max(map(sum, MIXED)):
            p.error("Mixed HTTP validation needs --chunk 2048 or larger")
        profile["mixed_prompt_lengths"] = MIXED
    profile["flags"] = flags(args)
    profile["coalesce_ms"] = args.coalesce_ms
    print(json.dumps(profile), flush=True)
    if args.dry_run:
        return
    ids = torch.load(args.goldens / "tokens.pt", weights_only=True)["input_ids"].flatten().tolist()
    stats = Path("steps.jsonl")
    with server(profile["flags"], ready_timeout=args.ready_timeout, stats=stats) as base:
        profile["allocator_per_chip"] = memory(Path("output.log"), profile)
        for point in profile["points"]:
            args.batches = [point["users"]]
            args.repeats = point["repeats"]
            run(base, args, stats, ids)
            row = json.loads(Path("sweep.jsonl").read_text().splitlines()[-1])
            offset = row["stats_offset"]
            point.update(intervals(stats, offset, row["users"]))
            point.update(groups(stats, offset))
            print("dispatch", point, flush=True)
            Path("profile.json").write_text(json.dumps(profile, indent=2) + "\n")
            if row["preemptions"] or row["recomputed_prompt_tokens"] or row["host_steps"]:
                raise RuntimeError("Unexpected preemption, prompt replay or host fallback")
        for seeded in (True, False):
            control = compare(base, args, ids, stats, seeded)
            for lengths in profile.get("mixed_prompt_lengths", ()):
                compare(base, args, ids, stats, seeded, lengths=lengths, control=control)
        print("Serial and concurrent IDs agree for both policies", flush=True)


if __name__ == "__main__":
    main()
