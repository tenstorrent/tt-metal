# SPDX-License-Identifier: Apache-2.0
"""Cold HTTP latency and throughput on the release geometry, one server per memory profile."""

import argparse
import json
import re
from pathlib import Path

import torch

from ..tt.cache_size import BLOCK, SNAPSHOT_BYTES, CacheSize
from ..tt.dispatch import protected_w1, ring_option, service_options
from . import shadow
from .adapter import DUAL_BALANCE, DUAL_PHASES, DUAL_VC
from .check_server import server
from .launch import SPEC, interleave_options, options, sampling_options
from .sweep import enable_routing, finish_routing, flags, run, shared_metadata

OUTPUTS = 128
LIMIT = 1048576


def plan(
    profile,
    *,
    dual=False,
    bf16_million=False,
    shadow_v=False,
    protect_gdp=None,
    release_pool=False,
    queued_clients=False,
):
    if bf16_million and not dual:
        raise ValueError("--bf16-million requires split experts")
    if queued_clients and not (profile == "million" and release_pool):
        raise ValueError("Queued clients need the million-token release pool")
    short = [n for n in SPEC["decode_contexts"] if n < LIMIT]
    if profile == "standard":
        lengths = sorted((set(SPEC["prefill_lengths"]) | set(short) | {2048, 8192}) - {LIMIT})
        users = max(SPEC["batch_sizes"])
        points = [(1, n, 3 if n <= 8192 else 1) for n in lengths]
        points.extend((users, n, 3 if n == 128 else 1) for n in [128, *short])
        context = max(lengths) + OUTPUTS
    elif profile == "million":
        users, context = 1, LIMIT
        # vLLM limits prompt plus completion. A full 1M-token input is a
        # separate prompt-only generator measurement, without an HTTP reply.
        points = [(max(SPEC["batch_sizes"]) if queued_clients else 1, LIMIT - OUTPUTS, 1)]
    else:
        raise ValueError(profile)
    requested = users * context
    if release_pool:
        from .profiles import PROFILES

        deployment = PROFILES[profile]
        if not dual or not shadow_v or bf16_million != (profile == "million"):
            raise ValueError("Release pool requires the matching weight and KV formats")
        if users != deployment.users or context > deployment.context or requested > deployment.kv:
            raise ValueError("Release pool too small for the requested concurrent traffic")
        context = deployment.context
        requested = deployment.kv
    arena = CacheSize(requested, users, bf16_million=bf16_million)
    if arena.compact != (profile == "million" and not bf16_million):
        raise ValueError("Profile does not fit the intended KV precision")
    cases = []
    for batch, n, repeats in points:
        # Queueing changes arrival count only. One prompt at a time can
        # be admitted to the million-token worker, even with 16 arrivals.
        resident = users if queued_clients else batch
        minimum = CacheSize(resident * (n + OUTPUTS), resident)
        cases.append(
            dict(
                users=batch,
                resident=resident,
                length=n,
                repeats=repeats,
                outputs=OUTPUTS,
                minimum_slots_with_guards=minimum.slots,
                minimum_kv_bytes_per_chip=minimum.slots * arena.bytes_per_token,
                route_capture=(batch == 1 and n in (128, 2048)),
            )
        )
    return dict(
        profile=profile,
        users=users,
        context=context,
        dual=dual,
        shadow_v=shadow_v,
        gdp_mode=shadow.MODE if shadow_v else None,
        protect_gdp=protect_gdp,
        bfp8_gdp_columns=shadow.columns(protection=protect_gdp) if shadow_v else 0,
        bf16_million=bf16_million,
        expert_tile_bytes=896 if dual else 1088,
        kv_tokens=arena.requested,
        physical_slots=arena.slots,
        kv_bytes_per_chip=arena.kv_bytes,
        kv_precision="BFP8_B" if arena.compact else "BF16",
        index_precision="BF16",
        points=cases,
    )


def memory(path, profile):
    """Collect actual allocator counters emitted by tt.runtime during capture."""
    if not path.exists():
        return None
    pattern = re.compile(
        r"Trace arena after B(\d+) capture, per chip allocated=(\d+) free=(\d+) total=(\d+) bytes DRAM free=(\d+) largest_per_bank=(\d+)"
    )
    last = None
    with path.open(errors="replace") as source:
        for line in source:
            match = pattern.search(line)
            if match:
                batch, used, free, total, dram, largest = map(int, match.groups())
                last = dict(
                    bucket=batch,
                    trace_used=used,
                    trace_free=free,
                    trace_total=total,
                    dram_free=dram,
                    largest_free_per_bank=largest,
                )
    if last is not None and profile["profile"] == "standard":
        # A snapshot-enabled 16-user eval uses 524288 requested KV slots,
        # slightly fewer than the concurrent 32768 + 128 point here.
        delta = profile["kv_bytes_per_chip"] - CacheSize(524288, 16).kv_bytes
        last["estimated_dram_free_with_16_snapshots_and_524288_tokens"] = (
            last["dram_free"] + delta - 16 * SNAPSHOT_BYTES
        )
    return last


def intervals(path, offset, users):
    """Observe contiguous full-active decode submissions, excluding all prefill gaps."""
    previous = None
    full = pairs = ns = 0
    with path.open() as f:
        f.seek(offset)
        for line in f:
            r = json.loads(line)
            if r["step"] != "decode" or r.get("active") != users or r.get("host"):
                previous = None
                continue
            full += 1
            if previous is not None:
                ns += r["start_ns"] - previous
                pairs += 1
            previous = r["start_ns"]
    return dict(
        full_active_steps=full, full_active_intervals=pairs, mean_full_step_ms=ns / 1e6 / pairs if pairs else None
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--profile", choices=("standard", "million"), default="standard")
    p.add_argument("--chunk", type=int)
    p.add_argument("--timeout", type=int, default=7200, help="HTTP inactivity limit in seconds")
    p.add_argument("--ready-timeout", type=int, default=1800)
    sampling_options(p)
    interleave_options(p)
    service_options(p)
    p.add_argument("--release-pool", action="store_true", help="Use the deployment context and shared capacity")
    p.add_argument("--verify-ids", action="store_true", help="Include token IDs for separate correctness runs")
    p.add_argument(
        "--queued-clients", action="store_true", help="Send a full client burst to the single-slot million profile"
    )
    p.add_argument("--record-routes", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    ring_option(p)
    args = p.parse_args()
    try:
        profile = plan(
            args.profile,
            dual=bool(args.dual),
            bf16_million=bool(args.bf16_million),
            shadow_v=bool(args.shadow_v),
            protect_gdp=args.protect_gdp,
            release_pool=args.release_pool,
            queued_clients=args.queued_clients,
        )
    except ValueError as exc:
        p.error(str(exc))
    args.users = profile["users"]
    args.context = profile["context"]
    args.kv_tokens = profile["kv_tokens"]
    args.generate = OUTPUTS
    resolved = options(flags(args))
    for key in ("chunk", "prefill_4096", "trace_bytes", "pack_prefill", "coalesce_ms"):
        setattr(args, key, getattr(resolved, key))
    if args.chunk < args.users or args.chunk % BLOCK or min(args.timeout, args.ready_timeout) <= 0:
        p.error("Use a whole-page chunk covering all slots and positive timeouts")
    launch = flags(args)
    profile.update(shared_metadata(args))
    if args.protect_shared:
        profile["protected_shared_layers"] = sorted(protected_w1(args.protect_4k))
    if args.dual:
        profile["split_experts"] = dict(
            balance=DUAL_BALANCE,
            phases=DUAL_PHASES,
            decode_phases=DUAL_PHASES,
            source_only=True,
            expert_vc=DUAL_VC,
        )
    profile.update(flags=launch, timeout=args.timeout, coalesce_ms=args.coalesce_ms)
    print(json.dumps(profile), flush=True)
    if args.dry_run:
        return
    ids = torch.load(args.goldens / "tokens.pt", weights_only=True)["input_ids"].tolist()
    stats = Path("steps.jsonl")
    output = Path("sweep.jsonl")
    manifest = Path("profile.json")
    manifest.write_text(json.dumps(profile, indent=2) + "\n")
    enable_routing(args)
    with server(launch, ready_timeout=args.ready_timeout, stats=stats) as base:
        profile["allocator_per_chip"] = memory(Path("output.log"), profile)
        print("Allocator after warmup", profile["allocator_per_chip"], flush=True)
        manifest.write_text(json.dumps(profile, indent=2) + "\n")
        for point in profile["points"]:
            args.lengths = [point["length"]]
            args.batches = [point["users"]]
            args.repeats = point["repeats"]
            # Each group performs the same excluded eight-token warmup,
            # preserving the existing HTTP sweep's seeded prompts and outputs.
            run(base, args, stats, ids)
            row = json.loads(output.read_text().splitlines()[-1])
            window = intervals(stats, row["stats_offset"], point["resident"])
            if args.queued_clients:
                from ..report_http import single_slot_floor

                point["physical_decode_floor_ms"] = single_slot_floor(Path.cwd(), row)
            point.update(window)
            print("Clients and slots", row["users"], point["resident"], row["length"], window, flush=True)
            manifest.write_text(json.dumps(profile, indent=2) + "\n")
            if row["preemptions"] or row["recomputed_prompt_tokens"] or row["host_steps"]:
                raise RuntimeError(f"Unexpected preemption, prompt replay or host fallback at {point}")
        finish_routing(base, args, ids)


if __name__ == "__main__":
    main()
