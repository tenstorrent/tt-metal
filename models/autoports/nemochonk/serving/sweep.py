# SPDX-License-Identifier: Apache-2.0
"""Measure uncached streaming TTFT and per-user and aggregate decode throughput."""

import argparse
import json
import os
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

from .. import floors
from ..eval.common import collect_metrics, counter_delta
from ..tt.dispatch import HEAD_PRECISION, W1_MODE, protected_w1, ring_option, service_options
from . import shadow
from .check_server import server
from .launch import NAME, interleave_options, options, sampling_options


def settings(parser, *, users=1, context=None):
    parser.add_argument("--context", type=int, default=context)
    parser.add_argument("--users", type=int, default=users)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--verify-ids", action="store_true", help="Include token IDs for separate correctness runs")
    parser.add_argument("--kv-tokens", type=int)
    parser.add_argument("--chunk", type=int, default=128)
    ring_option(parser)
    sampling_options(parser)
    parser.add_argument(
        "--no-parser-cache", action="store_true", help="Rebuild Mistral special-token regexes per parser"
    )
    interleave_options(parser)
    service_options(parser)
    parser.add_argument("--ready-timeout", type=int, default=1800)


def shared_metadata(args):
    # The worker reads its environment at import. CLI overrides can differ
    # from the environment of the client collecting the timing samples.
    mode = getattr(args, "shared_w1", int(W1_MODE))
    protected = bool(getattr(args, "protect_shared", False))
    return dict(
        shared_w1=mode,
        protect_shared=protected,
        **({"protect_4k": True} if getattr(args, "protect_4k", False) else {}),
        **({"sort_shared": True} if getattr(args, "sort_shared", False) else {}),
        bfp8_w1=mode != 0,
        batch_bfp8_w1=mode == 2,
        bfp8_shared_layers=(floors.MOE - len(protected_w1(getattr(args, "protect_4k", False))) * protected)
        if mode
        else 0,
    )


def flags(args):
    result = ["--shared-w1", str(getattr(args, "shared_w1", int(W1_MODE)))]
    if getattr(args, "page_order", None):
        result.extend(["--page-order", args.page_order])
    if getattr(args, "no_parser_cache", False):
        result.append("--no-parser-cache")
    for rows in (256, 1024, 8192):
        if getattr(args, f"prefill_{rows}", False):
            result.append(f"--prefill-{rows}")
    if getattr(args, "prefill_4096", None) is not None:
        result.append("--prefill-4096" if args.prefill_4096 else "--no-prefill-4096")
    if getattr(args, "coalesce_ms", None) is not None:
        result.extend(["--coalesce-ms", str(args.coalesce_ms)])
    if getattr(args, "interleave", None) is not None:
        result.extend(["--interleave", *map(str, args.interleave)])
    if getattr(args, "protect_gdp", None):
        result.extend(["--protect-gdp", args.protect_gdp])
    if getattr(args, "expert_read", None):
        result.extend(["--expert-read", args.expert_read])
    for rows in (1024, 2048):
        if mode := getattr(args, f"expert_read_{rows}", None):
            result.extend([f"--expert-read-{rows}", mode])
    for name in (
        "route_input",
        "routed_precision",
        "early_tp",
        "split_expansion",
        "stage_input",
        "sparse_experts",
        "sparse_waves",
        "b1_tail",
        "b1_input",
        "index_overlap",
        "batch_attention_depth",
        "batch_shared_depth",
        "dense_pipeline",
        "batch_stage",
        "batch_idle",
        "batch_transfer",
        "batch_startup",
        "sample_region",
        "gdp_gains",
        "batch_return",
    ):
        if getattr(args, name, None):
            result.extend(["--" + name.replace("_", "-"), str(getattr(args, name))])
    for name in (
        "prompt_precision",
        "routed_rms",
        "rms_scale",
        "batch_projection",
        "short_read",
        "gdp_transport",
        "gdp_pack_round",
        "gdp_short",
        "vocab_stream",
        "gdp_input",
        "gdp_history",
        "gdp_control",
        "window_kv",
        "resident_options",
        "gdp_wide_gate",
    ):
        if getattr(args, name, None):
            result.extend(["--" + name.replace("_", "-"), getattr(args, name)])
    if getattr(args, "gate_fraction", None):
        result.extend(["--gate-fraction", str(args.gate_fraction)])
    if getattr(args, "extended_route", None):
        result.extend(["--extended-route", args.extended_route])
    elif getattr(args, "batch_route", None):
        result.extend(["--batch-route", args.batch_route])
    if getattr(args, "tp_history", None) is not None:
        result.extend(["--tp-history", str(args.tp_history)])
    if getattr(args, "kv_phase", False):
        result.append("--kv-phase")
    if getattr(args, "tp_packets", False):
        result.append("--tp-packets")
    if getattr(args, "million_scan", None) is not None:
        result.extend(["--million-scan", args.million_scan])
    if getattr(args, "device_prefill", None) is not None:
        result.append("--device-prefill" if args.device_prefill else "--no-device-prefill")
    if getattr(args, "device_seeded_companions", None) is not None:
        result.append(
            "--device-seeded-companions" if args.device_seeded_companions else "--no-device-seeded-companions"
        )
    if getattr(args, "seeded_sampling_policy", "auto") != "auto":
        result.extend(["--seeded-sampling-policy", args.seeded_sampling_policy])
    for key in ("context", "users", "cache", "kv_tokens", "chunk", "trace_bytes", "ring_kib"):
        value = getattr(args, key)
        if value is not None:
            result.extend(["--" + key.replace("_", "-"), str(value)])
    for key in (
        "pack_gdp",
        "pack_mixed",
        "pack_dsa",
        "pack_join",
        "pack_head",
        "rolling_gdp",
        "local_plans",
        "batch_unpack",
        "finish_burst",
        "cold_finish",
        "decode_clock",
        "cohort_decode",
        "short_fourth",
        "short_projection",
        "dense_alias",
        "retain_down",
        "wide_shared",
        "wide_dense",
        "shared_tp",
        "gdp_tp",
        "gdp_prompt_tp",
        "dense_tp",
        "tiled_up",
        "join_first",
        "four_scatter",
        "extended_scan",
        "row_decode",
        "deep_experts",
        "reuse_mixed",
        "retain_batch",
        "stagger_input",
        "early_experts",
        "stripe_decode",
        "overlap_decode",
        "dual",
        "conversation_pool",
        "bf16_million",
        "shadow_v",
        "protect_shared",
        "protect_4k",
        "sort_shared",
    ):
        value = getattr(args, key, None)
        if value is not None:
            result.append(("--" if value else "--no-") + key.replace("_", "-"))
    if getattr(args, "pack_prefill", None) is not None:
        result.extend(["--pack-prefill", str(args.pack_prefill)])
    return result


def step_counts(path, offset=0):
    """Return iteration counts, avoiding assumptions about overlapping CQ submissions."""
    # A long agent run can log millions of steps. Retain only counters.
    buckets = Counter()
    device_first = host_first = 0
    decode = sampled = resident = page_only = chunks = continued = prompt = reused = saved = skipped = 0
    with path.open() as f:
        f.seek(offset)
        for line in f:
            row = json.loads(line)
            if row["step"] == "decode":
                buckets[row["bucket"]] += 1
                decode += 1
                sampled += row["host"]
                resident += not row["reload"]
                page_only += row["page_only"]
            elif row["step"] == "prefill":
                chunks += 1
                # One row per request, including packed groups. Only completed
                # prompts produce a first token. Earlier host-only logs omit the device count.
                final = sum(row.get("final", ()))
                device = row.get("device_first_tokens", 0)
                if not 0 <= device <= final:
                    raise ValueError("First-token count exceeds completed prefill rows")
                device_first += device
                host_first += final - device
                for start, end in zip(row["starts"], row["ends"], strict=True):
                    continued += start > 0
                    prompt += end - start
                reused += row.get("reused", 0)
                saved += row.get("saved", 0)
                skipped += row.get("skipped", 0)
    return dict(
        decode_steps=decode,
        decode_buckets=dict(buckets),
        host_steps=sampled,
        host_fraction=sampled / decode if decode else None,
        resident_steps=resident,
        page_only_steps=page_only,
        prefill_steps=chunks,
        device_first_tokens=device_first,
        host_first_tokens=host_first,
        continued_rows=continued,
        computed_prompt_tokens=prompt,
        restored_prompt_tokens=reused,
        saved_snapshots=saved,
        skipped_snapshots=skipped,
    )


def stream(base, prompt, count, seed, barrier, timeout, *, verify_ids=False):
    payload = {
        "model": NAME,
        "prompt": prompt,
        "max_tokens": count,
        "temperature": 1.0,
        "top_p": 1.0,
        "min_p": 0.005,
        "seed": seed,
        "ignore_eos": True,
        "stream": True,
        # Continuous counts avoid treating an empty text delta as a missing
        # token. Returning token IDs would echo the entire prompt on event 1.
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    tokens = []
    text = []
    if verify_ids:
        payload["return_token_ids"] = True
    req = Request(base + "/v1/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    barrier.wait()
    started = time.monotonic()
    events = []
    done = False
    usage = finish = ident = None
    try:
        with urlopen(req, timeout=timeout) as response:
            for line in response:
                when = time.monotonic()
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    done = True
                    break
                value = json.loads(raw)
                if "error" in value:
                    raise RuntimeError(value["error"])
                ident = value["id"]
                if value.get("usage"):
                    usage = value["usage"]
                    n = usage["completion_tokens"]
                    if n and (not events or n > events[-1][0]):
                        events.append((n, when))
                for choice in value["choices"]:
                    text.append(choice.get("text") or "")
                    if verify_ids:
                        tokens.extend(choice.get("token_ids") or [])
                    finish = choice.get("finish_reason") or finish
    except HTTPError as exc:
        raise RuntimeError(exc.read().decode(errors="replace")) from exc
    ended = time.monotonic()
    if not done or finish != "length" or not usage or usage["prompt_tokens"] != len(prompt):
        raise RuntimeError((done, finish, usage))
    if not events or events[0][0] != 1 or events[-1][0] != count:
        raise RuntimeError(("missing first or final event", events[:2], events[-2:]))
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached:
        raise RuntimeError(f"Expected a cold prompt, got {cached} cached tokens")
    if verify_ids and len(tokens) != count:
        raise RuntimeError(("incomplete token stream", len(tokens), count))
    return dict(
        id=ident,
        seed=seed,
        start_s=started,
        first_s=events[0][1],
        last_s=events[-1][1],
        end_s=ended,
        usage=usage,
        events=events,
        text="".join(text),
        **({"tokens": tokens} if verify_ids else {}),
    )


def summarize(requests):
    # In a staggered batch, the individual decode intervals need not overlap.
    # Report both raw aggregate rates, preserving wall-clock gaps explicitly.
    n = sum(x["usage"]["completion_tokens"] - 1 for x in requests)
    first = min(x["first_s"] for x in requests)
    last = max(x["last_s"] for x in requests)
    wall = max(x["end_s"] for x in requests) - min(x["start_s"] for x in requests)
    intervals = sum(x["last_s"] - x["first_s"] for x in requests)
    return dict(
        mean_ttft_s=statistics.fmean(x["first_s"] - x["start_s"] for x in requests),
        mean_step_ms=1000 * intervals / n,
        user_tokens_per_s=n / intervals,
        aggregate_decode_tokens_per_s=n / (last - first),
        aggregate_wall_tokens_per_s=(n + len(requests)) / wall,
        wall_s=wall,
    )


def make_prompt(ids, length, repeat, user=0):
    """The warmup uses repeat zero. Timed prompts start at repeat one."""
    offset = (repeat * 13 + user * 37) % len(ids)
    shifted = ids[offset:] + ids[:offset]
    return (shifted * ((length + len(ids) - 1) // len(ids)))[:length]


def run(base, args, stats, ids):
    def batch(n, length, repeat, output):
        barrier = Barrier(n, timeout=90)

        def worker(i):
            prompt = make_prompt(ids, length, repeat, i)
            return stream(
                base,
                prompt,
                output,
                1700 + 31 * repeat + i,
                barrier,
                args.timeout,
                verify_ids=getattr(args, "verify_ids", False),
            )

        with ThreadPoolExecutor(n) as pool:
            return list(pool.map(worker, range(n)))

    batch(1, min(128, max(args.lengths)), 0, min(8, args.generate))
    for length in args.lengths:
        for users in args.batches:
            group = f"b{users}-p{length}-o{args.generate}"
            records = []
            before = collect_metrics(base, Path(group + ".before.txt"))
            offset = stats.stat().st_size
            print("starting", group, flush=True)
            for repeat in range(args.repeats):
                replies = batch(users, length, repeat + 1, args.generate)
                records.append(summarize(replies))
                Path(f"{group}-r{repeat}.json").write_text(json.dumps(replies))
                print(group, repeat, records[-1], flush=True)
            after = collect_metrics(base, Path(group + ".after.txt"))
            mean = {key: statistics.fmean(r[key] for r in records) for key in records[0]}
            mean["user_tokens_per_s"] = 1000 / mean["mean_step_ms"]
            info = dict(
                users=users,
                context=args.context,
                head_precision=HEAD_PRECISION,
                **shared_metadata(args),
                stats_offset=offset,
                kv_tokens=args.kv_tokens,
                capacity=args.users,
                length=length,
                outputs=args.generate,
                repeats=args.repeats,
                preemptions=counter_delta(before, after, "vllm:num_preemptions_total"),
                **mean,
                **step_counts(stats, offset),
            )
            for key in (
                "page_order",
                "pack_gdp",
                "pack_mixed",
                "pack_dsa",
                "pack_join",
                "pack_head",
                "rolling_gdp",
                "gdp_transport",
                "gdp_pack_round",
                "gdp_short",
                "vocab_stream",
                "sample_region",
                "gdp_input",
                "gdp_history",
                "gdp_control",
                "window_kv",
                "resident_options",
                "gdp_wide_gate",
                "local_plans",
                "protect_gdp",
                "expert_read",
                "expert_read_1024",
                "expert_read_2048",
                "batch_unpack",
                "route_input",
                "early_tp",
                "split_expansion",
                "short_read",
                "finish_burst",
                "cold_finish",
                "decode_clock",
                "cohort_decode",
                "short_fourth",
                "short_projection",
                "dense_alias",
                "retain_down",
                "wide_shared",
                "wide_dense",
                "shared_tp",
                "gdp_tp",
                "gdp_prompt_tp",
                "dense_tp",
                "tiled_up",
                "join_first",
                "four_scatter",
                "extended_scan",
                "batch_route",
                "extended_route",
                "gate_fraction",
                "routed_precision",
                "routed_rms",
                "prompt_precision",
                "rms_scale",
                "batch_projection",
                "batch_attention_depth",
                "batch_shared_depth",
                "dense_pipeline",
                "batch_stage",
                "batch_idle",
                "batch_transfer",
                "batch_startup",
                "batch_return",
                "row_decode",
                "gdp_gains",
                "deep_experts",
                "reuse_mixed",
                "retain_batch",
                "stage_input",
                "sparse_experts",
                "sparse_waves",
                "b1_tail",
                "b1_input",
                "index_overlap",
                "stagger_input",
                "early_experts",
                "stripe_decode",
                "overlap_decode",
                "dual",
                "bf16_million",
                "million_scan",
                "tp_history",
                "tp_packets",
                "kv_phase",
                "shadow_v",
            ):
                if getattr(args, key, None) is not None:
                    info[key] = getattr(args, key)
            if getattr(args, "shadow_v", False):
                protection = getattr(args, "protect_gdp", None)
                info.update(
                    gdp_mode=shadow.MODE, bfp8_gdp_columns=shadow.columns(protection=protection), chunk=args.chunk
                )
                if getattr(args, "rolling_gdp", False):
                    from ..tt.dispatch import prompt_gdp_mode

                    info["gdp_mode_4096"] = prompt_gdp_mode(shadow.MODE, 4096, True)
                if users == 1:
                    info["prompt_bfp8_gdp_columns"] = shadow.columns(
                        min(length, args.chunk),
                        protection=protection,
                        prefill_256=getattr(args, "prefill_256", False),
                        short_projection=getattr(args, "short_projection", False),
                    )
            if getattr(args, "coalesce_ms", None) is not None:
                info["coalesce_ms"] = args.coalesce_ms
            for key in ("prefill_256", "prefill_1024", "prefill_4096", "prefill_8192"):
                if getattr(args, key, False):
                    info[key] = True
            if getattr(args, "interleave", None) is not None:
                info["interleave"] = args.interleave
            info["recomputed_prompt_tokens"] = info["computed_prompt_tokens"] - users * length * args.repeats
            print(json.dumps(info), flush=True)
            with Path("sweep.jsonl").open("a") as log:
                print(json.dumps(info), file=log)


def enable_routing(args):
    if args.record_routes:
        if args.users < 2:
            raise ValueError("Route audit needs a multi-user sweep")
        os.environ["NEMO_ROUTE_AUDIT"] = "1"


def finish_routing(base, args, ids):
    if args.record_routes:
        from ..tt.route_observer import ARTIFACT, TRIGGER

        TRIGGER.touch(exist_ok=False)
        # The probe follows every timed group. Its B1 decode generates no
        # multi-user route records and cannot contribute to any measured step.
        stream(base, ids[:32], 2, 3, Barrier(1), args.timeout)
        if not ARTIFACT.is_file():
            raise RuntimeError("Missing route audit after final probe")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--record-routes", action="store_true")
    p.add_argument("goldens", type=Path)
    p.add_argument("--lengths", type=int, nargs="+", default=[128])
    p.add_argument("--batches", type=int, nargs="+")
    p.add_argument("--generate", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--timeout", type=int, default=600)
    args = p.parse_args()
    args.batches = args.batches or [args.users]
    args.users = max(args.users, max(args.batches))
    args.context = args.context or max(1024, max(args.lengths) + args.generate)
    args.kv_tokens = args.kv_tokens or args.users * args.context
    if min(args.lengths) <= 0 or min(args.batches) <= 0 or args.generate < 2 or args.repeats < 1:
        p.error("Use positive lengths, concurrency and repeats, and at least two generated tokens")
    if args.context > 1048576 or args.context < max(args.lengths) + args.generate:
        p.error("Prompt and generated tokens must fit the model context")
    ids = torch.load(args.goldens / "tokens.pt", weights_only=True)["input_ids"].tolist()
    stats = Path("steps.jsonl")
    enable_routing(args)
    resolved = options(flags(args))
    args.prefill_4096 = resolved.prefill_4096
    args.coalesce_ms = resolved.coalesce_ms
    with server(flags(args), ready_timeout=args.ready_timeout, stats=stats) as base:
        run(base, args, stats, ids)
        finish_routing(base, args, ids)


if __name__ == "__main__":
    main()
