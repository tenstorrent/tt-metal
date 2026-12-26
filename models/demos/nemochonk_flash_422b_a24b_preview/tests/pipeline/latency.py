# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time one warm user or a queue of requests to the last layer acknowledgment on a local Blaze worker."""

import argparse
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

import ttnn
from models.demos.common.prefill.runners import prefill_producer as producer
from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import (
    check_boundary_completions,
    check_worker_descriptor,
    flash_manifest,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, DEPTH


def requests(length):
    if not 1 <= length <= DEPTH:
        raise ValueError("Invalid Flash input length")
    return [
        producer.ChunkPush(0, i, start, min(length, start + CHUNK), length)
        for i, start in enumerate(range(0, length, CHUNK))
    ]


def queued_forwards(length, users, width):
    """Build a fixed queue with the regular Blaze scheduler, one request per slot."""
    if not 2 <= users <= FlashConfig.MAX_USERS or not 1 <= length <= DEPTH:
        raise ValueError("Invalid Flash queue size or input length")
    if width not in (1, 4) or width != producer.FORWARD_CHUNKS or producer.CHUNK_SIZE != CHUNK:
        raise ValueError("Queue width and chunk size must match the worker")
    cfg = replace(
        producer._config_from_env(),
        num_users=users,
        max_requests=users,
        duration_s=float("inf"),
        p_gap=0,
        p_burst=0,
        multi_turn_prob=0,
        interleave="round_robin",
        slot_lengths=dict.fromkeys(range(users), length),
    )
    batches = []

    def capture(batch):
        batches.append(batch)
        return 0.0

    stats = producer.run_schedule(cfg, push_fn=capture)
    if stats.completed != users or stats.total_chunks != users * ((length + CHUNK - 1) // CHUNK):
        raise RuntimeError("Incomplete Flash request queue")
    return batches


def queue_latency(length, submit, events, *, width, users, forwards):
    """Include pipeline fill, partial chunks and drain. Times are relative to submission of the whole queue."""
    chunks = check_boundary_completions((event for _, event in events), lengths=(length,) * users)
    first = events[0][0]
    if first < submit or any(t1 < t0 for (t0, _), (t1, _) in zip(events, events[1:])):
        raise ValueError("Nonmonotonic completion times")
    last = {
        event.slot_id: t - submit
        for t, event in events
        if event.layer_end == FlashConfig.NUM_LAYERS and event.pos_end == length
    }
    elapsed = max(last.values())
    if elapsed <= 0 or forwards != (chunks + width - 1) // width:
        raise ValueError("Invalid Flash queue time or packing")
    return dict(
        users=users,
        tokens_per_user=length,
        tokens=users * length,
        width=width,
        chunks=chunks,
        forwards=forwards,
        padding=forwards * width * CHUNK - users * length,
        completions=len(events),
        submit_s=elapsed,
        slot_end_s=[last[i] for i in range(users)],
        tps=users * length / elapsed,
    )


def latency(length, submit, events, *, width=1, layer_times=False):
    """Check every layer and time a forward at the last live lane on each stage."""
    if width not in (1, 4):
        raise ValueError("Expected F1 or F4 for Flash latency")
    chunks = check_boundary_completions((event for _, event in events), lengths=(length,))
    first = events[0][0]
    if first < submit or any(t1 < t0 for (t0, _), (t1, _) in zip(events, events[1:])):
        raise ValueError("Nonmonotonic completion times")
    # Per-lane completions in a packed forward can be microseconds apart.
    # Use the last active lane at the 26/26 seam and at final retirement.
    layers = FlashConfig.NUM_LAYERS
    ends = {(event.layer_end, event.pos_end): t for t, event in events}
    forwards = []
    previous = first
    for start in range(0, length, width * CHUNK):
        stop = min(length, start + width * CHUNK)
        finish = ends[layers, stop]
        forwards.append(
            dict(
                start=start,
                tokens=stop - start,
                empty=width - (stop - start + CHUNK - 1) // CHUNK,
                stage0_s=ends[layers // 2, stop] - submit,
                stage1_s=finish - submit,
                interval_s=finish - previous,
            )
        )
        if layer_times:
            # These are receive timestamps on the producer. A layer ack follows
            # its state write, before its FFN. Keep the last live lane even if
            # this forward ended with an unfilled lane or a short chunk.
            forwards[-1]["layer_s"] = [ends[i, stop] - submit for i in range(1, layers + 1)]
        previous = finish
    return dict(
        tokens=length,
        chunks=chunks,
        width=width,
        last=length - (chunks - 1) * CHUNK,
        completions=len(events),
        submit_s=forwards[-1]["stage1_s"],
        ack_s=previous - first,
        final_interval_s=forwards[-1]["interval_s"],
        forwards=forwards,
    )


def measure(service, tokens, lengths, runs, *, layer_times=False, users=1):
    width = producer.FORWARD_CHUNKS
    if not 1 <= users <= FlashConfig.MAX_USERS or (users > 1 and layer_times):
        raise ValueError("Choose 1 to 16 slots. Per-layer timings require one user.")
    size = service.payload_size_bytes()
    channel = producer.connect_layer_completion_channel(60)
    layers = producer._completion_layers_per_chunk(None)
    if layers != FlashConfig.NUM_LAYERS or channel is None:
        raise RuntimeError("Expected a dense completion ring for the Flash worker")

    warmup = min(10 * CHUNK, len(tokens))
    digests = {n: hashlib.sha256(np.asarray(tokens[:n], dtype="<u4")).hexdigest() for n in {*lengths, warmup}}
    events = []
    drain = producer.start_layer_completion_drain(
        channel,
        num_layers=layers,
        chunk_layers=layers,
        on_completion=lambda event: events.append((perf_counter(), event)),
    )
    total = 0

    def run(n, repeat):
        nonlocal total
        if users == 1:
            pushes = requests(n)
            batches = [pushes[i : i + width] for i in range(0, len(pushes), width)]
        else:
            batches = queued_forwards(n, users, width)
        total += layers * sum(map(len, batches))
        events.clear()
        start = perf_counter()
        for batch in batches:
            producer._push(service, size, *producer._forward_payload(batch, lambda _: tokens))
        service.barrier()
        if drain.wait_for(total, timeout_s=120) != total:
            raise RuntimeError("Unexpected completion count")
        if users == 1:
            row = latency(n, start, events, width=width, layer_times=layer_times)
        else:
            row = queue_latency(n, start, events, users=users, width=width, forwards=len(batches))
        kind = "Flash latency" if users == 1 else "Flash queue"
        print(kind, json.dumps(dict(row, run=repeat, tokens_sha256=digests[n])), flush=True)
        return row

    try:
        # Warm full traces, then each exact tail shape once. Fence on all
        # layer acknowledgments before reusing slots for the next submission.
        run(warmup, -2)
        times = {n: [] for n in lengths}
        for repeat in range(-1, runs):
            for n in lengths:
                row = run(n, repeat)
                if repeat >= 0:
                    times[n].append(row)
        for n, rows in times.items():
            fields = ("submit_s", "ack_s", "final_interval_s") if users == 1 else ("submit_s", "tps")
            print("Flash median", n, json.dumps({k: median(r[k] for r in rows) for k in fields}), flush=True)
    finally:
        drain.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden", type=Path, help="Real prompt directory with manifest.json")
    parser.add_argument("--lengths", nargs="+", type=int, default=[50000, 51200])
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--users", type=int, default=1, help="Active slots, one copy of the prompt per slot")
    parser.add_argument(
        "--layer-times", action="store_true", help="Report last live lane ack times for all 52 layers per forward"
    )
    parser.add_argument(
        "--width", type=int, choices=(1, 4), default=1, help="Chunks per forward on the dedicated worker"
    )
    args = parser.parse_args()
    manifest = flash_manifest(args.width)
    producer._apply_manifest_env(str(manifest))
    producer._load_env_config()
    if (
        producer.ADAPTER.name != "mistral_5_flash"
        or producer.FORWARD_CHUNKS != args.width
        or producer.CHUNK_SIZE != CHUNK
    ):
        parser.error("The Flash manifest and worker environment must match --width")
    env = json.loads(manifest.read_text())["env"]
    if not 1 <= args.users <= int(env["PREFILL_NUM_USERS"]) or (args.users > 1 and args.layer_times):
        parser.error("Choose 1 to 16 slots. Per-layer timings require one user.")
    check_worker_descriptor(args.width, env)
    tokens = json.loads((args.golden / "manifest.json").read_text())["tokens"]
    if args.runs < 1 or min(args.lengths) < 1 or max(args.lengths) > min(len(tokens), DEPTH):
        parser.error("Need positive runs and enough real tokens within one slot")
    if len(set(args.lengths)) != len(args.lengths):
        parser.error("Use distinct lengths")
    # This process is the sole producer and owns shutdown of its dedicated worker.
    service = ttnn.H2DStreamService.connect(os.environ["PREFILL_H2D_SERVICE_ID"], timeout_ms=60000)
    try:
        measure(service, tokens, args.lengths, args.runs, layer_times=args.layer_times, users=args.users)
    finally:
        producer._push(service, service.payload_size_bytes(), *producer._shutdown_payload())
        service.barrier()


if __name__ == "__main__":
    main()
