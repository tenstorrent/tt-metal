# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time one warm user to the final layer acknowledgment on a dedicated local Blaze worker."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import ttnn
from models.demos.common.prefill.runners import prefill_producer as producer
from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import (
    check_boundary_completions,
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


def latency(length, submit, events):
    """Check the entire ordered layer history, including the exact last valid row."""
    chunks = check_boundary_completions((event for _, event in events), lengths=(length,))
    retired = [t for t, event in events if event.layer_end == FlashConfig.NUM_LAYERS]
    first, finish = events[0][0], retired[-1]
    return dict(
        tokens=length,
        chunks=chunks,
        last=length - (chunks - 1) * CHUNK,
        completions=len(events),
        submit_s=finish - submit,
        ack_s=finish - first,
        final_interval_s=finish - (retired[-2] if len(retired) > 1 else first),
    )


def measure(service, tokens, lengths, runs):
    size = service.payload_size_bytes()
    channel = producer.connect_layer_completion_channel(60)
    layers = producer._completion_layers_per_chunk(None)
    if layers != FlashConfig.NUM_LAYERS or channel is None:
        raise RuntimeError("Expected a dense completion ring for the Flash worker")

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
        pushes = requests(n)
        total += layers * len(pushes)
        events.clear()
        start = perf_counter()
        for push in pushes:
            producer._push(service, size, *producer._forward_payload([push], lambda _: tokens))
        service.barrier()
        if drain.wait_for(total, timeout_s=120) != total:
            raise RuntimeError("Unexpected completion count")
        row = latency(n, start, events)
        print("Flash latency", json.dumps(dict(row, run=repeat)), flush=True)
        return row

    try:
        # Warm full traces, then each exact tail shape once. Reuse just one slot
        # and fence on all layer acknowledgments before submitting the next request.
        run(min(10 * CHUNK, len(tokens)), -2)
        times = {n: [] for n in lengths}
        for repeat in range(-1, runs):
            for n in lengths:
                row = run(n, repeat)
                if repeat >= 0:
                    times[n].append(row)
        for n, rows in times.items():
            fields = ("submit_s", "ack_s", "final_interval_s")
            print("Flash median", n, json.dumps({k: median(r[k] for r in rows) for k in fields}), flush=True)
    finally:
        drain.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden", type=Path, help="Real prompt directory with manifest.json")
    parser.add_argument("--lengths", nargs="+", type=int, default=[50000, 51200])
    parser.add_argument("--runs", type=int, default=7)
    args = parser.parse_args()
    producer._apply_manifest_env(str(flash_manifest(1)))
    producer._load_env_config()
    if producer.ADAPTER.name != "mistral_5_flash" or producer.FORWARD_CHUNKS != 1 or producer.CHUNK_SIZE != CHUNK:
        parser.error("Expected the F1 Flash manifest")
    tokens = json.loads((args.golden / "manifest.json").read_text())["tokens"]
    if args.runs < 1 or min(args.lengths) < 1 or max(args.lengths) > min(len(tokens), DEPTH):
        parser.error("Need positive runs and enough real tokens within one slot")
    if len(set(args.lengths)) != len(args.lengths):
        parser.error("Use distinct lengths")
    # This process is the sole producer and owns shutdown of its dedicated worker.
    service = ttnn.H2DStreamService.connect(os.environ["PREFILL_H2D_SERVICE_ID"], timeout_ms=60000)
    try:
        measure(service, tokens, args.lengths, args.runs)
    finally:
        producer._push(service, service.payload_size_bytes(), *producer._shutdown_payload())
        service.barrier()


if __name__ == "__main__":
    main()
