# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""One producer clock, in nanoseconds. Keep raw spans for off-device reanalysis."""

import json
import math
import statistics
from pathlib import Path

from models.demos.common.prefill.runners.ci.summarize_ci_run import Stage, _perf_metrics

CHUNKS = 11
CHUNK = 5120


def measure(times, trace):
    """Each row contains submission and 40 ordered callbacks.

    Traced host callbacks all arrive after replay. Treat these as one retirement.
    For eager execution only IDs 0..20 represent independent work.
    """
    if len(times) != CHUNKS:
        raise ValueError("Incomplete SC1 prompt")
    spans = []
    wall = []
    start = times[0][0]
    prev = start
    for submit, callbacks in times:
        if (
            len(callbacks) != 40
            or submit < prev
            or callbacks[0] <= submit
            or any(a > b for a, b in zip(callbacks, callbacks[1:]))
        ):
            raise ValueError("Expected sequential submissions and 40 monotone completions")
        prev = callbacks[-1]
        wall.append((prev - submit) / 1e6)
        last = (prev - start) / 1e9
        acks = [(i, i + 1, (t - start) / 1e9) for i, t in enumerate(callbacks)]
        spans.append((last, last, 1, [(0, 40, last)]) if trace else (acks[0][2], last, 40, acks))
    _, rec = _perf_metrics(
        spans,
        CHUNK,
        1,
        setup="Flash SC1 in-process " + ("trace" if trace else "eager"),
        stages=[Stage(((0, 21),), "0..20")],
    )
    for name in ["throughput_tok_s"] if trace else ["throughput_tok_s", "ttft_s", "chunk_time_ms"]:
        if not rec[name] or any(not math.isfinite(x) or x <= 0 for x in rec[name].values()):
            raise ValueError(f"Missing or invalid {name} in SC1 run")
    rec.update(
        expected_chunks=CHUNKS,
        ttfs_ms=wall[0],
        submit_to_completion_ms=wall,
        prompt_tokens_per_s=CHUNKS * CHUNK / spans[-1][1],
        steady_tokens_per_s=(CHUNKS - 1) * CHUNK / (spans[-1][1] - spans[0][1]),
        producer_ns=[(s - start, [v - start for v in c]) for s, c in times],
    )
    return rec


def report(samples, directory, trace):
    """Select the median sustained-rate run, keeping all metrics from that same run."""
    if len(samples) != 5:
        raise ValueError("Expected five measured prompts")
    rates = [s["steady_tokens_per_s"] for s in samples]
    idx = rates.index(statistics.median(rates))
    record = dict(samples[idx], selected_sample=idx, samples=samples)
    data = json.dumps(record, allow_nan=False)
    if directory:
        dest = Path(directory)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / ("trace.json" if trace else "eager.json")).write_text(data + "\n")
    print(f"[SC1] median sample={idx} steady_tokens_per_s={rates[idx]:.2f} TTFS_ms={record['ttfs_ms']:.3f}", flush=True)
    return record
