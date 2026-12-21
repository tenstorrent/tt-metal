# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Use common retirement windows for shared producer logs and direct callback timestamps."""

import json
import math
import re
import statistics
from pathlib import Path

from models.demos.common.prefill.runners.ci.summarize_ci_run import (
    _CHUNK_RETIRE,
    _LAYER_ACK,
    Stage,
    _perf_metrics,
    _spans_from_logs,
)

CHUNKS = 11
CHUNK = 5120


# GLM-5.3 SC1 on 8 x 4: run_multirank_pcc.sh, request_len=1044480 and chunk_size=5120.
PROBE_CHUNKS = (0, 9, 19, 50, 101, 203)
PROBE_COUNT = PROBE_CHUNKS[-1] + 1
WARMUP_CHUNKS = 10


def measure(times, trace, *, probes=False):
    """Each row contains submission and 40 ordered callbacks.

    Traced host callbacks all arrive after replay. Treat these as one retirement.
    For eager execution only IDs 0..20 represent independent work.
    """
    count = PROBE_COUNT if probes else CHUNKS
    if len(times) != count:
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
    rec = _summary(spans, trace, count, "in-process")
    rec.update(
        expected_chunks=count,
        ttfs_ms=wall[0],
        submit_to_completion_ms=wall,
        prompt_tokens_per_s=count * CHUNK / spans[-1][1],
        steady_tokens_per_s=(count - 1) * CHUNK / (spans[-1][1] - spans[0][1]),
        producer_ns=[(s - start, [v - start for v in c]) for s, c in times],
    )
    return rec


def _summary(spans, trace, count, path):
    _, rec = _perf_metrics(
        spans,
        CHUNK,
        1,
        probe_chunks=PROBE_CHUNKS,
        setup=f"Flash SC1 {path} " + ("trace" if trace else "eager"),
        stages=[Stage(((0, 21),), "0..20")],
    )
    for name in ["throughput_tok_s"] if trace else ["throughput_tok_s", "ttft_s", "chunk_time_ms"]:
        if not rec[name] or any(not math.isfinite(x) or x <= 0 for x in rec[name].values()):
            raise ValueError(f"Missing or invalid {name} in SC1 run")
    # The shared summary only fills chunk_index for layer timing. Ensure
    # the gate can locate the deepest throughput probe for batched acks too.
    index = {f"@{(i+1)*CHUNK//1024}k": i for i in PROBE_CHUNKS if i < count}
    labels = set(index)
    if set(rec["throughput_tok_s"]) != labels:
        raise ValueError("Incomplete GLM-5.3 SC1 throughput probes")
    if not trace and (set(rec["ttft_s"]) != labels - {"@5k"} or set(rec["chunk_time_ms"]) != labels):
        raise ValueError("Incomplete GLM-5.3 SC1 layer probes")
    rec["chunk_index"] = index
    rec["probe_chunks"] = list(index.values())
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


def serving_metrics(logs, trace):
    """Validate the full acknowledgment stream before using GLM's producer-clock retirement windows."""
    log = (logs / "producer.log").read_text()
    records = list(_CHUNK_RETIRE.finditer(log))
    if len(records) != WARMUP_CHUNKS + PROBE_COUNT:
        raise ValueError("Incomplete producer retirements")
    previous = 0
    for i, record in enumerate(records):
        warmup = i < WARMUP_CHUNKS
        start = (i if warmup else i - WARMUP_CHUNKS) * CHUNK
        slot, lo, hi, first, end, flag, acks, layers = record.groups()
        if (int(slot), int(lo), int(hi), int(flag)) != (0, start, start + CHUNK, int(warmup)):
            raise ValueError(f"Wrong SC1 retirement at chunk {i}")
        if acks != "40" or [(int(a), int(b)) for a, b, _ in _LAYER_ACK.findall(layers or "")] != [
            (k, k + 1) for k in range(40)
        ]:
            raise ValueError(f"Expected 40 ordered layer completions at chunk {i}")
        if not previous <= float(first) <= float(end):
            raise ValueError("Non-monotone SC1 producer clock")
        previous = float(end)
    pushes = re.findall(r"\[producer\] first_push=([\d.]+)", log)
    spans = _spans_from_logs(logs, 0)
    if (
        len(spans) != PROBE_COUNT
        or len(pushes) != 1
        or not float(records[WARMUP_CHUNKS - 1][5]) <= float(pushes[0]) < spans[0][1]
    ):
        raise ValueError("Missing or invalid first measured push")
    if trace:
        spans = [(end, end, 1, [(0, 40, end)]) for _, end, _, _ in spans]
    rec = _summary(spans, trace, PROBE_COUNT, "shared producer")
    rec.update(
        expected_chunks=PROBE_COUNT,
        ttfs_ms=(spans[0][1] - float(pushes[0])) * 1000,
        prompt_tokens_per_s=PROBE_COUNT * CHUNK / (spans[-1][1] - float(pushes[0])),
        steady_tokens_per_s=(PROBE_COUNT - 1) * CHUNK / (spans[-1][1] - spans[0][1]),
    )
    return rec
