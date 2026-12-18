# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Local cold-prefix stream measurements with exact prompt and generation token counts."""

import argparse
import concurrent.futures
import json
import statistics
import threading
import time

import requests

from ..evals.report import metric_values
from .launch import NAME


def metrics(url):
    with requests.Session() as client:
        client.trust_env = False
        r = client.get(url + "/metrics", timeout=15)
        r.raise_for_status()
        return metric_values(r.text)


def report_delta(before, after, result, trials):
    stats = {}
    expected = result["batch"] * trials
    for label, field, count in (
        ("ttft", "time_to_first_token_seconds", expected),
        ("tpot", "inter_token_latency_seconds", expected * (result["output"] - 1)),
    ):
        name = "vllm:" + field
        observed = after[name + "_count"] - before.get(name + "_count", 0)
        if observed != count:
            raise ValueError((label, "unexpected counter increment", observed, count))
        stats[label] = (after[name + "_sum"] - before.get(name + "_sum", 0)) / count
    for label in ("num_preemptions_total", "prompt_tokens_total", "generation_tokens_total"):
        key = "vllm:" + label
        if key in after:
            stats[label] = after[key] - before.get(key, 0)
    print("served engine", result["batch"], result["length"], json.dumps(stats), flush=True)
    return stats


def stream(url, ids, n, barrier):
    # Token IDs give the same length with and without the tokenizer's chat wrapper.
    payload = dict(
        model=NAME,
        prompt=ids,
        cache_salt=f"inkling-speed-{time.time_ns()}-{threading.get_ident()}",
        temperature=0,
        max_tokens=n,
        ignore_eos=True,
        stream=True,
        stream_options={"include_usage": True},
    )
    with requests.Session() as client:
        client.trust_env = False
        barrier.wait()
        start = time.perf_counter()
        first = last = usage = None
        fragments = []
        # A full 1M prefill is 512 sequential chunks with increasing attention work.
        # Allow the first byte to take up to one hour per million scheduled rows.
        idle = max(1200, int(len(ids) * barrier.parties * 0.0036))
        with client.post(url + "/v1/completions", json=payload, stream=True, timeout=idle) as response:
            if response.status_code != 200:
                raise RuntimeError((response.status_code, response.text[:400]))
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if event.get("usage"):
                    usage = event["usage"]
                if event.get("choices"):
                    part = event["choices"][0]
                    if part.get("text") or (first is None and part.get("finish_reason")):
                        last = time.perf_counter()
                        first = first or last
                        fragments.append(part["text"])
        end = time.perf_counter()
        assert first and usage and usage["prompt_tokens"] == len(ids) and usage["completion_tokens"] == n, (
            usage,
            len(ids),
            n,
        )
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        if cached:
            raise ValueError(f"Expected cold prompt, got {cached} cached tokens")
        return dict(start=start, first=first, last=last, end=end, example="".join(fragments)[:100])


def measure(url, batch, length, n, repeats):
    measurements = []
    tpot = []
    ttft = []
    for trial in range(repeats):
        seed = time.time_ns() % 20000
        prompts = [
            [1000 + (seed + i) % 20000] + [1000 + ((j + 7 * i) * 137) % 20000 for j in range(length - 1)]
            for i in range(batch)
        ]
        barrier = threading.Barrier(batch)
        with concurrent.futures.ThreadPoolExecutor(batch) as pool:
            rows = list(pool.map(lambda ids: stream(url, ids, n, barrier), prompts))
        for r in rows:
            ttft.append(r["first"] - r["start"])
            if n > 1:
                tpot.append((r["last"] - r["first"]) / (n - 1))
        measurements.append(batch * n / (max(r["end"] for r in rows) - min(r["start"] for r in rows)))
        print(
            "speed trial",
            trial,
            "batch",
            batch,
            "length",
            length,
            "total",
            measurements[-1],
            "ttft",
            ttft[-batch:],
            flush=True,
        )
    result = dict(
        batch=batch,
        length=length,
        output=n,
        ttft=statistics.mean(ttft),
        total_including_prefill=statistics.mean(measurements),
    )
    if n > 1:
        result.update(user=1 / statistics.mean(tpot), total_decode=batch / statistics.mean(tpot))
    print("served", json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8912)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--out", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    measure(f"http://127.0.0.1:{args.port}", args.batch, args.length, args.out, args.repeats)
