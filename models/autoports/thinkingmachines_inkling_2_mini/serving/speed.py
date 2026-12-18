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

from .launch import NAME


def stream(url, ids, n, barrier):
    # Token IDs give the same length with and without the tokenizer's chat wrapper.
    payload = dict(
        model=NAME,
        prompt=ids,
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
        with client.post(url + "/v1/completions", json=payload, stream=True, timeout=1200) as response:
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
