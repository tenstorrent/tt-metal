# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Cold prompts and per-token client timestamps against the local vLLM server."""

import argparse
import json
import random
import re
import statistics
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

API = "http://127.0.0.1:8394/v1"
SERVED = "nemotron-cascade-3"
SPEC = json.loads((Path(__file__).resolve().parents[1] / "run_spec.json").read_text())


def counters(directory):
    before = (directory / "sampling_counts.bin").read_bytes()
    host, total = struct.unpack("<QQ", before) if before else (0, 0)
    response = requests.get(API[:-3] + "/metrics", timeout=30)
    response.raise_for_status()
    preemptions = re.findall(r"^vllm:num_preemptions_total(?:\{.*?\})? ([0-9.e+]+)", response.text, re.M)
    if not preemptions:
        raise ValueError("Server does not expose preemption counter")
    result = dict(host=host, steps=total, preemptions=sum(map(float, preemptions)))
    for metric in ("time_to_first_token", "request_prefill_time", "request_queue_time", "request_decode_time"):
        for unit in ("sum", "count"):
            name = f"{metric}_seconds_{unit}"
            entries = re.findall(rf"^vllm:{name}(?:\{{.*?\}})? ([0-9.eE+-]+)", response.text, re.M)
            result[name] = sum(map(float, entries))
    timing = directory / "prefill_timing.bin"
    if timing.exists():
        data = timing.read_bytes()
        calls, ns = struct.unpack("<QQ", data) if data else (0, 0)
        result.update(adapter_calls=calls, adapter_ns=ns)
    return result


def stream(model, prompt, count, *, greedy=False, barrier=None, delay=0, first=None, salt=None, draw_seed=None):
    payload = dict(
        model=model,
        prompt=prompt,
        max_tokens=count,
        ignore_eos=True,
        return_token_ids=True,
        stream=True,
        add_special_tokens=False,
        stream_options={"include_usage": True},
    )
    if greedy:
        payload["temperature"] = 0
    if draw_seed is not None:
        payload["seed"] = draw_seed
    if salt is not None:
        payload["cache_salt"] = salt
    body = json.dumps(payload, separators=(",", ":")).encode()
    if barrier is not None:
        barrier.wait(timeout=60)
    if delay:
        time.sleep(delay)
    tokens, times = [], []
    usage = None
    done = False
    start = time.perf_counter()
    with requests.post(
        API + "/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        stream=True,
        # Sixteen near-limit requests enter one by one through the shared KV
        # pool. The device job watchdog remains active during admission.
        timeout=(10, 43200 if len(prompt) >= 1000000 else 3600),
    ) as response:
        response.raise_for_status()
        # vLLM places every input ID in its first chunk. Preserve HTTP
        # chunk boundaries to avoid rescanning a multi-megabyte pending
        # line for every additional 8 KiB. Unchunked streams stay bounded.
        chunk = None if response.headers.get("Transfer-Encoding", "").lower() == "chunked" else 8192
        for line in response.iter_lines(chunk_size=chunk):
            received = time.perf_counter()
            if not line.startswith(b"data: "):
                continue
            if line == b"data: [DONE]":
                done = True
                break
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                part = choice.get("token_ids") or []
                echoed = choice.get("prompt_token_ids")
                if not tokens:
                    if echoed != prompt:
                        raise ValueError("First SSE choice did not echo the complete prompt IDs")
                elif echoed is not None:
                    raise ValueError("Repeated prompt IDs after first SSE choice")
                if part and not tokens and first is not None:
                    first.set()
                tokens.extend(part)
                times.extend([received] * len(part))
    if (
        not done
        or not usage
        or (usage["prompt_tokens"], usage["completion_tokens"], len(tokens)) != (len(prompt), count, count)
    ):
        raise ValueError(f"Incomplete SSE or incorrect token count: {usage}, received={len(tokens)}, done={done}")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return dict(prompt=len(prompt), requested=count, cached=cached, start=start, times=times, tokens=tokens)


def summarize(rows):
    ttfts = [(r["times"][0] - r["start"]) * 1e3 for r in rows]
    durations = [r["times"][-1] - r["times"][0] for r in rows]
    intervals = [len(r["times"]) - 1 for r in rows]
    per_user = [n / d for n, d in zip(intervals, durations) if d > 0]
    span = max(r["times"][-1] for r in rows) - min(r["times"][0] for r in rows)
    wall = max(r["times"][-1] for r in rows) - min(r["start"] for r in rows)
    return dict(
        # Offered concurrency may exceed the number actually in decode,
        # especially when the prompt is long relative to the output.
        clients=len(rows),
        peak_decoding=max(
            sum(other["times"][0] <= row["times"][0] <= other["times"][-1] for other in rows) for row in rows
        ),
        mean_decoding=sum(durations) / span if span else None,
        ttft_ms=statistics.mean(ttfts),
        ttft_each_ms=ttfts,
        wall_s=wall,
        tps_per_user=sum(intervals) / sum(durations) if sum(durations) else None,
        tps_each=per_user,
        min_tps=min(per_user, default=None),
        tps_total=sum(intervals) / span if span else None,
        tps_with_prefill=sum(len(r["tokens"]) for r in rows) / wall,
    )


def prompt(length, seed):
    # Distinct initial blocks prevent prefix cache hits. Exclude control token IDs.
    return random.Random(seed).choices(range(1000, 31000), k=length)


def probe_cases():
    return [
        (prompt(30000 if i == 0 else 128 + 39 * i, 55663 + i), 10400 if i in (0, 3) else 320 + 80 * i)
        for i in range(10)
    ]


def submit(model, cases, greedy=False, stagger=False, mixed=False, salt=None, draw_seed=None):
    gate = threading.Barrier(len(cases))
    events = [threading.Event() for _ in cases]
    with ThreadPoolExecutor(max_workers=len(cases) + 1) as pool:
        jobs = [
            pool.submit(
                stream,
                model,
                p,
                n,
                greedy=greedy,
                first=event,
                draw_seed=draw_seed[i] if isinstance(draw_seed, list) else draw_seed,
                barrier=gate,
                salt=salt,
                delay=i * 0.045 if stagger else 0,
            )
            for i, ((p, n), event) in enumerate(zip(cases, events, strict=True))
        ]
        if mixed:
            deadline = time.monotonic() + 300
            for event, job in zip(events, jobs, strict=True):
                while not event.wait(0.2):
                    if job.done():
                        job.result()
                    if time.monotonic() > deadline:
                        raise TimeoutError("Not all mixed load clients received their first token")
            if any(job.done() for job in jobs):
                raise RuntimeError("Mixed load clients ended before the new prompt")
            jobs.append(pool.submit(stream, model, prompt(32768, 91117), 128, salt=salt))
        return [j.result() for j in jobs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["sweep", "quick-sweep", "point", "mixed", "probe", "standin", "cache", "packed"]
    )
    parser.add_argument("directory", type=Path, help="job directory containing sampling_counts.bin")
    parser.add_argument("out", type=Path, help="new JSONL results file")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--prompt-seed", type=int, help="Regenerate the same cold prompts without fixing sampling")
    args = parser.parse_args()
    if args.prompt_seed is not None and args.mode not in ("point", "sweep", "quick-sweep"):
        parser.error("Only point and sweep trials support a prompt seed")
    model = "cascade-standin" if args.mode == "standin" else SERVED
    response = requests.get(API + "/models", timeout=10)
    response.raise_for_status()
    info = response.json()["data"][0]
    if info["id"] != model:
        raise ValueError(f"Unexpected server {info['id']}")
    limit = info["max_model_len"]
    seed = time.time_ns() if args.prompt_seed is None else args.prompt_seed
    with args.out.open("x") as out:

        def record(name, cases, **opts):
            before = counters(args.directory)
            if args.mode in ("probe", "mixed", "cache"):
                opts.setdefault("salt", f"cascade-{seed}")
            if opts.get("mixed"):
                opts["salt"] = f"cascade-{seed}-{name}"
            rows = submit(model, cases, **opts)
            after = counters(args.directory)
            delta = {k: after[k] - before[k] for k in before}
            result = dict(name=name, model=model, seed=seed, **delta, **summarize(rows[: len(cases)]))
            result["delivered_per_step"] = (
                sum(len(row["tokens"]) - 1 for row in rows) / delta["steps"] if delta["steps"] else None
            )
            if "draw_seed" in opts:
                result["sampling_seed"] = opts["draw_seed"]
            if opts.get("mixed"):
                result["arrival"] = summarize(rows[-1:])
                if rows[-1]["cached"] not in (0, None):
                    raise AssertionError("The incoming 32k prompt must be cold")
                arrival = rows[-1]["start"]
                slot_free = min(r["times"][-1] for r in rows[:-1])
                new_first = rows[-1]["times"][0]
                # Client-observed endpoints, not scheduler timestamps. The
                # original 16 requests already occupy the admission limit.
                result["first_finish_after_arrival_ms"] = (slot_free - arrival) * 1000
                result["new_first_after_finish_ms"] = (new_first - slot_free) * 1000
                result["tps_while_prompt_pending_after_finish"] = []
                for r in rows[:-1]:
                    stop = min(new_first, r["times"][-1])
                    n = sum(slot_free < t <= stop for t in r["times"])
                    result["tps_while_prompt_pending_after_finish"].append(
                        n / (stop - slot_free) if stop > slot_free else None
                    )
                result["tps_after_arrival"] = [
                    (
                        sum(t >= arrival for t in r["times"]) / (r["times"][-1] - arrival)
                        if r["times"][-1] > arrival
                        else 0.0
                    )
                    for r in rows[:-1]
                ]
                result["max_gap_ms"] = [
                    1000 * max(t - prev for prev, t in zip(r["times"], r["times"][1:])) for r in rows[:-1]
                ]
                result["active_on_arrival"] = sum(
                    r["times"][0] <= rows[-1]["start"] < r["times"][-1] for r in rows[:-1]
                )
            print(json.dumps(result), flush=True)
            print(json.dumps(dict(**result, rows=rows)), file=out, flush=True)
            return rows

        if args.mode in ("point", "sweep", "quick-sweep", "standin"):
            record("warmup", [(prompt(128, seed), 128)])
            points = [record("128x128", [(prompt(128, seed + i + 1), 128)])[0] for i in range(5)]
            stats = summarize(points)
            print("128x128 mean TTFT ms", stats["ttft_ms"], "tokens/s/user", stats["tps_per_user"], flush=True)
            if args.mode == "standin":
                record(
                    "concurrent",
                    [(prompt(129 + i, seed + 10 + i), 20 + i) for i in range(10)],
                    greedy=True,
                    stagger=True,
                )
                return
            if args.mode == "point":
                return
            for batch in SPEC["batch_sizes"]:
                lengths = set(SPEC["prefill_lengths"])
                if batch == 1:
                    lengths.update([2048, 8192])
                for length in sorted(lengths):
                    if args.mode == "quick-sweep" and length + 128 > limit:
                        continue
                    if batch == 1 and length == 128:
                        continue
                    if length + 128 > limit:
                        print(
                            json.dumps(
                                dict(name=f"B{batch}-P{length}", error="prompt + 128 exceeds context", limit=limit)
                            ),
                            file=out,
                            flush=True,
                        )
                        if length == limit:
                            record(
                                f"B{batch}-P{limit-128}-near-limit",
                                [
                                    (prompt(limit - 128, seed + batch * 10000000 + length + i), 128)
                                    for i in range(batch)
                                ],
                            )
                            if batch == 1:
                                record(f"B1-P{limit-1}-one-output", [(prompt(limit - 1, seed + 500000000), 1)])
                        continue
                    record(
                        f"B{batch}-P{length}",
                        [(prompt(length, seed + batch * 10000000 + length + i), 128) for i in range(batch)],
                    )
        elif args.mode == "mixed":
            record("mixed", [(prompt(128, seed + i), 1024) for i in range(16)], mixed=True)
            record(
                "mixed-stagger", [(prompt(128, seed + 100 + i), 512 if i == 0 else 1024) for i in range(16)], mixed=True
            )
        elif args.mode == "cache":
            cases = [(prompt(4225, seed), 24)]
            cold = record("cold", cases, greedy=True)
            warm = record("warm", cases, greedy=True)
            if cold[0]["cached"] not in (None, 0) or warm[0]["cached"] != 4224:
                raise AssertionError(f"Unexpected hit counts: cold {cold[0]['cached']}, warm {warm[0]['cached']}")
            compare(cold, warm)
            many = record("repeated", cases * 16, greedy=True)
            compare(cold * 16, many)
            # Two full intermediate chunks, then input row 16. A cache hit
            # skips both chunks and must reach exactly the same first draw.
            seeded = [(prompt(2065, 953451), 64)]
            draw_seed = (1 << 58) + 125
            cold = record("seeded-cold", seeded, draw_seed=draw_seed)
            warm = record("seeded-warm", seeded * 8, stagger=True, draw_seed=draw_seed)
            if cold[0]["cached"] not in (None, 0) or any(r["cached"] != 2048 for r in warm):
                raise AssertionError("Expected eight 2,048-token hits after one cold prompt")
            compare(cold * 8, warm)
        elif args.mode == "packed":
            # Seed each request separately. Reverse client submission order
            # in the final wave while retaining the same prompt/seed pairs.
            cases = [(prompt(128, 99651 + i), 32 + 2 * i) for i in range(16)]
            seeds = [(1 << 58) + 773 * i for i in range(16)]
            concurrent = record("packed", cases, draw_seed=seeds, salt=f"cold-{seed}")
            solo = [
                record(f"serial-{i}", [case], draw_seed=seeds[i], salt=f"solo-{seed}-{i}")[0]
                for i, case in enumerate(cases)
            ]
            reverse = record("reverse", cases[::-1], draw_seed=seeds[::-1], salt=f"again-{seed}")
            if any(row["cached"] not in (0, None) for row in concurrent + solo + reverse):
                raise AssertionError("Independent prompts require three cold runs")
            compare(solo, concurrent)
            compare(solo, reverse[::-1])
        elif args.mode == "probe":
            cases = probe_cases()
            concurrent = record("staggered", cases, greedy=True, stagger=True)
            if args.baseline:
                expected = json.loads(args.baseline.read_text().splitlines()[0])
                compare(concurrent, expected["rows"])
            solo = [record(f"solo{i}", [case], greedy=True)[0] for i, case in enumerate(cases)]
            compare(concurrent, solo)
            extended = cases[0][0] + concurrent[0]["tokens"][:128]
            continuation = record("continued", [(extended, 192)], greedy=True)[0]
            cold = record("fresh", [(extended, 192)], greedy=True, salt=f"cascade-fresh-{seed}")[0]
            if not continuation["cached"] or cold["cached"] not in (0, None):
                raise AssertionError("Session test requires a real hit and a cold prefill")
            compare([continuation], [cold])
            if continuation["tokens"] != concurrent[0]["tokens"][128:320]:
                raise AssertionError("Session extension differs from continuous decode")


def compare(a, b):
    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        for j, (x, y) in enumerate(zip(left["tokens"], right["tokens"], strict=True)):
            if x != y:
                raise AssertionError(f"Request {i}, first mismatch at token {j}: {x} vs {y}")


if __name__ == "__main__":
    main()
