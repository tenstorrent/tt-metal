# SPDX-License-Identifier: Apache-2.0
"""Untimed Qwen decode. Verify every post-prefill draw over HTTP without logging tokens."""
import asyncio
import json
import random
import secrets
import struct
import sys
from collections import defaultdict

import aiohttp

from audit_io import digest, marker, receipt

cases = {
    "default": {},
    "greedy": {"temperature": 0.0},
    "k32": {"top_k": 32},
    "k33": {"top_k": 33},
    "k64": {"top_k": 64, "top_p": 0.95},
    "k65": {"top_k": 65, "top_p": 0.9},
    "p90": {"top_k": 0, "top_p": 0.9},
    "unfiltered": {"top_k": 0},
    "seeded": {"top_k": 65, "seed": 421},
}


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


async def request(client, model, rng, case, length):
    controls = dict(temperature=1.0, top_p=1.0, repetition_penalty=1.0)
    controls.update(cases[case])
    body = dict(
        model=model, prompt=[rng.randrange(1000, 30000) for _ in range(128)],
        add_special_tokens=False, max_tokens=length, ignore_eos=True, return_token_ids=True, **controls
    )
    async with client.post("http://localhost:8000/v1/completions", json=body) as response:
        response.raise_for_status()
        result = await response.json()
    [choice] = result["choices"]
    ids = choice["token_ids"]
    assert choice["finish_reason"] == "length" and len(ids) == length
    assert all(0 <= token < 151936 for token in ids)
    return result["id"], ids[1:], controls


def verify(lines, results, secret):
    receipts = defaultdict(list)
    traces = set()
    for line in lines:
        short, rows = json.loads(line)
        traces.add(short)
        if len(results)==32 and len(rows)==32:
            print("FULL_BATCH",len(rows),flush=True)
        for rid, fingerprint, k, p, t in rows:
            receipts[rid].append((fingerprint, k, p, t))
    count = 0
    for request_id, tokens, params in results:
        matches = [rid for rid in receipts if request_id in rid]
        assert len(matches) == 1, "Could not match an HTTP completion to a unique traced decode"
        [rid] = matches
        for i, (token, (fingerprint, k, p, t)) in enumerate(zip(tokens, receipts.pop(rid), strict=True), 1):
            assert digest(secret, rid, i, token) == fingerprint, "HTTP token differs from device replicas"
            assert t == f32(params["temperature"])
            if t:
                expected_k = params.get("top_k", 65)
                assert k == expected_k or (expected_k == 0 and k in (-1, 0, 151936))
                assert p == f32(params["top_p"])
            count += 1
    assert not receipts
    return count, traces


def groups():
    yield "greedy32", [("greedy", 64)] * 32
    for n in (1, 8, 32):
        for case in cases:
            yield case, [(case, 7)] * n
        if n > 1:
            yield "mixed", [("greedy", 7)] * (n - 1) + [("k64", 7)]
            modes = ("greedy", "k32", "p90", "k64", "k65", "unfiltered")
            yield "turnover", [(modes[i % len(modes)], (7, 2, 4, 7)[i % 4]) for i in range(2 * n)]


async def run(model):
    rng = random.Random(421)
    total = requests = 0
    programs = set()
    secret = secrets.token_bytes(32)
    try:
        receipt.write_text("")
        marker.write_bytes(secret)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=420)) as client:
            for case, group in groups():
                offset = receipt.stat().st_size
                results = await asyncio.gather(*(request(client, model, rng, mode, n) for mode, n in group))
                with receipt.open() as f:
                    f.seek(offset)
                    count, traces = verify(f, results, secret)
                assert count == sum(n - 1 for _, n in group)
                total += count
                requests += len(results)
                programs.update(traces)
                print("QWEN_FP64", case, len(group), "requests", count, "matched decode tokens", flush=True)
        assert programs == {True, False}
        print("PASS QWEN_FP64", requests, "requests", total, "matched decode tokens, 8 replicas, HTTP, both traces")
    finally:
        marker.unlink(missing_ok=True)
        receipt.unlink(missing_ok=True)


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1]))
