# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CI-only route checks and aggregate timings. No request or response content is written."""

import asyncio
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
import time

import aiohttp


def observe():
    """Add passive route logging to the ephemeral CI checkout."""
    generator = Path("models/demos/llama31_8b_qb2/tt/generator.py")
    source = generator.read_text()
    start = '        self.sampler.reset_params(k=k, p=p, temp=temp.reciprocal())'
    assert source.count(start)==1
    log = """
        wide = getattr(self.sampler, "ttnn_sampler", None)
        used_k = wide.k if wide is not None else self.sampler._normalize_device_params(k, temp)[0].tolist()
        print("QB2_K", max(k.tolist()), max(used_k), flush=True)"""
    generator.write_text(source.replace(start,start+log))
    directory = Path(os.environ["PLUGIN_DIR"]) / "src/vllm_tt_plugin"
    for filename, anchor, code in (
        (
            "async_decode.py",
            "        self.count_decode_submission(model_input)",
            """
        _ks = [runner.requests[r].sampling_params.top_k for r in model_input.row_req_ids or []]
        if _ks:
            print(f"PATHB_DECODE {int(perform_device_sampling)} {len(_ks)} {min(_ks)} {max(_ks)}", flush=True)""",
        ),
        (
            "model_runner.py",
            '        synchronous extraction path.\n        """',
            """
        print(f"PATHB_PREFILL {int(model_input.perform_device_sampling)} {sum(batch_size_per_dp)}", flush=True)""",
        ),
    ):
        path = directory / filename
        source = path.read_text()
        assert source.count(anchor) == 1, (path, "missing or ambiguous observation location")
        patched = source.replace(anchor, anchor + code)
        compile(patched, str(path), "exec")
        path.write_text(patched)


async def request(client, model, rng, tokens, params):
    body = dict(
        model=model,
        prompt=[rng.randrange(1000, 30000) for _ in range(128)],
        add_special_tokens=False,
        max_tokens=tokens,
        ignore_eos=True,
        stream=True,
        stream_options={"include_usage": True},
        return_token_ids=True,
        **{"temperature": 1.0, "top_p": 1.0, **params},
    )
    times = []
    usage = finish = None
    async with client.post("http://localhost:8000/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.content:
            line = line.strip()
            if not line:
                continue
            assert line.startswith(b"data:")
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            assert "error" not in event and "choices" in event
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                assert choice["index"] == 0 and finish is None
                finish = choice.get("finish_reason")
                ids = choice["token_ids"]
                assert len(ids) <= 1, "Multiple tokens in one streaming frame"
                for token_id in ids:
                    assert 0 <= token_id < (128256 if "Llama" in model else 151936)
                    times.append(time.monotonic())
        else:
            raise RuntimeError("Missing completion marker")
    assert finish == "length" and len(times) == usage["completion_tokens"] == tokens
    return times


def audit(log, n, tokens, expected_k, device):
    import re
    # The API and the model worker share stdout. Access lines can begin
    # immediately after a complete route record and before its newline.
    prefills = [tuple(map(int, row)) for row in re.findall(r"PATHB_PREFILL ([01]) (\d+)", log)]
    decodes = [tuple(map(int, row)) for row in re.findall(r"PATHB_DECODE ([01]) (\d+) (-?\d+) (-?\d+)", log)]
    assert sum(count for _, count in prefills) == n and all(route == 0 for route, _ in prefills), prefills
    assert sum(count for _, count, _, _ in decodes) == n * (tokens - 1), decodes
    for route, count, lo, hi in decodes:
        assert bool(route) == device, (device, route, lo, hi)
        assert 0 < count <= n
        if expected_k is not None:
            assert lo == hi and (lo == expected_k or (expected_k == 0 and lo in (0, -1))), (lo, hi, expected_k)
    return dict(
        host_prefill_steps=len(prefills),
        host_decode_steps=sum(1 - step[0] for step in decodes),
        device_decode_steps=sum(step[0] for step in decodes),
        peak_decode_rows=max(step[1] for step in decodes),
        observed_k=sorted({step[2] for step in decodes}),
    )


async def exercise(model, default, mode):
    server_log = Path(os.environ["FILE_SERVER_LOG"])
    rng = random.Random(421)
    assert mode in ("stock", "wide")
    cases = [
        ("default", {}),
        ("greedy", {"temperature": 0.0}),
        ("k32", {"top_k": 32}),
        ("k33", {"top_k": 33}),
        ("k64", {"top_k": 64, "top_p": 0.95}),
        ("k65", {"top_k": 65}),
        ("p90", {"top_k": 0, "top_p": 0.9}),
        ("unfiltered", {"top_k": 0}),
        ("min_p", {"top_k": 32, "min_p": 0.05}),
    ]
    n = 8
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as client:
        for case, params in cases:
            expected_k = params.get("top_k", default) if case != "greedy" else None
            device = case != "min_p" and (mode in ("stock","wide") or expected_k is None or 1 <= expected_k <= 32)
            for rep, tokens in enumerate((4,) + (32,) * (2 if case=="min_p" else 15)):
                start = server_log.stat().st_size
                t0 = time.monotonic()
                results = await asyncio.gather(*(request(client, model, rng, tokens, params) for _ in range(n)))
                elapsed = time.monotonic() - t0
                with server_log.open("rb") as f:
                    f.seek(start)
                    lines = f.read().decode(errors="replace")
                    observed = audit(lines, n, tokens, expected_k, device)
                    if case=="k65":
                        assert "QB2_K 65 65" in lines
                        print("VERIFIED_QB2_K 65 65",flush=True)
                if rep:
                    result = dict(
                        model=model,
                        mode=mode,
                        server_k=default,
                        case=case,
                        rep=rep,
                        clients=n,
                        tokens=n * tokens,
                        output_tps=round(n * tokens / elapsed, 3),
                        tpot_ms=round(median([(x[-1] - x[0]) * 1000 / (tokens - 1) for x in results]), 3),
                        itl_ms=round(median([(b - a) * 1000 for x in results for a, b in zip(x, x[1:])]), 3),
                        **observed,
                    )
                    print("PATHB_RESULT " + json.dumps(result), flush=True)



        for k in (32,65,0,64):
            start=server_log.stat().st_size
            await request(client,model,rng,6,dict(top_k=k,top_p=0.9,temperature=0.71875,seed=421))
            with server_log.open("rb") as f:
                f.seek(start)
                lines=f.read().decode(errors="replace")
            audit(lines,1,6,k,True)
            checks=[s.split("QB2_CHECK_OK ")[1].strip().split() for s in lines.splitlines() if "QB2_CHECK_OK " in s]
            assert len(checks)==5 and all(c[1]==str(k in (32,64)) for c in checks), (k,checks)
            assert all(int(c[0])==k or (k==0 and int(c[0]) in (-1,128256)) for c in checks)
        print("PASS QB2_FP64 20 draws 4 replicas absolute counters",flush=True)
if __name__ == "__main__":
    if sys.argv[1] == "observe":
        observe()
    else:
        asyncio.run(exercise(sys.argv[1], int(sys.argv[2]), sys.argv[3]))
