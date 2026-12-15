# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CI-only route checks and aggregate timings. No request or response content is written."""

import asyncio
import json
import os
from pathlib import Path
import random
import re
from statistics import median
import sys
import time

import aiohttp


def observe():
    """Add passive route logging to the ephemeral CI checkout."""
    directory = Path(os.environ["PLUGIN_DIR"]) / "src/vllm_tt_plugin"
    for filename, anchor, code in (
        (
            "async_decode.py",
            "        self.count_decode_submission(model_input)",
            """
        _ks = [runner.requests[r].sampling_params.top_k for r in model_input.row_req_ids or []]
        _pos=sum(runner.requests[r].sampling_params.min_p > 0 for r in model_input.row_req_ids or [])
        if _ks:
            print(f"PATHB_DECODE {int(perform_device_sampling)} {len(_ks)} {min(_ks)} {max(_ks)} {_pos}", flush=True)""",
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


CANDIDATE = False
async def exercise(model, default, mode):
    server_log = Path(os.environ["FILE_SERVER_LOG"])
    rng = random.Random(421)
    k32 = dict(top_k=32)
    short = dict(top_k=32, min_p=.05)
    wide = dict(top_k=0, min_p=.05)
    cases = [
        ("k32",[k32]*8),
        ("k32min",[short]*8),
        ("unlimited",[wide]*8),
        ("k65p90",[dict(top_k=65,top_p=.9,min_p=.1,temperature=.75)]*8),
        ("one",[k32]*7+[short]),
        ("half",[k32,wide]*4),
        ("reset",[k32]*8),
    ]
    n = 8
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as client:
        for case, params in cases:
            for rep, tokens in enumerate((6,32,32,32,32,32)):
                start = server_log.stat().st_size
                t0 = time.monotonic()
                results = await asyncio.gather(*(request(client, model, rng, tokens, p) for p in params))
                elapsed = time.monotonic() - t0
                with server_log.open("rb") as f:
                    f.seek(start)
                    lines=f.read().decode(errors="replace")
                rows=[tuple(map(int,m)) for m in re.findall(r"PATHB_DECODE ([01]) (\d+) (-?\d+) (-?\d+) (\d+)",lines)]
                mixed=[r for r in rows if 0<r[4]<r[1]]
                positive=sum('min_p' in p for p in params)
                assert sum(r[1] for r in rows)==n*(tokens-1), (case,rows)
                assert sum(r[4] for r in rows)==positive*(tokens-1), (case,rows)
                if rep:
                    result = dict(case=case, rep=rep, output_tps=round(n*tokens/elapsed,3),
                        tpot_ms=round(median([(x[-1] - x[0])*1000/(tokens-1) for x in results]),3),
                        itl_ms=round(median([(b-a)*1000 for x in results for a,b in zip(x,x[1:])]),3),
                        steps=len(rows), device=sum(r[0] for r in rows), mixed=len(mixed),mixed_device=sum(r[0] for r in mixed),
                        min_rows=sum(r[4] for r in rows), min_device=sum(r[4]*r[0] for r in rows),peak=max(r[1] for r in rows))
                    print("MINP_RESULT " + json.dumps(result), flush=True)
                    assert not (0<positive<n) or mixed
                    assert all(r[0]==CANDIDATE for r in rows if r[4]), (case,rows)
                    if CANDIDATE or not positive:
                        assert all(r[0] for r in rows), (case,rows)

if __name__=="__main__":
    if sys.argv[1]=="observe":
        observe()
    else:
        asyncio.run(exercise(sys.argv[1],int(sys.argv[2]),sys.argv[3]))
