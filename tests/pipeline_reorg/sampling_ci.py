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
        _ps = [runner.requests[r].sampling_params for r in model_input.row_req_ids or []]
        if _ps:
            _wide = sum(p.top_k <= 0 or p.top_k > 32 for p in _ps)
            _minp = sum(p.min_p > 0 for p in _ps)
            _allow = sum(bool(getattr(p, "allowed_token_ids", None)) for p in _ps)
            print(f"QG_DECODE {int(perform_device_sampling)} {len(_ps)} {_wide} {_minp} {_allow}", flush=True)""",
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
                    assert 0 <= token_id < vocab(model)
                    if "allowed_token_ids" in params: assert token_id in params["allowed_token_ids"]
                    times.append(time.monotonic())
        else:
            raise RuntimeError("Missing completion marker")
    assert finish == "length" and len(times) == usage["completion_tokens"] == tokens
    return times


async def exercise(model, probe):
    mode, size = probe.split("-")
    n = int(size)
    log = Path(os.environ["FILE_SERVER_LOG"])
    rng = random.Random(421)
    base = dict(top_k=32)
    wide = dict(top_k=100)
    low = dict(top_k=32, min_p=.05)
    unlimited = dict(top_k=0)
    cases = [
        ("plain", [base]*n),
        ("wide", [wide]*n),
        ("unlimited", [unlimited]*n),
        ("minp", [low]*n),
    ]
    if n > 1:
        cases += [
            ("mixed", [base,wide]*(n//2)),
            ("mixedmin", [base]*(n-1)+[dict(top_k=100,min_p=.05)]),
        ]
    cases += [("reset",[base]*n)]
    mismatches=[]
    async def run(client,name,params,tokens,rep):
        start=log.stat().st_size
        t0=time.monotonic()
        results=await asyncio.gather(*(request(client,model,rng,tokens,p) for p in params))
        elapsed=time.monotonic()-t0
        with log.open("rb") as f:
            f.seek(start)
            lines=f.read().decode(errors="replace")
        rows=[tuple(map(int,m)) for m in re.findall(r"QG_DECODE ([01]) (\d+) (\d+) (\d+) (\d+)",lines)]
        # Columns: device choice, requests, wide/unlimited rows, min_p rows, allowlist rows.
        def want(r):
            return mode!="cpu" and not r[4] and (mode!="old" or not r[2]) and (mode=="new" or not r[3])
        mixed=[r for r in rows if 0<r[2]<r[1]]
        counts=[sum(r[i] for r in rows) for i in range(1,5)]
        expected=[len(params),sum(p.get("top_k",100) not in (1,32) for p in params),sum(p.get("min_p",0)>0 for p in params),sum("allowed_token_ids" in p for p in params)]
        ok=counts==[v*(tokens-1) for v in expected] and all(bool(r[0])==want(r) for r in rows)
        result=dict(case=name,rep=rep,tps=round(len(params)*tokens/elapsed,3),
            tpot=round(median([(x[-1]-x[0])*1000/(tokens-1) for x in results]),3),
            steps=len(rows),device=sum(r[0] for r in rows),mixed=len(mixed),mixed_device=sum(r[0] for r in mixed),
            peak=max((r[1] for r in rows),default=0),wide=counts[1],cutoff=counts[2],allow=counts[3],valid=ok)
        if not ok:
            mismatches.append((name,rep,counts,expected,rows[:2]))
        if rep or not ok:
            print("QG_RESULT "+json.dumps(result),flush=True)
        return len(mixed)
    print("QG_MODE",model,mode,n,flush=True)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=360)) as client:
        for name,params in cases:
            count=0
            for rep,tokens in enumerate((6,24,24,24,24,24)):
                count+=await run(client,name,params,tokens,rep) if rep else 0
                if not rep: await run(client,name,params,tokens,rep)
            if name.startswith("mixed") and not count:
                mismatches.append((name,"no shared step"))
        await run(client,"default",[{}],6,1)
        await run(client,"cpu",[dict(top_k=32,allowed_token_ids=[1111,1112])],6,1)
        if mode in ("full","new"):
            for k,m in [(32,0),(65,0),(100,0),(0,0)]+([(100,.05)] if mode=="new" else []):
                start=log.stat().st_size
                await request(client,model,rng,6,dict(top_k=k,top_p=.9,min_p=m,temperature=.71875,repetition_penalty=1.0,seed=421))
                with log.open("rb") as f:
                    f.seek(start)
                    lines=f.read().decode(errors="replace")
                checks=re.findall(r"QG_REF (-?\d+) ([01]) ([0-9.]+) ([01]) ([01])",lines)
                print("QG_CHECK",k,m,checks,flush=True)
                if len(checks)!=5 or not all((int(actual)==k or (k==0 and int(actual) in (-1,vocab(model)))) and int(short)==(0<k<=64) and float(threshold)==m and int(trace) and int(ok) for actual,short,threshold,trace,ok in checks):
                    mismatches.append(("reference",k,m,checks))
    assert not mismatches,mismatches[:6]
    print("QG_PASS",model,mode,n,flush=True)


def vocab(model):
    return 262144 if "gemma" in model else 248320 if "3.6" in model else 152064 if "2.5" in model else 151936


if __name__=="__main__":
    if sys.argv[1]=="observe":
        observe()
    else:
        asyncio.run(exercise(sys.argv[1],sys.argv[3]))
