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

    path=Path('models/common/sampling/generator.py')
    source=path.read_text()
    assert source.count('            self.tt_sampling.ttnn_sampler.state.check_errors()\n        return slot["output"]')==1
    source=source.replace('            self.tt_sampling.ttnn_sampler.state.check_errors()\n        return slot["output"]','            self.tt_sampling.ttnn_sampler.state.check_errors()\n        verify_min_p(self.tt_sampling.ttnn_sampler,slot["input"],slot["output"][0])\n        return slot["output"]')+"\n"+'def reference(scores, params, uniforms):\n    """Draw in descending score order, breaking ties by ascending token ID."""\n    if len(scores) != len(params) or len(params) != len(uniforms):\n        raise ValueError("Supply one parameter tuple and one uniform per row")\n    result = []\n    for logits, (k, p, temperature, min_p), uniform in zip(scores, params, uniforms):\n        p, temperature, min_p = torch.tensor([p, temperature, min_p], dtype=torch.float32).tolist()\n        u = float(uniform)\n        if not (0 <= u < 1 and 0 < p <= 1 and 0 <= min_p <= 1 and temperature >= 0):\n            raise ValueError("Invalid sampling parameter or uniform")\n        x = logits.double()\n        maximum, winner = x.max(dim=0)\n        if not torch.isfinite(maximum):\n            raise ValueError("Expected finite scores or negative infinity with at least one valid token")\n        if temperature == 0 or k == 1:\n            result.append(int(winner))\n            continue\n        weights = torch.exp((x - maximum) / temperature)\n        valid = torch.where(torch.isfinite(x) & (weights >= min_p))[0]\n        # torch.where emits ascending IDs. The stable sort preserves that order for equal logits.\n        ids = valid[torch.argsort(x[valid], descending=True, stable=True)]\n        if 1 < k < len(ids):\n            ids = ids[x[ids] >= x[ids[k - 1]]]\n        cdf = weights[ids].cumsum(0)\n        if p < 1:\n            end = int(torch.searchsorted(cdf, cdf[-1] * p, right=False))\n            cdf = cdf[: end + 1]\n        index = int(torch.searchsorted(cdf, cdf[-1] * u, right=True))\n        result.append(int(ids[index]))\n    return torch.tensor(result, dtype=torch.int64)\n\ndef draws(word: int, count: int) -> float:\n    """Reconstruct the uniform in math.hpp from the pre-draw state."""\n    mask = 2**32 - 1\n    x = (word + count * 0x9E3779B9) & mask\n    x = ((x ^ (x >> 16)) * 0x7FEB352D) & mask\n    x = ((x ^ (x >> 15)) * 0x846CA68B) & mask\n    return (x ^ (x >> 16)) / 2**32\n\n\ndef verify_min_p(wide, logits, tokens):\n    # Temperature 0.71875 identifies extra reference requests outside timing windows.\n    if wide is None or abs(wide.temperature[0]-0.71875)>1e-5:\n        return\n    shards=[ttnn.to_torch(x).reshape(32,-1) for x in ttnn.get_device_tensors(logits)]\n    scores=torch.cat(shards,dim=-1)[0:1,:128256]\n    pages=[ttnn.to_torch(x).reshape(-1,16).long()[:32] % 2**32 for x in ttnn.get_device_tensors(wide.state.controls)]\n    assert len(pages)==8 and all(torch.equal(x,pages[0]) for x in pages)\n    w=pages[0][0]\n    assert w[13]==0 and w[7]==0\n    u=draws(int(w[4]),int(w[5])-1)\n    want=reference(scores,[(wide.k[0],0.9,0.71875,wide.min_p[0])],[u])\n    copies=ttnn.get_device_tensors(tokens)\n    assert len(copies)==8 and all(int(ttnn.to_torch(x).flatten()[0])==int(want[0]) for x in copies)\n    print(f"MINP_FP64 {wide.k[0]} {int(wide.state.short)} {wide.min_p[0]:.5f}",flush=True)\n'
    compile(source,str(path),"exec")
    path.write_text(source)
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


CANDIDATE = True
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


        for k,m in ((32,0.05),(64,1.0),(65,0.05),(0,0.1),(32,0.0)):
            start=server_log.stat().st_size
            await request(client,model,rng,6,dict(top_k=k,top_p=0.9,min_p=m,temperature=0.71875,seed=421))
            with server_log.open("rb") as f:
                f.seek(start)
                lines=f.read().decode(errors="replace")
            checks=re.findall(r"MINP_FP64 (-?[0-9]+) ([01]) ([0-9.]+)",lines)
            assert len(checks)==5, (k,m,checks)
            for actual,short,threshold in checks:
                assert int(actual)==k or (k==0 and int(actual) in (-1,128256)), (k,checks)
                assert int(short)==(0<k<=64) and float(threshold)==m, (k,m,checks)
        print("PASS MINP_FP64 25 draws and all replicas",flush=True)

if __name__=="__main__":
    if sys.argv[1]=="observe":
        observe()
    else:
        asyncio.run(exercise(sys.argv[1],int(sys.argv[2]),sys.argv[3]))
