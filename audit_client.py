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
    controls = dict(temperature=1.0, top_p=1.0)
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
    assert all(0 <= token < 262144 for token in ids)
    return result["id"], ids, controls



async def run(model):
    import hashlib
    secret=secrets.token_bytes(32)
    try:
        receipt.write_text("")
        marker.write_bytes(secret)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=660)) as client:
            for rep in range(4):
                cases["greedy"] = {"temperature":0.0}
                if rep<2:
                    cases["greedy"].update(repetition_penalty=1.0,frequency_penalty=0.0,presence_penalty=0.0)
                offset=receipt.stat().st_size
                results=await asyncio.gather(*(request(client,model,random.Random(421+i),"greedy",64) for i in range(32)))
                with receipt.open() as f:
                    f.seek(offset)
                    batches=[json.loads(line) for line in f]
                receipts=defaultdict(list)
                stats=[entry[1] for entry in batches]
                print("VERIFIED_Q25_INPUT", stats[0][:3],"rows rawChanged adjustedChanged rawMax adjustedMax postMax adjustedFirst", [sum(s[i] for s in stats) for i in range(3,10)], "worstGap",max(s[-1] for s in stats),flush=True)
                assert all(s[0]==(rep>=2) for s in stats), "Unexpected penalty trace"
                batches=[entry[0] for entry in batches]
                for batch in batches:
                    for rid,fingerprint,hit,exact,tie in batch:
                        receipts[rid].append((fingerprint,hit,exact,tie))
                n=good=exact_count=ties=0
                sequences=[]
                for request_id,tokens,_ in results:
                    [rid]=[x for x in receipts if request_id in x]
                    sequences.append(tokens)
                    for i,(token,(fp,hit,exact,tie)) in enumerate(zip(tokens[1:],receipts.pop(rid),strict=True),1):
                        assert digest(secret,rid,i,token)==fp,"HTTP mismatch"
                        n+=1
                        good+=hit
                        exact_count+=exact
                        ties+=tie
                peak=max(map(len,batches))
                print("VERIFIED_Q25",rep,"peak",peak,"total",n,"max",good,"first",exact_count,"ties",ties,"replicas",8,flush=True)
                for size in (1,2,8,64):
                    print("VERIFIED_PREFIX",rep,size,hashlib.sha256(json.dumps([x[:size] for x in sequences]).encode()).hexdigest(),flush=True)
                assert not receipts and peak==32 and n==2016
                ok = good==n if rep==0 else ok and good==n
        assert ok, "Non-maximal greedy draws"
        print("PASS Q25_GREEDY 8064 draws, 8 replicas, HTTP",flush=True)
    finally:
        marker.unlink(missing_ok=True)
        receipt.unlink(missing_ok=True)
asyncio.run(run(sys.argv[1]))
