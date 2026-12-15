import asyncio, json, os, sys
from pathlib import Path
import aiohttp

marker=Path("/tmp/.vl3repeat")
async def request(client, model, number, neutral):
    body=dict(model=model, prompt=f"Text {number}:", temperature=1.0,top_p=1.0, top_k=50, max_tokens=10, seed=number*1000 if number else 123, return_token_ids=True, frequency_penalty=0.0,presence_penalty=0.0)
    if neutral:
        body["repetition_penalty"]=1.0
    async with client.post("http://localhost:8000/v1/completions",json=body) as r:
        r.raise_for_status()
        return (await r.json())["choices"][0]["token_ids"]

async def go():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=280)) as c:
        for phase in ("repeat","trace","neutral","serial"):
            if phase!="repeat":
                marker.write_text(phase)
            baseline=None
            for i in range(8):
                mode=i%4
                order=list(range(32))
                if phase=="serial":
                    order=[0]
                elif mode==2:
                    order.reverse()
                elif mode==3:
                    order=order[16:]+order[:16]
                seqs=await asyncio.gather(*(request(c,sys.argv[1],j,phase=="neutral") for j in order))
                seqs=[x for _,x in sorted(zip(order,seqs))]
                if baseline is None:baseline=seqs
                diff=sum(a!=b for a,b in zip(baseline,seqs))
                divergence=next((k for k in range(min(len(baseline[0]),len(seqs[0]))) if seqs[0][k]!=baseline[0][k]),-1 if seqs[0]==baseline[0] else min(len(seqs[0]),len(baseline[0])))
                print("SEED_REPORT",phase,i,"reordered",int(mode>1),"batch",len(seqs),"different",diff,"seed123_first_diff",divergence,flush=True)
            marker.unlink(missing_ok=True)
try:
    asyncio.run(go())
finally:
    marker.unlink(missing_ok=True)

