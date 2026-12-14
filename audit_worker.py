# SPDX-License-Identifier: Apache-2.0
"""Compare the active physical rows and all output replicas before the next replay."""
import json
import struct
from collections import Counter

import torch
import ttnn

from audit_io import digest, marker, receipt
from audit_rows import draws, snapshot


submitted = None
positions = Counter()
vocab = 151936


def record(runner, model_input, device):
    global submitted
    if marker.is_file():
        assert device, "Unexpected host decode during the Qwen trace audit"
        assert submitted is None, "Device submission did not execute a sampling trace"
        submitted = snapshot(runner.requests, model_input.row_req_ids, model_input.live_rows)


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]



previous = None
def gathered(x):
    shards=[ttnn.to_torch(a).reshape(32,-1).clone() for a in ttnn.get_device_tensors(x)]
    assert len(shards)==8
    return torch.cat(shards,dim=-1).bfloat16()
def before(sampler,logits):
    global previous
    if submitted is None:
        return
    x=gathered(logits)
    if logits.dtype!=ttnn.bfloat16:
        converted=ttnn.typecast(logits,ttnn.bfloat16,memory_config=ttnn.DRAM_MEMORY_CONFIG)
        y=gathered(converted)
        ttnn.deallocate(converted)
    else:
        y=x
    previous=x,y
def check(sampler,logits,tokens):
    global submitted,previous
    if submitted is None:
        return
    secret=marker.read_bytes()
    active = [i for i, row in enumerate(submitted) if row is not None]
    assert all(submitted[i][3]==0 for i in active)
    x,y=previous
    previous=None
    z=gathered(logits)
    scores=y[active,:sampler.vocab_size]
    wide=getattr(sampler,"full_vocab",None)
    if wide is not None:
        words=ttnn.to_torch(ttnn.get_device_tensors(wide.state.controls)[0]).reshape(-1,16).long()[:32]
        assert (words[active,7]==0).all() and (words[active,13]==0).all()
        assert (words[active,0]==1).all(), "Non-greedy controls"
    assert scores.shape==(len(active),sampler.vocab_size)
    best,want=scores.max(-1)
    assert torch.isfinite(best).all()
    replicas=ttnn.get_device_tensors(tokens)
    assert len(replicas)==8
    ids=ttnn.to_torch(replicas[0]).flatten().long()[active]
    assert all(torch.equal(ttnn.to_torch(x).flatten().long()[active],ids) for x in replicas[1:]),"Replica mismatch"
    exact=(ids==want)
    hits=(best==scores.gather(1,ids[:,None])[:,0])
    raw=x[active,:sampler.vocab_size]
    post=z[active,:sampler.vocab_size]
    def maxima(a):
        return int((a.max(-1).values==a.gather(1,ids[:,None])[:,0]).sum())
    info=[str(logits.dtype),int(sampler.vocab_size),int(x.shape[-1]),len(active),int((x!=z).sum()),int((x!=y).sum()),maxima(raw),maxima(scores),maxima(post),int(exact.sum()),float((best-scores.gather(1,ids[:,None])[:,0]).max())]
    rows=[]
    for j,i in enumerate(active):
        rid=submitted[i][0]
        positions[rid]+=1
        rows.append((rid,digest(secret,rid,positions[rid],int(ids[j])),int(hits[j]),int(exact[j]),int((scores[j]==best[j]).sum()>1)))
    with receipt.open("a") as out:
        print(json.dumps([rows,info]),file=out)
    submitted=None
