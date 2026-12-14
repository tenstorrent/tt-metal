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


def check(sampler, logits, tokens):
    global submitted
    if submitted is None:
        return
    secret = marker.read_bytes()
    active = [i for i, row in enumerate(submitted) if row is not None]

    assert all(submitted[i][3]==0 for i in active)
    shards=[ttnn.to_torch(x).reshape(32,-1) for x in ttnn.get_device_tensors(logits)]
    assert len(shards)==8
    scores=torch.cat(shards,dim=-1)[active,:sampler.vocab_size].bfloat16()
    assert scores.shape==(len(active),sampler.vocab_size)
    best,want=scores.max(-1)
    assert torch.isfinite(best).all()
    replicas=ttnn.get_device_tensors(tokens)
    assert len(replicas)==8
    ids=ttnn.to_torch(replicas[0]).flatten().long()[active]
    assert all(torch.equal(ttnn.to_torch(x).flatten().long()[active],ids) for x in replicas[1:]),"Replica mismatch"
    exact=(ids==want)
    hits=(best==scores.gather(1,ids[:,None])[:,0])
    rows=[]
    for j,i in enumerate(active):
        rid=submitted[i][0]
        positions[rid]+=1
        rows.append((rid,digest(secret,rid,positions[rid],int(ids[j])),int(hits[j]),int(exact[j]),int((scores[j]==best[j]).sum()>1)))
    with receipt.open("a") as out:
        print(json.dumps(rows),file=out)
    submitted=None
