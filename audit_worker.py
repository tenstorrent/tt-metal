# SPDX-License-Identifier: Apache-2.0
"""Compare the active physical rows and all output replicas before the next replay."""
import json
import struct
from collections import Counter

import torch
import ttnn

from audit_io import digest, marker, receipt
from audit_rows import draws, snapshot
from audit_reference import reference

submitted = None
positions = Counter()
vocab = 262144


def record(runner, model_input, device):
    global submitted
    if marker.is_file():
        assert device, "Unexpected host decode during the Qwen trace audit"
        assert submitted is None, "Device submission did not execute a sampling trace"
        submitted = snapshot(runner.requests, model_input.row_req_ids, model_input.live_rows)


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def check(sampler, logits, tokens, pos):
    global submitted
    if submitted is None:
        return
    secret = marker.read_bytes()
    active = [i for i, row in enumerate(submitted) if row is not None]
    controls = [submitted[i][1:] for i in active]
    assert active and sampler.state._vocab == vocab
    shards = [ttnn.to_torch(x).reshape(32, -1) for x in ttnn.get_device_tensors(logits)]
    scores = torch.cat(shards, dim=-1)[active, :vocab].bfloat16()
    assert len(shards) == 4 and scores.shape == (len(active), vocab)
    pages = [
        ttnn.to_torch(x).reshape(-1, 16).long()[:32] % 2**32
        for x in ttnn.get_device_tensors(sampler.state.controls)
    ]
    assert len(pages) == 4 and all(torch.equal(p, pages[0]) for p in pages)
    words = pages[0]
    assert words[:, 13].sum() == 0
    assert not words[active,7].any()
    counters=ttnn.to_torch(ttnn.get_device_tensors(pos)[0]).reshape(-1).long()
    drawn=[i for i in active if submitted[i][3]!=0 and submitted[i][1]!=1]
    if drawn:
        assert torch.equal(words[drawn,5],counters[drawn]), "Absolute position mismatch"
    uniforms = []
    for i, (k, p, t, minimum) in zip(active, controls, strict=True):
        greedy = t == 0 or k == 1
        limit = 1 if greedy else k if 0 < k < vocab else vocab
        assert words[i, 0] == limit or (limit==vocab and words[i, 0]==0), (i, k, t, sampler.k[i], limit)
        assert f32(sampler.temperature[i]) == f32(0 if greedy else t)
        assert f32(sampler.p[i]) == f32(1 if greedy else p)
        assert minimum == 0
        count = int(words[i, 5]) - int(not greedy)
        assert count >= 0
        uniforms.append(draws(int(words[i, 4]), count))
    want = torch.zeros(32, dtype=torch.long)
    want[active] = reference(scores, controls, uniforms)
    replicas = ttnn.get_device_tensors(tokens)
    assert len(replicas) == 4
    for replica in replicas:
        ids = ttnn.to_torch(replica).flatten().long()
        assert torch.equal(ids[active], want[active]), ("FP64 mismatch at slots", (ids != want).nonzero().flatten().tolist())
    rows = []
    for i in active:
        rid, k, p, t, _ = submitted[i]
        positions[rid] += 1
        rows.append((rid, digest(secret, rid, positions[rid], int(want[i])), k, f32(p), f32(t)))
    with receipt.open("a") as out:
        print(json.dumps((sampler.state.short, rows)), file=out)
    submitted = None
