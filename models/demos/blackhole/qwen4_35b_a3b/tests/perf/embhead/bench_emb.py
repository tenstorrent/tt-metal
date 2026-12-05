# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-EMBHEAD part A bench (ONE chip, via chips.sh): token embedding on the replicated real table.
Exactness (bit-exact vs the checkpoint rows, varying ids, >= 5 calls incl. trace replays with overwritten ids) + trace-replay us
per variant: ids4 single lookup, ids+repeat, from the resolve token row (typecast/to_layout/reshape/repeat|concat)."""

import argparse
import json
import os
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, trace_time
from models.demos.blackhole.qwen4_35b_a3b.ttnn import embedding_head as eh
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--secs", type=float, default=1.5)
a = ap.parse_args()
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


ck = Qwen4Checkpoint(SNAPSHOT)
t0 = time.time()
table = eh.embedding_table(ck)
rec(ev="table_loaded", s=round(time.time() - t0, 1), shape=list(table.shape), dtype=str(table.dtype))
dev = open_dev()
rec(ev="open", visible=os.environ.get("TT_VISIBLE_DEVICES"))
t0 = time.time()
emb = eh.TokenEmbedding(dev, table)
rec(ev="table_uploaded", s=round(time.time() - t0, 1), bytes=table.numel() * 2)
g = torch.Generator().manual_seed(7)


def check(name, fn, make_in, steps=6):
    """fn(input device tensor) -> R [1,4,32,2048] or [1,1,32,2048]; make_in(ids) -> input tensor on device."""
    ok = True
    for s in range(steps):
        ids = torch.randint(0, eh.VOCAB, (32,), generator=g)
        if s == 0:
            ids[:4] = torch.tensor([0, eh.VOCAB - 1, 1, eh.VOCAB // 2])  # table edges
        x = make_in(ids)
        out = ttnn.to_torch(fn(x))
        ref = table[ids]
        got = out.reshape(-1, 32, eh.HIDDEN)
        ok &= all(torch.equal(got[b], ref) for b in range(got.shape[0]))
    rec(ev="exact", variant=name, steps=steps, bit_exact=bool(ok), out_shape=list(out.shape))
    return ok


dram = ttnn.DRAM_MEMORY_CONFIG
up = lambda t, layout, dt: ttnn.from_torch(t, dtype=dt, layout=layout, device=dev, memory_config=dram)
mk4 = lambda ids: up(ids.to(torch.int32).reshape(1, 32).expand(4, 32).contiguous(), ttnn.ROW_MAJOR_LAYOUT, ttnn.uint32)
mk1 = lambda ids: up(ids.to(torch.int32).reshape(1, 1, 32), ttnn.ROW_MAJOR_LAYOUT, ttnn.uint32)


def mk_row(ids):
    row = torch.zeros(1, 1, 1, 32)
    row[..., :32] = ids.float()
    return up(row, ttnn.TILE_LAYOUT, ttnn.float32)


check("residual_ids4", emb.residual, mk4)
check("residual_repeat", emb.residual_repeat, mk1)
check("lookup", emb.lookup, mk1)
check("from_token_row_repeat", lambda r: emb.from_token_row(r, "repeat"), mk_row)
check("from_token_row_concat", lambda r: emb.from_token_row(r, "concat"), mk_row)

ids4 = mk4(torch.randint(0, eh.VOCAB, (32,), generator=g))
ids1 = mk1(torch.randint(0, eh.VOCAB, (32,), generator=g))
row = mk_row(torch.randint(0, eh.VOCAB, (32,), generator=g))
for name, fn in {
    "residual_ids4": lambda: emb.residual(ids4),
    "residual_repeat": lambda: emb.residual_repeat(ids1),
    "lookup": lambda: emb.lookup(ids1),
    "tokens_from_row_repeat": lambda: eh.tokens_from_row(row, streams=4, variant="repeat"),
    "tokens_from_row_concat": lambda: eh.tokens_from_row(row, streams=4, variant="concat"),
    "tokens_from_row_1": lambda: eh.tokens_from_row(row, streams=1),
    "from_token_row_repeat": lambda: emb.from_token_row(row, "repeat"),
    "from_token_row_concat": lambda: emb.from_token_row(row, "concat"),
}.items():
    try:
        t = trace_time(dev, fn, reps=10, secs=a.secs)
        rec(ev="time", variant=name, **t)
    except Exception as e:
        rec(ev="time", variant=name, error=str(e)[:300])

# host feed: 4x32 uint32 ids into the persistent device buffer (outside the trace)
buf = emb.alloc_ids(4)
lat = []
for i in range(200):
    h = emb.host_ids(torch.randint(0, eh.VOCAB, (32,), generator=g), 4)
    t0 = time.perf_counter()
    ttnn.copy_host_to_device_tensor(h, buf)
    ttnn.synchronize_device(dev)
    lat.append((time.perf_counter() - t0) * 1e6)
lat.sort()
rec(ev="h2d_ids", median_us=round(lat[100], 1), min_us=round(lat[0], 1), n=200)
# trace replay with the ids buffer overwritten between replays (address-stable input), PCC-free: exactness
tid = ttnn.begin_trace_capture(dev, cq_id=0)
outr = emb.residual(buf)
ttnn.end_trace_capture(dev, tid, cq_id=0)
ok = True
for i in range(6):
    ids = torch.randint(0, eh.VOCAB, (32,), generator=g)
    ttnn.copy_host_to_device_tensor(emb.host_ids(ids, 4), buf)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    got = ttnn.to_torch(outr).reshape(4, 32, eh.HIDDEN)
    ok &= all(torch.equal(got[b], table[ids]) for b in range(4))
rec(ev="exact_trace_replay", steps=6, bit_exact=bool(ok))
ttnn.release_trace(dev, tid)
ttnn.close_mesh_device(dev)
rec(ev="done")
