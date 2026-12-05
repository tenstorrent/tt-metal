# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA C2 lone smoke (ONE chip via chips.sh): QsaPrefill (ttnn/qsa_prefill.py) vs the CPU oracle (tt/qsa.py Qsa.forward with S = T, chunk by chunk with the state carried)
for ONE user slot of a fresh pool: layer output, K / V rows, complete compressed index blocks, the raw-key ring, and that the other slots stay zero.
  python smoke_prefill.py --out r.jsonl --chunks 64          # chunk 0 only
  python smoke_prefill.py --out r.jsonl --chunks 40,24       # chunk 1 starts at position 40 (a multiple of 4, not of 32)"""
import argparse
import json
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import Qsa
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import QsaPrefill
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import QsaChipStock, QsaShape

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--chunks", default="64")
ap.add_argument("--user", type=int, default=5)
ap.add_argument("--pair", type=int, default=0)
ap.add_argument("--head", type=int, default=0)
ap.add_argument("--cap", type=int, default=2304)
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--write", default="slice_write")
a = ap.parse_args()
torch.set_num_threads(8)
chunks = [int(c) for c in a.chunks.split(",")]
total = sum(chunks)
rec = lambda d: (print(json.dumps(d), flush=True), open(a.out, "a").write(json.dumps(d) + "\n"))

w, cfg = qd.load_weights(3)
geom = cfg.per_chip(4).qsa
U, p, h = 16, a.pair, a.head
chip = p * geom.kv_tp + h
ws = w.chip_shard(geom, chip)
shape = QsaShape.from_dims(ws.dims, users=U, ctx=a.cap)
cos, sin = qd.rope_table_cfg(ws.dims, a.cap + 8)
g = torch.Generator().manual_seed(a.seed)
x = torch.randn(1, ws.dims.hidden_size, generator=g)
xs = [x]
for _ in range(total - 1):  # AR(1) stream, unit variance
    xs.append(0.9 * xs[-1] + (1 - 0.81) ** 0.5 * torch.randn(1, ws.dims.hidden_size, generator=g))
x_all = torch.cat(xs).bfloat16()  # [total, H]

dev = open_dev()
chain = QsaChipStock(dev, ws, shape, 16 * p)
pre = QsaPrefill(dev, chain, ws, cos, sin, write=a.write)
rec(dict(event="init", chunks=chunks, user=a.user, cap=a.cap, chip=chip))
orc = Qsa(ws)
state = None
p0 = 0
outs = []
for ci, t in enumerate(chunks):
    xc = x_all[p0 : p0 + t]
    t0 = time.time()
    xd = pre.upload(xc, p0)
    try:
        od = pre.forward(xd, a.user, p0, t)
        out = ttnn.to_torch(od)[0, 0, :t].float()
        ttnn.synchronize_device(dev)
    except Exception as e:  # noqa
        rec(dict(event="error", chunk=ci, p0=p0, t=t, error=str(e).splitlines()[0][:600]))
        raise
    dt = time.time() - t0
    k = p0 + t
    cs, sn = cos[:k].unsqueeze(0), sin[:k].unsqueeze(0)
    mask = torch.arange(k).reshape(1, -1) <= (torch.arange(p0, k).reshape(-1, 1))
    o, state, _ = orc.forward(xc.reshape(1, t, -1), (cs, sn), mask.reshape(1, 1, t, k), state)
    rec(
        dict(event="chunk_out", chunk=ci, p0=p0, t=t, eager_s=round(dt, 2), pcc_out=round(qd.pcc(out, o[0].float()), 6))
    )
    outs.append((out, o[0].float()))
    p0 += t
# ---- state
kv = ttnn.to_torch(chain.kv)[0].float()  # [U,C,512]
want_k, want_v = state.keys[0, 0].float(), state.values[0, 0].float()
hd = ws.dims.head_dim
rec(
    dict(
        event="state",
        pcc_v=round(qd.pcc(kv[a.user, :total, :hd], want_v), 6),
        pcc_k=round(qd.pcc(kv[a.user, :total, hd:], want_k), 6),
        absmax_k=float((kv[a.user, :total, hd:] - want_k).abs().max()),
        tail_zero=float(kv[a.user, total:].abs().max()),
    )
)
nb = total // 4
ob = qd.pool_blocks(state.raw_index_keys[:, : nb * 4], cos, sin, ws.index_k_norm, ws.eps)[0]
ic = ttnn.to_torch(chain.idx)[a.user, 0, :nb].float()
rec(dict(event="idx", blocks=nb, pcc=round(qd.pcc(ic, ob.float()), 6), absmax=float((ic - ob.float()).abs().max())))
ring = ttnn.to_torch(chain.ring)[0, a.user].float()  # [32,128]
raw = state.raw_index_keys[0].float()
want = torch.zeros(32, 128)
for pos in range(total):
    want[pos % 4] = raw[pos]
rec(
    dict(
        event="ring",
        pcc=round(qd.pcc(ring[:4], want[:4]), 6),
        absmax=float((ring[:4] - want[:4]).abs().max()),
        rest=float(ring[4:].abs().max()),
    )
)
other = [u for u in range(U) if u != a.user]
rec(
    dict(
        event="other_slots",
        kv=float(kv[other].abs().max()),
        idx=float(ttnn.to_torch(chain.idx)[other].float().abs().max()),
        ring=float(ttnn.to_torch(chain.ring)[0, other].float().abs().max()),
    )
)
pre.close()
chain.close()
ttnn.close_mesh_device(dev)
