# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA P0 correctness (ONE chip via chips.sh): the stock-op QSA body (ttnn/qsa_stock.py) vs the oracle (tt/qsa.py), chip (pair p, kv head h)
for every h of pair p, `steps` consecutive decode steps with the caches carried (steps cross two compress-4 block boundaries), varying hidden.
Checks per step: out-proj partial (live rows) and gated attention before the out-proj PCC; dead rows exactly zero; the KV row and (at a block
boundary) the compressed index row written; the selected-token set; after both heads: sum of the two partials vs the full-weight oracle."""
import argparse
import json
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import TILE, QsaChipStock, QsaShape, StepInputs

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--pair", type=int, default=0)
ap.add_argument("--heads", default="0,1")
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--hist", type=int, default=8192)
ap.add_argument("--wdtype", default="bf8")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--cap", type=int, default=8320)
ap.add_argument("--chunk", type=int, default=32)
ap.add_argument("--pad", type=int, default=0)
ap.add_argument("--full", type=int, default=1)
ap.add_argument("--fused", type=int, default=0)
ap.add_argument(
    "--nomask", type=int, default=1
)  # dead lanes attend to a zero KV row: the out-proj rows are exactly 0 without the row-mask multiply
ap.add_argument("--kv", default="row")
ap.add_argument(
    "--idxtail", type=int, default=0
)  # fused index_tail program (qsa_q4.index_tail4) instead of split/index_q/ring/pool
ap.add_argument("--fid", default="HiFi4")  # sparse_sdpa math fidelity
ap.add_argument("--x", default="")  # extra QsaChipStock switches, "sel_pipe=1,post_tiles=2" (ints)
a = ap.parse_args()
xo = {k: int(v) for k, v in (kv.split("=") for kv in a.x.split(",") if kv)}
torch.set_num_threads(8)
w, cfg = qd.load_weights(3)
geom = cfg.per_chip(4).qsa
U, p = geom.q_heads_per_chip and 16, a.pair
row0 = 16 * p
case = qd.make_case(w, users=U, hist=a.hist, steps=a.steps, seed=a.seed + 10 * p)
g = torch.Generator().manual_seed(100 + p)
dev = open_dev()
rec = lambda d: (print(json.dumps(d), flush=True), open(a.out, "a").write(json.dumps(d) + "\n"))
partial_sum = {}  # step -> sum over heads of the live rows

for h in [int(x) for x in a.heads.split(",")]:
    chip = p * geom.kv_tp + h
    ws = w.chip_shard(geom, chip)
    shape = QsaShape.from_dims(ws.dims, users=U, ctx=a.cap, pad_to=a.pad)
    orc = qd.Oracle(ws, qd.shard_case(case, w, slice(0, U), h), U, a.hist, a.steps)
    cos, sin = orc.cos, orc.sin
    t0 = time.time()
    chain = QsaChipStock(
        dev,
        ws,
        shape,
        row0,
        wdtype=a.wdtype,
        sdpa_chunk=a.chunk,
        fid_sdpa=a.fid,
        fused=bool(a.fused),
        mask_out=not a.nomask,
        kv_mode=a.kv,
        idx_tail=bool(a.idxtail),
        **xo,
    )
    chain.tap = ("sparse", "flat")
    blocks = qd.pool_blocks(case["raw"], cos, sin, ws.index_k_norm, ws.eps)
    chain.load_history(case["keys"][:, h : h + 1], case["values"][:, h : h + 1], blocks)
    ttnn.synchronize_device(dev)
    rec(dict(event="init", pair=p, head=h, chip=chip, row0=row0, wdtype=a.wdtype, s=round(time.time() - t0, 1)))
    inputs = StepInputs(shape, row0, cos, sin)
    for t in range(a.steps):
        pos = a.hist + t
        hid = case["hidden"][t]
        x32 = torch.randn(TILE, ws.dims.hidden_size, generator=g).bfloat16()
        x32[row0 : row0 + U] = hid
        chain.set_inputs(inputs.host(pos))
        chain.set_hidden(x32)
        t1 = time.time()
        try:
            out = ttnn.to_torch(chain.run())
            ttnn.synchronize_device(dev)
        except Exception as e:  # noqa
            rec(dict(event="error", pair=p, head=h, step=t, error=str(e).splitlines()[0][:400]))
            raise
        dt = time.time() - t1
        o_out, o_pre, o_sel, o_k, o_v = orc.step(hid)
        live = out[0, 0, row0 : row0 + U].float()
        dead = torch.cat([out[0, 0, :row0], out[0, 0, row0 + U :]]).float()
        flat = chain.dbg["flat"][0, 0, row0 : row0 + U].float()
        res = dict(
            event="step",
            pair=p,
            head=h,
            step=t,
            pos=pos,
            eager_s=round(dt, 2),
            pcc_out=round(qd.pcc(live, o_out.float()), 6),
            pcc_attn=round(qd.pcc(flat, o_pre.float()), 6),
            dead_absmax=float(dead.abs().max()) if dead.numel() else 0.0,
            nan=bool(torch.isnan(out).any()),
        )
        res["pcc_out_min_user"] = round(min(qd.pcc(live[u], o_out[u].float()) for u in range(U)), 6)
        # selected-token sets
        sp = chain.dbg["sparse"][0, 0].to(torch.int64) & 0xFFFFFFFF
        jac = []
        for u in range(U):
            row = sp[row0 + u]
            toks = row[row != 0xFFFFFFFF] - u * a.cap
            m = torch.zeros(o_sel.shape[1], dtype=torch.bool)
            m[toks] = True
            inter, uni = (m & o_sel[u]).sum().item(), (m | o_sel[u]).sum().item()
            jac.append(inter / uni)
        res["sel_jaccard_min"] = round(min(jac), 5)
        res["n_selected"] = int(o_sel[0].sum())
        # KV row + compressed block written
        kvh = ttnn.to_torch(chain.kv)[0].float()  # [U,C,512]
        res["pcc_kv_row"] = round(qd.pcc(kvh[:, pos], torch.cat([o_v[:, 0], o_k[:, 0]], -1).float()), 6)
        if pos % 4 == 3:
            blk = pos // 4
            ob = qd.pool_blocks(orc.state.raw_index_keys[:, : (blk + 1) * 4], cos, sin, ws.index_k_norm, ws.eps)[:, blk]
            ic = ttnn.to_torch(chain.idx)[:, 0, blk].float()
            res["pcc_idx_block"] = round(qd.pcc(ic, ob.float()), 6)
        rec(res)
        partial_sum.setdefault((p, t), []).append(live.clone())
    chain.close()
    ttnn.synchronize_device(dev)

if a.full and len(a.heads.split(",")) == 2:
    full_orc = qd.Oracle(w, dict(raw=case["raw"], keys=case["keys"], values=case["values"]), U, a.hist, a.steps)
    for t in range(min(a.steps, 3)):
        o_out = full_orc.step(case["hidden"][t])[0]
        rec(
            dict(
                event="pair_sum",
                pair=p,
                step=t,
                pcc_sum_vs_full=round(qd.pcc(sum(partial_sum[(p, t)]), o_out.float()), 6),
            )
        )
ttnn.close_mesh_device(dev)
