# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-QSA rung R5 + R0 (ONE chip OR the ttsim simulator; ``bin/sim.sh run b2-qsa -- python run_ksplit_pcc.py ...``): the FAST QSA chain with the K-split
(``ksplit=True``) vs the K = 1 chain (control, built first on the SAME case) vs the oracle (tt/qsa.py), real layer-3 weights, ``--users`` live users on the chip
(lanes 2 / 4 / 8 -> K = 16 / 8 / 8), ``--steps`` consecutive decode steps from position ``--hist`` (positions < 4 * 512 / K have fully masked splits, 12 / 700 / 2100 cover
masked, partly masked and the top-k regime).  Per step: out-proj partial and gated attention PCC (K-split vs oracle, K = 1 vs oracle, K-split vs K = 1), dead rows exactly
zero, no NaN, KV pool row (strip_ones) vs the oracle row, ones columns == 1.  ``--probe`` (R0): after every K = 1 step ``QsaChipStock.probe_margin`` (the merge precondition: row
max logit in [X - 75, X - 10]) and a ``margin`` report over all steps.  One ``SUMMARY`` line per step + one per run (sim=1 when TT_METAL_SIMULATOR is set)."""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import TILE, QsaChipStock, QsaShape, StepInputs  # noqa: E402

SIM = int(bool(os.environ.get("TT_METAL_SIMULATOR")))
FAST = dict(
    fused=True, idx_tail=True, sel_pipe=True, post_tiles=2, seg_mask=True, mt_live=True
)  # qsa_flag.chain_options() with QWEN4_QSA_FAST=1


def summary(**kw):
    print("SUMMARY " + " ".join([f"sim={SIM}"] + [f"{k}={v}" for k, v in kw.items()]), flush=True)


def build(dev, ws, shape, ksplit, k_env):
    if k_env:
        os.environ[ksp.ENV_K] = str(k_env)
    chain = QsaChipStock(
        dev, ws, shape, 0, wdtype="bf8", sdpa_chunk=96, mask_out=False, kv_mode="row", ksplit=bool(ksplit), **FAST
    )
    os.environ.pop(ksp.ENV_K, None)
    chain.tap = ("sparse", "flat")
    return chain


def run_steps(dev, chain, case, orc, ws, shape, a, probe):
    cos, sin = orc.cos, orc.sin
    blocks = qd.pool_blocks(case["raw"], cos, sin, ws.index_k_norm, ws.eps)
    chain.load_history(case["keys"][:, 0:1], case["values"][:, 0:1], blocks)
    inputs = StepInputs(shape, 0, cos, sin)
    g = torch.Generator().manual_seed(100)
    outs, flats, margins = [], [], []
    for t in range(a.steps):
        pos = a.hist + t
        x32 = torch.randn(TILE, ws.dims.hidden_size, generator=g).bfloat16()
        x32[: a.users] = case["hidden"][t]
        chain.set_inputs(inputs.host(pos))
        chain.set_hidden(x32)
        out = ttnn.to_torch(chain.run())
        outs.append(out[0, 0].float())
        flats.append(chain.dbg["flat"][0, 0].float())
        if probe:
            margins.append(chain.probe_margin()[0])
    return outs, flats, margins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=4)
    ap.add_argument("--hist", type=int, default=700)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--cap", type=int, default=8320)
    ap.add_argument("--head", type=int, default=0)
    ap.add_argument("--k", type=int, default=0, help="override the K table (QWEN4_QSA_KSPLIT_K) for the K-split chain")
    ap.add_argument("--probe", action="store_true", help="R0: the margin probe on the K = 1 chain")
    ap.add_argument("--no-split", action="store_true", help="only the K = 1 chain (R0)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(4)
    w, cfg = qd.load_weights(3)
    geom = cfg.per_chip(4).qsa
    ws = w.chip_shard(geom, a.head)
    U = a.users
    case = qd.make_case(w, users=U, hist=a.hist, steps=a.steps, seed=a.seed)
    orc = qd.Oracle(ws, qd.shard_case(case, w, slice(0, U), a.head), U, a.hist, a.steps)
    shape = QsaShape.from_dims(ws.dims, users=U, ctx=a.cap, pad_to=2112)
    o = [
        orc.step(case["hidden"][t]) for t in range(a.steps)
    ]  # oracle: out, pre-out gated attention, selection, new k row, v row
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
    ok = True
    res = {}
    try:
        for name, ksplit in (("k1", 0), ("ks", 1)):
            if ksplit and a.no_split:
                continue
            t0 = time.time()
            chain = build(dev, ws, shape, ksplit, a.k)
            kk = chain.ks.k if chain.ks else 1
            outs, flats, margins = run_steps(dev, chain, case, orc, ws, shape, a, a.probe and not ksplit)
            res[name] = (outs, flats)
            pool = ttnn.to_torch(chain.kv)[0].float()  # [U, ctx, 512 | 544]
            for t in range(a.steps):
                pos = a.hist + t
                live = outs[t][:U]
                dead = torch.cat([outs[t][U:]])
                row = torch.cat([o[t][4][:, 0], o[t][3][:, 0]], -1).float()  # [V | K] of the oracle's new row
                kv_pcc = qd.pcc(ksp.strip_ones(pool)[:, pos], row)
                okk = (
                    qd.pcc(live, o[t][0].float()) > 0.9995
                    and qd.pcc(flats[t][:U], o[t][1].float()) > 0.9995
                    and float(dead.abs().max()) == 0.0
                    and bool(torch.isfinite(outs[t]).all())
                    and kv_pcc > 0.9999
                    and (not ksplit or bool((pool[:, pos, ksp.HD : ksp.K_COL] == 1).all()))
                )
                ok &= bool(okk)
                summary(rung="R5", chain=name, users=U, k=kk, hist=a.hist, step=t, pos=pos, ok=int(okk),
                        pcc_out=round(qd.pcc(live, o[t][0].float()), 6), pcc_attn=round(qd.pcc(flats[t][:U], o[t][1].float()), 6),
                        pcc_kv_row=round(kv_pcc, 6), dead_absmax=float(dead.abs().max()), nan=int(torch.isnan(outs[t]).any()))  # fmt: skip
            if margins:
                rep = ksp.margin_report(torch.stack(margins))
                summary(
                    rung="R0",
                    users=U,
                    hist=a.hist,
                    steps=a.steps,
                    **{
                        k: (int(v) if isinstance(v, bool) else round(v, 3) if isinstance(v, float) else v)
                        for k, v in rep.items()
                    },
                )
            summary(rung="R5", chain=name, users=U, k=kk, hist=a.hist, built_and_ran_s=round(time.time() - t0, 1))
            chain.close()
        if "ks" in res:
            for t in range(a.steps):
                p_o = qd.pcc(res["ks"][0][t][:U], res["k1"][0][t][:U])
                p_a = qd.pcc(res["ks"][1][t][:U], res["k1"][1][t][:U])
                okk = p_o > 0.9998 and p_a > 0.9998
                ok &= bool(okk)
                summary(
                    rung="R5",
                    cmp="ks_vs_k1",
                    users=U,
                    hist=a.hist,
                    step=t,
                    ok=int(okk),
                    pcc_out=round(p_o, 6),
                    pcc_attn=round(p_a, 6),
                )
    finally:
        ttnn.close_mesh_device(dev)
    summary(rung="R5", done=1, ok=int(ok))
    if a.out:
        open(a.out, "a").write(json.dumps(dict(users=U, hist=a.hist, ok=ok)) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
