# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B4-LAYER0: layer 3 (QSA mixer + MoE) on ONE chip, real converter weights, the 4 chip slices one after the other (partials summed on
the host in bf16 = the all-reduce), >= 8 decode steps from position 8192 (two compress-4 block boundaries) with every state carried
(KV pool, compressed index rows, raw-key ring), vs the fp32 oracles on the weights as the device holds them.
Run: chips.sh run b4-layer0 -- python <this> --label layer3_pcc --steps 8   (--chips 0 --moe 0 --steps 1 = the lone smoke)
"""

import argparse
import os

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tests import layer_oracle as lo
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.layer.common import Rec, open_chip, pcc  # isort: skip


ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--hist", type=int, default=8192)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--layer", type=int, default=3)
ap.add_argument(
    "--chips",
    default="0,1,2,3",
    help="QSA chip slices to build (all 4 = the full gate; fewer = smoke, per-chip checks only)",
)
ap.add_argument("--moe", type=int, default=1)
ap.add_argument(
    "--swap", default="", help="mutation sanity, e.g. 0:1,1:0 = chip 0 holds chip 1's QSA files and vice versa"
)
ap.add_argument(
    "--original",
    type=int,
    default=0,
    help="also the original-checkpoint-weights chain (own router): the bfp8/bfp4 format floor",
)
ap.add_argument("--experts-fidelity", default="HiFi4")
args = ap.parse_args()
rec = Rec(args.label)
CH = [int(c) for c in args.chips.split(",")]
SWAP = {int(a): int(b) for a, b in (x.split(":") for x in args.swap.split(","))} if args.swap else {}
ALL4 = CH == [0, 1, 2, 3]
U = 16
ck = Qwen4Checkpoint(SNAPSHOT)
cfg = ck.config
unit = L.Unit(args.layer)
horc_a, horc_m = lo.hc_oracle(ck, args.layer, "attn"), lo.hc_oracle(ck, args.layer, "mlp")
inputs = lo.correlated_inputs(ck, args.steps, args.seed)
# ---- host side first (no device): oracle weights as the device holds them, the planted context from the layer's own step-0 block
w_orig = lo.qsa_original_weights(ck, args.layer)
w_full = lo.qsa_full_weights_from_files(w_orig, unit)
shard_w = [lo.qsa_shard_weights_from_files(w_orig, unit, c) for c in range(4)]
x0, _ = horc_a.read(lo.flat_residual(inputs[0]))
cases = [
    lo.qsa_layer_case(
        w_full, x0[U * p : U * (p + 1)].bfloat16(), hist=args.hist, steps=args.steps, seed=args.seed + 10 * p + 1
    )
    for p in range(2)
]
qorc = lo.QsaShardsOracle(w_full, shard_w, cases, args.hist, args.steps)
orig_full = (
    [qd.Oracle(w_orig, dict(raw=c["raw"], keys=c["keys"], values=c["values"]), U, args.hist, args.steps) for c in cases]
    if args.original
    else []
)
rec(ev="host_ready", chips=CH, swap=SWAP, hist=args.hist)

mesh = open_chip()
rec(ev="open", args=vars(args), visible=os.environ.get("TT_VISIBLE_DEVICES"))
try:
    layout = L.grr.Layout(mesh)
    hc_a, hc_m = L.Hc(mesh, unit, "attn", layout), L.Hc(mesh, unit, "mlp", layout)
    qsa = []
    for c in CH:
        sh = L.QsaShard(mesh, shard_w[SWAP.get(c, c)], unit, c, files_chip=SWAP.get(c))
        sh.chain.tap = ("sparse", "flat")
        p, h = c // 2, c % 2
        blocks = qd.pool_blocks(cases[p]["raw"], qorc.cos, qorc.sin, shard_w[c].index_k_norm, shard_w[c].eps)
        sh.load_history(cases[p]["keys"][:, h : h + 1], cases[p]["values"][:, h : h + 1], blocks)
        qsa.append(sh)
    ttnn.synchronize_device(mesh)
    moe = [L.MoeShard(mesh, unit, cfg, c, experts_fidelity=args.experts_fidelity) for c in range(4)] if args.moe else []
    morc = lo.MoeShardsOracle(ck, args.layer, unit, with_original=bool(args.original)) if args.moe else None
    rec(ev="loaded", qsa_chips=CH, moe=len(moe))
    ok = True
    for step, r4 in enumerate(inputs):
        pos = args.hist + step
        Rd = L.upload_residual(mesh, r4)
        blk, coef = hc_a.read(Rd)
        xa = L.download(blk, (32, 2048))
        for sh in qsa:
            sh.set_pos(pos, qorc.cos, qorc.sin)
        parts_d = []
        for sh in qsa:
            o = sh.mixer(blk)
            parts_d.append(L.download(o, (32, 2048)))
            ttnn.deallocate(o)
        # oracle (state carried), fed the device's own block (the HC read is checked against its own oracle below)
        block_o, st = horc_a.read(lo.flat_residual(r4))
        parts_o, y_full_o, aux = qorc.step(xa)
        per_chip = []
        for i, c in enumerate(CH):
            sh, p, h = qsa[i], c // 2, c % 2
            live = slice(U * p, U * (p + 1))
            dead = torch.cat([parts_d[i][: U * p], parts_d[i][U * (p + 1) :]])
            pre, sel, k_o, v_o = aux[c]
            sp = sh.chain.dbg["sparse"][0, 0].to(torch.int64) & 0xFFFFFFFF
            jac = []
            for u in range(U):
                row = sp[sh.row0 + u]
                m = torch.zeros(sel.shape[1], dtype=torch.bool)
                m[row[row != 0xFFFFFFFF] - u * sh.shape.ctx] = True
                jac.append((m & sel[u]).sum().item() / (m | sel[u]).sum().item())
            kvh = ttnn.to_torch(sh.chain.kv)[0].float()
            d_ = dict(
                chip=c, pair=p, head=h,
                partial=round(pcc(parts_d[i][live], parts_o[c][live]), 6),
                partial_min_user=round(min(pcc(parts_d[i][U * p + u], parts_o[c][U * p + u]) for u in range(U)), 6),
                attn=round(pcc(sh.chain.dbg["flat"][0, 0, sh.row0 : sh.row0 + U].float(), pre.float()), 6),
                dead_absmax=float(dead.abs().max()),
                kv_row=round(pcc(kvh[:, pos], torch.cat([v_o[:, 0], k_o[:, 0]], -1).float()), 6),
                sel_jaccard_min=round(min(jac), 4),
            )  # fmt: skip
            if pos % 4 == 3:
                blk_i = pos // 4
                ob = qd.pool_blocks(
                    qorc.shards[c].state.raw_index_keys[:, : (blk_i + 1) * 4],
                    qorc.cos,
                    qorc.sin,
                    shard_w[c].index_k_norm,
                    shard_w[c].eps,
                )[:, blk_i]
                d_["idx_block"] = round(pcc(ttnn.to_torch(sh.chain.idx)[:, 0, blk_i].float(), ob.float()), 6)
            per_chip.append(d_)
        row = dict(
            ev="pcc",
            step=step,
            pos=pos,
            boundary=bool(pos % 4 == 3),
            hc_attn_block=pcc(xa, block_o),
            qsa_chips=per_chip,
            finite=bool(all(torch.isfinite(p_).all() for p_ in parts_d)),
        )
        ok &= (
            row["finite"]
            and min(d_["partial"] for d_ in per_chip) >= 0.999
            and min(d_["kv_row"] for d_ in per_chip) >= 0.9999
        )
        ok &= all(d_.get("idx_block", 1.0) >= 0.9999 for d_ in per_chip)
        if ALL4:
            ya = torch.stack(parts_d).sum(0).bfloat16()
            R1d = hc_a.write(L.upload_block(mesh, ya), Rd, coef, memory_config=L.DRAM)
            R1_t = L.download(R1d, (4, 32, 2048))
            R1_o = lo.unflat_residual(horc_a.write(sum(parts_o), st))
            row.update(
                qsa_y=pcc(ya.float(), sum(parts_o)), qsa_y_vs_full_oracle=pcc(ya.float(), y_full_o), R1=pcc(R1_t, R1_o)
            )
            if orig_full:  # original checkpoint weights (bf16), full 16-head layer, own router below
                y_orig = torch.cat(
                    [orig_full[p_].step(xa[U * p_ : U * (p_ + 1)].bfloat16())[0].float() for p_ in range(2)]
                )
                R1_orig = lo.unflat_residual(horc_a.write(y_orig, st))
                row.update(qsa_y_vs_original=pcc(ya.float(), y_orig), R1_vs_original=pcc(R1_t, R1_orig))
            ok &= row["qsa_y"] >= 0.999 and row["R1"] >= 0.999 and row["qsa_y_vs_full_oracle"] >= 0.999
            if moe:
                xm, coef_m = hc_m.read(R1d)
                xm_t = L.download(xm, (32, 2048))
                pm, routings = [], []
                for sh in moe:
                    out = sh.partial(xm, keep_routing=True)
                    pm.append(L.download(out, (32, 2048)))
                    routings.append(sh.blk.last_routing)
                    ttnn.deallocate(out)
                ym = torch.stack(pm).sum(0).bfloat16()
                R2d = hc_m.write(L.upload_block(mesh, ym), R1d, coef_m, memory_config=L.DRAM)
                R2_t = L.download(R2d, (4, 32, 2048))
                xm_o_same, st_m = horc_m.read(lo.flat_residual(R1_t))
                pm_o = morc.partials(xm_t, routings[0])
                R2_same = lo.unflat_residual(horc_m.write(sum(pm_o), st_m))
                xm_o, st_m2 = horc_m.read(lo.flat_residual(R1_o))
                R2_o = lo.unflat_residual(horc_m.write(sum(morc.partials(xm_o, routings[0])), st_m2))
                row.update(
                    moe_x=pcc(xm_t, xm_o_same), moe_partial=[round(pcc(a, b), 6) for a, b in zip(pm, pm_o)],
                    moe_y=pcc(ym.float(), sum(pm_o)), R2_same_input=pcc(R2_t, R2_same), R2_independent=pcc(R2_t, R2_o),
                    finite_R2=bool(torch.isfinite(R2_t).all()),
                )  # fmt: skip
                if orig_full:
                    xo_orig, st_o = horc_m.read(lo.flat_residual(R1_orig))
                    of2, _ = morc.original_forward(xo_orig)
                    row["R2_vs_original_chain"] = pcc(R2_t, lo.unflat_residual(horc_m.write(of2, st_o)))
                ok &= (
                    min(row["moe_partial"]) >= 0.999
                    and row["R2_same_input"] >= 0.999
                    and row["R2_independent"] >= 0.999
                )
                for t in (xm, R2d):
                    ttnn.deallocate(t)
            ttnn.deallocate(R1d)
        rec(**row)
        for t in (Rd, blk):
            ttnn.deallocate(t)
    if SWAP:
        rec(ev="mutation", swap=SWAP, detected=bool(not ok), note="gate expected to FAIL with swapped chip slices")
    else:
        rec(ev="pcc_summary", passed=bool(ok), steps=args.steps, chips=CH)
finally:
    ttnn.close_mesh_device(mesh)
    rec(ev="closed")
