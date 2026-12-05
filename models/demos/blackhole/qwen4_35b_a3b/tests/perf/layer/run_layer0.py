# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B4-LAYER0: layer 0 (GDN mixer + MoE) end to end on ONE chip, real converter weights, the 4 TP4/EP4 shards one after the other
(partials summed on the host in bf16 = the all-reduce), >= 8 decode steps with every state carried, vs the fp32 oracles.
Run: chips.sh run b4-layer0 -- python <this> --label layer0_pcc --steps 8"""

import argparse
import os

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tests import layer_oracle as lo
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.layer.common import Rec, open_chip, pcc  # isort: skip


ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--inputs", choices=("emb", "synthetic"), default="emb")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--layer", type=int, default=0)
ap.add_argument("--shards", type=int, default=4)
ap.add_argument("--direct", type=int, default=1, help="proj/out/hc direct (the lean GDN chain)")
ap.add_argument("--original", type=int, default=1, help="also the original-weights, own-router full-layer oracle")
ap.add_argument("--mutate", type=int, default=0)
ap.add_argument(
    "--mutate-only",
    type=int,
    default=0,
    help="skip the PCC steps (shards are NOT pre-built: L1 holds one shard at a time)",
)
ap.add_argument("--experts-fidelity", default="HiFi4")
args = ap.parse_args()
rec = Rec(args.label)
mesh = open_chip()
rec(ev="open", args=vars(args), visible=os.environ.get("TT_VISIBLE_DEVICES"))
d = bool(args.direct)
ck = Qwen4Checkpoint(SNAPSHOT)
cfg = ck.config
unit = L.Unit(args.layer)
NS = args.shards


def top8_agree(dev_idx, x, router_w):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb

    lg, _, ridx = mb.oracle_routing(x, router_w, cfg.top_k, True)
    return mb.match_top8(dev_idx, lg, ridx)  # (exact, tie, real) tokens of 32


try:
    layout = L.grr.Layout(mesh)
    hc_a, hc_m = L.Hc(mesh, unit, "attn", layout), L.Hc(mesh, unit, "mlp", layout)
    gdn, moe = [], []
    if not args.mutate_only:
        gdn = [L.GdnShard(mesh, unit, c, proj_direct=d, out_direct=d) for c in range(NS)]
        moe = [L.MoeShard(mesh, unit, cfg, c, experts_fidelity=args.experts_fidelity) for c in range(NS)]
        rec(ev="loaded", experts_ring=moe[0].se.ring, geos=[(m.geo.local_lo, m.geo.local_experts) for m in moe])
    gorc = lo.GdnShardsOracle(ck, unit, args.layer)
    horc_a, horc_m = lo.hc_oracle(ck, args.layer, "attn"), lo.hc_oracle(ck, args.layer, "mlp")
    morc = lo.MoeShardsOracle(ck, args.layer, unit, with_original=bool(args.original))
    inputs = (
        lo.embedding_inputs(ck, args.steps, args.seed)
        if args.inputs == "emb"
        else lo.synthetic_inputs(args.steps, args.seed)
    )
    block_mc = None  # (the sharded block is only used by the PCC loop below: set per shard list)
    if gdn and d:
        block_mc = gdn[0].act_mc
    ok = True
    R1_o_prev = None
    for step, r4 in enumerate([] if args.mutate_only else inputs):
        # ---------------- device GDN sub-block
        Rd = L.upload_residual(mesh, r4)
        blk, coef = hc_a.read(Rd, block_memory=block_mc)
        parts = [L.download(sh.mixer(blk, step % 4, block_is_act=d), (32, 2048)) for sh in gdn]
        ya = torch.stack(parts).sum(0).bfloat16()
        R1d = hc_a.write(L.upload_block(mesh, ya), Rd, coef, memory_config=L.DRAM)
        R1_t = L.download(R1d, (4, 32, 2048))
        # oracle GDN sub-block (carried states)
        block_o, st = horc_a.read(lo.flat_residual(r4))
        pa_o, full_o = gorc.step(block_o)
        R1_o = lo.unflat_residual(horc_a.write(sum(pa_o[:NS]), st))
        R1_orig = lo.unflat_residual(horc_a.write(full_o, st)) if NS == 4 else None
        # ---------------- device MoE sub-block (input = the device residual R1d)
        xm, coef_m = hc_m.read(R1d)
        xm_t = L.download(xm, (32, 2048))
        pm, routings = [], []
        for sh in moe:
            out = sh.partial(xm, keep_routing=True)
            pm.append(L.download(out, (32, 2048)))
            routings.append(sh.blk.last_routing)
            ttnn.deallocate(out)
        same_routing = all(torch.equal(routings[0][0].sort(-1)[0], r[0].sort(-1)[0]) for r in routings[1:])
        ym = torch.stack(pm).sum(0).bfloat16()
        R2d = hc_m.write(L.upload_block(mesh, ym), R1d, coef_m, memory_config=L.DRAM)
        R2_t = L.download(R2d, (4, 32, 2048))
        active = [
            int(
                torch.unique(
                    routings[0][0][
                        (routings[0][0] >= m.geo.local_lo) & (routings[0][0] < m.geo.local_lo + m.geo.local_experts)
                    ]
                ).numel()
            )
            for m in moe
        ]
        # oracle MoE: (same input) on the device residual R1d, device routing, device-view weights
        xm_o_same, st_m = horc_m.read(lo.flat_residual(R1_t))
        pm_o = morc.partials(xm_t, routings[0])  # x = the device's own block (isolates the sub-block arithmetic)
        ym_o = sum(pm_o[:NS])
        R2_same = lo.unflat_residual(horc_m.write(ym_o, st_m))
        # oracle MoE chain independent: R1_o -> read -> MoE (device routing) -> write
        xm_o, st_m2 = horc_m.read(lo.flat_residual(R1_o))
        R2_o = lo.unflat_residual(horc_m.write(sum(morc.partials(xm_o, routings[0])[:NS]), st_m2))
        t8 = top8_agree(routings[0][0], xm_t, morc.bw.router)
        row = dict(
            ev="pcc", step=step, inputs=args.inputs,
            gdn_block=pcc(L.download(blk, (32, 2048)), block_o) if not d else None,
            gdn_partial=[round(pcc(p, q), 6) for p, q in zip(parts, pa_o)],
            gdn_y=pcc(ya.float(), sum(pa_o[:NS])), R1=pcc(R1_t, R1_o), R1_vs_original=pcc(R1_t, R1_orig) if R1_orig is not None else None,
            gdn_state=[round(pcc(L.download(sh.state, (32, 8, 128, 128)), gorc.state_slice(c)), 6) for c, sh in enumerate(gdn)],
            moe_x=pcc(xm_t, xm_o_same), moe_x_indep=pcc(xm_t, xm_o),
            moe_partial=[round(pcc(p, q), 6) for p, q in zip(pm, pm_o)],
            moe_y=pcc(ym.float(), ym_o), R2_same_input=pcc(R2_t, R2_same), R2_independent=pcc(R2_t, R2_o),
            routers_agree=bool(same_routing), top8_exact_tie_real=list(t8), active_per_chip=active,
            finite=bool(torch.isfinite(R2_t).all()),
        )  # fmt: skip
        if args.original and NS == 4:
            of, orouting = morc.original_forward(xm_o)
            # original-weights end-to-end (own router): R2 from the ORIGINAL chain
            xo_orig, st_o = horc_m.read(lo.flat_residual(R1_orig))
            of2, _ = morc.original_forward(xo_orig)
            R2_orig = lo.unflat_residual(horc_m.write(of2, st_o))
            row["R2_vs_original_chain"] = pcc(R2_t, R2_orig)
            row["moe_y_vs_original"] = pcc(ym.float(), morc.original_forward(xm_t)[0])
        rec(**row)
        ok &= row["R1"] >= 0.999 and row["R2_same_input"] >= 0.999 and row["R2_independent"] >= 0.999
        ok &= min(row["gdn_state"]) >= 0.9999 and min(row["gdn_partial"]) >= 0.999 and min(row["moe_partial"]) >= 0.999
        ok &= row["routers_agree"] and row["finite"]
        for t in (Rd, R1d, R2d, blk, xm):
            ttnn.deallocate(t)
    if not args.mutate_only:
        rec(ev="pcc_summary", passed=bool(ok), steps=args.steps)
    if args.mutate and NS == 4:
        import gc

        del gdn, moe
        gc.collect()
        # mutation sanity: chips 1 and 2 hold each other's routed-expert files -> the MoE sum must leave the oracle
        r4 = inputs[0]
        Rd = L.upload_residual(mesh, r4)
        xm, _ = hc_m.read(Rd)
        xt = L.download(xm, (32, 2048))
        outs, routing0 = [], None
        for c in range(4):  # one shard at a time (the emulation holds one chip's L1 at a time)
            sh = L.MoeShard(mesh, unit, cfg, c, experts_chip={1: 2, 2: 1}.get(c))
            o = sh.partial(xm, keep_routing=True)
            outs.append(L.download(o, (32, 2048)))
            routing0 = routing0 or sh.blk.last_routing
            ttnn.deallocate(o)
            del sh
            gc.collect()
        ys = torch.stack(outs).sum(0)
        good = sum(morc.partials(xt, routing0))
        p = pcc(ys, good)
        rec(ev="mutation", swapped="routed-expert files of chips 1,2", moe_y_pcc_vs_oracle=p, detected=bool(p < 0.99))
finally:
    ttnn.close_mesh_device(mesh)
    rec(ev="closed")
