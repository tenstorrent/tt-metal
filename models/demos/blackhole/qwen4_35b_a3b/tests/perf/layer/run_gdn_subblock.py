# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B4-LAYER0 early deliverable: the GDN sub-block (HC-attn read -> GDN mixer -> [all-reduce] -> HC-attn write) of layer 0 with the
real converter weights, on ONE chip.  ``--mode pcc``: the 4 TP4 shards one after the other on this chip, partials summed on the host
(bf16), 8 steps with every state carried, vs the fp32 oracle (device-view weights) and vs the original checkpoint weights.
Run: chips.sh run b4-layer0 -- python <this> --mode pcc --steps 8 --label gdn_pcc"""

import argparse
import os

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tests import layer_oracle as lo
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.layer.common import (  # isort: skip
    Rec,
    open_chip,
    pcc,
    trace_replay,
)

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--mode", choices=("pcc", "tracepcc", "perf"), default="pcc")
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--shards", type=int, default=4)
ap.add_argument("--inputs", choices=("emb", "synthetic"), default="emb")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--layer", type=int, default=0)
ap.add_argument("--proj-direct", type=int, default=0)
ap.add_argument("--out-direct", type=int, default=0)
ap.add_argument("--hc-direct", type=int, default=0)
ap.add_argument("--aux", choices=("l1", "dram"), default="l1")
ap.add_argument(
    "--mutate",
    type=int,
    default=0,
    help="after the pcc steps: one more step with chips 1 and 2 projection files swapped",
)
ap.add_argument("--secs", type=float, default=3.0)
args = ap.parse_args()
rec = Rec(args.label)
mesh = open_chip()
rec(ev="open", args=vars(args), visible=os.environ.get("TT_VISIBLE_DEVICES"))
AUX = ttnn.L1_MEMORY_CONFIG if args.aux == "l1" else ttnn.DRAM_MEMORY_CONFIG
ck = Qwen4Checkpoint(SNAPSHOT)
unit = L.Unit(args.layer)


def make_shards(**kw):
    return [L.GdnShard(mesh, unit, c, proj_direct=bool(args.proj_direct), out_direct=bool(args.out_direct), aux=AUX, **kw)
            for c in range(args.shards)]  # fmt: skip


def make_inputs():
    if args.inputs == "emb":
        return lo.embedding_inputs(ck, args.steps, args.seed)
    return lo.synthetic_inputs(args.steps, args.seed)


try:
    layout = L.grr.Layout(mesh)
    hc = L.Hc(mesh, unit, "attn", layout)
    shards = make_shards()
    inputs = make_inputs()
    orc = lo.GdnShardsOracle(ck, unit, args.layer)
    hc_o = lo.hc_oracle(ck, args.layer, "attn")
    ok = True
    block_mc = shards[0].act_mc if args.hc_direct else None
    for step, r4 in enumerate(inputs):
        Rd = L.upload_residual(mesh, r4)
        blk, coef = hc.read(Rd, block_memory=block_mc)
        block_t = L.download(blk, (32, 2048))
        partials = [L.download(sh.mixer(blk, step % 4, block_is_act=bool(args.hc_direct)), (32, 2048)) for sh in shards]
        y = torch.stack(partials).sum(0).bfloat16()
        new = L.download(hc.write(L.upload_block(mesh, y), Rd, coef, memory_config=L.DRAM), (4, 32, 2048))
        coef_t = L.download(coef, (4, 32))
        # oracle
        block_o, st = hc_o.read(lo.flat_residual(r4))
        partials_o, full_o = orc.step(block_o)
        y_o = sum(partials_o[: args.shards])
        new_o = lo.unflat_residual(hc_o.write(y_o, st))
        full4 = args.shards == 4
        new_full = lo.unflat_residual(hc_o.write(full_o, st)) if full4 else None
        row = dict(
            ev="pcc", step=step, inputs=args.inputs,
            block=pcc(block_t, block_o), coef=pcc(coef_t, st.injection.t()),
            partial=[round(pcc(p, q), 6) for p, q in zip(partials, partials_o)],
            y=pcc(y.float(), y_o), new_resid=pcc(new, new_o),
            new_resid_vs_original=pcc(new, new_full) if full4 else None,
            y_vs_original=pcc(y.float(), full_o) if full4 else None,
            state=[round(pcc(L.download(sh.state, (32, 8, 128, 128)), orc.state_slice(c)), 6) for c, sh in enumerate(shards)],
            state_vs_original=[round(pcc(L.download(sh.state, (32, 8, 128, 128)), orc.full_state_slice(c)), 6) for c, sh in enumerate(shards)] if full4 else None,
            finite=bool(torch.isfinite(new).all()),
        )  # fmt: skip
        rec(**row)
        ok &= (
            row["new_resid"] >= 0.999
            and row["y"] >= 0.999
            and min(row["partial"]) >= 0.999
            and min(row["state"]) >= 0.9999
        )
    rec(ev="pcc_summary", passed=bool(ok), steps=args.steps)
    if args.mutate and args.shards == 4:
        # mutation sanity: chips 1 and 2 hold each other's in-projection file; the sum must leave the oracle
        bad = [L.GdnShard(mesh, unit, c, proj_direct=bool(args.proj_direct), out_direct=bool(args.out_direct), aux=AUX,
                          in_chip={1: 2, 2: 1}.get(c)) for c in range(4)]  # fmt: skip
        r4 = inputs[0]
        Rd = L.upload_residual(mesh, r4)
        blk, coef = hc.read(Rd, block_memory=block_mc)
        ys = torch.stack(
            [L.download(sh.mixer(blk, 0, block_is_act=bool(args.hc_direct)), (32, 2048)) for sh in bad]
        ).sum(0)
        o2 = lo.GdnShardsOracle(ck, unit, args.layer, with_original=False)
        block_o, _ = hc_o.read(lo.flat_residual(r4))
        good_o = sum(o2.step(block_o)[0])
        rec(
            ev="mutation",
            swapped="in-proj files of chips 1,2",
            y_pcc_vs_oracle=pcc(ys, good_o),
            detected=bool(pcc(ys, good_o) < 0.99),
        )
finally:
    ttnn.close_mesh_device(mesh)
    rec(ev="closed")
