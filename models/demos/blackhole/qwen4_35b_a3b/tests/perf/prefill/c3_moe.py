# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""C3 one-chip gate of the prefill MoE block (router + shared + routed experts) on REAL layer weights and REAL text activations.

Run ONLY as  chips.sh run b6-prefill -- env PYTHONPATH=<worktree> python c3_moe.py --T 512 [--mode stock|unified] [--pcc] [--perf] [--out F.jsonl]
x = the HC-read output of the decode chain on real text (b5 accuracy file, layer 30 ``blk_mlp``, 64 steps x 32 users = 2048 tokens);
weights = the checkpoint's layer, this chip's 64 experts (EP4 chip ``--chip``).  PCC is against the torch oracle on the weights AS THE DEVICE HOLDS THEM
(bfp4 experts, bf8 shared) with the DEVICE routing, plus the original-bf16-weights PCC (the format floor); routing = top-8 id sets vs the bf16-logit oracle.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import moe as pm

ACC = "/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc/sw_base_main_28_40.pt"

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=512)
ap.add_argument("--layer", type=int, default=30)
ap.add_argument(
    "--chip", type=int, default=2, help="EP4 chip whose 64 experts are local (2 = the busiest of the real-text draw)"
)
ap.add_argument("--mode", default=None, choices=["stock", "unified"])
ap.add_argument("--pcc", action="store_true")
ap.add_argument("--perf", action="store_true")
ap.add_argument(
    "--decode",
    action="store_true",
    help="also run the decode MoeBlock (M=32 per call) on the same tokens and compare routing + routed partial",
)
ap.add_argument("--random", action="store_true", help="random weights (no checkpoint)")
ap.add_argument("--ufid", default="LoFi", choices=["LoFi", "HiFi2", "HiFi3", "HiFi4"], help="unified op math fidelity")
ap.add_argument("--ufp32", action="store_true", help="unified op fp32 dest accumulation")
ap.add_argument("--act16", action="store_true", help="unified op: bf16 activations inside the op")
ap.add_argument("--out", default=None)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--windows", type=int, default=6)
a = ap.parse_args()

commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"],
    capture_output=True,
    text=True,
    cwd=os.path.dirname(os.path.abspath(__file__)),
).stdout.strip()
fo = open(a.out, "a") if a.out else None


def rec(**k):
    s = json.dumps(
        {
            "commit": commit,
            "chips": os.environ.get("TT_VISIBLE_DEVICES"),
            "T": a.T,
            "layer": a.layer,
            "chip": a.chip,
            "argv": " ".join(sys.argv[1:]),
            **k,
        }
    )
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


cfg = es.load_config()
t0 = time.time()
if a.random:
    bw = mb.BlockWeights.random(cfg, seed=3)
    geo = es.Geo.from_config(cfg, ep=4, chip=a.chip, tokens=128)
    ew = es.make_weights(geo, seed=0)
else:
    ck = Qwen4Checkpoint(SNAPSHOT)
    bw, ew = pm.load_layer_weights(ck, a.layer, a.chip)
rec(ev="weights_loaded", secs=round(time.time() - t0, 1))
acc = torch.load(ACC, map_location="cpu", mmap=True, weights_only=False)
real = (
    acc["blk_mlp"][a.layer].reshape(-1, 2048).to(torch.bfloat16)
)  # real HC-read outputs of the decode chain, 2048 tokens
x_host = real.repeat(-(-a.T // real.shape[0]), 1)[
    : a.T
].clone()  # T > 2048: the same tokens again (same routing statistics; timing only)

mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=512 << 20)
try:
    t0 = time.time()
    moe = pm.PrefillMoe(
        mesh,
        cfg,
        bw,
        ew,
        a.chip,
        pm.PrefillMoeOpts(
            mode=a.mode,
            unified_fidelity=getattr(ttnn.MathFidelity, a.ufid),
            unified_fp32_dest=a.ufp32,
            **(dict(unified_act_dtype=ttnn.bfloat16) if a.act16 else {}),
        ),
    )
    rec(ev="built", mode=moe.mode, secs=round(time.time() - t0, 1))
    up = lambda t: ttnn.from_torch(
        t.reshape(1, 1, *t.shape[-2:]),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )  # noqa: E731
    rd = lambda t: ttnn.to_torch(t).float().reshape(-1, t.shape[-1])  # noqa: E731
    x = up(x_host)
    if a.pcc:
        geo = moe.geo
        r = moe.route(x)
        idx_dev = ttnn.to_torch(r.idx).reshape(-1, 8)[: a.T].to(torch.int64)
        sc_dev = ttnn.to_torch(r.scores).reshape(-1, 8)[: a.T].float()
        wq = bw.device_view()
        wq = mb.BlockWeights(*(t.float() for t in (wq.router, wq.sh_gate, wq.sh_up, wq.sh_down, wq.sh_sg)))
        ref_logits, ref_scores, ref_idx = mb.oracle_routing(x_host, wq.router, 8, bf16_logits=True)
        exact, tie, real = mb.match_top8(idx_dev, ref_logits, ref_idx)
        sc_ref_dev = torch.gather(torch.softmax(ref_logits.float(), -1), 1, idx_dev)
        sc_ref_dev = sc_ref_dev / sc_ref_dev.sum(-1, keepdim=True)
        rec(
            ev="router",
            exact_tokens=exact,
            tie_tokens=tie,
            real_mismatch=real,
            score_pcc=round(es.pcc(sc_dev, sc_ref_dev), 5),
        )
        routed = moe.routed(x, r)
        got_r = rd(routed)[: a.T]
        ttnn.synchronize_device(mesh)
        q = [es.quantize_like_device(w, ttnn.bfloat4_b) for w in ew]
        scores_t = sc_dev.to(torch.bfloat16)
        ref_q = es.reference_partial(x_host, idx_dev.to(torch.int32), scores_t, *q, geo)
        ref_o = es.reference_partial(x_host, idx_dev.to(torch.int32), scores_t, *ew, geo)
        rec(
            ev="routed",
            pcc_dev_weights=round(es.pcc(got_r, ref_q), 5),
            pcc_orig=round(es.pcc(got_r, ref_o), 5),
            gain_orig=round(float((got_r * ref_o).sum() / (ref_o * ref_o).sum()), 5),
            gain=round(float((got_r * ref_q).sum() / (ref_q * ref_q).sum()), 5),
            rows=es.routed_rows(idx_dev.to(torch.int32), geo),
            active=es.active_local(idx_dev.to(torch.int32), geo),
            finite=bool(torch.isfinite(got_r).all()),
        )
        sh = moe.shared(x)
        got_s = rd(sh)[: a.T]
        xf = x_host.float()
        sref = F.linear(F.silu(F.linear(xf, wq.sh_gate)) * F.linear(xf, wq.sh_up), wq.sh_down) * torch.sigmoid(
            F.linear(xf, wq.sh_sg)
        )
        so = F.linear(
            F.silu(F.linear(xf, bw.sh_gate.float())) * F.linear(xf, bw.sh_up.float()), bw.sh_down.float()
        ) * torch.sigmoid(F.linear(xf, bw.sh_sg.float()))
        rec(
            ev="shared",
            pcc_dev_weights=round(es.pcc(got_s, sref), 5),
            pcc_orig=round(es.pcc(got_s, so), 5),
            gain=round(float((got_s * sref).sum() / (sref * sref).sum()), 5),
        )
        blk = ttnn.add(routed, sh, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16)
        got_b = rd(blk)[: a.T]
        rec(
            ev="block",
            pcc_dev_weights=round(es.pcc(got_b, ref_q + sref), 5),
            pcc_orig=round(es.pcc(got_b, ref_o + so), 5),
        )
        # second call, same inputs: the persistent buffers must not leak state between calls
        got_r2 = rd(moe.routed(x, r))[: a.T]
        rec(ev="repeat", routed_equal=bool(torch.equal(got_r, got_r2)), pcc=round(es.pcc(got_r2, ref_q), 5))
    if a.decode:
        # the decode block of the SAME chip (b2-moeblock: DRAM-sharded router / shared matmuls, StockExperts at 32 tokens) on the same tokens, 32 at a time
        geo32 = es.Geo.from_config(cfg, ep=4, chip=a.chip, tokens=32)
        se32 = es.StockExperts(
            mesh,
            geo32,
            tail="lean",
            route="pinned",
            sharded_out=True,
            ohsd=8,
            fp32_dest_acc_en=True,
            math_fidelity=ttnn.MathFidelity.HiFi4,
            weights=ew,
        )
        blk = mb.MoeBlock(mesh, se32, bw, chip=a.chip)
        r = moe.route(x)
        idx_p = ttnn.to_torch(r.idx).reshape(-1, 8)[: a.T].to(torch.int64)
        routed_p = rd(moe.routed(x, r))[: a.T]
        same, dec_routed, n32 = 0, [], min(a.T // 32, 8)
        for c in range(n32):
            x32 = up(x_host[c * 32 : (c + 1) * 32])
            xs = blk.reshard_x(x32)
            logits, g, u, sg = blk.projections(xs)
            rd32 = blk.route(logits)
            idx_d = ttnn.to_torch(rd32["idx"]).reshape(-1, 8)[:32].to(torch.int64)
            same += sum(set(p_.tolist()) == set(d_.tolist()) for p_, d_ in zip(idx_p[c * 32 : (c + 1) * 32], idx_d))
            red = blk.routed(blk.x_rows(x32), rd32)
            dec_routed.append(rd(red)[:32])
            ttnn.synchronize_device(mesh)
        dec_routed = torch.cat(dec_routed)
        sel = torch.arange(n32 * 32)
        # the whole decode block on the same slices: the decode shared expert is TP4 (each chip owns 128 of the 512 intermediate columns), so the
        # full-width reference = this chip's decode routed partial + the SUM of the 4 chips' decode shared partials (one MoeBlock per chip index)
        blks = [mb.MoeBlock(mesh, se32, bw, chip=c) for c in range(4)]
        dec_shared = []
        for c in range(n32):
            x32 = up(x_host[c * 32 : (c + 1) * 32])
            acc_s = 0
            for bc in blks:
                _, g_, u_, sg_ = bc.projections(bc.reshard_x(x32))
                acc_s = acc_s + rd(bc.shared_partial(g_, u_, sg_))[:32]
            dec_shared.append(acc_s)
        dec_blk = dec_routed + torch.cat(dec_shared)
        pre_blk = rd(moe.block(x))[: n32 * 32]
        rec(
            ev="vs_decode",
            tokens=n32 * 32,
            routing_same_set=same,
            routing_frac=round(same / (n32 * 32), 4),
            routed_pcc_vs_decode=round(es.pcc(routed_p[sel], dec_routed), 5),
            block_pcc_vs_decode=round(es.pcc(pre_blk, dec_blk), 5),
            block_gain_vs_decode=round(float((pre_blk * dec_blk).sum() / (dec_blk * dec_blk).sum()), 5),
        )
    if a.perf and moe.mode == "unified":
        r = moe.route(x)
        for _ in range(2):  # compile / allocate
            ttnn.deallocate(moe.routed(x, r))
        moe.prof = {}
        walls = []
        for _ in range(a.reps + 2):
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            ttnn.deallocate(moe.routed(x, r))
            ttnn.synchronize_device(mesh)
            walls.append((time.perf_counter() - t0) * 1e6)
        walls.sort()
        n = a.reps + 2
        rec(
            ev="perf",
            part="routed_unified_eager",
            median_us=round(walls[len(walls) // 2], 1),
            min_us=round(walls[0], 1),
            us_per_token=round(walls[len(walls) // 2] / a.T, 3),
            stages_us={k: round(v / n * 1e6, 1) for k, v in moe.prof.items()},
        )
        moe.prof = None
        first_ms, med, mn, mx = es.time_trace(mesh, lambda: moe.shared(x), reps=a.reps, windows=a.windows)
        rec(ev="perf", part="shared", median_us=round(med, 1), us_per_token=round(med / a.T, 3))
    elif a.perf:
        r = moe.route(x)
        fns = {
            "route": lambda: moe.route(x).scores,
            "shared": lambda: moe.shared(x),
            "routed": lambda: moe.routed(x, r),
        }
        for name, fn in fns.items():
            first_ms, med, mn, mx = es.time_trace(mesh, fn, reps=a.reps, windows=a.windows)
            rec(
                ev="perf",
                part=name,
                first_ms=round(first_ms, 1),
                median_us=round(med, 1),
                min_us=round(mn, 1),
                us_per_token=round(med / a.T, 3),
            )
finally:
    ttnn.close_mesh_device(mesh)
