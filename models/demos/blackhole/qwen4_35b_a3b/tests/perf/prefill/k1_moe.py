# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K1-MOE gate (b2-moeblock): the S1U routed path with the FUSED combine (QWEN4_PREFILL_GLUE=fused: host pack + unified op + ONE post_combine_reduce)
and, only after the independent sync audit of the gather kernel (K1_PACK_AUDITED=1 + --device), the DEVICE pack (glue=device), vs the HOST glue
(current S1U: embedding gather + fast-reduce in <= 2048-token slices), vs the torch oracle, on REAL layer weights and REAL text activations, one chip.

Run ONLY as  int.sh <label> <timeout> -- <this file> --T 512 [--pcc] [--perf] [--out F.jsonl]   (one lone process, chip 2 claimed).
x = HC-read outputs of the decode chain on real text (b5 acc file, layer 30 ``blk_mlp``, 2048 tokens; T > 2048 repeats them: same routing statistics).
--pcc : routed / block PCC of the fused glue vs the torch oracle (device-quantised weights, DEVICE routing) and vs the host-glue S1U output (+ bit-equality)
--perf: eager wall + stage split of the host and fused glue; then TRACE replay of the device ops alone on a pre-uploaded host pack (host / fused combine), us per token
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
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.prefill.k1_routing import make_routing
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_pack
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import moe as pm

ACC = "/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc/sw_base_main_28_40.pt"

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=512)
ap.add_argument("--layer", type=int, default=30)
ap.add_argument(
    "--chip", type=int, default=2, help="EP4 chip whose 64 experts are local (2 = the busiest of the real-text draw)"
)
ap.add_argument("--pcc", action="store_true")
ap.add_argument("--perf", action="store_true")
ap.add_argument(
    "--device", action="store_true", help="also the device pack (glue=device); refused unless K1_PACK_AUDITED=1"
)
ap.add_argument(
    "--routing",
    default="real",
    help="real (the router on the real tokens) | random | skew90 | nonlocal | one_expert | sentinel (k1_routing.py: synthetic top-8 ids)",
)
ap.add_argument(
    "--poison",
    action="store_true",
    help="NaN-fill the DRAM the device glue's [M,H] tensors reuse (never-written rows must not matter)",
)
ap.add_argument(
    "--bound",
    action="store_true",
    help="--perf --device: also time the device path with max_dispatched_tokens_per_expert = busiest count (tile aligned, the host path's bound) instead of T",
)
ap.add_argument("--random", action="store_true", help="random weights (no checkpoint)")
ap.add_argument("--out", default=None)
ap.add_argument("--reps", type=int, default=4)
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
    geo0 = es.Geo.from_config(cfg, ep=4, chip=a.chip, tokens=128)
    ew = es.make_weights(geo0, seed=0)
else:
    ck = Qwen4Checkpoint(SNAPSHOT)
    bw, ew = pm.load_layer_weights(ck, a.layer, a.chip)
rec(ev="weights_loaded", secs=round(time.time() - t0, 1))
acc = torch.load(ACC, map_location="cpu", mmap=True, weights_only=False)
real = acc["blk_mlp"][a.layer].reshape(-1, 2048).to(torch.bfloat16)
x_host = real.repeat(-(-a.T // real.shape[0]), 1)[: a.T].clone()

if a.device and os.environ.get("K1_PACK_AUDITED") != "1":
    sys.exit(
        "--device runs moe_pack's gather kernel (cross-core sync): audited SAFE TO SMOKE-RUN; set K1_PACK_AUDITED=1 for smoke runs only"
    )

# the host / fused references run the upstream ops on host-packed routing; the fused combine reads the 256-entry skip table by expert id (a sentinel id would read past
# it) and an empty-routing chip is untested there: those routings run the device glue against the torch oracle only
use_host = a.routing not in ("nonlocal", "sentinel")

mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=512 << 20)
try:
    t0 = time.time()
    moe = pm.PrefillMoe(mesh, cfg, bw, ew, a.chip, pm.PrefillMoeOpts(mode="unified", glue="host"))
    rec(ev="built", mode=moe.mode, routing=a.routing, secs=round(time.time() - t0, 1))
    up = lambda t: ttnn.from_torch(  # noqa: E731
        t.reshape(1, 1, *t.shape[-2:]),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    rd = lambda t: ttnn.to_torch(t).float().reshape(-1, t.shape[-1])  # noqa: E731
    x = up(x_host)
    geo = moe.geo
    r = moe.route(x)
    if (
        a.routing != "real"
    ):  # synthetic router output (ids uint16 TILE, scores bf16 TILE), the experts and the oracle see it
        ids_s, sc_s = make_routing(a.routing, a.T, geo.local_lo)
        r = pm.Routing(
            ttnn.from_torch(
                sc_s.reshape(1, 1, a.T, 8),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            ttnn.from_torch(
                ids_s.reshape(1, 1, a.T, 8).to(torch.int32),
                dtype=ttnn.uint16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            a.T,
        )
    idx_dev = ttnn.to_torch(r.idx).reshape(-1, 8)[: a.T].to(torch.int64)
    sc_dev = ttnn.to_torch(r.scores).reshape(-1, 8)[: a.T].float()

    def poison():  # two NaN [M, H] bf16 tensors (the pack buffer and the unified op's table), freed again: the next allocations reuse that DRAM
        m = moe_pack.LocalRoutedGather.capacity(a.T, 8, geo.local_experts)
        ps = [
            ttnn.from_torch(torch.full((m, 2048), float("nan"), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for _ in range(2)
        ]  # fmt: skip
        ttnn.synchronize_device(mesh)
        for t_ in ps:
            ttnn.deallocate(t_)

    def routed(glue):
        moe.glue = glue
        if a.poison and glue == "device":
            poison()
        return moe.routed(x, r)

    if a.pcc:
        q = [es.quantize_like_device(w, ttnn.bfloat4_b) for w in ew]
        scores_t = sc_dev.to(torch.bfloat16)
        ref_q = es.reference_partial(x_host, idx_dev.to(torch.int32), scores_t, *q, geo)
        ref_o = es.reference_partial(x_host, idx_dev.to(torch.int32), scores_t, *ew, geo)
        loc = (idx_dev >= geo.local_lo) & (idx_dev < geo.local_lo + 64)
        counts = torch.bincount((idx_dev - geo.local_lo)[loc], minlength=64)
        rec(ev="routing", local_pairs=int(counts.sum()), active=int((counts > 0).sum()), busiest=int(counts.max()))
        host = fused = None
        if use_host:
            host = rd(routed("host"))[: a.T]
            rec(
                ev="routed_host",
                pcc_dev_weights=round(es.pcc(host, ref_q), 5),
                pcc_orig=round(es.pcc(host, ref_o), 5),
                gain=round(float((host * ref_q).sum() / (ref_q * ref_q).sum()), 5),
            )
        sh = moe.shared(x)
        wq = bw.device_view()
        wq = mb.BlockWeights(*(t.float() for t in (wq.router, wq.sh_gate, wq.sh_up, wq.sh_down, wq.sh_sg)))
        xf = x_host.float()
        sref = F.linear(F.silu(F.linear(xf, wq.sh_gate)) * F.linear(xf, wq.sh_up), wq.sh_down) * torch.sigmoid(
            F.linear(xf, wq.sh_sg)
        )
        blk_of = lambda routed_t: rd(
            ttnn.add(routed_t, sh, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16)
        )[
            : a.T
        ]  # noqa: E731
        for glue in (["fused"] if use_host else []) + (["device"] if a.device else []):
            o = routed(glue)
            got = rd(o)[: a.T]
            ttnn.synchronize_device(mesh)
            blk = blk_of(o)
            got2 = rd(routed(glue))[: a.T]
            extra = {}
            if host is not None:
                extra.update(
                    vs_host_pcc=round(es.pcc(got, host), 6),
                    vs_host_bit_equal=bool(torch.equal(got, host)),
                    vs_host_equal_frac=round(float((got == host).float().mean()), 4),
                    vs_host_max_abs=float((got - host).abs().max()),
                )
            if glue == "device" and fused is not None:  # same unified-op math, same combine op: bit-equal expected
                extra.update(
                    vs_fused_bit_equal=bool(torch.equal(got, fused)),
                    vs_fused_equal_frac=round(float((got == fused).float().mean()), 4),
                    vs_fused_max_abs=float((got - fused).abs().max()),
                )
            if glue == "fused":
                fused = got
            rec(
                ev="routed_" + glue,
                routing=a.routing,
                poison=a.poison and glue == "device",
                pcc_dev_weights=round(es.pcc(got, ref_q), 5),
                pcc_orig=round(es.pcc(got, ref_o), 5),
                gain=round(float((got * ref_q).sum() / (ref_q * ref_q).sum()), 5),
                block_pcc_dev_weights=round(es.pcc(blk, ref_q + sref), 5),
                absmax=float(got.abs().max()),
                all_zero=bool((got == 0).all()),
                ref_all_zero=bool((ref_q == 0).all()),
                repeat_equal=bool(torch.equal(got, got2)),
                finite=bool(torch.isfinite(got).all()),
                **extra,
            )
    if a.perf:
        for glue in ("host", "fused") if use_host else ():
            moe.glue = glue
            for _ in range(2):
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
            med, n = walls[len(walls) // 2], a.reps + 2
            rec(
                ev="perf",
                part=f"{glue}_eager",
                median_us=round(med, 1),
                us_per_token=round(med / a.T, 3),
                stages_us={k: round(v / n * 1e6, 1) for k, v in moe.prof.items()},
            )
            moe.prof = None
        # trace replay of the DEVICE ops alone: the host pack is made once and kept (counts / offsets / row index / rowpos or kpos)
        for glue in ("host", "fused") if use_host else ():
            moe.glue = glue
            pk = moe.host_pack(r, a.T)
            ttnn.synchronize_device(mesh)
            ref = rd(moe._routed_unified(x, r, pack=pk))[: a.T]  # eager, same pack
            (first_ms, med, mn, mx), tid, outs = es.time_trace(
                mesh, lambda: moe._routed_unified(x, r, pack=pk), reps=a.reps, windows=a.windows, keep_trace=True
            )
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            replay_equal = all(torch.equal(rd(o)[: a.T], ref) for o in outs)
            ttnn.release_trace(mesh, tid)
            rec(
                ev="perf",
                part=f"{glue}_device_ops_trace",
                first_ms=round(first_ms, 1),
                median_us=round(med, 1),
                min_us=round(mn, 1),
                us_per_token=round(med / a.T, 3),
                replay_equals_eager=replay_equal,
            )
        rec(
            ev="l1_check",
            idx=str(r.idx.memory_config().buffer_type),
            scores=str(r.scores.memory_config().buffer_type),
            x=str(x.memory_config().buffer_type),
        )  # no persistent L1 tensors (audit T3)
        if (
            a.device
        ):  # only after k1_pack_smoke.py's trace gate passed: the full device path, eager twice (miss, hit) then replay
            moe.glue = "device"
            ref = rd(routed("device"))[: a.T]
            rd2 = rd(routed("device"))[: a.T]
            (first_ms, med, mn, mx), tid, outs = es.time_trace(
                mesh, lambda: moe.routed(x, r), reps=a.reps, windows=a.windows, keep_trace=True
            )
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            replay_equal = all(torch.equal(rd(o)[: a.T], ref) for o in outs)
            ttnn.release_trace(mesh, tid)
            rec(
                ev="perf",
                part="device_full_trace",
                first_ms=round(first_ms, 1),
                median_us=round(med, 1),
                min_us=round(mn, 1),
                us_per_token=round(med / a.T, 3),
                replay_equals_eager=replay_equal,
                eager_repeat_equal=bool(torch.equal(ref, rd2)),
            )
            if (
                a.bound
            ):  # the static bound T (256 m-tiles at 8192) vs the busiest expert's count rounded to a tile (71 m-tiles) the host path passes: same routing, same output expected
                cap = (
                    max(32, -(-int(counts.max()) // 32) * 32)
                    if a.pcc
                    else max(
                        32,
                        -(
                            -int(
                                torch.bincount(
                                    (idx_dev - geo.local_lo)[(idx_dev >= geo.local_lo) & (idx_dev < geo.local_lo + 64)],
                                    minlength=64,
                                ).max()
                            )
                            // 32
                        )
                        * 32,
                    )
                )
                moe.bound_override = cap
                outb = rd(moe.routed(x, r))[: a.T]
                (first_ms, med, mn, mx), tid, outs = es.time_trace(
                    mesh, lambda: moe.routed(x, r), reps=a.reps, windows=a.windows, keep_trace=True
                )
                ttnn.release_trace(mesh, tid)
                moe.bound_override = None
                rec(
                    ev="perf",
                    part="device_full_trace_bound_busiest",
                    bound=cap,
                    m_tiles=cap // 32,
                    median_us=round(med, 1),
                    min_us=round(mn, 1),
                    us_per_token=round(med / a.T, 3),
                    equal_to_bound_T=bool(torch.equal(outb, ref)),
                )
finally:
    ttnn.close_mesh_device(mesh)
