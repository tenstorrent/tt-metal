# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""C1 (B6-PREFILL-BUILD1) parity + timing of the GDN prefill core ``ttnn/gdn_prefill.py`` on ONE chip, real layer weights, ONE head shard.

  --mode parity  prefill ``--chunks`` (comma list of chunk lengths, e.g. 1000,1048) of one user, then compare against the existing token-by-token
                 decode path (``GdnShard`` project -> ``gdn_step`` -> out_project, T steps on the same chip, P3 head-major state):
                 per-token layer outputs (the shard's partial), the final fp32 state, the conv ring; then ``--steps`` more decode steps on BOTH
                 (the oracle continuing, and a second GdnShard that received the prefill hand-off) and compare outputs and states each step.
  --mode time    prefill chunk timing per layer (eager, synchronised, median of ``--reps``): the whole chunk and its parts.

  chips.sh run b2-gdn -- python .../c1_prefill.py --label X --chunks 64            (one variant per process, SIGTERM only)
"""

import argparse
import json
import os
import signal
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402

gdn_p3.configure()  # the p3 preset must be selected before gdn_step is first imported

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.gdn_prefill import GdnPrefill  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--mode", choices=("parity", "time"), default="parity")
ap.add_argument("--chunks", default="64", help="chunk lengths of the prompt, comma list")
ap.add_argument("--steps", type=int, default=16)
ap.add_argument("--layer", type=int, default=0, help="a GDN layer of the converted store")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument(
    "--rows", type=int, default=1, help="parity: live lanes of the hand-off target shard (the oracle stays rows=1)"
)
ap.add_argument("--lane", type=int, default=0, help="parity: the lane of the target shard that receives the prefill")
ap.add_argument(
    "--trace", action="store_true", help="time mode: also time the whole chunk as a replayed trace (full chunks only)"
)
ap.add_argument(
    "--cpu-ref",
    action="store_true",
    help="parity: also the exact fp32 serial gated delta rule (reference.py) on the device projection: which of prefill / decode is closer",
)
ap.add_argument("--store", default="/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1")
args = ap.parse_args()
CHUNKS = [int(c) for c in args.chunks.split(",")]
T = sum(CHUNKS)

OUT = f"/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/logs/{args.label}.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fo = open(OUT, "a")
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))


def rec(**k):
    s = json.dumps(k, default=str)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else 1.0


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
rec(ev="open", args=vars(args), visible=os.environ.get("TT_VISIBLE_DEVICES"), T=T)
unit = L.Unit(args.layer, Path(args.store))
ROW_TILE = 32


def tile_rows(x_row, lane=0):
    """[2048] bf16 -> a [1, 1, 32, 2048] tile with the row at ``lane`` (the decode block of one live lane)."""
    blk = torch.zeros(1, 1, ROW_TILE, D.HIDDEN, dtype=torch.bfloat16)
    blk[0, 0, lane] = x_row
    return ttnn.from_torch(
        blk, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def decode_step(shard, x_row, t, lane=0):
    """One token through the decode path of ``shard`` at position ``t`` (ring phase t % 4); the shard's partial output row [2048] of ``lane``."""
    blk = tile_rows(x_row, lane)
    shard.step(shard.project(blk), t % 4)
    out = ttnn.to_torch(shard.out_project()).reshape(-1, D.HIDDEN)[lane].float()
    ttnn.deallocate(blk)
    return out


def pad_up(n):
    return (n + 31) // 32 * 32


def prefill(core, x):
    """The chunks of ``CHUNKS`` over ``x`` [T, 2048]; returns (outputs [T, 2048] float, carry)."""
    carry, outs, at = core.new_carry(), [], 0
    for n in CHUNKS:
        xp = torch.zeros(pad_up(n), D.HIDDEN, dtype=torch.bfloat16)
        xp[:n] = x[at : at + n]
        xd = ttnn.from_torch(xp.reshape(1, -1, D.HIDDEN), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        y = core.chunk(xd, carry, t_valid=n)
        outs.append(ttnn.to_torch(y).reshape(-1, D.HIDDEN)[:n].float())
        ttnn.deallocate(xd)
        ttnn.deallocate(y)
        at += n
    return torch.cat(outs), carry


rc = 0
try:
    g = torch.Generator().manual_seed(args.seed)
    x_all = torch.randn(T + args.steps, D.HIDDEN, generator=g).to(torch.bfloat16)
    core = GdnPrefill(mesh, unit, args.shard)
    if args.mode == "time":
        xs = torch.randn(1, CHUNKS[0], D.HIDDEN, generator=g).to(torch.bfloat16)
        xd = ttnn.from_torch(
            xs, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        carry = core.new_carry()
        wins, parts = [], []
        for i in range(args.reps + 2):  # the first two runs compile / warm up
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            y = core.chunk(xd, carry)
            ttnn.synchronize_device(mesh)
            wins.append((time.perf_counter() - t0) * 1e3)
            ttnn.deallocate(y)
            prof = {}
            ttnn.deallocate(core.chunk(xd, carry, profile=prof))
            parts.append(prof)
        med = {k: round(statistics.median(p[k] for p in parts[2:]), 3) for k in parts[0]}
        rec(
            ev="time",
            chunk=CHUNKS[0],
            ms_median=round(statistics.median(wins[2:]), 3),
            ms_all=[round(w, 3) for w in wins],
            parts_ms=med,
            parts_sum=round(sum(med.values()), 3),
        )
        if args.trace:
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            y = core.chunk(xd, carry)
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            ts = []
            for i in range(args.reps + 2):
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                ts.append((time.perf_counter() - t0) * 1e3)
            rec(
                ev="trace",
                chunk=CHUNKS[0],
                ms_median=round(statistics.median(ts[2:]), 3),
                ms_all=[round(w, 3) for w in ts],
            )
            ttnn.release_trace(mesh, tid)
        # the full-width view of the same projections (SP4: T/4 tokens per chip, all four head shards' columns): random bf8 weights, same config
        for name, m, k, n in (
            ("in_proj_T_N3136", CHUNKS[0], D.HIDDEN, 3136),
            ("in_proj_T4_N12544", CHUNKS[0] // 4, D.HIDDEN, 4 * 3136),
            ("out_proj_T_K1024", CHUNKS[0], D.VALUE_WIDTH, D.HIDDEN),
            ("out_proj_T4_K4096", CHUNKS[0] // 4, 4 * D.VALUE_WIDTH, D.HIDDEN),
        ):
            xa = ttnn.from_torch(torch.randn(1, m, k).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            wa = ttnn.from_torch(torch.randn(k, n).to(torch.bfloat16), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            ts = []
            for i in range(args.reps + 2):
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                ya = ttnn.linear(
                    xa, wa, dtype=ttnn.bfloat16, compute_kernel_config=core.ckc, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
                ttnn.synchronize_device(mesh)
                ts.append((time.perf_counter() - t0) * 1e3)
                ttnn.deallocate(ya)
            rec(ev="matmul", name=name, m=m, k=k, n=n, ms_median=round(statistics.median(ts[2:]), 3))
            ttnn.deallocate(xa)
            ttnn.deallocate(wa)
    else:
        # ---- the oracle: T tokens one by one through the decode path
        oracle = L.GdnShard(mesh, unit, args.shard, rows=1)
        t0 = time.perf_counter()
        ref = torch.stack([decode_step(oracle, x_all[t], t) for t in range(T)])
        rec(ev="oracle", tokens=T, seconds=round(time.perf_counter() - t0, 2))
        ref_state = oracle.state_host()[0]
        # ---- the prefill
        t0 = time.perf_counter()
        out, carry = prefill(core, x_all[:T])
        ttnn.synchronize_device(mesh)
        rec(ev="prefill", chunks=CHUNKS, seconds=round(time.perf_counter() - t0, 2))
        pre_state = ttnn.to_torch(carry.state).float().reshape(D.HEADS, D.HEAD_DIM, D.HEAD_DIM)
        tok_pcc = [pcc(out[t], ref[t]) for t in range(T)]
        hist = ttnn.to_torch(carry.history).reshape(3, D.QKV_WIDTH).bfloat16()
        ring_ref = [
            ttnn.to_torch(oracle.ring[(T - 3 + j) % 4]).reshape(-1, D.QKV_WIDTH)[0].bfloat16() for j in range(3)
        ]
        res = dict(
            ev="parity", T=T, chunks=CHUNKS, out_pcc=pcc(out, ref), tok_pcc_min=min(tok_pcc), tok_pcc_mean=statistics.mean(tok_pcc),
            state_pcc=pcc(pre_state, ref_state),
            state_head_pcc_min=min(pcc(pre_state[h], ref_state[h]) for h in range(D.HEADS)),
            state_rel_max=float((pre_state - ref_state).abs().max() / ref_state.abs().max().clamp_min(1e-12)),
            ring_pcc=min(pcc(hist[j], ring_ref[j]) for j in range(3)),
            ring_equal=[bool(torch.equal(hist[j], ring_ref[j])) for j in range(3)],
            finite=bool(torch.isfinite(out).all() and torch.isfinite(pre_state).all()),
        )  # fmt: skip
        res["passed"] = bool(
            res["out_pcc"] >= 0.999 and res["state_pcc"] >= 0.9999 and res["ring_pcc"] >= 0.9999 and res["finite"]
        )
        if args.cpu_ref:
            from models.demos.blackhole.qwen4_35b_a3b.reference import gated_delta_recurrent

            xd = ttnn.from_torch(x_all[:T].reshape(1, T, D.HIDDEN), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            proj = (
                ttnn.to_torch(ttnn.linear(xd, core.w_in, dtype=ttnn.bfloat16, compute_kernel_config=core.ckc))
                .reshape(T, -1)
                .bfloat16()
            )
            taps = unit.torch("gdn_conv_taps", args.shard).bfloat16().reshape(4, D.QKV_WIDTH)
            raw = torch.cat([torch.zeros(3, D.QKV_WIDTH, dtype=torch.bfloat16), proj[:, : D.QKV_WIDTH]])
            conv = torch.nn.functional.silu(
                sum(raw[j : j + T].float() * taps[j].float() for j in range(4)).to(torch.bfloat16)
            )
            rep_ = D.HEADS // D.QK_HEADS
            q = conv[:, : D.QK_WIDTH].reshape(1, T, D.QK_HEADS, D.HEAD_DIM).repeat_interleave(rep_, dim=2)
            k = (
                conv[:, D.QK_WIDTH : 2 * D.QK_WIDTH]
                .reshape(1, T, D.QK_HEADS, D.HEAD_DIM)
                .repeat_interleave(rep_, dim=2)
            )
            v = conv[:, 2 * D.QK_WIDTH :].reshape(1, T, D.HEADS, D.HEAD_DIM)
            a_col, b_col = 3072, 3104  # gdn_prefill.A_COL / B_COL
            beta = proj[:, b_col : b_col + D.HEADS].reshape(1, T, D.HEADS).sigmoid()
            neg_exp_a, dt_bias = unit.torch("gdn_neg_exp_A", args.shard).float().reshape(-1), unit.torch(
                "gdn_dt_bias", args.shard
            ).float().reshape(-1)
            log_decay = neg_exp_a * torch.nn.functional.softplus(
                proj[:, a_col : a_col + D.HEADS].float().reshape(1, T, D.HEADS) + dt_bias
            )
            truths = {}  # decode rounds beta to bf16 (reference_step), the prefill gates keep it fp32
            for name, bt in (
                ("beta_bf16", beta),
                ("beta_fp32", proj[:, b_col : b_col + D.HEADS].float().reshape(1, T, D.HEADS).sigmoid()),
            ):
                truths[name] = gated_delta_recurrent(q, k, v, log_decay, bt, None, l2_normalize_qk=True)[1].reshape(
                    D.HEADS, D.HEAD_DIM, D.HEAD_DIM
                )
            rec(ev="cpu_ref", **{f"{who}_vs_{name}": dict(pcc=pcc(st, tr), rel_max=float((st - tr).abs().max() / tr.abs().max()))
                                 for name, tr in truths.items() for who, st in (("prefill", pre_state), ("oracle", ref_state))})  # fmt: skip
        if args.cpu_ref:  # where does the prefill state error come from: the device gates or the scan itself
            pd = ttnn.linear(xd, core.w_in, dtype=ttnn.bfloat16, compute_kernel_config=core.ckc)
            g_dev, b_dev = core.gates(pd, T)
            gh, bh = ttnn.to_torch(g_dev).reshape(T, D.HEADS).float(), ttnn.to_torch(b_dev).reshape(T, D.HEADS).float()
            g_cpu, b_cpu = log_decay.reshape(T, D.HEADS), proj[:, b_col : b_col + D.HEADS].float().sigmoid()
            rec(ev="diag_gates", g_rel_max=float((gh - g_cpu).abs().max() / g_cpu.abs().max()), g_pcc=pcc(gh, g_cpu),
                beta_abs_max=float((bh - b_cpu).abs().max()), beta_pcc=pcc(bh, b_cpu))  # fmt: skip
            carry0 = core.new_carry()
            qd, kd, vd = ttnn.experimental.kda.qkv_causal_conv1d_silu(
                pd, carry0.history, *core.taps, D.QK_WIDTH, D.QK_WIDTH, D.VALUE_WIDTH, program_config=core.conv_pc,
                actual_start=core.actual_start, predecessor_carry=carry0.history,
            )  # fmt: skip
            from models.demos.blackhole.qwen4_35b_a3b.reference import _l2_norm

            # hypothesis: the scan op casts the L2-normalised k to bf16 before the recurrence (the state depends on k, v, g, beta only)
            truths["k_norm_bf16"] = gated_delta_recurrent(
                q, _l2_norm(k.float()).bfloat16(), v, log_decay, proj[:, b_col : b_col + D.HEADS].float().reshape(1, T, D.HEADS).sigmoid(), None,
                l2_normalize_qk=False,
            )[1].reshape(D.HEADS, D.HEAD_DIM, D.HEAD_DIM)  # fmt: skip
            rec(ev="diag_knorm", prefill_vs_k_norm_bf16=pcc(pre_state, truths["k_norm_bf16"]), prefill_vs_exact=pcc(pre_state, truths["beta_fp32"]),
                exact_vs_k_norm_bf16=pcc(truths["beta_fp32"], truths["k_norm_bf16"]))  # fmt: skip
            qh, kh, vh = (ttnn.to_torch(t).reshape(T, -1).bfloat16() for t in (qd, kd, vd))
            ref_qkv = (conv[:, : D.QK_WIDTH], conv[:, D.QK_WIDTH : 2 * D.QK_WIDTH], conv[:, 2 * D.QK_WIDTH :])
            rec(ev="diag_conv", **{n: dict(pcc=pcc(a, b), max_abs=float((a.float() - b.float()).abs().max()), ref_max=float(b.float().abs().max()),
                                           frac_unequal=float((a != b).float().mean())) for n, a, b in zip("qkv", (qh, kh, vh), ref_qkv)})  # fmt: skip
            qd_t = qh.reshape(1, T, D.QK_HEADS, D.HEAD_DIM).repeat_interleave(rep_, dim=2)
            kd_t = kh.reshape(1, T, D.QK_HEADS, D.HEAD_DIM).repeat_interleave(rep_, dim=2)
            truths["conv_op_inputs"] = gated_delta_recurrent(qd_t, kd_t, vh.reshape(1, T, D.HEADS, D.HEAD_DIM), log_decay,
                                                             proj[:, b_col : b_col + D.HEADS].float().reshape(1, T, D.HEADS).sigmoid(), None,
                                                             l2_normalize_qk=True)[1].reshape(D.HEADS, D.HEAD_DIM, D.HEAD_DIM)  # fmt: skip
            up32 = lambda t: ttnn.from_torch(
                t.reshape(1, T, D.HEADS).float().contiguous(),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )  # noqa: E731, fmt: skip
            for name, (gg, bb) in dict(dev_gates=(g_dev, b_dev), cpu_gates=(up32(g_cpu), up32(b_cpu))).items():
                _, st = ttnn.transformer.chunk_gated_delta_rule(
                    qd, kd, vd, gg, bb, initial_state=core.new_carry().state, output_final_state=True, output_head_major=True,
                    chunk_size=32, eye=core.consts[0], tril=core.consts[1], ones=core.consts[2], masks=core.consts[3], num_key_heads=D.QK_HEADS,
                )  # fmt: skip
                st = ttnn.to_torch(st).float().reshape(D.HEADS, D.HEAD_DIM, D.HEAD_DIM)
                for tn in ("beta_fp32", "conv_op_inputs"):
                    rec(ev="diag_scan", gates=name, truth=tn, pcc_vs_truth=pcc(st, truths[tn]), rel_max=float((st - truths[tn]).abs().max() / truths[tn].abs().max()))  # fmt: skip
        rec(**res)
        rc = 0 if res["passed"] else 3
        # ---- hand-off + continuation: the oracle continues, a fresh shard gets the prefill state
        # the other lanes of the target hold live (random) state that the hand-off must leave alone
        init = torch.randn(args.rows, D.HEADS, D.HEAD_DIM, D.HEAD_DIM, generator=g) * 0.1
        init[args.lane] = 0
        shard2 = L.GdnShard(mesh, unit, args.shard, rows=args.rows, init_state=init)
        t0 = time.perf_counter()
        core.hand_off(carry, shard2, args.lane, T)
        ttnn.synchronize_device(mesh)
        cold_ms = round((time.perf_counter() - t0) * 1e3, 1)
        worst, ln = 1.0, args.lane
        for name, fn in (
            ("write_lane", lambda: core.write_lane(carry.state, shard2.state, args.rows, ln)),
            ("hand_off", lambda: core.hand_off(carry, shard2, ln, T)),
        ):  # warm repeats (idempotent)
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            fn()
            ttnn.synchronize_device(mesh)
            rec(ev="warm_ms", what=name, ms=round((time.perf_counter() - t0) * 1e3, 2))
        others = [r for r in range(args.rows) if r != ln]
        st = shard2.state_host()
        rec(ev="hand_off", rows=args.rows, lane=ln, cold_ms=cold_ms, lane_bit_equal=bool(torch.equal(st[ln], pre_state)),
            others_untouched=bool(torch.equal(st[others], init[others])) if others else True)  # fmt: skip
        for i in range(args.steps):
            t = T + i
            a, b = decode_step(oracle, x_all[t], t), decode_step(shard2, x_all[t], t, ln)
            worst = min(worst, pcc(a, b))
            if i in (0, args.steps - 1):
                sa, sb = oracle.state_host()[0], shard2.state_host()[ln]
                rec(ev="follow", step=i, out_pcc=pcc(a, b), state_pcc=pcc(sa, sb))
        sa, sb = oracle.state_host()[0], shard2.state_host()[ln]
        fin = dict(ev="follow_done", steps=args.steps, out_pcc_min=worst, state_pcc=pcc(sa, sb))
        fin["passed"] = bool(fin["out_pcc_min"] >= 0.999 and fin["state_pcc"] >= 0.9999)
        rec(**fin)
        if not fin["passed"]:
            rc = 3
finally:
    ttnn.close_mesh_device(mesh)
    rec(ev="closed")
sys.exit(rc)
