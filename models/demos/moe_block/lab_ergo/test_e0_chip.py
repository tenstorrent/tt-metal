# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Lab E0: one chip's share of Ergo's routed MoE with generic ttnn ops, vs ergo_ref.

Galaxy 8x4 per-chip load: 8 local experts, R rows each (R = T * 8 / 256), x rows bf16, expert weights bfloat4_b
(LoFi), relu, square, matmul, rms_norm with weight g[e], times the route weight, then the weighted rows are summed
into tokens (a 0/1 one-hot matmul: a stand-in, the real combine is cross-chip).

Variants (E0_VARIANTS, comma list; default "loop,batched"):
  loop     per expert: matmul(up) -> relu -> square -> matmul(down) -> rms_norm(weight=g[e]) -> mul(route weight)
  fused    as loop, relu fused into the up matmul (activation="relu"), then square
  batched  all 8 experts in one op a stage: [8, R, H] @ [8, H, I] ..., rms_norm (no weight) -> mul(g [8,1,H]) -> mul(w)
Matmul program config: E0_MMCFG = "auto" (default, ttnn picks) | "mc<in0_block_w>" (MatmulMultiCoreReuseMultiCast
on the full grid, per_core_M/N from the grid, e.g. mc4) | "1d<in0_block_w>" (MatmulMultiCoreReuseMultiCast1D, x
mcast to every core, each core its N slice of the weights, e.g. 1d8). Program configs apply to the loop/fused variants.

Run (functional):  scripts/run_safe_pytest_fanout.sh --chip 0 models/demos/moe_block/lab_ergo/test_e0_chip.py -s
Run (perf):        scripts/run_safe_pytest_fanout.sh --chip 0 --slow --profile models/demos/moe_block/lab_ergo/test_e0_chip.py -s
then:              python models/demos/moe_block/lab_ergo/e0_parse.py <ops_perf_results csv>
"""
import math
import os
import time

import pytest
import torch
import ttnn

from models.demos.moe_block.lab_ergo.ergo_ref import chip_share_forward, chip_share_routing, make_expert_weights, pcc

H, I, N_LOC, E_TOTAL, K = 8192, 4096, 8, 256, 8
EPS = 1e-6
N_ITERS = int(os.environ.get("E0_ITERS", "6"))  # 1 warm-up + 5 measured

try:
    from tracy import signpost
except Exception:  # no tracy -> no-op
    def signpost(*a, **k):
        pass


_HOST = {}


def host_weights():
    """fp32 weights + bf4 host tensors (converted once a process)."""
    if "w" not in _HOST:
        t0 = time.time()
        up, down, g = make_expert_weights(N_LOC, H, I, seed=10)
        up_tt = [ttnn.from_torch(up[e], dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT) for e in range(N_LOC)]
        down_tt = [ttnn.from_torch(down[e], dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT) for e in range(N_LOC)]
        # the bf4-rounded weights, for a reference that isolates the kernels' error from the weights' quantization
        up_q = torch.stack([ttnn.to_torch(t).float() for t in up_tt])
        down_q = torch.stack([ttnn.to_torch(t).float() for t in down_tt])
        upb = ttnn.from_torch(up, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
        downb = ttnn.from_torch(down, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
        _HOST["w"] = dict(up=up, down=down, g=g, up_tt=up_tt, down_tt=down_tt, up_q=up_q, down_q=down_q, upb=upb, downb=downb)
        print(f"E0 host weights ready in {time.time() - t0:.1f} s")
    return _HOST["w"]


def n_tokens_for(R):
    T = R * E_TOTAL // K
    touched = T * (1 - (1 - N_LOC / E_TOTAL) ** K)  # tokens with >= 1 route on this chip
    return int(math.ceil(touched / 32) * 32)


def mm_cfg(kind, M, Kd, N, grid, act=None):
    """None (ttnn picks) or a program config. kind: auto | mc<in0_block_w> (2D mcast, M over rows, N over columns) |
    1d<in0_block_w> (1D, x mcast to all cores, each core a slice of N: per_core_N = ceil(Nt / cores))."""
    if kind == "auto":
        return None
    gx, gy = grid.x, grid.y
    Mt, Nt, Kt = M // 32, N // 32, Kd // 32
    in0_bw = int(kind[2:])
    assert Kt % in0_bw == 0
    if kind.startswith("mc"):
        per_m = max(1, math.ceil(Mt / gy))
        per_n = max(1, math.ceil(Nt / gx))
    elif kind.startswith("1d"):
        per_m = Mt
        per_n = max(1, math.ceil(Nt / (gx * gy)))
    else:
        raise ValueError(kind)
    out_sb_w = max(d for d in range(1, min(per_n, 8) + 1) if per_n % d == 0)
    out_sb_h = max(d for d in range(1, max(1, 8 // out_sb_w) + 1) if per_m % d == 0)
    if kind.startswith("mc"):
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(gx, gy), in0_block_w=in0_bw, out_subblock_h=out_sb_h,
            out_subblock_w=out_sb_w, per_core_M=per_m, per_core_N=per_n, transpose_mcast=False, fused_activation=act)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(gx, gy), in0_block_w=in0_bw, out_subblock_h=out_sb_h, out_subblock_w=out_sb_w,
        per_core_M=per_m, per_core_N=per_n, fuse_batch=True, fused_activation=act, mcast_in0=True)


@pytest.mark.parametrize("R", [int(r) for r in os.environ.get("E0_R", "160,320,640").split(",")])
def test_e0_chip(device, R):
    grid = device.compute_with_storage_grid_size()
    variants = os.environ.get("E0_VARIANTS", "loop,batched").split(",")
    mmkind = os.environ.get("E0_MMCFG", "auto")
    print(f"E0 R={R} grid={grid.x}x{grid.y} variants={variants} mmcfg={mmkind}")
    w = host_weights()
    n_tok = n_tokens_for(R)
    gen = torch.Generator().manual_seed(R)
    x_tok = torch.randn(n_tok, H, generator=gen).bfloat16().float()
    tok, wts = chip_share_routing(N_LOC, R, n_tok, K=K, seed=R + 1)
    wts = wts.bfloat16().float()

    ref = chip_share_forward(x_tok, tok, wts, w["up"], w["down"], w["g"], EPS)
    refq = chip_share_forward(x_tok, tok, wts, w["up_q"], w["down_q"], w["g"], EPS)

    dram = ttnn.DRAM_MEMORY_CONFIG
    lofi = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=False,
        packer_l1_acc=True)
    hifi2 = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True,
        packer_l1_acc=True)
    norm_ck = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
        packer_l1_acc=False)
    t_up = mm_cfg(mmkind, R, H, I, grid)
    t_up_relu = mm_cfg(mmkind, R, H, I, grid, act=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU))
    t_dn = mm_cfg(mmkind, R, I, H, grid)

    def dev(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=dram)

    x_e = [dev(ref["x"][e]) for e in range(N_LOC)]  # [R, H] rows as the dispatch would land them
    w_e = [dev(wts[e].unsqueeze(-1).expand(R, 32).contiguous()[:, :1]) for e in range(N_LOC)]  # [R, 1]
    g_e = [dev(w["g"][e].unsqueeze(0)) for e in range(N_LOC)]  # [1, H] TILE
    x_b = dev(ref["x"])  # [8, R, H]
    w_b = dev(wts.unsqueeze(-1))  # [8, R, 1]
    g_b = dev(w["g"].unsqueeze(1))  # [8, 1, H]
    # one-hot token <- route matrix, [n_tok, 8R], route weights NOT in it (applied by the mul)
    S = torch.zeros(n_tok, N_LOC * R)
    for e in range(N_LOC):
        S[tok[e], e * R + torch.arange(R)] = 1.0
    S_t = dev(S)

    need_loop = any(v in ("loop", "fused") for v in variants)
    up_d = [ttnn.to_device(t, device, memory_config=dram) for t in w["up_tt"]] if need_loop else None
    dn_d = [ttnn.to_device(t, device, memory_config=dram) for t in w["down_tt"]] if need_loop else None
    up_b = ttnn.to_device(w["upb"], device, memory_config=dram) if "batched" in variants else None
    dn_b = ttnn.to_device(w["downb"], device, memory_config=dram) if "batched" in variants else None

    def run_loop(fused):
        st = {k: [] for k in ("up", "act", "down", "norm", "weighted")}
        for e in range(N_LOC):
            if fused:
                u = ttnn.matmul(x_e[e], up_d[e], memory_config=dram, dtype=ttnn.bfloat16, compute_kernel_config=lofi,
                                program_config=t_up_relu, activation="relu" if t_up_relu is None else None)
                a = ttnn.square(u)
            else:
                u = ttnn.matmul(x_e[e], up_d[e], memory_config=dram, dtype=ttnn.bfloat16, compute_kernel_config=lofi,
                                program_config=t_up)
                r = ttnn.relu(u)
                a = ttnn.square(r)
            d = ttnn.matmul(a, dn_d[e], memory_config=dram, dtype=ttnn.bfloat16, compute_kernel_config=lofi,
                            program_config=t_dn)
            n = ttnn.rms_norm(d, epsilon=EPS, weight=g_e[e], memory_config=dram, compute_kernel_config=norm_ck)
            y = ttnn.mul(n, w_e[e], memory_config=dram)
            for k, v in (("up", u), ("act", a), ("down", d), ("norm", n), ("weighted", y)):
                st[k].append(v)
        Y = ttnn.concat(st["weighted"], dim=0, memory_config=dram)  # [8R, H]
        out = ttnn.matmul(S_t, Y, memory_config=dram, dtype=ttnn.bfloat16, compute_kernel_config=hifi2)
        return st, out

    def run_batched():
        u = ttnn.matmul(x_b, up_b, memory_config=dram, dtype=ttnn.bfloat16, compute_kernel_config=lofi)
        r = ttnn.relu(u)
        a = ttnn.square(r)
        d = ttnn.matmul(a, dn_b, memory_config=dram, dtype=ttnn.bfloat16, compute_kernel_config=lofi)
        n0 = ttnn.rms_norm(d, epsilon=EPS, memory_config=dram, compute_kernel_config=norm_ck)
        n = ttnn.mul(n0, g_b, memory_config=dram)
        y = ttnn.mul(n, w_b, memory_config=dram)
        Y = ttnn.reshape(y, (N_LOC * R, H))
        out = ttnn.matmul(S_t, Y, memory_config=dram, dtype=ttnn.bfloat16, compute_kernel_config=hifi2)
        return {"up": u, "act": a, "down": d, "norm": n, "weighted": y}, out

    for v in variants:
        for it in range(N_ITERS):
            signpost(f"E0 R={R} {v} {mmkind} it={it}")
            if v == "batched":
                st, out = run_batched()
            else:
                st, out = run_loop(fused=(v == "fused"))
            ttnn.synchronize_device(device)
            if it == 0:  # PCC on the warm-up's outputs
                row = []
                for k in ("up", "act", "down", "norm", "weighted"):
                    tt = st[k]
                    got = torch.stack([ttnn.to_torch(t).float() for t in tt]) if isinstance(tt, list) else ttnn.to_torch(tt).float()
                    got = got.reshape(ref[k].shape)
                    if k == "up" and v == "fused":  # the fused matmul's output is relu(up)
                        row.append(("up(relu)", pcc(got, ref[k].relu()), pcc(got, refq[k].relu())))
                        continue
                    row.append((k, pcc(got, ref[k]), pcc(got, refq[k])))
                got = ttnn.to_torch(out).float()[:n_tok]
                row.append(("final", pcc(got, ref["final"]), pcc(got, refq["final"])))
                print(f"E0_PCC R={R} {v} {mmkind}: " + "  ".join(f"{k} {a:.5f}/{b:.5f}" for k, a, b in row))
                for k, a, b in row:
                    assert b > 0.98, f"{v} {k} pcc(bf4 ref) {b}"
            for t in (st[k] if isinstance(st[k], list) else [st[k]] for k in st):
                for tt in t:
                    ttnn.deallocate(tt)
            ttnn.deallocate(out)
            ttnn.ReadDeviceProfiler(device)
        signpost(f"E0 end R={R} {v}")
