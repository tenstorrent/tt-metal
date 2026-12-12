# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level cases for ttnn.experimental.conv3d (Wan2.2 VAE), 1.0 vs 2.0 compute kernel.

Usage: compare.py kernel --case tools/llk2_regen/compare/cases/conv3d.py:<FUNC> --out r.json
       timing.py kernel --case tools/llk2_regen/compare/cases/conv3d.py:<FUNC> --out t.json

One case per traced kernel variant, named v_<8 hex of its kernels.json id> (v_4d5c31d9, ...): the traced per-device
input shape (N, T, H, W, C, bf16 row-major, DRAM), weight [k^3 * C_in, C_out] prepared with the variant's C_in_block,
bias [1, C_out], the variant's C_in/C_out/T/H/W blocking, HiFi2, fp32 Dest, the device's full compute grid. These
reproduce the traced compile-time args, so the case reaches exactly that kernel id (meta["kernel_id"]).
s_<hex> is the same variant on one spatial block (T/H/W_out = the blocking; channels, blocking and C_in/C_out block
counts unchanged): the same compile-time switches with smaller T/H/W_out args, for ttsim.
REGEN_CONV3D_NEG=1 (B side only, negative control) negates output channel 0 of the weight B reads, so B must fail.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import ttnn  # noqa: E402

# (id hex, input N T H W C, C_out, kernel, C_in_block, C_out_block, (T, H, W)_out_block) per traced variant, from
# $REGEN_DATA/<run>/evidence/kernel:conv3d/variants.json (kernel from the weight rows and the T/H/W shrink; padding 0).
VARIANTS = [
    ("4d5c31d9", (1, 3, 32, 54, 384), 384, (3, 3, 3), 96, 96, (1, 8, 4)),  # fp32 partials, 4 C_in blocks
    ("76cd6966", (1, 6, 242, 418, 96), 96, (3, 3, 3), 96, 96, (1, 8, 8)),  # bf16, M_t 2
    ("284a89f1", (1, 6, 122, 210, 192), 192, (3, 3, 3), 96, 96, (1, 8, 4)),  # fp32 partials, 2 C_in blocks
    ("b7b6f27b", (1, 4, 62, 106, 384), 384, (3, 3, 3), 96, 96, (1, 8, 4)),
    ("2c48bd15", (1, 6, 242, 418, 96), 3, (3, 3, 3), 96, 32, (1, 16, 8)),  # streamed output, N_t 1, M_t 4
    ("087aa328", (1, 4, 242, 418, 192), 96, (1, 3, 3), 192, 96, (1, 4, 8)),  # K_t 54
    ("c590eeff", (1, 4, 60, 104, 384), 768, (3, 1, 1), 384, 32, (1, 1, 1)),  # one patch per block, N_t 1, K_t 36
    ("f4932865", (1, 4, 122, 210, 384), 192, (1, 3, 3), 192, 96, (1, 32, 4)),  # fp32 partials, M_t 4
    ("9d5d2817", (1, 2, 62, 106, 384), 192, (1, 3, 3), 192, 96, (1, 32, 4)),
    ("b85c174b", (1, 3, 30, 52, 384), 768, (3, 1, 1), 384, 32, (1, 1, 1)),
    ("f6bcf288", (1, 4, 62, 106, 192), 384, (3, 3, 3), 64, 128, (1, 8, 4)),  # fp32 partials, N_t 4, 3 C_in blocks
    ("986b36f4", (1, 3, 32, 54, 32), 384, (3, 3, 3), 32, 96, (1, 2, 32)),  # K_t 27
    ("d803e2c7", (1, 3, 242, 418, 96), 96, (3, 3, 3), 96, 96, (1, 8, 8)),
    ("3652d634", (1, 3, 122, 210, 192), 192, (3, 3, 3), 96, 96, (1, 8, 4)),
    ("76d79396", (1, 3, 62, 106, 384), 384, (3, 3, 3), 96, 96, (1, 8, 4)),
    ("2c3121d5", (1, 1, 242, 418, 192), 96, (1, 3, 3), 192, 96, (1, 4, 8)),
    ("2fa4e766", (1, 3, 242, 418, 96), 3, (3, 3, 3), 96, 32, (1, 16, 8)),
    ("0b32bf7d", (1, 3, 62, 106, 192), 384, (3, 3, 3), 64, 128, (1, 8, 4)),
    ("304ca022", (1, 1, 122, 210, 384), 192, (1, 3, 3), 192, 96, (1, 32, 4)),
    ("cf69405c", (1, 1, 62, 106, 384), 192, (1, 3, 3), 192, 96, (1, 32, 4)),
]
BY_ID = {v[0]: v for v in VARIANTS}


def _ckc():
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )


def _conv_case(dev, seed, vid, one_block=False):
    _, (n, t, h, w, c), c_out, k, cin_b, cout_b, (tb, hb, wb) = BY_ID[vid]
    if one_block:  # one spatial block: the same switches, smaller T/H/W_out
        t, h, w = tb + k[0] - 1, hb + k[1] - 1, wb + k[2] - 1
    g = torch.Generator().manual_seed(seed)
    x_t = torch.randn((n, t, h, w, c), generator=g)
    fan_in = c * k[0] * k[1] * k[2]
    w_t = torch.randn((c_out, c) + tuple(k), generator=g) * fan_in**-0.5
    b_t = torch.randn((1, c_out), generator=g) * 0.1
    w_neg_t = w_t.clone()
    w_neg_t[0] = -w_neg_t[0]

    x = ttnn.from_torch(
        x_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    def prep_w(wt):
        tw = ttnn.from_torch(wt, dtype=ttnn.bfloat16, pad_value=0)
        return ttnn.experimental.prepare_conv3d_weights(
            weight_tensor=tw, groups=1, C_in_block=cin_b, alignment=32, device=dev
        )

    wd = prep_w(w_t)
    wd_neg = prep_w(w_neg_t)
    bd = ttnn.from_torch(
        b_t,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        pad_value=0,
    )
    grid = dev.compute_with_storage_grid_size()
    cfg = ttnn.Conv3dConfig(
        weights_dtype=ttnn.bfloat16,
        output_layout=ttnn.ROW_MAJOR_LAYOUT,
        T_out_block=tb,
        W_out_block=wb,
        H_out_block=hb,
        C_out_block=cout_b,
        C_in_block=cin_b,
        compute_with_storage_grid_size=grid,
    )

    def launch():
        weight = wd_neg if os.environ.get("REGEN_CONV3D_NEG") == "1" else wd
        return ttnn.experimental.conv3d(
            input_tensor=x,
            weight_tensor=weight,
            bias_tensor=bd,
            device=dev,
            config=cfg,
            output_channels=c_out,
            kernel_size=k,
            stride=(1, 1, 1),
            padding=(0, 0, 0),
            padding_mode="zeros",
            dtype=ttnn.bfloat16,
            groups=1,
            compute_kernel_config=_ckc(),
        )

    def run():
        out = launch()
        o = ttnn.to_torch(out)
        ttnn.deallocate(out)
        return o

    meta = {
        "op": "Conv3dDeviceOperation",
        "kernel_id": f"conv3d_compute_{vid}",
        "traced_shape": not one_block,
        "input": [n, t, h, w, c],
        "c_out": c_out,
        "kernel": list(k),
        "C_in_block": cin_b,
        "C_out_block": cout_b,
        "out_block": [tb, hb, wb],
        "grid": [grid.x, grid.y],
    }
    return {"run": run, "launch": launch, "meta": meta}


def _make(vid, one_block):
    def f(dev, seed):
        return _conv_case(dev, seed, vid, one_block)

    f.__name__ = ("s_" if one_block else "v_") + vid
    return f


for _v in VARIANTS:
    globals()["v_" + _v[0]] = _make(_v[0], False)
    globals()["s_" + _v[0]] = _make(_v[0], True)


# Review cases (forms the traced variants do not reach), small enough for ttsim:
# (input N T H W C, C_out, kernel, C_in_block, C_out_block, (T, H, W)_out_block, bias, grid or None for the full grid).
EXTRA = {
    # bias off, one C_in block (no reduction CBs), bf16 partials, M_t 2
    "r_nobias": ((1, 3, 10, 10, 32), 96, (3, 3, 3), 32, 96, (1, 8, 8), False, None),
    # bias off, 2 C_in blocks: fp32 partials reduced over workers
    "r_nobias_red": ((1, 3, 10, 6, 64), 96, (3, 3, 3), 32, 96, (1, 8, 4), False, None),
    # partial last tile row with M_t 2 (40 patches), several spatial blocks on one core
    "r_partial": ((1, 4, 12, 10, 32), 64, (3, 3, 3), 32, 64, (1, 5, 8), True, (1, 1)),
    # K_t 1 (1x1x1 kernel, C_in_block 32): not ported, must keep 1.0 (LLK2_SWITCH_MISS) and match it
    "r_k1": ((1, 1, 8, 8, 32), 64, (1, 1, 1), 32, 64, (1, 4, 8), True, None),
}


def _extra_case(dev, seed, name):
    (n, t, h, w, c), c_out, k, cin_b, cout_b, (tb, hb, wb), bias, grid = EXTRA[name]
    g = torch.Generator().manual_seed(seed)
    x_t = torch.randn((n, t, h, w, c), generator=g)
    w_t = torch.randn((c_out, c) + tuple(k), generator=g) * (c * k[0] * k[1] * k[2]) ** -0.5
    b_t = torch.randn((1, c_out), generator=g) * 0.1
    x = ttnn.from_torch(
        x_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    wd = ttnn.experimental.prepare_conv3d_weights(
        weight_tensor=ttnn.from_torch(w_t, dtype=ttnn.bfloat16, pad_value=0),
        groups=1,
        C_in_block=cin_b,
        alignment=32,
        device=dev,
    )
    bd = (
        ttnn.from_torch(
            b_t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            pad_value=0,
        )
        if bias
        else None
    )
    gr = ttnn.CoreCoord(*grid) if grid is not None else dev.compute_with_storage_grid_size()
    cfg = ttnn.Conv3dConfig(
        weights_dtype=ttnn.bfloat16,
        output_layout=ttnn.ROW_MAJOR_LAYOUT,
        T_out_block=tb,
        W_out_block=wb,
        H_out_block=hb,
        C_out_block=cout_b,
        C_in_block=cin_b,
        compute_with_storage_grid_size=gr,
    )

    def launch():
        return ttnn.experimental.conv3d(
            input_tensor=x,
            weight_tensor=wd,
            bias_tensor=bd,
            device=dev,
            config=cfg,
            output_channels=c_out,
            kernel_size=k,
            stride=(1, 1, 1),
            padding=(0, 0, 0),
            padding_mode="zeros",
            dtype=ttnn.bfloat16,
            groups=1,
            compute_kernel_config=_ckc(),
        )

    def run():
        out = launch()
        o = ttnn.to_torch(out)
        ttnn.deallocate(out)
        return o

    meta = {"op": "Conv3dDeviceOperation", "review_case": name, "expect_miss": name == "r_k1", "grid": [gr.x, gr.y]}
    return {"run": run, "launch": launch, "meta": meta}


def _make_extra(name):
    def f(dev, seed):
        return _extra_case(dev, seed, name)

    f.__name__ = name
    return f


for _n in EXTRA:
    globals()[_n] = _make_extra(_n)
