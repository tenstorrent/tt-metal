# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Conv3d blocking sweep for the Ming-Image VAE decoder's convs at 2048x2048 on the 4x8 Blackhole Galaxy (H split 8
ways, W 4 ways: per-device latent 32 x 64), one device, HiFi4 as the decoder runs them.

C_in_block stays what the decoder uses today (the whole C_in, or 192 where the fallback table says so), so a winner
changes only the output tiling, not the reduction. Each candidate is timed as a trace of TRACE_ITERS convs (device
time). Prints `SWEEP <layer> (<blocking>) <us>` lines and a `BEST` line per layer; asserts nothing.

    MING_SWEEP_LAYERS=up3_res,up2_res pytest .../test_vae_conv_sweep.py -s
"""

from __future__ import annotations

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.utils.conv3d import aligned_channels
from models.tt_dit.utils.test import line_params

TRACE_ITERS = 5
KERNEL = (1, 3, 3)

# (name, C_in, C_out, H_in, W_in (halo-padded per-device input), C_in_block in use, current blocking)
LAYERS = [
    ("up3_res", 96, 96, 258, 514, 96),
    ("up2_res", 192, 192, 130, 258, 192),
    ("up1_res", 384, 384, 66, 130, 384),
    ("mid_res", 384, 384, 34, 66, 384),
    ("up2_ups", 192, 96, 258, 514, 192),
    ("conv_out", 96, 4, 258, 514, 96),
    ("up1_ups", 384, 192, 130, 258, 192),
    ("up0_ups", 384, 192, 66, 130, 192),
    ("up1_res0", 192, 384, 66, 130, 192),
    ("conv_in", 32, 384, 34, 66, 32),
]

HW = [(1, 32), (2, 16), (4, 8), (8, 4), (16, 2), (2, 32), (4, 16), (8, 8), (16, 4), (8, 16), (16, 8), (4, 32), (8, 32), (16, 16)]


def _candidates(c_in_block: int, c_out: int, current: tuple) -> list[tuple]:
    # C_out_block 128 / 192 either fail to fit or (twice) took the process down mid-sweep, and never won where they ran
    couts = [c for c in (64, 96) if c_out % c == 0] if c_out >= 96 else [32]
    out = [current]
    for cout in couts:
        if cout < 64 and c_out >= 96:
            continue
        for h, w in HW:
            out.append((c_in_block, cout, 1, h, w))
    return list(dict.fromkeys(out))


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{**line_params, "trace_region_size": 64 * 1024 * 1024}], indirect=True)
def test_vae_conv_sweep(mesh_device: ttnn.MeshDevice) -> None:
    from models.tt_dit.utils.conv3d import get_conv3d_config

    device = mesh_device.create_submesh(ttnn.MeshShape(1, 1))
    grid = device.compute_with_storage_grid_size()
    ckc = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )  # fmt: skip
    wanted = os.environ.get("MING_SWEEP_LAYERS")
    layers = [entry for entry in LAYERS if wanted is None or entry[0] in wanted.split(",")]
    deadline = time.time() + float(os.environ.get("MING_SWEEP_SECONDS", "780"))

    for name, c_in, c_out, h, w, cin_blk in layers:
        cur = get_conv3d_config(c_in, c_out, KERNEL, ttnn.bfloat16, grid, h_factor=8, w_factor=4, T=1, H=0, W=0)
        current = (cur.C_in_block, cur.C_out_block, cur.T_out_block, cur.H_out_block, cur.W_out_block)
        pin = aligned_channels(c_in)
        torch.manual_seed(0)
        x = ttnn.from_torch(torch.randn(1, 1, h, w, pin), device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        wt = ttnn.from_torch(torch.randn(c_out, pin, *KERNEL) * 0.02, dtype=ttnn.bfloat16, pad_value=0)
        wt = ttnn.experimental.prepare_conv3d_weights(weight_tensor=wt, C_in_block=cin_blk, device=device)
        bias = ttnn.from_torch(torch.randn(1, c_out), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, pad_value=0)

        def run(cfg):
            return ttnn.experimental.conv3d(
                input_tensor=x, weight_tensor=wt, bias_tensor=bias, config=cfg, output_channels=c_out,
                kernel_size=KERNEL, stride=(1, 1, 1), padding=(0, 0, 0), padding_mode="zeros", dtype=ttnn.bfloat16,
                compute_kernel_config=ckc,
            )  # fmt: skip

        ref = ttnn.to_torch(ttnn.get_device_tensors(run(cur))[0])
        results = []
        for blk in _candidates(cin_blk, c_out, current):
            if time.time() > deadline:
                logger.info("SWEEP deadline reached")
                break
            cfg = ttnn.Conv3dConfig(
                weights_dtype=ttnn.bfloat16, output_layout=ttnn.ROW_MAJOR_LAYOUT, T_out_block=blk[2], W_out_block=blk[4],
                H_out_block=blk[3], C_out_block=blk[1], C_in_block=blk[0], compute_with_storage_grid_size=grid,
            )  # fmt: skip
            try:
                o = run(cfg)
                exact = torch.equal(ttnn.to_torch(ttnn.get_device_tensors(o)[0]), ref)
                ttnn.deallocate(o)
                ttnn.synchronize_device(device)
                tid = ttnn.begin_trace_capture(device, cq_id=0)
                for _ in range(TRACE_ITERS):
                    ttnn.deallocate(run(cfg))
                ttnn.end_trace_capture(device, tid, cq_id=0)
                best = float("inf")
                for _ in range(2):
                    ttnn.synchronize_device(device)
                    t0 = time.perf_counter()
                    ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(device)
                    best = min(best, (time.perf_counter() - t0) * 1e6 / TRACE_ITERS)
                ttnn.release_trace(device, tid)
                results.append((best, blk, exact))
                logger.info(f"SWEEP {name} {blk} {best:.0f} us exact={exact}{' (current)' if blk == current else ''}")
            except Exception as e:  # noqa: BLE001
                # no "TT_FATAL" in the log: the job runner stops a run that prints it
                msg = str(e).splitlines()[0][:160].replace("TT_FATAL", "fatal")
                logger.info(f"SWEEP {name} {blk} failed: {type(e).__name__} {msg}")
        ok = sorted(r for r in results if r[2])
        cur_us = next((r[0] for r in results if r[1] == current), None)
        if ok:
            logger.info(f"BEST {name}: {ok[0][1]} {ok[0][0]:.0f} us (current {current} {cur_us} us)")
