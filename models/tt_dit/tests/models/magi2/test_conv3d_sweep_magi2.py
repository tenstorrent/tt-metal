# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""conv3d blocking sweep for TurboVAED's convs at the production size (refined 1088x1920, a 7-latent-frame middle
chunk, H over 4 and W over 8 devices), HiFi4 / fp32 accumulation as the decoder runs them, on one chip. Per shape:
the current blocking (vae_turbo_magi2._BLOCKINGS) and up to MAGI2_SWEEP_N candidates (H_block * W_block = 32, T_block
near 4-7, the larger C_in / C_out blocks first), each timed on device by trace (bruteforce_conv3d_sweep._trace_us).
Writes <MAGI2_OUTPUT>/conv3d_sweep/<shape>.json and logs "SWEEP <shape> ...".

Input dims are per device with the halo / time padding the conv3d op sees (persistent-padded path: T + 2, H + 2,
W + 2 for 3x3x3)."""

from __future__ import annotations

import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.vae.vae_turbo_magi2 import _BLOCKINGS
from models.tt_dit.tests.models.wan2_2 import bruteforce_conv3d_sweep as bf
from models.tt_dit.utils.conv3d import aligned_channels

# (name, C_in, C_out, kernel, T_in, H_in, W_in) per device, in FLOP order (largest first)
# Middle chunk of the shipped config (first_chunk_size 7, step_size 7): 9 latent frames -> 36 output frames.
SHAPES = [
    ("up1_res_256", 256, 256, (3, 3, 3), 38, 70, 62),
    ("up2_res_128", 128, 128, (3, 3, 3), 38, 138, 122),
    ("up0_res_512", 512, 512, (3, 3, 3), 20, 36, 32),
    ("up3_res_64", 64, 64, (3, 3, 3), 38, 138, 122),
    ("up2_in_256to128", 256, 128, (3, 3, 3), 38, 70, 62),
    ("up3_in_128to64", 128, 64, (3, 3, 3), 38, 138, 122),
    ("mid_res_512", 512, 512, (3, 3, 3), 11, 19, 17),
    ("up1_sp_256", 256, 256, (1, 3, 3), 36, 70, 62),
    ("up2_sp_128", 128, 128, (1, 3, 3), 36, 138, 122),
    ("up1_in_512to256", 512, 256, (3, 3, 3), 20, 36, 32),
    ("up0_sp_512", 512, 512, (1, 3, 3), 18, 36, 32),
    ("conv_out_64to32", 64, 32, (3, 3, 3), 38, 138, 122),
    ("up1_tconv_256", 256, 512, (3, 1, 1), 20, 34, 30),
    ("up0_tconv_512", 512, 1024, (3, 1, 1), 11, 17, 15),
    ("conv_in_64to512", 64, 512, (3, 3, 3), 11, 19, 17),
]

ONE_CHIP = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((1, 1), {"l1_small_size": 32768, "trace_region_size": bf.TRACE_REGION_SIZE}, id="1x1")],
    indirect=True,
)


@pytest.mark.timeout(1500)
def test_conv3d_sweep_parallel():
    """MAGI2_SWEEP_PARALLEL=1: every shape at once, one pytest process per shape on its own chip of the Galaxy
    (TT_VISIBLE_DEVICES=<i>), logs in /tmp; then the per-shape results. Opens no device itself."""
    if os.environ.get("MAGI2_SWEEP_PARALLEL") != "1":
        pytest.skip("set MAGI2_SWEEP_PARALLEL=1")
    import subprocess
    import sys

    only = os.environ.get("MAGI2_SWEEP_ONLY")
    names = [s[0] for s in SHAPES if not only or s[0] in only.split(",")]
    procs = []
    for i, name in enumerate(names):
        env = {**os.environ, "TT_VISIBLE_DEVICES": str(i), "MAGI2_SWEEP_ONLY": name}
        env.pop("MAGI2_SWEEP_PARALLEL")
        log = open(f"/tmp/magi2_sweep_{name}.log", "w")
        cmd = [sys.executable, "-m", "pytest", f"{__file__}::test_conv3d_sweep", "-k", name, "-s", "--timeout=900"]
        procs.append((name, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
        time.sleep(5)  # stagger device opens
    t0 = time.time()
    while any(p.poll() is None for _, p, _ in procs) and time.time() - t0 < 1300:
        time.sleep(30)
        logger.info(f"SWEEP PARALLEL {sum(p.poll() is None for _, p, _ in procs)} running after {time.time() - t0:.0f} s")
    out = os.path.join(os.environ.get("MAGI2_OUTPUT", "magi2_output"), "conv3d_sweep")
    for name, p, log in procs:
        if p.poll() is None:
            p.kill()
        log.close()
        path = os.path.join(out, f"{name}.json")
        if os.path.exists(path):
            with open(path) as f:
                s = json.load(f)
            logger.info(f"SWEEP RESULT {name}: current {s['current']} {s['current_us']} us -> best {s['best']} "
                        f"{s['best_us']:.0f} us ({s['flops'] / s['best_us'] / 1e6:.1f} TFLOP/s), x{s['speedup']}")  # fmt: skip
        else:
            tail = open(f"/tmp/magi2_sweep_{name}.log").read()[-600:]
            logger.warning(f"SWEEP RESULT {name}: no result, rc {p.returncode}: {tail}")


def _candidates(c_in, c_out, kernel, t_in, h_in, w_in, n):
    combos = bf.build_all_blockings(c_in, c_out, kernel, h_in, w_in, t_in, max_t_block=8, hw_product=32)
    t_out = t_in - (kernel[0] - 1)

    def priority(c):
        cin, cout, t, h, w = c
        waste = (-t_out) % t / t_out  # idle fraction of the last T block
        return (round(waste, 2) > 0.15, -cin, -cout, abs(t - 5), abs(h - w))

    return sorted(combos, key=priority)[:n]


@ONE_CHIP
@pytest.mark.parametrize(("name", "c_in", "c_out", "kernel", "t_in", "h_in", "w_in"), SHAPES, ids=[s[0] for s in SHAPES])
@pytest.mark.timeout(900)
def test_conv3d_sweep(mesh_device, name, c_in, c_out, kernel, t_in, h_in, w_in):
    if os.environ.get("MAGI2_SWEEP_ONLY") and name not in os.environ["MAGI2_SWEEP_ONLY"].split(","):
        pytest.skip("not in MAGI2_SWEEP_ONLY")
    n = int(os.environ.get("MAGI2_SWEEP_N", 24))
    budget = float(os.environ.get("MAGI2_SWEEP_BUDGET_S", 720))
    device = mesh_device
    grid = device.compute_with_storage_grid_size()
    ckc = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )  # fmt: skip
    cin_pad, cout_pad = aligned_channels(c_in), max(32, c_out)
    torch.manual_seed(0)
    x = ttnn.from_torch(torch.randn(1, t_in, h_in, w_in, cin_pad), device=device, dtype=ttnn.bfloat16,
                        layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    w = torch.randn(cout_pad, cin_pad, *kernel)
    b = ttnn.from_torch(torch.randn(1, cout_pad), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    weights = {}

    def weight(cin_blk):
        if cin_blk not in weights:
            wt = ttnn.from_torch(w, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            weights[cin_blk] = ttnn.experimental.prepare_conv3d_weights(weight_tensor=wt, C_in_block=cin_blk, device=device)
        return weights[cin_blk]

    def timed(blk, iters):
        cin_blk, cout_blk, t_blk, h_blk, w_blk = blk
        cfg = ttnn.Conv3dConfig(weights_dtype=ttnn.bfloat16, output_layout=ttnn.ROW_MAJOR_LAYOUT, T_out_block=t_blk,
                                W_out_block=w_blk, H_out_block=h_blk, C_out_block=cout_blk, C_in_block=cin_blk,
                                compute_with_storage_grid_size=grid)  # fmt: skip
        args = (device, x, weight(cin_blk), b, cfg, cout_pad, kernel, (1, 1, 1), (0, 0, 0), ckc)
        return bf._trace_us(args, iters, executes=2 if iters > 2 else 1)

    flops = 2 * c_in * c_out * kernel[0] * kernel[1] * kernel[2] * (t_in - kernel[0] + 1) * (h_in - kernel[1] + 1) * (
        w_in - kernel[2] + 1
    )
    current = _BLOCKINGS.get((cin_pad, cout_pad, kernel))
    # also time the LTX-style guesses measured on the Galaxy (job 253894) next to the sweep's candidates
    seeds = {(512, 512): (64, 256, 1, 16, 2), (256, 256): (64, 256, 1, 16, 2), (512, 256): (64, 256, 1, 16, 2),
             (128, 128): (128, 64, 6, 2, 16), (128, 64): (128, 64, 6, 2, 16), (64, 64): (64, 64, 6, 2, 16),
             (64, 32): (64, 32, 6, 2, 16)}  # fmt: skip
    seed = seeds.get((cin_pad, cout_pad)) if kernel == (3, 3, 3) else None
    results, t_start = [], time.time()
    base_us = None
    if current is not None:
        try:
            base_us = timed(current, 5)
            results.append({"blocking": list(current), "us": base_us, "current": True})
            logger.info(f"SWEEP {name} current {current}: {base_us:.0f} us ({flops / base_us / 1e6:.1f} TFLOP/s)")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"SWEEP {name} current {current} failed: {e}")
    best = (base_us or float("inf"), current)
    for blk in ([seed] if seed else []) + _candidates(c_in, c_out, kernel, t_in, h_in, w_in, n):
        if tuple(blk) == tuple(current or ()):
            continue
        if time.time() - t_start > budget:
            logger.info(f"SWEEP {name}: time budget reached")
            break
        try:
            probe = timed(blk, 2)
            if probe > 1.5 * best[0]:
                results.append({"blocking": list(blk), "us": probe, "status": "slow"})
                continue
            us = timed(blk, 5)
        except Exception as e:  # noqa: BLE001
            results.append({"blocking": list(blk), "us": None, "status": f"fail: {str(e)[:120]}"})
            continue
        results.append({"blocking": list(blk), "us": us})
        if us < best[0]:
            best = (us, blk)
            logger.info(f"SWEEP {name} new best {blk}: {us:.0f} us ({flops / us / 1e6:.1f} TFLOP/s)")
    summary = {"name": name, "shape": [c_in, c_out, list(kernel), t_in, h_in, w_in], "flops": flops,
               "current": list(current) if current else None, "current_us": base_us, "best": list(best[1]) if best[1] else None,
               "best_us": best[0], "speedup": (base_us / best[0]) if base_us else None,
               "elapsed_s": time.time() - t_start, "results": results}  # fmt: skip
    out = os.path.join(os.environ.get("MAGI2_OUTPUT", "magi2_output"), "conv3d_sweep")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{name}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    logger.info(f"SWEEP RESULT {name}: current {current} {base_us} us -> best {best[1]} {best[0]:.0f} us")
