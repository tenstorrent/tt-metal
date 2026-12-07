# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Program-cache growth of the prefill RMSNorm forms under a changing L1 occupancy (scratch probe): the same shapes
run while different L1 tensors are held; a form whose programmes depend on the live allocator compiles new ones."""

import torch
import ttnn
from loguru import logger

from models.demos.gpt_oss.demo.dflash_demo import parametrize_dflash_mesh

H = 2880


def _composite_mean(x, w, eps=1e-5):
    xf = ttnn.typecast(x, ttnn.float32)
    sq = ttnn.multiply(xf, xf)
    ms = ttnn.mean(sq, dim=-1, keepdim=True)
    sq.deallocate(True)
    a = ttnn.add(ms, eps)
    ms.deallocate(True)
    r = ttnn.rsqrt(a)
    a.deallocate(True)
    y0 = ttnn.multiply(xf, r)
    xf.deallocate(True)
    r.deallocate(True)
    y = ttnn.multiply(y0, w, dtype=ttnn.bfloat16)
    y0.deallocate(True)
    return y


def _composite_matmul(x, w, ones, eps=1e-5):
    """Mean of squares as a matmul with a [H, 32] column of 1 / H (every output column the same)."""
    xf = ttnn.typecast(x, ttnn.float32)
    sq = ttnn.multiply(xf, xf)
    ms = ttnn.matmul(sq, ones, dtype=ttnn.float32)
    sq.deallocate(True)
    ms1 = ttnn.slice(ms, [0, 0, 0, 0], [1, 1, ms.shape[2], 1])
    ms.deallocate(True)
    a = ttnn.add(ms1, eps)
    ms1.deallocate(True)
    r = ttnn.rsqrt(a)
    a.deallocate(True)
    y0 = ttnn.multiply(xf, r)
    xf.deallocate(True)
    r.deallocate(True)
    y = ttnn.multiply(y0, w, dtype=ttnn.bfloat16)
    y0.deallocate(True)
    return y


_CK = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                      fp32_dest_acc_en=True, packer_l1_acc=False)  # fmt: skip


def _bf16_matmul(x, w_bf, col, eps=1e-5):
    """BF16 traffic: squares in BF16, the mean accumulated in FP32 by the matmul, the scale applied in BF16."""
    sq = ttnn.multiply(x, x)
    ms = ttnn.matmul(sq, col, dtype=ttnn.float32, compute_kernel_config=_CK)
    sq.deallocate(True)
    m1 = ttnn.slice(ms, [0, 0, 0, 0], [1, 1, ms.shape[2], 1])
    ms.deallocate(True)
    a = ttnn.add(m1, eps)
    m1.deallocate(True)
    r = ttnn.rsqrt(a)
    a.deallocate(True)
    y0 = ttnn.multiply(x, r, dtype=ttnn.bfloat16)
    r.deallocate(True)
    y = ttnn.multiply(y0, w_bf)
    y0.deallocate(True)
    return y


def _fp32_in(x, w, ck):
    xf = ttnn.typecast(x, ttnn.float32)
    y = ttnn.rms_norm(xf, weight=w, epsilon=1e-5, compute_kernel_config=ck, dtype=ttnn.bfloat16)
    xf.deallocate(True)
    return y


def _err(y, ref):
    """max abs error, mean abs error, and the share of outputs that differ from the BF16-rounded reference"""
    d = ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float()
    return (f"max {(d - ref).abs().max():.3g} mean {(d - ref).abs().mean():.3g} "
            f"bf16-mismatch {(d != ref.bfloat16().float()).float().mean():.3f}")  # fmt: skip


_KEEP = []


def _keep(t):
    """(the stats tensor of the previous pre_post call is freed when the next one is made)"""
    while _KEEP:
        _KEEP.pop().deallocate(True)
    _KEEP.append(t)
    return t


def _timed(mesh_device, fn, n=20):
    import time
    fn().deallocate(True)
    ttnn.synchronize_device(mesh_device)
    t = time.perf_counter()
    for _ in range(n):
        fn().deallocate(True)
    ttnn.synchronize_device(mesh_device)
    return (time.perf_counter() - t) / n * 1e3


@parametrize_dflash_mesh()
def test_norm_progcache(mesh_device, device_params):
    rep = ttnn.ReplicateTensorToMesh(mesh_device)
    torch.manual_seed(0)
    xt = torch.randn(1, 1, 8192, H) * 3
    wt = torch.rand(1, 1, 1, H) + 0.5
    x = ttnn.from_torch(xt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=rep)
    w = ttnn.from_torch(wt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=rep)
    w_rm = ttnn.from_torch(wt.reshape(1, 1, H // 32, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                           device=mesh_device, mesh_mapper=rep)  # fmt: skip
    w_bf = ttnn.from_torch(wt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=rep)
    col = ttnn.from_torch(torch.full((1, 1, H, 32), 1.0 / H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                          device=mesh_device, mesh_mapper=rep)  # fmt: skip
    w_tile = __import__("models.demos.gpt_oss.tt.rms_norm", fromlist=["x"]).tile_weight(w_rm)
    ones = ttnn.from_torch(torch.full((1, 1, H, 32), 1.0 / H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                           device=mesh_device, mesh_mapper=rep)  # fmt: skip
    xt = xt.bfloat16().float()
    ref = xt * torch.rsqrt(xt.pow(2).mean(-1, keepdim=True) + 1e-5) * wt
    ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                          fp32_dest_acc_en=True, packer_l1_acc=False)  # fmt: skip
    forms = {
        "composite_mean": lambda: _composite_mean(x, w),
        "composite_matmul": lambda: _composite_matmul(x, w, ones),
        "bf16_matmul": lambda: _bf16_matmul(x, w_bf, col),
        "pre_post": lambda: ttnn.rms_norm_post_all_gather(
            x, _keep(ttnn.rms_norm_pre_all_gather(x, compute_kernel_config=ck, dtype=ttnn.bfloat16)), epsilon=1e-5,
            weight=w_rm, compute_kernel_config=ck, dtype=ttnn.bfloat16),
        "rms_norm_tile_gamma": lambda: ttnn.rms_norm(x, weight=w_tile, epsilon=1e-5, compute_kernel_config=ck),
        "rms_norm_tile_gamma_fp32": lambda: ttnn.rms_norm(x, weight=w, epsilon=1e-5, compute_kernel_config=ck),
        "rms_norm_fp32_in": lambda: _fp32_in(x, w_tile, ck),
        "rms_norm": lambda: ttnn.rms_norm(x, weight=w_rm, epsilon=1e-5, compute_kernel_config=ck),
    }
    for name, fn in forms.items():
        y = fn()
        err = _err(y, ref)
        y.deallocate(True)
        counts = [mesh_device.num_program_cache_entries()]
        held = []
        for i in range(8):  # hold one more L1 tensor (lower lowest-occupied address) before each call
            held.append(ttnn.from_torch(torch.zeros(1, 1, 32, 32 * (i + 1) * 4), dtype=ttnn.bfloat16,
                                        layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=rep,
                                        memory_config=ttnn.L1_MEMORY_CONFIG))  # fmt: skip
            y = fn()
            y.deallocate(True)
            counts.append(mesh_device.num_program_cache_entries())
        for t in held:
            t.deallocate(True)
        ms = _timed(mesh_device, fn)
        logger.info(f"PROGCACHE {name}: {ms:.2f} ms per 8K-row call, err {err}, program cache entries {counts} (lowest L1 "
                    f"{mesh_device.lowest_occupied_compute_l1_address()})")  # fmt: skip

    # every form again with resident L1 held down to the batched DFlash runners' floor with the batch-1 runner (~913 KB)
    floor = int(__import__("os").environ.get("NORM_FLOOR", "913600"))
    wall = []
    while (mesh_device.lowest_occupied_compute_l1_address() or 1 << 30) > floor:
        wall.append(ttnn.from_torch(torch.zeros(1, 1, 32, 32 * 64 * 2), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                    device=mesh_device, mesh_mapper=rep, memory_config=ttnn.L1_MEMORY_CONFIG))  # fmt: skip
    for name, fn in forms.items():
        try:
            fn().deallocate(True)
            ttnn.synchronize_device(mesh_device)
            c0 = mesh_device.num_program_cache_entries()
            y = fn()
            err = _err(y, ref)
            y.deallocate(True)
            logger.info(f"FLOOR {mesh_device.lowest_occupied_compute_l1_address()}: {name} ok, "
                        f"{_timed(mesh_device, fn):.2f} ms, err {err}, new programmes "
                        f"{mesh_device.num_program_cache_entries() - c0}")  # fmt: skip
        except Exception as e:
            logger.info(f"FLOOR {mesh_device.lowest_occupied_compute_l1_address()}: {name} FAILS: {str(e)[:300]}")
