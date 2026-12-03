# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""G0m (mock compile, simulated Galaxy: TT_METAL_MOCK_CLUSTER_DESC_PATH, no /dev/tenstorrent) of sparse_sdpa
KV_WINDOW_FP8 (pone kern D2) on P's mesh setup: 4x8, FABRIC_1D_RING, fabric payload 5184, l1_small 20480. For P's four
chunk sizes (q rows chunk / 32 a chip, 64 heads, window table [carry 128 | own rows], top-k 512, the 110-core grid,
fp32 DEST) every window mode's program is built (validation, CB allocation under l1_small, JIT compile of reader /
writer / compute) and enqueued: KV_WINDOW_FP8, ROW_BFP4 + bf16 window (P today), KV_WINDOW (bf16), FP8 without a window.
Mock = no execution: outputs are not checked here (G1 does that on a device). Also: ttnn's host fp8 conversion is exact
on the reference's values, and the refusals (host-side validation). Prints KERN_G0M lines; MOCK_OK at the end."""

import importlib.util
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("kv_window_fp8_reference", HERE / "kv_window_fp8_reference.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
_spec = importlib.util.spec_from_file_location(
    "ckv_bfp4_reference", HERE.parent.parent / "ckv_bfp4_ttnn" / "tests" / "reference.py"
)
B4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B4)

K_DIM, WIN, TOPK, KC, H = 512, 128, 640, 128, 64
F = ttnn.bringup.SparseKVFormat


def _router(payload=5184):
    rc = ttnn._ttnn.fabric.FabricRouterConfig()
    rc.max_packet_payload_size_bytes = payload
    return rc


def _ckc(fp32=True):
    return ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=fp32, packer_l1_acc=False
    )


def _rep(t, mesh, dtype):
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def test_host_fp8_conversion_is_exact():
    g = torch.Generator().manual_seed(11)
    v = R.fp8_rows(256, K_DIM, g)
    t = ttnn.from_torch(v.view(1, 1, 256, K_DIM), dtype=ttnn.fp8_e4m3, layout=ttnn.ROW_MAJOR_LAYOUT)
    back = ttnn.to_torch(t).float().view(256, K_DIM)
    assert torch.equal(back, v)
    logger.info(f"KERN_G0M host fp8 conversion exact on {v.numel()} values ({len(torch.unique(v))} distinct)")


_PARAMS = [
    {"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "fabric_router_config": _router(), "l1_small_size": 20480}
]


@pytest.mark.parametrize("device_params", _PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
def test_build_all_window_modes(mesh_device):
    mesh = mesh_device
    g = torch.Generator().manual_seed(0)
    T = 4096
    hist = R.fp8_rows(T, K_DIM, g)
    t_fp8 = _rep(hist.view(1, 1, T, K_DIM), mesh, ttnn.fp8_e4m3)
    t_rec = _rep(B4.encode_rows(hist.bfloat16()).view(1, 1, T, -1), mesh, ttnn.uint8)
    t_b16 = _rep(hist.view(1, 1, T, K_DIM).bfloat16(), mesh, ttnn.bfloat16)
    for chunk in (1024, 2048, 3072, 5120):
        S = chunk // 32
        Tw = WIN + S
        q = (torch.randn(1, H, S, K_DIM, generator=g) * K_DIM**-0.5).to(torch.bfloat16)
        win = torch.randn(Tw, K_DIM, generator=g).to(torch.bfloat16)
        idx = R.index_rows(S, WIN, TOPK - WIN, Tw, T, lambda s: WIN, lambda s: 512, g, consecutive=True)
        R.check_index_rows(idx, WIN, Tw, T)
        tq, ti = _rep(q, mesh, ttnn.bfloat16), _rep(idx.to(torch.int32), mesh, ttnn.uint32)
        ts = _rep(torch.zeros(1, 1, 1, H, dtype=torch.bfloat16), mesh, ttnn.bfloat16)
        tw = _rep(win.view(1, 1, Tw, K_DIM), mesh, ttnn.bfloat16)
        kw = dict(
            scale=1.0, k_chunk_size=KC, compute_kernel_config=_ckc(), attention_sink=ts, max_grid=ttnn.CoreCoord(11, 10)
        )
        runs = {
            "kv_window_fp8": lambda: ttnn.bringup.sparse_sdpa(
                tq, t_fp8, ti, K_DIM, kv_format=F.FP8_E4M3, kv_window=tw, **kw
            ),
            "row_bfp4": lambda: ttnn.bringup.sparse_sdpa(
                tq, t_rec, ti, K_DIM, kv_format=F.ROW_BFP4, kv_window=tw, **kw
            ),
            "kv_window_bf16": lambda: ttnn.bringup.sparse_sdpa(
                tq, t_b16, ti, K_DIM, kv_format=F.BF16, kv_window=tw, **kw
            ),
        }
        for name, run in runs.items():
            out = run()
            ttnn.synchronize_device(mesh)
            assert tuple(out.shape) == (1, H, S, K_DIM), out.shape
            ttnn.deallocate(out)
            logger.info(f"KERN_G0M BUILD_OK {name} chunk {chunk} (q rows {S}, H {H}, Tw {Tw}, T {T}, 110 cores)")
        # FP8 without a window (the plain path, unchanged): one table [window; history], compacted lists
        i = idx.clone()
        top = i[..., WIN:]
        i[..., WIN:] = torch.where(top >= 0, top + Tw, top)
        tbl = _rep(R.fp8_exact(torch.cat([win.float(), hist])).view(1, 1, -1, K_DIM), mesh, ttnn.fp8_e4m3)
        out = ttnn.bringup.sparse_sdpa(
            tq, tbl, _rep(i.to(torch.int32), mesh, ttnn.uint32), K_DIM, kv_format=F.FP8_E4M3, **kw
        )
        ttnn.synchronize_device(mesh)
        logger.info(f"KERN_G0M BUILD_OK fp8_plain chunk {chunk}")
        for t in (out, tbl, tq, ti, ts, tw):
            ttnn.deallocate(t)
    logger.info("KERN_G0M MOCK_OK all window modes built at chunks 1024 / 2048 / 3072 / 5120")


@pytest.mark.parametrize("device_params", _PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
def test_refusals(mesh_device, expect_error):
    mesh = mesh_device
    g = torch.Generator().manual_seed(1)
    q = (torch.randn(1, 32, 2, K_DIM, generator=g) * K_DIM**-0.5).to(torch.bfloat16)
    idx = R.index_rows(2, WIN, TOPK - WIN, 256, 1024, lambda s: WIN, lambda s: 8, g)
    tq, ti = _rep(q, mesh, ttnn.bfloat16), _rep(idx.to(torch.int32), mesh, ttnn.uint32)
    th = _rep(R.fp8_rows(1024, K_DIM, g).view(1, 1, -1, K_DIM), mesh, ttnn.fp8_e4m3)
    tw = _rep(torch.randn(1, 1, 256, K_DIM, generator=g).bfloat16(), mesh, ttnn.bfloat16)
    kw = dict(kv_format=F.FP8_E4M3, scale=1.0, k_chunk_size=KC)
    w8 = _rep(torch.zeros(1, 1, 256, 576, dtype=torch.uint8), mesh, ttnn.uint8)
    with expect_error(RuntimeError, "a bf16 kv_window"):
        ttnn.bringup.sparse_sdpa(tq, th, ti, K_DIM, compute_kernel_config=_ckc(), kv_window=w8, **kw)
    with expect_error(RuntimeError, "requires a bf16 q"):
        ttnn.bringup.sparse_sdpa(
            _rep(q.float(), mesh, ttnn.fp8_e4m3), th, ti, K_DIM, compute_kernel_config=_ckc(), kv_window=tw, **kw
        )
    ti_win = _rep(idx[..., :KC].contiguous().to(torch.int32), mesh, ttnn.uint32)
    with expect_error(RuntimeError, "needs TOPK > k_chunk_size"):
        ttnn.bringup.sparse_sdpa(tq, th, ti_win, K_DIM, compute_kernel_config=_ckc(), kv_window=tw, **kw)
    with expect_error(RuntimeError, "fp32_dest_acc_en"):
        ttnn.bringup.sparse_sdpa(tq, th, ti, K_DIM, compute_kernel_config=_ckc(False), kv_window=tw, **kw)
    with expect_error(RuntimeError, "high_precision"):
        ttnn.bringup.sparse_sdpa(
            tq, th, ti, K_DIM, compute_kernel_config=_ckc(), kv_window=tw, high_precision=True, **kw
        )
    # a window with a kv_format other than ROW_BFP4 / BF16 / FP8_E4M3 stays refused (ROW_BFP8: kv is the window)
    rec8 = _rep(torch.zeros(1, 1, 256, 576, dtype=torch.uint8), mesh, ttnn.uint8)
    with expect_error(RuntimeError, "kv_window"):
        ttnn.bringup.sparse_sdpa(
            tq,
            rec8,
            ti_win,
            K_DIM,
            kv_format=F.ROW_BFP8,
            scale=1.0,
            k_chunk_size=KC,
            compute_kernel_config=_ckc(),
            kv_window=tw,
        )
    logger.info("KERN_G0M REFUSALS_OK")
