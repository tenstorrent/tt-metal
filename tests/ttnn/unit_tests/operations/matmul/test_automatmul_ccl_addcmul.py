# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""GCL5 (C9, DESIGN.md 2.75): the all-gather + matmul's fused addcmul, y = a + s * (gather(x) @ W_r + bias_r) * b, as
tt-metal's all_gather_minimal_matmul_async (addcmul_input_tensor1 = a [.., S, N'], addcmul_input_tensor2 = b one row
[1, N'] or [.., S, N'], scalar = s). The 2D programs apply it in their kernels (the fused path's FusedAG, the split
path's 2D plan, interleaved or L1-sharded output: amm_tern.h's reads on the in0 RISC, mm2d_compute's AMM_TERN pass);
with an addcmul the split path's planner offers 2D plans only (never a ttnn.addcmul after the call): another plan kind
forced (CCL_MM_PLAN) is refused.

PCC per die against torch on the device-rounded operands. Cases: both paths, b row / full, s = 1 / 0.5, with and without
a bias, the operands' dtypes, every split plan kind forced through CCL_MM_PLAN, tt-metal's signature (with chunks), the
refusals (an activation with the ternary, mismatched shapes). The reduce-scatter's addcmul (on the RS output,
minimal_matmul_strided_reduce_scatter_async) runs in the RS's last step (tt-metal's ring strided RS program, rs_tern) on
a closed ring (DRAM / L1 interleaved output; a sharded one by one conversion after, beyond tt-metal)."""
import math

import pytest
import torch

import ttnn

from tests.ttnn.unit_tests.operations.matmul.test_automatmul_ccl_io import (
    AXES,
    C,
    DT,
    FABRICS,
    MESH,
    R,
    ag_ref,
    amm,
    check,
    device_rounded,
    forced,
    group_x,
    mesh_per_die,
    ngroups,
    per_die,
    rank_of,
    rs_ref,
    ttnn_weight,
)

TIMEOUT = 600


def _operands(mesh, axis, S, Nn, brow, adt="bf16", bdt="bf16", seed=5):
    """a [S, N'] and b ([1, N'] or [S, N']) per die, different on every die; their device-rounded torch values"""
    torch.manual_seed(seed)
    a = mesh_per_die(mesh, [torch.randn(S, Nn) for _ in range(R * C)], DT[adt])
    b = mesh_per_die(mesh, [torch.randn(1 if brow else S, Nn) * 0.5 + 0.5 for _ in range(R * C)], DT[bdt])
    return a, b, [t.reshape(S, Nn) for t in per_die(a)], [t.reshape(-1, Nn) for t in per_die(b)]


def _bias(mesh, axis, n, Nn, seed=7):
    torch.manual_seed(seed)
    bs = [torch.randn(Nn) * 0.5 for _ in range(n)]
    b = mesh_per_die(mesh, [bs[rank_of(axis, d)].reshape(1, Nn) for d in range(R * C)], ttnn.bfloat16)
    return b, {rank_of(axis, e): t.reshape(-1, Nn)[0] for e, t in enumerate(per_die(b))}


def _split_info(wt, axis):
    cw, _ = amm()._ccl_weight(wt, "ag", cluster_axis=axis)
    li = amm()._op().automatmul_last_info(cw.layout)
    return (li or {}).get("mode"), (li or {}).get("io") or []


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split", None], ids=["fused", "split", "priced"])
@pytest.mark.parametrize("brow", [True, False], ids=["brow", "bfull"])
@pytest.mark.parametrize("s", [1.0, 0.5], ids=["s1", "s05"])
@pytest.mark.parametrize("with_bias", [False, True], ids=["nobias", "bias"])
@pytest.mark.parametrize("S, K, Nn", [(512, 5120, 1024), (1024, 6144, 1280)], ids=["s512_n1024", "s1024_n1280"])
def test_ag_addcmul(mesh_device, device_params, axis, path, brow, s, with_bias, S, K, Nn):
    n = ngroups(axis)[1]
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    a, b, ar, br = _operands(mesh_device, axis, S, Nn, brow)
    kw = {}
    bias_r = None
    if with_bias:
        kw["bias"], bias_r = _bias(mesh_device, axis, n, Nn)
    with forced(AG_PATH=path):
        y = amm().all_gather_matmul(x, wt, cluster_axis=axis, addcmul_input_tensor1=a, addcmul_input_tensor2=b,
                                    scalar=s, **kw)
    if path == "split":
        mode, io = _split_info(wt, axis)
        print(f"GCL5 ag addcmul S={S} N={Nn} brow={brow} s={s} bias={with_bias}: split mode {mode} io {io}")
        if mode == "2D":
            assert not any("addcmul" in e for e in io), f"2D applies the addcmul in its kernels: {io}"
    check(y, lambda d: ar[d] + s * ag_ref(axis, xs, Wr, d, bias=bias_r) * br[d], 0.997,
          f"ag addcmul {path} brow={brow} s={s} bias={with_bias}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("plan", ["2D", "ROWS", "BANDS", "1D"], ids=["2d", "rows", "bands", "1d"])
@pytest.mark.parametrize("brow", [True, False], ids=["brow", "bfull"])
def test_ag_split_addcmul_plans(mesh_device, device_params, axis, plan, brow):
    """every split plan kind forced: 2D applies the addcmul in its kernels; any other is refused (no addcmul after)"""
    n = ngroups(axis)[1]
    S, K, Nn = (128, 2048, 2048) if plan in ("BANDS", "1D") else (4096, 2048, 256)
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    a, b, ar, br = _operands(mesh_device, axis, S, Nn, brow)
    if plan != "2D":
        with pytest.raises(ValueError, match="2D"), forced(AG_PATH="split", CCL_MM_PLAN=plan):
            amm().all_gather_matmul(x, wt, cluster_axis=axis, addcmul_input_tensor1=a, addcmul_input_tensor2=b,
                                    scalar=0.75)
        return
    with forced(AG_PATH="split", CCL_MM_PLAN=plan):
        y = amm().all_gather_matmul(x, wt, cluster_axis=axis, addcmul_input_tensor1=a, addcmul_input_tensor2=b,
                                    scalar=0.75)
    mode, io = _split_info(wt, axis)
    print(f"GCL5 ag split plan={plan} brow={brow}: mode {mode} io {io}")
    assert mode == plan, f"forced {plan}, ran {mode}"
    assert not any("addcmul" in e for e in io), f"{plan}: addcmul after: {io}"
    check(y, lambda d: ar[d] + 0.75 * ag_ref(axis, xs, Wr, d) * br[d], 0.997, f"ag split {plan} brow={brow}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split"])
@pytest.mark.parametrize("brow", [True, False], ids=["brow", "bfull"])
def test_ag_addcmul_streamed(mesh_device, device_params, axis, path, brow):
    """S 8192 with a bf8_b weight: with b one row the whole block's a CB does not fit, so the plan streams a in subblock
    rows (AMM_TERN_SH; DESIGN.md 2.75) instead of splitting the call into chunks; a full b keeps the whole block (the
    call in chunks: GCL5-ST, DESIGN.md section 4)"""
    n = ngroups(axis)[1]
    S, K, Nn = 8192, 5120, 1280
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    a, b, ar, br = _operands(mesh_device, axis, S, Nn, brow)
    with forced(AG_PATH=path):
        y = amm().all_gather_matmul(x, wt, cluster_axis=axis, addcmul_input_tensor1=a, addcmul_input_tensor2=b,
                                    scalar=0.5)
    check(y, lambda d: ar[d] + 0.5 * ag_ref(axis, xs, Wr, d) * br[d], 0.997, f"ag streamed {path} brow={brow}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split"])
@pytest.mark.parametrize("brow", [True, False], ids=["brow", "bfull"])
def test_ag_addcmul_l1_width_out(mesh_device, device_params, axis, path, brow):
    """an L1 width-sharded output: the split path's L1S native 2D plan applies the addcmul (no ttnn.addcmul after)"""
    n = ngroups(axis)[1]
    S, K, Nn = 256, 4096, 1024
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    a, b, ar, br = _operands(mesh_device, axis, S, Nn, brow)
    crs = ttnn.num_cores_to_corerangeset(8, mesh_device.compute_with_storage_grid_size(), True)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                           ttnn.ShardSpec(crs, (S, Nn // 8), ttnn.ShardOrientation.ROW_MAJOR))
    with forced(AG_PATH=path):
        y = amm().all_gather_matmul(x, wt, cluster_axis=axis, memory_config=mc, addcmul_input_tensor1=a,
                                    addcmul_input_tensor2=b, scalar=0.5)
    assert y.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    if path == "split":
        mode, io = _split_info(wt, axis)
        print(f"GCL5 ag l1_width split brow={brow}: mode {mode} io {io}")
        assert not any("addcmul" in e for e in io), f"addcmul after: {io}"
    check(y, lambda d: ar[d] + 0.5 * ag_ref(axis, xs, Wr, d) * br[d], 0.997, f"ag l1_width {path} brow={brow}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split"])
@pytest.mark.parametrize("adt, bdt", [("bf8", "bf16"), ("bf16", "bf8"), ("fp32", "fp32"), ("bf8", "bf8")],
                         ids=["a8", "b8", "f32", "ab8"])
def test_ag_addcmul_dtypes(mesh_device, device_params, axis, path, adt, bdt):
    n = ngroups(axis)[1]
    S, K, Nn = 512, 5120, 1024
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    for brow in (True, False):
        a, b, ar, br = _operands(mesh_device, axis, S, Nn, brow, adt, bdt)
        with forced(AG_PATH=path, CCL_MM_PLAN="2D" if path == "split" else None):
            y = amm().all_gather_matmul(x, wt, cluster_axis=axis, addcmul_input_tensor1=a, addcmul_input_tensor2=b,
                                        scalar=1.5)
        check(y, lambda d: ar[d] + 1.5 * ag_ref(axis, xs, Wr, d) * br[d], 0.995, f"ag {path} {adt}/{bdt} brow={brow}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("chunks", [1, 2])
@pytest.mark.parametrize("brow", [True, False], ids=["brow", "bfull"])
def test_all_gather_minimal_matmul_async_addcmul(mesh_device, device_params, axis, chunks, brow):
    """tt-metal's signature: scalar, addcmul_input_tensor1 / 2, with a bias and chunks"""
    n = ngroups(axis)[1]
    S, K, Nn = 512, 5120, 2048
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    a, b, ar, br = _operands(mesh_device, axis, S, Nn, brow)
    bias, bias_r = _bias(mesh_device, axis, n, Nn)
    ckc = ttnn.init_device_compute_kernel_config(mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    outs = amm().all_gather_minimal_matmul_async(
        x, wt, bias_tensor=bias, scalar=0.5, addcmul_input_tensor1=a, addcmul_input_tensor2=b,
        multi_device_global_semaphore=None, topology=ttnn.Topology.Ring, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=ttnn.bfloat16, compute_kernel_config=ckc, num_links=2, cluster_axis=axis, chunks=chunks)
    assert isinstance(outs, list) and len(outs) == chunks
    for c, y in enumerate(outs):
        w0, w1 = c * Nn // chunks, (c + 1) * Nn // chunks
        check(y, lambda d: (ar[d] + 0.5 * ag_ref(axis, xs, Wr, d, bias=bias_r) * br[d])[:, w0:w1], 0.997,
              f"agmm addcmul chunk {c}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
def test_ag_addcmul_leading_dims(mesh_device, device_params, axis):
    """x [1, 2, S / 2, K'] (folded into M), a / b in the output's shape [1, 2, S / 2, N'] and one row [1, 1, 1, N']"""
    n = ngroups(axis)[1]
    S, K, Nn = 512, 5120, 1024
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S // 2, K // n, lead=[1, 2])
    torch.manual_seed(3)
    at = [torch.randn(1, 2, S // 2, Nn) for _ in range(R * C)]
    a = ttnn.from_torch(torch.cat(at, dim=0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0))
    ar = [t.reshape(S, Nn) for t in per_die(a)]
    for path in ("fused", "split"):
        for brow in (True, False):
            torch.manual_seed(4)
            bt = [torch.randn(1, 1, 1, Nn) if brow else torch.randn(1, 2, S // 2, Nn) for _ in range(R * C)]
            b = ttnn.from_torch(torch.cat(bt, dim=0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0))
            br = [t.reshape(-1, Nn) for t in per_die(b)]
            with forced(AG_PATH=path):
                y = amm().all_gather_matmul(x, wt, cluster_axis=axis, addcmul_input_tensor1=a,
                                            addcmul_input_tensor2=b, scalar=2.0)
            assert list(y.shape)[-3:] == [2, S // 2, Nn]
            check(y, lambda d: ar[d] + 2.0 * ag_ref(axis, xs, Wr, d) * br[d], 0.997, f"ag lead {path} brow={brow}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
def test_ag_addcmul_refusals(mesh_device, device_params, axis):
    n = ngroups(axis)[1]
    S, K, Nn = 128, 5120, 1024
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    x, _ = group_x(mesh_device, axis, S, K // n)
    a, b, _, _ = _operands(mesh_device, axis, S, Nn, True)
    with pytest.raises(ValueError):  # an activation with the ternary (as tt-metal)
        amm().all_gather_matmul(x, wt, cluster_axis=axis, activation="relu", addcmul_input_tensor1=a,
                                addcmul_input_tensor2=b)
    with pytest.raises(ValueError):  # a without b
        amm().all_gather_matmul(x, wt, cluster_axis=axis, addcmul_input_tensor1=a)
    with pytest.raises(ValueError):  # a with the wrong rows
        a2, _, _, _ = _operands(mesh_device, axis, 2 * S, Nn, True)
        amm().all_gather_matmul(x, wt, cluster_axis=axis, addcmul_input_tensor1=a2, addcmul_input_tensor2=b)
    with pytest.raises(ValueError):  # b with the wrong width
        _, b2, _, _ = _operands(mesh_device, axis, S, 2 * Nn, True)
        amm().all_gather_matmul(x, wt, cluster_axis=axis, addcmul_input_tensor1=a, addcmul_input_tensor2=b2)
    with pytest.raises(ValueError):  # tt-metal's signature: fused_activation with the ternary
        amm().all_gather_minimal_matmul_async(x, wt, cluster_axis=axis, fused_activation="relu",
                                              addcmul_input_tensor1=a, addcmul_input_tensor2=b, scalar=1.0)


# ------------------------------------------------------------------------------------------------ reduce-scatter
@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("brow", [True, False], ids=["brow", "bfull"])
@pytest.mark.parametrize("s", [1.0, 0.5], ids=["s1", "s05"])
@pytest.mark.parametrize("S, Kr, N", [(512, 1024, 4096), (256, 2048, 5120)], ids=["s512_n4096", "s256_n5120"])
@pytest.mark.parametrize("omc", ["dram", "l1_width"])
def test_mmrs_addcmul(mesh_device, device_params, axis, brow, s, S, Kr, N, omc):
    n = ngroups(axis)[1]
    rs_mc = ttnn.DRAM_MEMORY_CONFIG
    if omc == "l1_width":  # written interleaved, then one to_memory_config (beyond tt-metal: defect T-8)
        if (N // n) % (8 * 32) or brow is False or s != 1.0:
            pytest.skip("one l1_width case per shape (N / n over 8 cores in whole tiles)")
        crs = ttnn.num_cores_to_corerangeset(8, mesh_device.compute_with_storage_grid_size(), True)
        rs_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                  ttnn.ShardSpec(crs, (S, N // n // 8), ttnn.ShardOrientation.ROW_MAJOR))
    torch.manual_seed(0)
    Ws = [torch.randn(Kr, N) / math.sqrt(Kr * n) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(Kr, N) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, Kr)
    a, b, ar, br = _operands(mesh_device, axis, S, N // n, brow)
    bias, bias_r = _bias(mesh_device, axis, n, N)
    ckc = ttnn.init_device_compute_kernel_config(mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    mm, rs = amm().minimal_matmul_strided_reduce_scatter_async(
        x, wt, 3, None, ttnn.CoreCoord(0, 8), compute_kernel_config=ckc, num_links=2,
        memory_config_mm=ttnn.DRAM_MEMORY_CONFIG, rs_output_mem_config=rs_mc,
        topology=ttnn.Topology.Ring, cluster_axis=axis, bias=bias, fused_ternary_scalar=s, addcmul_input_tensor1=a,
        addcmul_input_tensor2=b)
    cw, _ = amm()._ccl_weight(wt, "rs", cluster_axis=axis)
    io = (amm()._op().automatmul_last_info(cw.layout) or {}).get("io") or []
    print(f"GCL5 mmrs addcmul S={S} N={N} brow={brow} s={s} omc={omc}: io {io}")
    # native on a closed ring; off one (beyond tt-metal's Ring-only MMRS) the recorded ttnn.addcmul after the RS
    assert all("not a closed ring" in e for e in io if "ttnn.addcmul" in e), f"rs addcmul after: {io}"
    if omc == "l1_width":  # (tt-metal's strided RS writer does not build with a sharded output: one conversion)
        assert rs.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    check(mm, lambda d: xs[d].reshape(S, Kr) @ Wr[rank_of(axis, d)] + bias_r[rank_of(axis, d)], 0.998, "mmrs mm")
    check(rs, lambda d: ar[d] + s * rs_ref(axis, xs, Wr, d, bias_r) * br[d], 0.997, f"mmrs addcmul brow={brow}")
