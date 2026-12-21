# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""GCL2 (DESIGN.md 2.52): the fused collectives' I/O as tt-metal's fused ops take it, on QB2's (1, 4) ring (FABRIC_1D)
and a Galaxy's 8 x 4 mesh (either axis; FABRIC_1D_RING rings, FABRIC_1D lines):

- ttnn weights read in place (natural K order; no torch-side preparation): bf16 / bf8_b / bf4_b / fp32, DRAM
  interleaved or DRAM width-sharded, tt-metal's fuse_swiglu tile-pair weight;
- every x dtype tt-metal accepts (bf16, bf8_b, bf4_b, fp32 gathered as they are; GCL3: 4-tile packets for bf8_b / bf4_b,
  1-tile packets for fp32);
- output dtype and memory_config, a fused bias, a persistent output, the caller's gather buffer, batch-folded x;
- tt-metal's signatures (all_gather_minimal_matmul_async, all_gather_matmul_async,
  minimal_matmul_strided_reduce_scatter_async, matmul_reduce_scatter_async), and the ValueError refusals.

Correctness is PCC per die against torch fp32 on the device-rounded inputs. Run each case in its own process."""
import math
import os

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole


def _galaxy():
    try:
        return "GALAXY" in str(ttnn.cluster.get_cluster_type()).upper()
    except Exception:  # noqa: BLE001
        return False


GLX = _galaxy()
R, C = (8, 4) if GLX else (1, 4)
pytestmark = [
    pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole"),
    pytest.mark.skipif(ttnn.get_num_devices() < 4, reason="needs QB2's (1, 4) ring or a Galaxy"),
]
MESH = pytest.mark.parametrize("mesh_device", [(R, C)], indirect=True)


def _params(fabric):
    return {"fabric_config": fabric, "l1_small_size": 24576, "trace_region_size": 64 << 20}


if GLX and os.environ.get("AMM_IO_F2D") == "1":  # GCL9 (DESIGN.md 2.89): the Galaxy suite under FABRIC_2D instead
    FABRICS = pytest.mark.parametrize(
        "device_params", [pytest.param(_params(ttnn.FabricConfig.FABRIC_2D), id="f2d")], indirect=True)
    AXES = pytest.mark.parametrize("axis", [0, 1], ids=["axis0_n8", "axis1_n4"])
elif GLX:
    FABRICS = pytest.mark.parametrize(
        "device_params",
        [pytest.param(_params(ttnn.FabricConfig.FABRIC_1D_RING), id="ring"),
         pytest.param(_params(ttnn.FabricConfig.FABRIC_1D), id="line")], indirect=True)
    AXES = pytest.mark.parametrize("axis", [0, 1], ids=["axis0_n8", "axis1_n4"])
else:
    FABRICS = pytest.mark.parametrize(
        "device_params", [pytest.param(_params(ttnn.FabricConfig.FABRIC_1D), id="qb2")], indirect=True)
    AXES = pytest.mark.parametrize("axis", [1], ids=["qb2"])
TIMEOUT = 300
DT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b, "fp32": ttnn.float32}
FLOOR = {"bf16": 0.999, "bf8": 0.998, "bf4": 0.98, "fp32": 0.999}


def amm():
    from ttnn._experimental import automatmul

    return automatmul


def forced(**kv):
    from ttnn._experimental.automatmul import _debug

    return _debug.force(**kv)


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def ngroups(axis):
    return (R, C)[1 - axis], (R, C)[axis]


def rank_of(axis, d):
    return d % C if axis == 1 else d // C


def group_of(axis, d):
    return d // C if axis == 1 else d % C


def per_die(t):
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


def mesh_per_die(mesh, tensors, dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """a mesh tensor whose die d (row-major) holds tensors[d] (each [.., a, b])"""
    full = torch.stack([t.reshape(1, *t.shape[-2:]) for t in tensors]).reshape(R, C, *tensors[0].shape[-2:])
    return ttnn.from_torch(full, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=memory_config,
                           mesh_mapper=ttnn.ShardTensor2dMesh(mesh, dims=(0, 1), mesh_shape=(R, C)))


def group_x(mesh, axis, S, Kr, dtype="bf16", seed=1, lead=None):
    """x per die [*lead, S, Kr], different on every die; returns (x, per-die torch x as the device holds it)"""
    torch.manual_seed(seed)
    shp = (lead or [1, 1]) + [S, Kr]
    xs = [torch.randn(*shp) * 0.5 for _ in range(R * C)]
    full = torch.cat(xs, dim=0)  # [R C lead0, lead1.., S, Kr]: die d (row-major) holds xs[d]
    x = ttnn.from_torch(full, dtype=DT[dtype], layout=ttnn.TILE_LAYOUT, device=mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
    return x, per_die(x)


def ag_ref(axis, xs, Ws, d, act=None, bias=None):
    """die d's all_gather_matmul: its group's x in rank order, @ W_rank(d)"""
    g, n = group_of(axis, d), ngroups(axis)[1]
    dies = [e for e in range(R * C) if group_of(axis, e) == g]
    dies.sort(key=lambda e: rank_of(axis, e))
    f = torch.cat([xs[e].reshape(-1, xs[e].shape[-1]) for e in dies], dim=-1)
    y = f @ Ws[rank_of(axis, d)]
    if bias is not None:
        y = y + bias[rank_of(axis, d)]
    if act == "relu":
        y = torch.relu(y)
    return y


def ttnn_weight(mesh, axis, Ws, dtype, kind="dram"):
    """rank r's W_r on every die of rank r (natural K order), DRAM interleaved or width-sharded"""
    per = [Ws[rank_of(axis, d)] for d in range(R * C)]
    if kind == "dram":
        return mesh_per_die(mesh, per, DT[dtype])
    K, Nn = Ws[0].shape
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    shw = (Nn // 8 + 31) // 32 * 32
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                           ttnn.ShardSpec(crs, (K, shw), ttnn.ShardOrientation.ROW_MAJOR))
    return mesh_per_die(mesh, per, DT[dtype], memory_config=mc)


def device_rounded(w):
    """per-die torch of a weight / bias as the device holds it"""
    return per_die(w)


def check(y, ref, floor, what):
    got = per_die(y)
    for d in range(R * C):
        r = ref(d)
        p = pcc(got[d].reshape(r.shape), r)
        assert p >= floor, f"{what} die {d}: PCC {p:.6f} < {floor}"


# ------------------------------------------------------------------------------------------------ all-gather, in place
@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split", None], ids=["fused", "split", "priced"])
@pytest.mark.parametrize("wdt, wmem", [("bf8", "dram"), ("bf16", "dram"), ("bf4", "dram"), ("fp32", "dram"),
                                       ("bf8", "width")])
@pytest.mark.parametrize("S, K, Nn", [(128, 5120, 1024), (512, 5120, 1056)], ids=["s128_n1024", "s512_n1056"])
def test_ag_inplace_weight(mesh_device, device_params, axis, path, wdt, wmem, S, K, Nn):
    n = ngroups(axis)[1]
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, wdt, wmem)
    Wd = device_rounded(wt)
    x, xs = group_x(mesh_device, axis, S, K // n)
    for i in range(2):  # the second call reuses the programs and the gather buffer
        with forced(AG_PATH=path):
            y = amm().all_gather_matmul(x, wt, cluster_axis=axis)
        assert list(y.shape) == [1, 1, S, Nn]
        Wr = {rank_of(axis, e): Wd[e].reshape(K, Nn) for e in range(R * C)}
        check(y, lambda d: ag_ref(axis, xs, Wr, d), FLOOR[wdt], f"in place {wdt}/{wmem} path={path} call {i}")
        ttnn.deallocate(y)


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split"])
@pytest.mark.parametrize("xdt", ["bf8", "bf4", "fp32"])
@pytest.mark.parametrize("w", ["inplace", "prep"])
def test_ag_x_dtype(mesh_device, device_params, axis, path, xdt, w):
    n = ngroups(axis)[1]
    S, K, Nn = 256, 5120, 1024
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    x, xs = group_x(mesh_device, axis, S, K // n, dtype=xdt)
    if w == "inplace":
        wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
        Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    else:
        wt = amm().prepare_ag_weight(mesh_device, Ws, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2", cluster_axis=axis)
        Wr = {r: Ws[r] for r in range(n)}
    # GCL3 (DESIGN.md 2.55): a float32 x is gathered by automatmul's gather in 1-tile packets, fused or split, with
    # either weight kind
    with forced(AG_PATH=path):
        y = amm().all_gather_matmul(x, wt, cluster_axis=axis, dtype=ttnn.bfloat16)
    assert y.dtype == ttnn.bfloat16
    check(y, lambda d: ag_ref(axis, xs, Wr, d), 0.98 if xdt == "bf4" else 0.997, f"x {xdt} w {w} path={path}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split"])
@pytest.mark.parametrize("opt", ["bias", "bias_relu", "odt_bf8", "odt_fp32", "l1", "l1_width", "out_tensor",
                                 "gather_buffer", "fold", "default_odt_bf8x"])
def test_ag_options(mesh_device, device_params, axis, path, opt):
    n = ngroups(axis)[1]
    S, K, Nn = 256, 5120, 1024
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    lead = [2, 1] if opt == "fold" else None
    Sx = S // 2 if opt == "fold" else S
    x, xs = group_x(mesh_device, axis, Sx, K // n, dtype="bf8" if opt == "default_odt_bf8x" else "bf16", lead=lead)
    kw, act, bias_r = {}, None, None
    if opt.startswith("bias"):
        bs = [torch.randn(Nn) * 0.1 for _ in range(n)]
        b = mesh_per_die(mesh_device, [bs[rank_of(axis, d)].reshape(1, Nn) for d in range(R * C)], ttnn.bfloat16)
        kw["bias"] = b
        bias_r = {rank_of(axis, e): t.reshape(-1, Nn)[0] for e, t in enumerate(per_die(b))}
        act = "relu" if opt == "bias_relu" else None
    if opt == "odt_bf8":
        kw["dtype"] = ttnn.bfloat8_b
    if opt == "odt_fp32":
        kw["dtype"] = ttnn.float32
    if opt == "l1":
        kw["memory_config"] = ttnn.L1_MEMORY_CONFIG
    if opt == "l1_width":
        crs = ttnn.num_cores_to_corerangeset(8, mesh_device.compute_with_storage_grid_size(), True)
        kw["memory_config"] = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                                ttnn.ShardSpec(crs, (S, Nn // 8), ttnn.ShardOrientation.ROW_MAJOR))
    out = None
    if opt == "out_tensor":
        out = ttnn.from_torch(torch.zeros(1, 1, S, Nn), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                              device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
        kw["output_tensor"] = out
    if opt == "gather_buffer":
        kw["gather_buffer"] = ttnn.from_torch(torch.zeros(1, 1, S, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                              device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                              mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
    with forced(AG_PATH=path):
        y = amm().all_gather_matmul(x, wt, cluster_axis=axis, activation=act, **kw)
    if out is not None:
        assert y is out or y.buffer_address() == out.buffer_address()
    if opt == "fold":
        assert list(y.shape) == [2, 1, Sx, Nn]
    want_dt = {"odt_bf8": ttnn.bfloat8_b, "odt_fp32": ttnn.float32, "default_odt_bf8x": ttnn.bfloat8_b}.get(opt,
                                                                                                         ttnn.bfloat16)
    assert y.dtype == want_dt
    if opt == "l1":
        assert y.memory_config().buffer_type == ttnn.BufferType.L1
    if opt == "l1_width":
        assert y.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    floor = 0.995 if opt in ("odt_bf8", "default_odt_bf8x") else 0.998
    check(y, lambda d: ag_ref(axis, xs, Wr, d, act=act, bias=bias_r), floor, f"{opt} path={path}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("opt", ["inplace", "prep", "bias", "odt_bf8", "x_bf8", "l1", "untransposed"])
def test_ag_transposed(mesh_device, device_params, axis, opt):
    """GCL6 (DESIGN.md 2.80): the fused path on a transposed 2D plan (the in0 senders and the gather's gate cores in row
    0, M across the columns): a flux_o-shaped call (K 3072, N' 768, S 2048) on its transposed fused plan (asserted
    through the price's "tr"), with a ttnn weight read in place or a prepared one, a fused bias, a bf8_b output, a bf8_b
    x, an L1 output; "untransposed" (CCL_TR=0) runs the same call on the column-0 plan. GCL15: the transposed plan is
    forced (CCL_TR=2, transposed only): since GCL14's mixed sender NoCs the planner's own pick for this call on QB2 is
    untransposed, so the default no longer exercised the transposed path this test covers"""
    n = ngroups(axis)[1]
    S, K, Nn = 2048, 3072, 768
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    x, xs = group_x(mesh_device, axis, S, K // n, dtype="bf8" if opt == "x_bf8" else "bf16")
    if opt == "prep":
        wt = amm().prepare_ag_weight(mesh_device, Ws, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2", cluster_axis=axis)
        Wr = {r: Ws[r] for r in range(n)}
    else:
        wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
        Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    kw, bias_r = {}, None
    if opt == "bias":
        bs = [torch.randn(Nn) * 0.1 for _ in range(n)]
        b = mesh_per_die(mesh_device, [bs[rank_of(axis, d)].reshape(1, Nn) for d in range(R * C)], ttnn.bfloat16)
        kw["bias"] = b
        bias_r = {rank_of(axis, e): t.reshape(-1, Nn)[0] for e, t in enumerate(per_die(b))}
    if opt == "odt_bf8":
        kw["dtype"] = ttnn.bfloat8_b
    if opt == "l1":
        kw["memory_config"] = ttnn.L1_MEMORY_CONFIG
    hooks = {"AG_PATH": "fused", "CCL_TR": "0" if opt == "untransposed" else "2"}
    for i in range(2):  # the second call reuses the programs and the gather buffer
        with forced(**hooks):
            y = amm().all_gather_matmul(x, wt, cluster_axis=axis, **kw)
            cw = wt if opt == "prep" else list(amm()._CCL_RAW.values())[-1]
            from ttnn._experimental.automatmul import _ccl

            tr = _ccl.ag_prices(cw, S)["tr"]  # (the plain bf16 call's plan; the variants' plans: krn_audit cases_tr)
        assert tr == (0.0 if opt == "untransposed" else 1.0), f"the fused plan's orientation: tr {tr}"
        floor = 0.995 if opt in ("odt_bf8", "x_bf8") else 0.998
        check(y, lambda d: ag_ref(axis, xs, Wr, d, bias=bias_r), floor, f"transposed {opt} call {i}")
        ttnn.deallocate(y)


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split"])
@pytest.mark.parametrize("h", [1088, 2176, 4352])
def test_ag_swiglu_tt_weight(mesh_device, device_params, axis, path, h):
    """tt-metal's fuse_swiglu weight (per die [g0, u0, g1, u1, ...] tile pairs), read in place. GCL4 (F22): h 2176 (N'
    4352) and 4352 (N' 8704), Nt % 8 == 0, were read as bank-major strips (the pair fold took two gates or two ups);
    natural order now"""
    n = ngroups(axis)[1]
    S, K = 256, 5120
    torch.manual_seed(0)
    Wg = [torch.randn(K, h) / math.sqrt(K) for _ in range(n)]
    Wu = [torch.randn(K, h) / math.sqrt(K) for _ in range(n)]

    def pairs(g, u):
        return torch.stack([g.reshape(K, h // 32, 32), u.reshape(K, h // 32, 32)], dim=2).reshape(K, 2 * h)

    Wp = [pairs(Wg[r], Wu[r]) for r in range(n)]
    wt = ttnn_weight(mesh_device, axis, Wp, "bf8")
    Wd = {rank_of(axis, e): t.reshape(K, 2 * h) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    with forced(AG_PATH=path):
        y = amm().all_gather_matmul(x, wt, cluster_axis=axis, activation="swiglu", swiglu=True)
    assert list(y.shape) == [1, 1, S, h]

    def ref(d):
        z = ag_ref(axis, xs, Wd, d).reshape(S, h // 32, 2, 32)
        return (torch.nn.functional.silu(z[:, :, 0]) * z[:, :, 1]).reshape(S, h)

    check(y, ref, 0.995, f"swiglu path={path}")


# ------------------------------------------------------------------------------------------------ tt-metal signatures
@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("chunks", [1, 2])
def test_all_gather_minimal_matmul_async_signature(mesh_device, device_params, axis, chunks):
    n = ngroups(axis)[1]
    S, K, Nn = 512, 5120, 2048
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    gb = ttnn.from_torch(torch.zeros(1, 1, S, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
    ckc = ttnn.init_device_compute_kernel_config(mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    outs = amm().all_gather_minimal_matmul_async(
        x, wt, multi_device_global_semaphore=None, topology=ttnn.Topology.Ring, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=ttnn.bfloat16, compute_kernel_config=ckc, persistent_output_buffer=gb, num_links=2, cluster_axis=axis,
        force_transpose=True, num_workers_per_link=4, num_buffers_per_channel=8, chunks=chunks)
    assert isinstance(outs, list) and len(outs) == chunks
    for c, y in enumerate(outs):
        w0 = c * Nn // chunks
        check(y, lambda d: ag_ref(axis, xs, Wr, d)[:, w0:w0 + Nn // chunks], 0.998, f"agmm chunk {c}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
def test_all_gather_minimal_matmul_async_refusals(mesh_device, device_params, axis):
    n = ngroups(axis)[1]
    K, Nn = 5120, 1024
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    x, _ = group_x(mesh_device, axis, 128, K // n)
    with pytest.raises(ValueError):  # FSDP
        amm().all_gather_minimal_matmul_async(x, wt, cluster_axis=axis, fsdp_cluster_axis=1 - axis)
    with pytest.raises(ValueError):  # a gather buffer of the wrong width
        gb = ttnn.from_torch(torch.zeros(1, 1, 128, K // 2), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
        amm().all_gather_matmul(x, wt, cluster_axis=axis, gather_buffer=gb)
    with pytest.raises(ValueError):  # S not a multiple of 32
        x2 = ttnn.from_torch(torch.zeros(1, 1, 48, K // n), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
        amm().all_gather_matmul(x2, wt, cluster_axis=axis)
    with pytest.raises(ValueError):  # x ROW_MAJOR
        x3 = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        amm().all_gather_matmul(x3, wt, cluster_axis=axis)


# ------------------------------------------------------------------------------------------------ reduce-scatter
def rs_ref(axis, xs, Ws, d, bias=None):
    """die d's block of sum over its group of x_q @ W_q (+ bias_q)"""
    g, n = group_of(axis, d), ngroups(axis)[1]
    tot = 0
    for e in range(R * C):
        if group_of(axis, e) == g:
            z = xs[e].reshape(-1, xs[e].shape[-1]) @ Ws[rank_of(axis, e)]
            if bias is not None:
                z = z + bias[rank_of(axis, e)]
            tot = tot + z
    Nb = tot.shape[-1] // n
    r = rank_of(axis, d)
    return tot[:, r * Nb:(r + 1) * Nb]


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("opt", ["inplace", "inplace_bias", "odt_fp32", "odt_bf8", "x_bf8", "l1", "fold",
                                 "out_tensor"])
def test_rs_options(mesh_device, device_params, axis, opt):
    n = ngroups(axis)[1]
    S, Kr, N = 256, 1024, 4096
    torch.manual_seed(0)
    Ws = [torch.randn(Kr, N) / math.sqrt(Kr * n) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(Kr, N) for e, t in enumerate(device_rounded(wt))}
    lead = [2, 1] if opt == "fold" else None
    Sx = S // 2 if opt == "fold" else S
    x, xs = group_x(mesh_device, axis, Sx, Kr, dtype="bf8" if opt == "x_bf8" else "bf16", lead=lead)
    kw, bias_r = {}, None
    if opt == "inplace_bias":
        bs = [torch.randn(N) * 0.1 for _ in range(n)]
        b = mesh_per_die(mesh_device, [bs[rank_of(axis, d)].reshape(1, N) for d in range(R * C)], ttnn.bfloat16)
        kw["bias"] = b
        bias_r = {rank_of(axis, e): t.reshape(-1, N)[0] for e, t in enumerate(per_die(b))}
    if opt == "odt_fp32":
        kw["dtype"] = ttnn.float32
    if opt == "odt_bf8":
        kw["dtype"] = ttnn.bfloat8_b
    if opt == "l1":
        kw["memory_config"] = ttnn.L1_MEMORY_CONFIG
    out = None
    if opt == "out_tensor":
        out = ttnn.from_torch(torch.zeros(1, 1, S, N // n), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                              device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
        kw["output_tensor"] = out
    y = amm().matmul_reduce_scatter(x, wt, cluster_axis=axis, **kw)
    if opt == "fold":
        assert list(y.shape) == [2, 1, Sx, N // n]
    if out is not None:
        assert y.buffer_address() == out.buffer_address()
    floor = 0.995 if opt in ("odt_bf8", "x_bf8") else 0.998
    check(y, lambda d: rs_ref(axis, xs, Wr, d, bias_r), floor, f"rs {opt}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("sig", ["mmrs", "mrs_async"])
def test_rs_signatures(mesh_device, device_params, axis, sig):
    n = ngroups(axis)[1]
    if sig == "mrs_async" and GLX:
        pytest.skip("matmul_reduce_scatter_async reduces over the whole mesh (cluster_axis None): a 2D Galaxy mesh "
                    "has two axes")
    S, Kr, N = 512, 1024, 4096
    torch.manual_seed(0)
    Ws = [torch.randn(Kr, N) / math.sqrt(Kr * n) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(Kr, N) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, Kr)
    bs = [torch.randn(N) * 0.1 for _ in range(n)]
    b = mesh_per_die(mesh_device, [bs[rank_of(axis, d)].reshape(1, N) for d in range(R * C)], ttnn.bfloat16)
    bias_r = {rank_of(axis, e): t.reshape(-1, N)[0] for e, t in enumerate(per_die(b))}
    ckc = ttnn.init_device_compute_kernel_config(mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
    if sig == "mmrs":
        mm, rs = amm().minimal_matmul_strided_reduce_scatter_async(
            x, wt, 3, None, ttnn.CoreCoord(0, 8), compute_kernel_config=ckc, num_links=2,
            memory_config_mm=ttnn.DRAM_MEMORY_CONFIG, rs_output_mem_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=ttnn.Topology.Ring, cluster_axis=axis, bias=b)
    else:
        inter = ttnn.from_torch(torch.zeros(1, 1, S, N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
        outb = ttnn.from_torch(torch.zeros(1, 1, S, N // n), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
        mm, rs = amm().matmul_reduce_scatter_async(x, wt, inter, outb, 3, None, ttnn.CoreCoord(0, 8), bias=b,
                                                   compute_kernel_config=ckc)
        assert rs.buffer_address() == outb.buffer_address() and mm.buffer_address() == inter.buffer_address()
    check(mm, lambda d: xs[d].reshape(S, Kr) @ Wr[rank_of(axis, d)] + bias_r[rank_of(axis, d)], 0.998, f"{sig} mm")
    check(rs, lambda d: rs_ref(axis, xs, Wr, d, bias_r), 0.998, f"{sig} rs")


# ------------------------------------------------------------------------------------------------ 2D fabric (GCL-6)
@pytest.mark.skipif(not GLX, reason="the 2D fabric configs on a Galaxy's 8 x 4 mesh")
@MESH
@pytest.mark.parametrize("device_params", [pytest.param(_params(ttnn.FabricConfig.FABRIC_2D), id="fabric2d")],
                         indirect=True)
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("axis", [0, 1], ids=["axis0_n8", "axis1_n4"])
@pytest.mark.parametrize("path", ["fused", "split", None], ids=["fused", "split", "priced"])
@pytest.mark.parametrize("xdt, w", [("bf16", "inplace"), ("bf8", "inplace"), ("fp32", "inplace"), ("bf8", "prep"),
                                    ("bf16", "prep")])
def test_fabric_2d(mesh_device, device_params, axis, path, xdt, w):
    """GCL-6 / GCL9 (DESIGN.md 2.89): under FABRIC_2D every Galaxy axis is a chain of fabric neighbours, so the
    all-gather runs automatmul's own gather on the 2D packet header (fused or split, any x dtype, a ttnn weight read in
    place or a prepared one), never ttnn.all_gather; the reduce-scatter stays tt-metal's"""
    n = ngroups(axis)[1]
    S, K, Nn = 256, 5120, 1024
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    x, xs = group_x(mesh_device, axis, S, K // n, dtype=xdt)
    if w == "inplace":
        wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
        Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    else:
        wt = amm().prepare_ag_weight(mesh_device, Ws, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2", cluster_axis=axis)
        Wr = {r: Ws[r] for r in range(n)}
    for i in range(2):  # the second call reuses the programs and the gather buffer
        with forced(AG_PATH=path):
            y = amm().all_gather_matmul(x, wt, cluster_axis=axis, dtype=ttnn.bfloat16)
        check(y, lambda d: ag_ref(axis, xs, Wr, d), 0.997, f"2D x {xdt} w {w} path={path} call {i}")
        ttnn.deallocate(y)
    cw = wt if w == "prep" else list(amm()._CCL_RAW.values())[-1]
    progs = {c.program for _, c in cw._calls.values()}
    assert progs and progs <= {"FusedAG", "AllGather"}, f"2D all-gather programs {progs}: not automatmul's gather"
    if path is None and xdt == "bf16" and w == "inplace":
        Kr, N = 1024, 4096
        Wrs = [torch.randn(Kr, N) / math.sqrt(Kr * n) for _ in range(n)]
        wr = ttnn_weight(mesh_device, axis, Wrs, "bf8")
        Wrr = {rank_of(axis, e): t.reshape(Kr, N) for e, t in enumerate(device_rounded(wr))}
        x2, xs2 = group_x(mesh_device, axis, S, Kr, seed=3)
        z = amm().matmul_reduce_scatter(x2, wr, cluster_axis=axis)
        check(z, lambda d: rs_ref(axis, xs2, Wrr, d), 0.998, "2D matmul_reduce_scatter")


# ------------------------------------------------------------------------------------------------ C1 AG (GCL4)
def _x_mc(kind, S, Kr):
    """x placements tt-metal's fused AG takes (GCL4 probes): L1 interleaved, L1 / DRAM width-sharded"""
    if kind == "l1":
        return ttnn.L1_MEMORY_CONFIG
    if kind == "l1ws":
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                 ttnn.ShardSpec(crs, (S, Kr // 8), ttnn.ShardOrientation.ROW_MAJOR))
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                             ttnn.ShardSpec(crs, (S, Kr // 8), ttnn.ShardOrientation.ROW_MAJOR))


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("xk", ["l1", "l1ws", "dramws"])
@pytest.mark.parametrize("S", [256, 1024])
def test_ag_x_in_place(mesh_device, device_params, axis, xk, S):
    """C1 (AG): x in L1 interleaved or L1 / DRAM width-sharded (tt-metal's fused AG takes each) is gathered where it is
    by tt-metal's all_gather (no copy to DRAM), then automatmul's matmul; tt-metal's AG signature too"""
    n = ngroups(axis)[1]
    K, Nn = 2048, 1024
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x0, xs = group_x(mesh_device, axis, S, K // n)
    x = ttnn.to_memory_config(x0, _x_mc(xk, S, K // n))
    y = amm().all_gather_matmul(x, wt, cluster_axis=axis)
    check(y, lambda d: ag_ref(axis, xs, Wr, d), 0.998, f"ag x {xk}")
    cw, _ = amm()._ccl_weight(wt, "ag", cluster_axis=axis)
    io = (amm()._op().automatmul_last_info(cw.layout) or {}).get("io") or []
    assert any("gathered in place" in e for e in io), io
    y2 = amm().all_gather_minimal_matmul_async(x, wt, cluster_axis=axis, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    y2 = y2[0] if isinstance(y2, list) else y2
    check(y2, lambda d: ag_ref(axis, xs, Wr, d), 0.998, f"agmm x {xk}")
