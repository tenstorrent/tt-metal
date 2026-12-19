# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""GCL4 (DESIGN.md, GCL4 section): the collectives' split paths apply a bias and the activation after it whatever plan
their matmul picks. Before GCL4 the split paths called the native matmul() directly, which runs a plan that does not
fuse a bias (ROWS before NAT5, the L1S conversion route, SwiGLU) without the bias and without the activation (the
caller adds both: only matmul_io did), so a split call that picked such a plan returned act-less, bias-less y with no
error (REL side finding 1). The split paths now go through matmul_io, and matmul() refuses (TT_FATAL) a bias it cannot
fuse outside matmul_io.

Cases: the shape the planner prices to ROWS (narrow N' = 256 at a large gathered S: K 2048, S 4096, in-place bf8
weight; QB2 and Galaxy), every plan kind forced through the debug hook CCL_MM_PLAN, both collectives, tt-metal's
all_gather_matmul_async signature (always the split path). PCC per die against torch on the device-rounded inputs."""
import math

import pytest
import torch

import ttnn

from tests.ttnn.unit_tests.operations.matmul.test_automatmul_ccl_io import (
    AXES,
    C,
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


def _forced(call, plan):
    """a call under a forced plan; a plan the shape has no configuration for (ROWS at S 512, N' 512) is skipped"""
    try:
        return call()
    except ValueError as e:
        if plan is not None and f"no {plan} config" in str(e):
            pytest.skip(f"no {plan} configuration for this shape")
        raise
ACTS = {None: lambda y: y, "relu": torch.relu, "silu": torch.nn.functional.silu}


def _bias(mesh, axis, n, N, seed=7):
    torch.manual_seed(seed)
    bs = [torch.randn(N) * 0.5 + 0.25 for _ in range(n)]  # large next to y: a dropped bias cannot pass the PCC floor
    b = mesh_per_die(mesh, [bs[rank_of(axis, d)].reshape(1, N) for d in range(R * C)], ttnn.bfloat16)
    return b, {rank_of(axis, e): t.reshape(-1, N)[0] for e, t in enumerate(per_die(b))}


def _split_mode(wt, kind, axis):
    """the split path's matmul mode and io (the collective weight's layout, its last call)"""
    cw, _ = amm()._ccl_weight(wt, kind, cluster_axis=axis)
    li = amm()._op().automatmul_last_info(cw.layout)
    return (li or {}).get("mode"), (li or {}).get("io")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("act", [None, "relu", "silu"], ids=["noact", "relu", "silu"])
@pytest.mark.parametrize("plan", [None, "ROWS", "2D"], ids=["priced", "rows", "2d"])
@pytest.mark.parametrize("S, K, Nn", [(4096, 2048, 256), (512, 5120, 512)], ids=["s4096_n256", "s512_n512"])
def test_ag_split_bias_act(mesh_device, device_params, axis, act, plan, S, K, Nn):
    n = ngroups(axis)[1]
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    b, bias_r = _bias(mesh_device, axis, n, Nn)
    with forced(AG_PATH="split", CCL_MM_PLAN=plan):
        y = _forced(lambda: amm().all_gather_matmul(x, wt, cluster_axis=axis, activation=act, bias=b), plan)
    mode, io = _split_mode(wt, "ag", axis)
    print(f"GCL4 ag S={S} K={K} N={Nn} plan={plan} act={act}: split matmul mode {mode} io {io}")
    if plan is not None:
        assert mode == plan, f"forced {plan}, ran {mode}"
    check(y, lambda d: ACTS[act](ag_ref(axis, xs, Wr, d, bias=bias_r)), 0.997, f"ag split {plan}/{act} ({mode})")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("plan", [None, "ROWS", "2D"], ids=["priced", "rows", "2d"])
@pytest.mark.parametrize("S, Kr, N", [(4096, 2048, 256), (256, 1024, 4096)], ids=["s4096_n256", "s256_n4096"])
def test_rs_split_bias(mesh_device, device_params, axis, plan, S, Kr, N):
    n = ngroups(axis)[1]
    torch.manual_seed(0)
    Ws = [torch.randn(Kr, N) / math.sqrt(Kr * n) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")  # a ttnn weight: the split path
    Wr = {rank_of(axis, e): t.reshape(Kr, N) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, Kr)
    b, bias_r = _bias(mesh_device, axis, n, N)
    with forced(CCL_MM_PLAN=plan):
        y = _forced(lambda: amm().matmul_reduce_scatter(x, wt, cluster_axis=axis, bias=b), plan)
    mode, io = _split_mode(wt, "rs", axis)
    print(f"GCL4 rs S={S} Kr={Kr} N={N} plan={plan}: split matmul mode {mode} io {io}")
    if plan is not None:
        assert mode == plan, f"forced {plan}, ran {mode}"
    check(y, lambda d: rs_ref(axis, xs, Wr, d, bias_r), 0.997, f"rs split {plan} ({mode})")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("plan", [None, "ROWS"], ids=["priced", "rows"])
def test_all_gather_matmul_async_bias_act(mesh_device, device_params, axis, plan):
    """tt-metal's all_gather_matmul_async signature (always the split path) at the ROWS-priced shape"""
    if R > 1 and C > 1:
        pytest.skip("all_gather_matmul_async gathers over the whole mesh (cluster_axis None): one axis only (QB2)")
    n = ngroups(axis)[1]
    S, K, Nn = 4096, 2048, 256
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    b, bias_r = _bias(mesh_device, axis, n, Nn)
    with forced(CCL_MM_PLAN=plan):
        ag, y = amm().all_gather_matmul_async(x, wt, bias=b, activation="relu")
    check(y, lambda d: torch.relu(ag_ref(axis, xs, Wr, d, bias=bias_r)), 0.997, f"agmm_async {plan}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("act", [None, "relu"], ids=["noact", "relu"])
@pytest.mark.parametrize("plan", [None, "ROWS"], ids=["priced", "rows"])
@pytest.mark.parametrize("S, K, Nn", [(512, 5120, 512), (4096, 2048, 256)], ids=["s512_n512", "s4096_n256"])
def test_ag_split_bias_persistent_output(mesh_device, device_params, axis, act, plan, S, K, Nn):
    """a persistent output with a bias: written in place when the split matmul's plan fuses the bias (no copy in io, as
    before GCL4); a plan that does not fuse it adds the bias after, into the output (NAT6's R12a)"""
    n = ngroups(axis)[1]
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    b, bias_r = _bias(mesh_device, axis, n, Nn)
    out = ttnn.from_torch(torch.zeros(1, 1, S, Nn), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
    with forced(AG_PATH="split", CCL_MM_PLAN=plan):
        y = _forced(lambda: amm().all_gather_matmul(x, wt, cluster_axis=axis, activation=act, bias=b,
                                                    output_tensor=out), plan)
    mode, io = _split_mode(wt, "ag", axis)
    io = io or []
    print(f"GCL4 ag out S={S} N={Nn} plan={plan} act={act}: mode {mode} io {io}")
    assert y.buffer_address() == out.buffer_address()
    fused = not any("bias: added after" in e for e in io)
    if mode in ("2D", "BANDS", "1D"):  # plans that fuse a row bias: in place, nothing converted
        assert fused and not any("copy" in e for e in io), f"{mode}: the fused bias must write in place: {io}"
    if not fused:  # (NAT6 R12a: added into output_tensor in place; before it, a copy)
        assert any("into output_tensor" in e or "copy" in e for e in io), io
    check(out, lambda d: ACTS[act](ag_ref(axis, xs, Wr, d, bias=bias_r)), 0.997, f"ag out {plan}/{act} ({mode})")


# ------------------------------------------------------------------------------------------------ RS output I/O (C5-C7)
@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("opt", ["odt_bf8", "odt_bf4", "out_tensor", "out_tensor_bf8", "l1_width", "l1_height",
                                 "dram_width"])
def test_rs_split_native_output(mesh_device, device_params, axis, opt):
    """GCL4: the split RS path's output dtype (C5: partials in the output dtype, no typecast), placement (C6: sharded
    written by tt-metal's RS) and persistent output (C7: written in place by the RS) need no op after the RS"""
    n = ngroups(axis)[1]
    S, Kr, N = 256, 1024, 4096
    Nb = N // n
    torch.manual_seed(0)
    Ws = [torch.randn(Kr, N) / math.sqrt(Kr * n) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(Kr, N) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, Kr)
    b, bias_r = _bias(mesh_device, axis, n, N)
    kw = {"bias": b}
    want_dt = {"odt_bf8": ttnn.bfloat8_b, "odt_bf4": ttnn.bfloat4_b, "out_tensor_bf8": ttnn.bfloat8_b}.get(opt,
                                                                                                     ttnn.bfloat16)
    if want_dt != ttnn.bfloat16:
        kw["dtype"] = want_dt
    grid = mesh_device.compute_with_storage_grid_size()
    if opt == "l1_width":
        crs = ttnn.num_cores_to_corerangeset(8, grid, True)
        kw["memory_config"] = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                                ttnn.ShardSpec(crs, (S, Nb // 8), ttnn.ShardOrientation.ROW_MAJOR))
    if opt == "l1_height":
        crs = ttnn.num_cores_to_corerangeset(8, grid, True)
        kw["memory_config"] = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                                ttnn.ShardSpec(crs, (S // 8, Nb), ttnn.ShardOrientation.ROW_MAJOR))
    if opt == "dram_width":
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
        kw["memory_config"] = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                                                ttnn.ShardSpec(crs, (S, Nb // 8), ttnn.ShardOrientation.ROW_MAJOR))
    out = None
    if opt.startswith("out_tensor"):
        out = ttnn.from_torch(torch.zeros(1, 1, S, Nb), dtype=want_dt, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                              memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
        kw["output_tensor"] = out
    y = amm().matmul_reduce_scatter(x, wt, cluster_axis=axis, **kw)
    mode, io = _split_mode(wt, "rs", axis)
    print(f"GCL4 rs {opt}: mode {mode} io {io} out {y.memory_config()}")
    assert y.dtype == want_dt
    if out is not None:
        assert y.buffer_address() == out.buffer_address()
    if "memory_config" in kw:
        assert y.memory_config().memory_layout == kw["memory_config"].memory_layout
        assert y.memory_config().buffer_type == kw["memory_config"].buffer_type
    assert not any(k in e for e in (io or []) for k in ("typecast", "rs out:", "copy")), io
    # bf4_b: the partials are bf4_b too, reduced as tt-metal's fused RS reduces its matmul dtype, so the output carries
    # n + 1 bf4 roundings (the die's partial, then one per ring hop's add). With PCC = 1 / sqrt(1 + r s2) for r roundings
    # of relative error variance s2 each, the measured 0.960 (QB2, n 4, 291830) and 0.930 (Galaxy axis 0, n 8, 291832)
    # both give s2 = 0.017-0.021 per bf4 rounding; the floor takes s2 = 0.03 (QB2 0.934, Galaxy n 8 0.877). bf8_b keeps a
    # fixed floor (its s2 is ~1 / 256 of bf4's).
    floor = 1.0 / math.sqrt(1.0 + (n + 1) * 0.03) if want_dt == ttnn.bfloat4_b else (
        0.995 if want_dt == ttnn.bfloat8_b else 0.998)
    check(y, lambda d: rs_ref(axis, xs, Wr, d, bias_r), floor, f"rs {opt}")


# ------------------------------------------------------------------------------------------------ F21 / L1 weight (GCL4)
@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("act", ["relu", "silu"])
def test_mmrs_signature_fused_activation(mesh_device, device_params, axis, act):
    """tt-metal's minimal_matmul_strided_reduce_scatter_async fused_activation: applied to the matmul's output (bias
    included) before the reduction (tt-metal does the same: Galaxy 291832 probe rs_relu)"""
    n = ngroups(axis)[1]
    S, Kr, N = 256, 1024, 4096
    torch.manual_seed(0)
    Ws = [torch.randn(Kr, N) / math.sqrt(Kr * n) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(Kr, N) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, Kr)
    b, bias_r = _bias(mesh_device, axis, n, N)
    op = {"relu": ttnn.UnaryOpType.RELU, "silu": ttnn.UnaryOpType.SILU}[act]
    mm, rs = amm().minimal_matmul_strided_reduce_scatter_async(
        x, wt, 3, None, ttnn.CoreCoord(0, 8), cluster_axis=axis, bias=b, fused_activation=ttnn.UnaryWithParam(op))
    f = ACTS[act]
    check(mm, lambda d: f(xs[d].reshape(S, Kr) @ Wr[rank_of(axis, d)] + bias_r[rank_of(axis, d)]), 0.998, f"mm {act}")
    Nb = N // n

    def ref(d):
        tot = sum(f(xs[e].reshape(S, Kr) @ Wr[rank_of(axis, e)] + bias_r[rank_of(axis, e)])
                  for e in range(R * C) if (e // C if axis == 1 else e % C) == (d // C if axis == 1 else d % C))
        r = rank_of(axis, d)
        return tot[:, r * Nb:(r + 1) * Nb]

    check(rs, ref, 0.998, f"rs {act}")


# ------------------------------------------------------------------------------------------- two-tensor RS input (GCL4)
@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("Kp", [512, 384], ids=["half", "k384"])
@pytest.mark.parametrize("S", [256, 1024])
def test_rs_two_tensor(mesh_device, device_params, axis, S, Kp):
    """tt-metal's minimal_matmul_strided_reduce_scatter_async with x = [prefix, suffix] concatenated over K (prefix
    [.., S, Kp], suffix [.., S, Kr - Kp], the weight the full [Kr, N]): one 2D matmul program whose in0 sender reads K
    tiles [0, Kp / 32) from the prefix and the rest from the suffix, in place (no concat); then the reduce-scatter. With
    a bias; reference: (concat over K of prefix / suffix) @ W per die, then the group's sum"""
    n = ngroups(axis)[1]
    Kr, N = 1024, 4096
    torch.manual_seed(0)
    Ws = [torch.randn(Kr, N) / math.sqrt(Kr * n) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(Kr, N) for e, t in enumerate(device_rounded(wt))}
    xp, xps = group_x(mesh_device, axis, S, Kp, seed=1)
    xq, xqs = group_x(mesh_device, axis, S, Kr - Kp, seed=2)
    xs = [torch.cat([xps[d], xqs[d]], dim=-1) for d in range(R * C)]  # the concatenated x as the device holds it
    b, bias_r = _bias(mesh_device, axis, n, N)
    mm, rs = amm().minimal_matmul_strided_reduce_scatter_async(
        [xp, xq], wt, 3, None, ttnn.CoreCoord(0, 8), cluster_axis=axis, bias=b)
    li = amm().last_info(wt) or {}  # (the RS signature's matmul: automatmul.matmul on the ttnn weight read in place)
    mode, io = li.get("mode"), li.get("io")
    print(f"GCL4 rs two-tensor S={S} Kp={Kp} Kr={Kr} N={N}: matmul mode {mode} io {io}")
    assert mode == "2D", f"a two-tensor input runs the 2D program, ran {mode}"
    assert not io, f"a two-tensor input is read in place (no conversion), got io {io}"
    check(mm, lambda d: xs[d].reshape(S, Kr) @ Wr[rank_of(axis, d)] + bias_r[rank_of(axis, d)], 0.998,
          f"mm two-tensor Kp {Kp}")
    check(rs, lambda d: rs_ref(axis, xs, Wr, d, bias_r), 0.998, f"rs two-tensor Kp {Kp}")
    # matmul_reduce_scatter_async's signature takes the same two-tensor x (its group: the whole mesh, as tt-metal; a
    # one-row mesh's, i.e. axis 1 on QB2)
    if R == 1 and axis == 1:
        mm2, rs2 = amm().matmul_reduce_scatter_async([xp, xq], wt, bias=b)
        check(mm2, lambda d: xs[d].reshape(S, Kr) @ Wr[rank_of(axis, d)] + bias_r[rank_of(axis, d)], 0.998,
              f"mm2 two-tensor Kp {Kp}")
        check(rs2, lambda d: rs_ref(axis, xs, Wr, d, bias_r), 0.998, f"mrs two-tensor Kp {Kp}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("S", [256, 1024])
def test_rs_two_tensor_unaligned(mesh_device, device_params, axis, S):
    """a prefix K that is not whole tiles (400 + 624 of 1024), as tt-metal's fused concat takes it: each tensor on its
    own padded tiles, the weight padded per segment (prepare_weight_for_concatenated_input's layout: [W[:400], 16 zero
    rows, W[400:], 16 zero rows], K 1056); read in place by the 2D program, no concat"""
    n = ngroups(axis)[1]
    Kr, N, Kp = 1024, 4096, 400
    torch.manual_seed(0)
    Ws = [torch.randn(Kr, N) / math.sqrt(Kr * n) for _ in range(n)]

    def seg(w):
        return torch.cat([w[:Kp], torch.zeros(416 - Kp, N), w[Kp:], torch.zeros(640 - (Kr - Kp), N)], dim=0)
    wt = ttnn_weight(mesh_device, axis, [seg(w) for w in Ws], "bf8")
    Wp = {rank_of(axis, e): t.reshape(1056, N) for e, t in enumerate(device_rounded(wt))}
    Wr = {r: torch.cat([w[:Kp], w[416:416 + Kr - Kp]], dim=0) for r, w in Wp.items()}  # the device's W, unpadded
    xp, xps = group_x(mesh_device, axis, S, Kp, seed=1)
    xq, xqs = group_x(mesh_device, axis, S, Kr - Kp, seed=2)
    xs = [torch.cat([xps[d], xqs[d]], dim=-1) for d in range(R * C)]
    mm, rs = amm().minimal_matmul_strided_reduce_scatter_async([xp, xq], wt, 3, None, ttnn.CoreCoord(0, 8),
                                                               cluster_axis=axis)
    check(mm, lambda d: xs[d].reshape(S, Kr) @ Wr[rank_of(axis, d)], 0.998, "mm two-tensor unaligned")
    check(rs, lambda d: rs_ref(axis, xs, Wr, d), 0.998, "rs two-tensor unaligned")


def _place(mesh, t, kind, S, K):
    """t (DRAM interleaved, from group_x) in placement kind: dram | l1 (interleaved) | l1ws | dramws (WIDTH_SHARDED,
    whole tiles per shard)"""
    if kind == "dram":
        return t
    if kind == "l1":
        return ttnn.to_memory_config(t, ttnn.L1_MEMORY_CONFIG)
    nc = 8 if (K // 8) % 32 == 0 else 4
    if kind == "l1ws":
        crs = ttnn.num_cores_to_corerangeset(nc, mesh.compute_with_storage_grid_size(), True)
        bt = ttnn.BufferType.L1
    else:
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nc - 1, 0))})
        bt = ttnn.BufferType.DRAM
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, bt,
                           ttnn.ShardSpec(crs, (S, K // nc), ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.to_memory_config(t, mc)


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("p1, p2, dt, Kp", [
    ("l1", "l1", "bf16", 512), ("l1ws", "l1ws", "bf16", 512), ("dramws", "dramws", "bf16", 512),
    ("l1", "dram", "bf16", 384), ("dram", "l1ws", "bf16", 512), ("dramws", "l1", "bf16", 512),
    ("dram", "dram", "bf8", 512), ("dram", "dram", "fp32", 384), ("l1ws", "l1ws", "bf8", 512),
    ("dramws", "dramws", "fp32", 512)],
    ids=["l1", "l1ws", "dramws", "l1_dram", "dram_l1ws", "dramws_l1", "bf8", "fp32", "l1ws_bf8", "dramws_fp32"])
@pytest.mark.parametrize("S", [256, 1024])
def test_rs_two_tensor_placements(mesh_device, device_params, axis, S, p1, p2, dt, Kp):
    """the two-tensor x in the placements tt-metal's two-tensor MMRS accepts (Galaxy probes, PCC 0.99999): both L1
    interleaved, both L1 / DRAM WIDTH_SHARDED, mixed placements; bf8 / fp32 inputs. Read in place by the 2D program's
    own in0 sender (two interleaved tensors in one buffer type by bank, else through their TensorAccessors), no
    conversion; mm and rs against torch on the inputs as the device holds them"""
    n = ngroups(axis)[1]
    Kr, N = 1024, 4096
    torch.manual_seed(0)
    Ws = [torch.randn(Kr, N) / math.sqrt(Kr * n) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(Kr, N) for e, t in enumerate(device_rounded(wt))}
    xp0, _ = group_x(mesh_device, axis, S, Kp, dtype=dt, seed=1)
    xq0, _ = group_x(mesh_device, axis, S, Kr - Kp, dtype=dt, seed=2)
    xp, xq = _place(mesh_device, xp0, p1, S, Kp), _place(mesh_device, xq0, p2, S, Kr - Kp)
    xs = [torch.cat([a, b], dim=-1) for a, b in zip(per_die(xp), per_die(xq))]
    b, bias_r = _bias(mesh_device, axis, n, N)
    mm, rs = amm().minimal_matmul_strided_reduce_scatter_async(
        [xp, xq], wt, 3, None, ttnn.CoreCoord(0, 8), cluster_axis=axis, bias=b)
    li = amm().last_info(wt) or {}
    mode, io = li.get("mode"), li.get("io")
    print(f"GCL4 rs two-tensor {p1}+{p2} {dt} S={S} Kp={Kp}: matmul mode {mode} io {io}")
    assert mode == "2D", f"a two-tensor input runs the 2D program, ran {mode}"
    assert not io, f"a two-tensor input is read in place (no conversion), got io {io}"
    check(mm, lambda d: xs[d].reshape(S, Kr) @ Wr[rank_of(axis, d)] + bias_r[rank_of(axis, d)], 0.998,
          f"mm two-tensor {p1}+{p2} {dt}")
    check(rs, lambda d: rs_ref(axis, xs, Wr, d, bias_r), 0.998, f"rs two-tensor {p1}+{p2} {dt}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("S", [256, 1024])
def test_rs_two_tensor_addcmul(mesh_device, device_params, axis, S):
    """the two-tensor x with the RS's addcmul (fused_ternary_scalar 0.5, addcmul_input_tensor1 / 2 [S, N / n] per die):
    the matmul reads the two tensors in place, the addcmul runs in the RS's last step (_rs_common); out = a + 0.5 rs b"""
    n = ngroups(axis)[1]
    Kr, Kp, N = 1024, 384, 4096
    Nb = N // n
    torch.manual_seed(0)
    Ws = [torch.randn(Kr, N) / math.sqrt(Kr * n) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(Kr, N) for e, t in enumerate(device_rounded(wt))}
    xp, xps = group_x(mesh_device, axis, S, Kp, seed=1)
    xq, xqs = group_x(mesh_device, axis, S, Kr - Kp, seed=2)
    xs = [torch.cat([xps[d], xqs[d]], dim=-1) for d in range(R * C)]
    b, bias_r = _bias(mesh_device, axis, n, N)
    torch.manual_seed(5)
    ta = mesh_per_die(mesh_device, [torch.randn(S, Nb) for _ in range(R * C)], ttnn.bfloat16)
    tb = mesh_per_die(mesh_device, [torch.randn(S, Nb) * 0.5 + 0.5 for _ in range(R * C)], ttnn.bfloat16)
    ar, br = [t.reshape(S, Nb) for t in per_die(ta)], [t.reshape(S, Nb) for t in per_die(tb)]
    mm, rs = amm().minimal_matmul_strided_reduce_scatter_async(
        [xp, xq], wt, 3, None, ttnn.CoreCoord(0, 8), num_links=2, topology=ttnn.Topology.Ring, cluster_axis=axis,
        bias=b, fused_ternary_scalar=0.5, addcmul_input_tensor1=ta, addcmul_input_tensor2=tb)
    check(mm, lambda d: xs[d].reshape(S, Kr) @ Wr[rank_of(axis, d)] + bias_r[rank_of(axis, d)], 0.998,
          "mm two-tensor addcmul")
    check(rs, lambda d: ar[d] + 0.5 * rs_ref(axis, xs, Wr, d, bias_r) * br[d], 0.997, "rs two-tensor addcmul")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("case", ["unaligned", "dtype", "tile16", "three"])
def test_rs_two_tensor_refused(mesh_device, device_params, axis, case):
    """what the in-place two-tensor read does not take is refused (ValueError) before anything runs: a prefix whose K is
    not whole tiles against a weight not padded per segment (tt-metal refuses it too: prefix_padded_K +
    suffix_padded_K must equal the weight's K), two dtypes (tt-metal refuses it too), a prefix in 16x32 tiles (tt-metal
    accepts it and returns wrong data, PCC 0.05: defect T-10), more than two tensors"""
    n = ngroups(axis)[1]
    S, Kr, N = 256, 1024, 4096
    torch.manual_seed(0)
    Ws = [torch.randn(Kr, N) / math.sqrt(Kr * n) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Kp = 400 if case == "unaligned" else 512
    xp, _ = group_x(mesh_device, axis, S, Kp, seed=1)
    xq, _ = group_x(mesh_device, axis, S, Kr - Kp, seed=2)
    xs = [xp, xq]
    if case == "dtype":
        xs = [xp, group_x(mesh_device, axis, S, Kr - Kp, dtype="bf8", seed=2)[0]]
    if case == "tile16":
        full = torch.randn(R * C, 1, S, Kp)
        xs = [ttnn.from_torch(full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([16, 32]),
                              device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                              mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0)), xq]
    if case == "three":
        xs = [xp, xq, xq]
    with pytest.raises(ValueError, match="two-tensor|two tensors"):
        amm().minimal_matmul_strided_reduce_scatter_async(xs, wt, 3, None, ttnn.CoreCoord(0, 8), cluster_axis=axis)


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split", None])
@pytest.mark.parametrize("S, K, Nn", [(256, 2048, 512), (2048, 6144, 1280)])
def test_ag_weight_in_l1(mesh_device, device_params, axis, path, S, K, Nn):
    """an all-gather weight in L1 interleaved (tt-metal's fused AG takes it, Galaxy 291832 probe ag_w_l1): read in place
    by the fused AG's 2D in1 sender (GCL4), or by the split path's matmul; the priced pick (None) too. An L1-sharded
    weight stays refused"""
    n = ngroups(axis)[1]
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = mesh_per_die(mesh_device, [Ws[rank_of(axis, d)] for d in range(R * C)], ttnn.bfloat8_b,
                      memory_config=ttnn.L1_MEMORY_CONFIG)
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    y = amm().all_gather_matmul(x, wt, cluster_axis=axis, path=path)
    check(y, lambda d: ag_ref(axis, xs, Wr, d), 0.998, f"ag L1 weight path={path} S {S}")
    if path is None and S == 256:
        sh = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                               ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0),
                                                                                ttnn.CoreCoord(7, 0))]),
                                              [K, Nn // 8], ttnn.ShardOrientation.ROW_MAJOR))
        ws = mesh_per_die(mesh_device, [Ws[rank_of(axis, d)] for d in range(R * C)], ttnn.bfloat8_b, memory_config=sh)
        with pytest.raises(ValueError):
            amm().all_gather_matmul(x, ws, cluster_axis=axis)


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split", None])
@pytest.mark.parametrize("S, h", [(256, 1088), (1024, 2176), (2048, 1088)])
def test_ag_swiglu_bias(mesh_device, device_params, axis, S, h, path):
    """F22: a bias with SwiGLU on tt-metal's fuse_swiglu weight (per die [g0, u0, g1, u1, ...]): the bias of the paired
    width added before the gate / up fold (as tt-metal's fused AG, Galaxy 293045 probe) by the 2D program, on the split
    path and (F22b) in the fused AG's program; None: the priced pick. h 2176 (N' 4352, Nt % 8 == 0: the weight read in
    natural order, the NaN of QB2 294213)"""
    n = ngroups(axis)[1]
    K = 5120
    torch.manual_seed(0)
    Wp = [torch.randn(K, 2 * h) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Wp, "bf8")
    Wd = {rank_of(axis, e): t.reshape(K, 2 * h) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    b, bias_r = _bias(mesh_device, axis, n, 2 * h)
    y = amm().all_gather_matmul(x, wt, cluster_axis=axis, activation="swiglu", swiglu=True, bias=b, path=path)
    assert list(y.shape) == [1, 1, S, h]

    def ref(d):
        z = ag_ref(axis, xs, Wd, d, bias=bias_r).reshape(S, h // 32, 2, 32)
        return (torch.nn.functional.silu(z[:, :, 0]) * z[:, :, 1]).reshape(S, h)

    check(y, ref, 0.995, f"swiglu+bias S {S} h {h} path {path}")
    if path == "split":
        cw, _ = amm()._ccl_weight(wt, "ag", cluster_axis=axis, swiglu=True)  # (the SwiGLU wrap's own entry)
        mode = (amm()._op().automatmul_last_info(cw.layout) or {}).get("mode")
        assert mode == "2D", mode


# ------------------------------------------------------------------------------------------------ AG fused_activation (GCL4)
_UNARY = {  # name: (ttnn.UnaryWithParam factory, torch reference, PCC floor)
    "elu": (lambda: ttnn.UnaryWithParam(ttnn.UnaryOpType.ELU, 1.0), torch.nn.functional.elu, 0.997),
    "leaky_relu": (lambda: ttnn.UnaryWithParam(ttnn.UnaryOpType.LEAKY_RELU, 0.1),
                   lambda z: torch.nn.functional.leaky_relu(z, 0.1), 0.997),
    "hardswish": (lambda: ttnn.UnaryWithParam(ttnn.UnaryOpType.HARDSWISH), torch.nn.functional.hardswish, 0.997),
    "abs": (lambda: ttnn.UnaryWithParam(ttnn.UnaryOpType.ABS), torch.abs, 0.997),
    "exp": (lambda: ttnn.UnaryWithParam(ttnn.UnaryOpType.EXP), torch.exp, 0.99),
    "gelu": (lambda: ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU), torch.nn.functional.gelu, 0.997),
}


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split"])
@pytest.mark.parametrize("act", sorted(_UNARY))
def test_ag_fused_activation_unary(mesh_device, device_params, axis, path, act):
    """tt-metal's all_gather_minimal_matmul_async fused_activation (any ttnn.UnaryWithParam): fused into the 2D
    epilogue after the bias (NAT17's P2, KEY:UNARY) on both paths, as tt-metal applies it to the matmul's output"""
    n = ngroups(axis)[1]
    S, K, Nn = 512, 2048, 1024
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    b, bias_r = _bias(mesh_device, axis, n, Nn)
    mk, f, floor = _UNARY[act]
    with forced(AG_PATH=path):
        y = amm().all_gather_minimal_matmul_async(x, wt, bias_tensor=b, fused_activation=mk(), cluster_axis=axis,
                                                   memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16)
    y = y[0] if isinstance(y, list) else y
    check(y, lambda d: f(ag_ref(axis, xs, Wr, d, bias=bias_r)), floor, f"ag {act} path={path}")
