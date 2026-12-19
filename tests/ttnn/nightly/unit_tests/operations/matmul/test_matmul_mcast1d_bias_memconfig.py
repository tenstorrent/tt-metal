# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Parametrized ttsim probe: ttnn.linear fused-bias across weight+bias configurations
OUTSIDE #69167 (@EazyHood: DRAM WIDTH_SHARDED weight + DRAM INTERLEAVED bias).

Cells covered:
  A: HEIGHT_SHARDED DRAM weight + INTERLEAVED DRAM bias
  B: BLOCK_SHARDED  DRAM weight + INTERLEAVED DRAM bias
  C: WIDTH_SHARDED  L1   weight + INTERLEAVED DRAM bias
  D: HEIGHT_SHARDED L1   weight + INTERLEAVED DRAM bias
  E: BLOCK_SHARDED  L1   weight + INTERLEAVED DRAM bias
  F: SHARDED weight + SHARDED-like-weight bias (L1 WIDTH, DRAM WIDTH), plus BIAS_SHARDED subblock/is_dram checks
"""

import pytest
import torch
import ttnn


def _pearson_pcc(golden: torch.Tensor, actual: torch.Tensor) -> float:
    g = golden.float().reshape(-1)
    a = actual.float().reshape(-1)
    g = g - g.mean()
    a = a - a.mean()
    denom = torch.sqrt(torch.sum(g * g) * torch.sum(a * a))
    if float(denom) == 0.0:
        return 1.0 if torch.equal(golden.float(), actual.float()) else 0.0
    return float(torch.sum(g * a) / denom)


def _capture_ops(fn):
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
    try:
        fn()
    finally:
        captured = ttnn.graph.end_graph_capture()
    return [
        node["params"]["name"]
        for node in captured
        if node.get("node_type") == "function_start" and "name" in node.get("params", {})
    ]


def _make_grid_set(cols: int, rows: int) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cols - 1, rows - 1))}
    )


def _make_sharded_mem(layout, buf_type, grid_cols: int, grid_rows: int, shard_h: int, shard_w: int):
    grid = _make_grid_set(grid_cols, grid_rows)
    spec = ttnn.ShardSpec(grid, [shard_h, shard_w], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(layout, buf_type, spec)


def _hifi_compute_config(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def _exec_case(
    cell: str,
    case_id: str,
    tt_x,
    tt_w,
    tt_b,
    torch_ref: torch.Tensor,
    program_config=None,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
    compute_kernel_config=None,
    expect_valid: bool = True,
    pcc_threshold: float = 0.9999,
):
    bias_mode = "UNKNOWN"
    try:
        try:
            op_names = _capture_ops(
                lambda: ttnn.linear(
                    tt_x,
                    tt_w,
                    bias=tt_b,
                    program_config=program_config,
                    memory_config=memory_config,
                    compute_kernel_config=compute_kernel_config,
                )
            )
            has_bin = any("Binary" in n or "Add" in n for n in op_names)
            bias_mode = "POST_ADD" if has_bin else "FUSED"
        except Exception as cap_exc:
            bias_mode = f"CAP_ERR:{type(cap_exc).__name__}"

        tt_out = ttnn.linear(
            tt_x,
            tt_w,
            bias=tt_b,
            program_config=program_config,
            memory_config=memory_config,
            compute_kernel_config=compute_kernel_config,
        )
        got = ttnn.to_torch(tt_out)
        pcc = _pearson_pcc(torch_ref, got)
        max_diff = float(torch.max(torch.abs(torch_ref.float() - got.float())))
        status = "PASS" if pcc >= pcc_threshold else "SILENT_FAIL"
        print(
            f"TTSIM_CELL | {cell} | {case_id} | {bias_mode} | {status} | PCC={pcc:.6f} | max_diff={max_diff:.5f}",
            flush=True,
        )
        assert pcc >= pcc_threshold, (
            f"[{cell}/{case_id}] {bias_mode} wrong output: PCC={pcc:.6f}, max_diff={max_diff:.5f}"
        )
    except AssertionError:
        raise
    except Exception as exc:
        msg = " ".join(str(exc).split())
        if len(msg) > 220:
            msg = msg[:220] + "..."
        is_opt_crash = "bad_optional_access" in msg
        is_cb_crash = "circular_buffer_config" in msg
        tag = (
            "CRASH_BAD_OPTIONAL"
            if is_opt_crash
            else ("CRASH_CB_ON_DRAM" if is_cb_crash else ("TT_FATAL" if not expect_valid else "ERR_UNEXPECTED"))
        )
        print(
            f"TTSIM_CELL | {cell} | {case_id} | {bias_mode} | {tag} | PCC=N/A | {msg}",
            flush=True,
        )
        if expect_valid or is_opt_crash or is_cb_crash:
            pytest.fail(f"[{cell}/{case_id}] ({bias_mode}) raised {tag}: {msg}")


def _build_tensors(
    device,
    M,
    K,
    N,
    w_mem,
    b_mem=ttnn.DRAM_MEMORY_CONFIG,
    x_mem=ttnn.DRAM_MEMORY_CONFIG,
    batch=1,
    full_bias=False,
):
    torch.manual_seed(42)
    x_shape = (1, batch, M, K) if batch > 1 else (M, K)
    w_shape = (1, batch, K, N) if batch > 1 else (K, N)
    b_shape = (1, 1, M, N) if full_bias else ((1, 1, 1, N) if batch > 1 else (1, N))

    x = torch.randn(*x_shape, dtype=torch.bfloat16)
    w = torch.randn(*w_shape, dtype=torch.bfloat16)
    col_ramp = torch.linspace(-4.0, 4.0, steps=N, dtype=torch.float32)
    b_vals = (torch.randn(*b_shape, dtype=torch.float32) * 0.5 + col_ramp).to(torch.bfloat16)

    ref = (torch.matmul(x.float(), w.float()) + b_vals.float()).to(torch.bfloat16)

    tt_x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=x_mem)
    tt_w = ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=w_mem)
    tt_b = ttnn.from_torch(b_vals, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=b_mem)
    return tt_x, tt_w, tt_b, ref


# ===========================================================================
# Cell A: HEIGHT_SHARDED DRAM weight + INTERLEAVED DRAM bias
# ===========================================================================
def test_a1_dram_height_sharded_default_unbatched(device):
    M, K, N = 64, 256, 512  # 8x16 weight tiles across 8 DRAM banks -> 16 tiles/bank; 16 bias tiles
    dx, dy = device.dram_grid_size().x, device.dram_grid_size().y
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, dx, dy, K // (dx * dy), N)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem)
    _exec_case("A", "A1_default_unbatched_dram_hs", tt_x, tt_w, tt_b, ref, program_config=None, expect_valid=False)


def test_a2_dram_height_sharded_mcast1d_is_sharded(device):
    M, K, N = 32, 256, 512
    dx, dy = device.dram_grid_size().x, device.dram_grid_size().y
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, dx, dy, K // (dx * dy), N)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem)
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(8, 1),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=2,
        per_core_M=1,
        per_core_N=2,
        fuse_batch=True,
        mcast_in0=True,
    )
    _exec_case("A", "A2_mcast1d_in0_dram_hs", tt_x, tt_w, tt_b, ref, program_config=pc, expect_valid=False)


def test_a3_dram_height_sharded_mcast2d(device):
    M, K, N = 64, 256, 512
    dx, dy = device.dram_grid_size().x, device.dram_grid_size().y
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, dx, dy, K // (dx * dy), N)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem)
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(4, 2),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=2,
        out_block_h=1,
        out_block_w=4,
        per_core_M=1,
        per_core_N=4,
        transpose_mcast=False,
        fuse_batch=True,
    )
    _exec_case("A", "A3_mcast2d_dram_hs", tt_x, tt_w, tt_b, ref, program_config=pc, expect_valid=False)


def test_a4_dram_height_sharded_batched_linear(device):
    """Cell A: batched DRAM HEIGHT_SHARDED weight using optimal DRAM-bank worker grid + DRAM INTERLEAVED bias."""
    opt_cores = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    batch = len(opt_cores)
    M, K, N = 32, 128, 512  # 64 weight tiles/bank; 16 bias tiles
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in opt_cores])
    x_mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_grid, [M, K], ttnn.ShardOrientation.ROW_MAJOR),
    )
    w_mem = _make_sharded_mem(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        device.dram_grid_size().x,
        device.dram_grid_size().y,
        K,
        N,
    )
    out_mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_grid, [M, N], ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem, x_mem=x_mem, batch=batch)
    pc = ttnn.MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig(
        in0_block_w=K // 32, per_core_M=M // 32, per_core_N=N // 32, fused_activation=None
    )
    _exec_case(
        "A",
        "A4_batched_hs_dram_linear_with_bias",
        tt_x,
        tt_w,
        tt_b,
        ref,
        program_config=pc,
        memory_config=out_mem,
        compute_kernel_config=_hifi_compute_config(device),
        expect_valid=True,
    )


def test_a5_dram_height_sharded_batched_reuse_full_bias(device):
    """Cell A: batched DRAM HEIGHT_SHARDED weight + full [M, N] bias on reuse_optimized (IN1_SHARDED omits !is_dram)."""
    batch = device.dram_grid_size().x
    M, K, N = 32, 128, 512
    x_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, 4, 2, M, K)
    w_mem = _make_sharded_mem(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        device.dram_grid_size().x,
        device.dram_grid_size().y,
        K,
        N,
    )
    out_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, 4, 2, M, N)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem, x_mem=x_mem, batch=batch, full_bias=True)
    pc = ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=(4, 2),
        in0_block_w=K // 32,
        out_subblock_h=1,
        out_subblock_w=4,
        per_core_M=M // 32,
        per_core_N=N // 32,
    )
    _exec_case(
        "A",
        "A5_dram_hs_reuse_full_bias",
        tt_x,
        tt_w,
        tt_b,
        ref,
        program_config=pc,
        memory_config=out_mem,
        compute_kernel_config=_hifi_compute_config(device),
        expect_valid=False,
    )


# ===========================================================================
# Cell B: BLOCK_SHARDED DRAM weight + INTERLEAVED DRAM bias
# ===========================================================================
@pytest.mark.parametrize("grid_cols", [4, 8], ids=["dram_4x1", "dram_8x1"])
def test_b1_dram_block_sharded_default(device, grid_cols):
    M, K, N = 64, 128, 512
    dx = min(grid_cols, device.dram_grid_size().x)
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.DRAM, dx, 1, K, N // dx)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem)
    _exec_case("B", f"B1_default_{grid_cols}x1", tt_x, tt_w, tt_b, ref, program_config=None, expect_valid=False)


def test_b2_dram_block_sharded_reuse_full_bias(device):
    M, K, N = 64, 128, 512
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.DRAM, 4, 1, K, N // 4)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem, full_bias=True)
    pc = ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=(1, 1),
        in0_block_w=K // 32,
        out_subblock_h=1,
        out_subblock_w=2,
        per_core_M=M // 32,
        per_core_N=N // 32,
    )
    _exec_case("B", "B2_reuse_full_bias_4x1", tt_x, tt_w, tt_b, ref, program_config=pc, expect_valid=False)


def test_b3_dram_block_sharded_mcast2d_reject(device):
    M, K, N = 64, 128, 512
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.DRAM, 4, 1, K, N // 4)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem)
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(4, 1),
        in0_block_w=4,
        out_subblock_h=1,
        out_subblock_w=2,
        out_block_h=2,
        out_block_w=4,
        per_core_M=2,
        per_core_N=4,
        transpose_mcast=False,
        fuse_batch=True,
    )
    _exec_case("B", "B3_mcast2d_dram_bs_reject", tt_x, tt_w, tt_b, ref, program_config=pc, expect_valid=False)


# ===========================================================================
# Cell C: WIDTH_SHARDED L1 weight + INTERLEAVED DRAM bias
# ===========================================================================
@pytest.mark.parametrize("grid_cols,grid_rows,M", [(4, 1, 32), (4, 2, 64)], ids=["l1_4x1", "l1_4x2"])
def test_c1_l1_width_sharded_default(device, grid_cols, grid_rows, M):
    K, N = 128, 512
    w_mem = _make_sharded_mem(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, grid_cols, grid_rows, K, N // (grid_cols * grid_rows)
    )
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem)
    _exec_case("C", f"C1_default_{grid_cols}x{grid_rows}", tt_x, tt_w, tt_b, ref, program_config=None, expect_valid=False)


@pytest.mark.parametrize("grid_cols", [4, 8], ids=["l1_4x1", "l1_8x1"])
def test_c2_l1_width_sharded_mcast2d(device, grid_cols):
    M, K, N = 32, 128, 512
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, grid_cols, 1, K, N // grid_cols)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem)
    per_core_N = (N // 32) // grid_cols
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(grid_cols, 1),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=per_core_N,
        per_core_M=1,
        per_core_N=per_core_N,
        transpose_mcast=False,
        fuse_batch=True,
    )
    _exec_case(
        "C",
        f"C2_mcast2d_{grid_cols}x1",
        tt_x,
        tt_w,
        tt_b,
        ref,
        program_config=pc,
        compute_kernel_config=_hifi_compute_config(device),
        expect_valid=True,
    )


@pytest.mark.parametrize("grid_cols,grid_rows,M", [(4, 1, 32), (4, 2, 64)], ids=["l1_4x1", "l1_4x2"])
def test_c3_l1_width_sharded_mcast1d_in0_true(device, grid_cols, grid_rows, M):
    """Probes Sibling Bug 1: unchecked optional_bias.value().shard_spec().value() crash."""
    K, N = 128, 512
    num_cores = grid_cols * grid_rows
    w_mem = _make_sharded_mem(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, grid_cols, grid_rows, K, N // num_cores
    )
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem)
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(grid_cols, grid_rows),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=M // 32,
        per_core_N=(N // 32) // num_cores,
        fuse_batch=True,
        mcast_in0=True,
    )
    _exec_case("C", f"C3_mcast1d_in0_true_{grid_cols}x{grid_rows}", tt_x, tt_w, tt_b, ref, program_config=pc, expect_valid=True)


def test_c4_l1_width_sharded_mcast1d_in0_false(device):
    M, K, N = 32, 128, 512
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, 4, 1, K, N // 4)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem)
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(4, 1),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=1,
        per_core_N=16,
        fuse_batch=True,
        mcast_in0=False,
    )
    _exec_case("C", "C4_mcast1d_in0_false_4x1", tt_x, tt_w, tt_b, ref, program_config=pc, expect_valid=False)


def test_c5_default_l1_hs_in0_l1_ws_in1_dram_bias(device):
    M, K, N = 128, 128, 512
    x_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, 4, 1, M // 4, K)
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, 4, 1, K, N // 4)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem, x_mem=x_mem)
    _exec_case(
        "C",
        "C5_default_l1_hs_in0_l1_ws_in1",
        tt_x,
        tt_w,
        tt_b,
        ref,
        program_config=None,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        expect_valid=False,
    )


# ===========================================================================
# Cell D: HEIGHT_SHARDED L1 weight + INTERLEAVED DRAM bias
# ===========================================================================
@pytest.mark.parametrize("grid_cols", [4, 8], ids=["l1_4x1", "l1_8x1"])
def test_d1_l1_height_sharded_default(device, grid_cols):
    M, K, N = 64, 256, 512
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, grid_cols, 1, K // grid_cols, N)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem)
    _exec_case("D", f"D1_default_{grid_cols}x1", tt_x, tt_w, tt_b, ref, program_config=None, expect_valid=False)


def test_d2_l1_height_sharded_mcast1d_reject(device):
    M, K, N = 64, 256, 512
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, 4, 1, K // 4, N)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem)
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(4, 1),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=2,
        per_core_M=2,
        per_core_N=4,
        fuse_batch=True,
        mcast_in0=True,
    )
    _exec_case("D", "D2_mcast1d_reject_4x1", tt_x, tt_w, tt_b, ref, program_config=pc, expect_valid=False)


def test_d3_l1_height_sharded_batched_reuse_full_bias(device):
    batch, M, K, N = 4, 32, 128, 512
    x_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, 4, 1, M, K)
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, 4, 1, K, N)
    out_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, 4, 1, M, N)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem, x_mem=x_mem, batch=batch, full_bias=True)
    pc = ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=(4, 1),
        in0_block_w=K // 32,
        out_subblock_h=1,
        out_subblock_w=4,
        per_core_M=M // 32,
        per_core_N=N // 32,
    )
    _exec_case(
        "D",
        "D3_batched_reuse_full_bias_4x1",
        tt_x,
        tt_w,
        tt_b,
        ref,
        program_config=pc,
        memory_config=out_mem,
        compute_kernel_config=_hifi_compute_config(device),
        expect_valid=True,
    )


# ===========================================================================
# Cell E: BLOCK_SHARDED L1 weight + INTERLEAVED DRAM bias
# ===========================================================================
@pytest.mark.parametrize("grid_cols,grid_rows,M", [(4, 2, 64), (2, 4, 128)], ids=["l1_4x2", "l1_2x4"])
def test_e1_l1_block_sharded_default(device, grid_cols, grid_rows, M):
    K, N = 128, 512
    w_mem = _make_sharded_mem(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, grid_cols, grid_rows, K // grid_rows, N // grid_cols
    )
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem)
    _exec_case("E", f"E1_default_{grid_cols}x{grid_rows}", tt_x, tt_w, tt_b, ref, program_config=None, expect_valid=False)


def test_e2_l1_block_sharded_mcast2d_reject(device):
    M, K, N = 64, 128, 512
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, 4, 2, K // 2, N // 4)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem)
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(4, 2),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=2,
        out_block_h=1,
        out_block_w=4,
        per_core_M=1,
        per_core_N=4,
        transpose_mcast=False,
        fuse_batch=True,
    )
    _exec_case("E", "E2_mcast2d_reject_4x2", tt_x, tt_w, tt_b, ref, program_config=pc, expect_valid=False)


# ===========================================================================
# Cell F: SHARDED weight + SHARDED bias (matching layout & location) + wrap/is_dram checks
# ===========================================================================
@pytest.mark.parametrize(
    "grid_cols,grid_rows,per_core_N,out_block_w,out_subblock_w,case_tag",
    [
        (4, 1, 4, 4, 4, "F1_l1_ws_4x1_single_wblk"),
        (4, 1, 4, 2, 2, "F2_l1_ws_4x1_multi_wblk2"),
        (4, 1, 4, 1, 1, "F3_l1_ws_4x1_multi_wblk4"),
        (4, 2, 2, 2, 2, "F4_l1_ws_4x2_single_wblk"),
        (4, 2, 2, 1, 1, "F5_l1_ws_4x2_multi_wblk2"),
    ],
    ids=["F1_single_4x1", "F2_wrap2_4x1", "F3_wrap4_4x1", "F4_single_4x2", "F5_wrap2_4x2"],
)
def test_f_l1_width_sharded_matched_bias(device, grid_cols, grid_rows, per_core_N, out_block_w, out_subblock_w, case_tag):
    M, K, N = 32, 128, 512
    num_cores = grid_cols * grid_rows
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, grid_cols, grid_rows, K, N // num_cores)
    b_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, grid_cols, grid_rows, 32, N // num_cores)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem, b_mem=b_mem)
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(grid_cols, grid_rows),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=out_subblock_w,
        out_block_h=1,
        out_block_w=out_block_w,
        per_core_M=1,
        per_core_N=per_core_N,
        fuse_batch=True,
        mcast_in0=True,
    )
    _exec_case(
        "F",
        case_tag,
        tt_x,
        tt_w,
        tt_b,
        ref,
        program_config=pc,
        compute_kernel_config=_hifi_compute_config(device),
        expect_valid=True,
    )


def test_f6_dram_width_sharded_matched_bias(device):
    """Cell F: DRAM WIDTH_SHARDED weight + matching DRAM WIDTH_SHARDED bias (1x1 L1 in0 matching test_linear.py)."""
    M, K, N = 32, 256, 512
    dx, dy = device.dram_grid_size().x, device.dram_grid_size().y
    num_dram = dx * dy
    x_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, 1, 1, M, K)
    w_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, dx, dy, K, N // num_dram)
    b_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, dx, dy, 32, N // num_dram)
    out_mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=w_mem, b_mem=b_mem, x_mem=x_mem)
    pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=K // 32, per_core_M=M // 32, per_core_N=N // 32, fused_activation=None
    )
    _exec_case(
        "F",
        "F6_dram_ws_matched_dram_pc",
        tt_x,
        tt_w,
        tt_b,
        ref,
        program_config=pc,
        memory_config=out_mem,
        compute_kernel_config=_hifi_compute_config(device),
        expect_valid=True,
    )


def test_f7_intl_weight_dram_ws_bias_mcast1d(device):
    M, K, N = 32, 128, 512
    dx, dy = device.dram_grid_size().x, device.dram_grid_size().y
    b_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, dx, dy, 32, N // (dx * dy))
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=ttnn.DRAM_MEMORY_CONFIG, b_mem=b_mem)
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(dx, dy),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=2,
        out_block_h=1,
        out_block_w=2,
        per_core_M=1,
        per_core_N=2,
        fuse_batch=True,
        mcast_in0=True,
    )
    _exec_case("F", "F7_intl_weight_dram_ws_bias_mcast1d", tt_x, tt_w, tt_b, ref, program_config=pc, expect_valid=False)


def test_f8_intl_weight_l1_ws_bias_multi_wblk2(device):
    M, K, N = 32, 128, 512
    b_mem = _make_sharded_mem(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, 4, 1, 32, N // 4)
    tt_x, tt_w, tt_b, ref = _build_tensors(device, M, K, N, w_mem=ttnn.DRAM_MEMORY_CONFIG, b_mem=b_mem)
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(4, 1),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=2,
        out_block_h=1,
        out_block_w=2,
        per_core_M=1,
        per_core_N=4,
        fuse_batch=True,
        mcast_in0=True,
    )
    _exec_case(
        "F",
        "F8_intl_weight_l1_ws_bias_multi_wblk2",
        tt_x,
        tt_w,
        tt_b,
        ref,
        program_config=pc,
        compute_kernel_config=_hifi_compute_config(device),
        expect_valid=True,
    )
