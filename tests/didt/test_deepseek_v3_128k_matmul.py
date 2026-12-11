# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
DIDT tests for Deepseek V3 prefill matmuls (128k sequence length).

Covers MLA, MoE gate, dense MLP, shared expert, and routed expert on
single-chip and 8×4 Galaxy. Per-chip grid: 11×10 (Blackhole only).
"""

import pytest
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole, skip_for_wormhole_b0
from models.demos.deepseek_v3_d_p.tests.deepseek_v3_matmul_config import DENSE_MLP_MATMUL_PARAMS as DENSE_MLP_PARAMS
from models.demos.deepseek_v3_d_p.tests.deepseek_v3_matmul_config import GATE_MATMUL_CONFIG, GRID_SIZE
from models.demos.deepseek_v3_d_p.tests.deepseek_v3_matmul_config import MLA_MATMUL_PARAMS as MLA_PARAMS
from models.demos.deepseek_v3_d_p.tests.deepseek_v3_matmul_config import OPTIMAL_PROGRAM_CONFIG
from models.demos.deepseek_v3_d_p.tests.deepseek_v3_matmul_config import (
    ROUTED_EXPERT_MATMUL_PARAMS as ROUTED_EXPERT_PARAMS,
)
from models.demos.deepseek_v3_d_p.tests.deepseek_v3_matmul_config import (
    SHARED_EXPERT_MATMUL_PARAMS as SHARED_EXPERT_PARAMS,
)
from models.demos.deepseek_v3_d_p.tests.deepseek_v3_matmul_config import get_prefill_matmul_program_config
from models.demos.deepseek_v3_d_p.tt.mla.mla_config import MLA_MATMUL_CONFIG
from tt_py_test_utils_common.matmul_window import NoBlocksInWindow, NotWindowable, window_matmul
from tt_py_test_utils_common.op_test_base import OpParameter, OpTestBase

# ---------------------------------------------------------------------------
# Test harness
# ---------------------------------------------------------------------------

# Single-chip and 8×4 Galaxy (32 chips).
MESH_DEVICE_PARAMS = [
    pytest.param(1, id="1chips"),
    pytest.param((8, 4), id="galaxy"),
]


class DeepseekV3MatmulTest(OpTestBase):
    """OpTestBase wrapper for Deepseek V3 prefill matmuls (DRAM, 11×10 grid)."""

    def __init__(
        self,
        mesh_device,
        in0_shape,
        in1_shape,
        in0_mem_config,
        in1_mem_config,
        out_mem_config,
        in0_dtype,
        in1_dtype,
        out_dtype,
        in0_layout,
        in1_layout,
        program_config,
        compute_config,
        loop_count=1000,
        determinism_check_enabled=False,
        determinism_check_interval=False,
    ):
        activation = OpParameter(in0_shape, in0_dtype, in0_layout, in0_mem_config)
        arguments = [OpParameter(in1_shape, in1_dtype, in1_layout, in1_mem_config)]
        super().__init__(
            mesh_device,
            activation,
            arguments,
            out_mem_config,
            out_dtype,
            program_config,
            compute_config,
            loop_count=loop_count,
            determinism_check_enabled=determinism_check_enabled,
            determinism_check_interval=determinism_check_interval,
        )


# ---------------------------------------------------------------------------
# Shared test runner
# ---------------------------------------------------------------------------


# The batched MLA matmuls (batch = heads) run with the model's own config for their per-chip sequence length
# (mla_config.py), so the test loads the chips as the model does.
MODEL_MLA_WEIGHT = {"q_nope_wkv_b1": "wkv_b1", "v_out_wkv_b2": "wkv_b2"}


def _model_mla_config(workload_id, M):
    """(program config, output memory config, output dtype) the model runs this batched MLA matmul with."""
    weight = MODEL_MLA_WEIGHT.get(workload_id)
    entry = MLA_MATMUL_CONFIG.get(weight, {}).get(M) if weight else None
    if not isinstance(entry, dict):
        raise ValueError(f"no model config for batched MLA matmul {workload_id} at M={M}")
    return entry["program_config"], entry["out_mem_config"], entry["out_dtype"]


def _run_matmul_test(
    mesh_device,
    M: int,
    K: int,
    N: int,
    in1_dtype,
    math_fidelity,
    didt_workload_iterations,
    determinism_check_interval,
    batch: int = 1,
    grid_size: tuple[int, int] = GRID_SIZE,
    workload_id: str | None = None,
    window_size: tuple[int, int] | None = None,
    window_origin: tuple[int, int] | None = None,
) -> None:
    """Run one Deepseek V3 matmul DIDT test (DRAM, optional optimal program config).

    window_size / window_origin (--grid-size / --grid-origin): run on that window of the grid_size grid with every
    core doing the work it does on the full grid (tt_py_test_utils_common/matmul_window.py), for core-exclusion
    checks. Without a window the test is unchanged."""
    dram_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    out_mem_config, out_dtype = dram_mem_config, ttnn.DataType.BFLOAT16
    if batch == 1:
        optimal_config = OPTIMAL_PROGRAM_CONFIG.get(workload_id) if workload_id else None
        program_config = get_prefill_matmul_program_config(M, K, N, grid_size, optimal_config=optimal_config)
    else:
        program_config, out_mem_config, out_dtype = _model_mla_config(workload_id, M)
    ComputeConfigClass = ttnn.types.BlackholeComputeKernelConfig if is_blackhole() else ttnn.WormholeComputeKernelConfig
    compute_config = ComputeConfigClass(
        math_fidelity=math_fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=True,
    )

    if window_size is not None:
        origin = tuple(window_origin or (0, 0))
        full_config = program_config
        try:
            M_window, N_window, program_config = window_matmul(full_config, M, N, tuple(window_size), origin, batch)
        except NoBlocksInWindow as e:
            pytest.skip(f"nothing to verify: {e} (those cores are idle on the full grid too)")
        except NotWindowable as e:
            pytest.skip(f"cannot run this window with the full grid's per-core work: {e}")
        logger.info(
            f"Deepseek V3 DIDT matmul window {window_size[0]}x{window_size[1]} at {origin[0]}x{origin[1]}: every core "
            f"keeps its full-grid block ({full_config.per_core_M}x{full_config.per_core_N} tiles); "
            f"output {M_window}x{N_window} of the full {M}x{N}"
        )
        M, N = M_window, N_window

    in0_shape = [1, batch, M, K]
    in1_shape = [1, batch, K, N]

    logger.info(
        f"Deepseek V3 DIDT matmul: in0={in0_shape}, in1={in1_shape}, "
        f"in1_dtype={in1_dtype}, fidelity={math_fidelity}"
    )

    test = DeepseekV3MatmulTest(
        mesh_device,
        in0_shape=in0_shape,
        in1_shape=in1_shape,
        in0_mem_config=dram_mem_config,
        in1_mem_config=dram_mem_config,
        out_mem_config=out_mem_config,
        in0_dtype=ttnn.DataType.BFLOAT16,
        in1_dtype=in1_dtype,
        out_dtype=out_dtype,
        in0_layout=ttnn.TILE_LAYOUT,
        in1_layout=ttnn.TILE_LAYOUT,
        program_config=program_config,
        compute_config=compute_config,
        loop_count=didt_workload_iterations,
        determinism_check_enabled=determinism_check_interval > 0,
        determinism_check_interval=determinism_check_interval,
    )

    # ND core attribution from the program config the test passes: each core computes and writes one output block
    # (2D: block (by = y, bx = x); 1D: block i on core i, row-major). A windowed config carries the window origin
    # (allowed_worker_cores).
    test.nd_core_config = program_config

    test.run_op_test()


# =============================================================================
# MLA (6 matmuls): bfloat16 activations, bfloat8_b weights, HiFi2
# =============================================================================

MLA_MATMUL_PARAMS = [pytest.param(*row, id=row[5]) for row in MLA_PARAMS]


@skip_for_wormhole_b0("Grid 11x10 requires Blackhole")
@pytest.mark.parametrize("M, K, N, batch, in1_dtype, workload_id", MLA_MATMUL_PARAMS)
@pytest.mark.parametrize("mesh_device", MESH_DEVICE_PARAMS, indirect=["mesh_device"])
def test_deepseek_v3_mla_matmul(
    mesh_device,
    M,
    K,
    N,
    batch,
    in1_dtype,
    workload_id,
    didt_workload_iterations,
    determinism_check_interval,
    grid_size,
    grid_origin,
):
    """MLA matmuls: bfloat16 in0, bfloat8_b in1, HiFi2."""
    _run_matmul_test(
        mesh_device=mesh_device,
        M=M,
        K=K,
        N=N,
        in1_dtype=in1_dtype,
        math_fidelity=ttnn.MathFidelity.HiFi2,
        didt_workload_iterations=didt_workload_iterations,
        determinism_check_interval=determinism_check_interval,
        window_size=grid_size,
        window_origin=grid_origin,
        batch=batch,
        workload_id=workload_id,
    )


# =============================================================================
# Gate: bfloat16, HiFi2
# =============================================================================


@skip_for_wormhole_b0("Grid 11x10 requires Blackhole")
@pytest.mark.parametrize("mesh_device", MESH_DEVICE_PARAMS, indirect=["mesh_device"])
def test_deepseek_v3_gate_matmul(
    mesh_device,
    didt_workload_iterations,
    determinism_check_interval,
    grid_size,
    grid_origin,
):
    """MoE gate matmul: 4096×1792×256, bfloat16, HiFi2."""
    M, K, N, in1_dtype, workload_id = GATE_MATMUL_CONFIG
    _run_matmul_test(
        mesh_device=mesh_device,
        M=M,
        K=K,
        N=N,
        in1_dtype=in1_dtype,
        math_fidelity=ttnn.MathFidelity.HiFi2,
        didt_workload_iterations=didt_workload_iterations,
        determinism_check_interval=determinism_check_interval,
        window_size=grid_size,
        window_origin=grid_origin,
        workload_id=workload_id,
    )


# =============================================================================
# Dense MLP: bfloat4_b, LoFi (MoE)
# =============================================================================

DENSE_MLP_MATMUL_PARAMS = [pytest.param(*row, id=row[3]) for row in DENSE_MLP_PARAMS]


@skip_for_wormhole_b0("Grid 11x10 requires Blackhole")
@pytest.mark.parametrize("M, K, N, workload_id", DENSE_MLP_MATMUL_PARAMS)
@pytest.mark.parametrize("mesh_device", MESH_DEVICE_PARAMS, indirect=["mesh_device"])
def test_deepseek_v3_dense_mlp_matmul(
    mesh_device,
    M,
    K,
    N,
    workload_id,
    didt_workload_iterations,
    determinism_check_interval,
    grid_size,
    grid_origin,
):
    """Dense MLP matmuls: bfloat4_b, LoFi."""
    _run_matmul_test(
        mesh_device=mesh_device,
        M=M,
        K=K,
        N=N,
        in1_dtype=ttnn.DataType.BFLOAT4_B,
        math_fidelity=ttnn.MathFidelity.LoFi,
        didt_workload_iterations=didt_workload_iterations,
        determinism_check_interval=determinism_check_interval,
        window_size=grid_size,
        window_origin=grid_origin,
        workload_id=workload_id,
    )


# =============================================================================
# Shared expert: bfloat4_b, LoFi (MoE)
# =============================================================================

SHARED_EXPERT_MATMUL_PARAMS = [pytest.param(*row, id=row[3]) for row in SHARED_EXPERT_PARAMS]


@skip_for_wormhole_b0("Grid 11x10 requires Blackhole")
@pytest.mark.parametrize("M, K, N, workload_id", SHARED_EXPERT_MATMUL_PARAMS)
@pytest.mark.parametrize("mesh_device", MESH_DEVICE_PARAMS, indirect=["mesh_device"])
def test_deepseek_v3_shared_expert_matmul(
    mesh_device,
    M,
    K,
    N,
    workload_id,
    didt_workload_iterations,
    determinism_check_interval,
    grid_size,
    grid_origin,
):
    """Shared expert matmuls: bfloat4_b, LoFi."""
    _run_matmul_test(
        mesh_device=mesh_device,
        M=M,
        K=K,
        N=N,
        in1_dtype=ttnn.DataType.BFLOAT4_B,
        math_fidelity=ttnn.MathFidelity.LoFi,
        didt_workload_iterations=didt_workload_iterations,
        determinism_check_interval=determinism_check_interval,
        window_size=grid_size,
        window_origin=grid_origin,
        workload_id=workload_id,
    )


# =============================================================================
# Routed expert: bfloat4_b, LoFi (MoE)
# =============================================================================

ROUTED_EXPERT_MATMUL_PARAMS = [pytest.param(*row, id=row[3]) for row in ROUTED_EXPERT_PARAMS]


@skip_for_wormhole_b0("Grid 11x10 requires Blackhole")
@pytest.mark.parametrize("M, K, N, workload_id", ROUTED_EXPERT_MATMUL_PARAMS)
@pytest.mark.parametrize("mesh_device", MESH_DEVICE_PARAMS, indirect=["mesh_device"])
def test_deepseek_v3_routed_expert_matmul(
    mesh_device,
    M,
    K,
    N,
    workload_id,
    didt_workload_iterations,
    determinism_check_interval,
    grid_size,
    grid_origin,
):
    """Routed expert matmuls: bfloat4_b, LoFi."""
    _run_matmul_test(
        mesh_device=mesh_device,
        M=M,
        K=K,
        N=N,
        in1_dtype=ttnn.DataType.BFLOAT4_B,
        math_fidelity=ttnn.MathFidelity.LoFi,
        didt_workload_iterations=didt_workload_iterations,
        determinism_check_interval=determinism_check_interval,
        window_size=grid_size,
        window_origin=grid_origin,
        workload_id=workload_id,
    )
