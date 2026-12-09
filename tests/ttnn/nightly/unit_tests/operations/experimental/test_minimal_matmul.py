# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch
import ttnn
from loguru import logger

from tt_py_test_utils_common.utility_functions import (
    comp_pcc,
    is_blackhole,
    is_wormhole_b0,
    skip_with_llk_assert,
    skip_with_watcher,
)
from tests.ttnn.utils_for_testing import assert_program_cache_flat
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu

from tracy.process_model_log import (
    get_latest_ops_log_filename,
    run_device_profiler,
)
from tests.ttnn.profiling.realtime_profiler_utils import profile_realtime_program, require_realtime_profiler

# Every test in this module takes the function-scoped `device` fixture without
# parametrizing device_params, so the device is opened once per module rather than
# once per test.
pytestmark = pytest.mark.use_module_device


def assert_quality(torch_output, tt_output):
    pcc_passed, pcc_val = comp_pcc(torch_output, tt_output)
    relative_rmse_val = torch.nn.functional.mse_loss(torch_output, tt_output).sqrt().item() / torch_output.std().item()
    logger.info(f"PCC: {pcc_val:.7f}, Relative RMSE: {relative_rmse_val:.4f}")
    return {
        "pcc": pcc_val,
        "relative_rmse": relative_rmse_val,
    }


# Fused activations that take parameters: (ttnn activation factory, torch reference). Each changes a
# large share of a randn matmul output (standard deviation sqrt(K)): hardshrink with lambda = 16 zeroes
# about 40% of it at K = 1024, so a tile row the activation skips shows up in the PCC.
FUSED_PARAM_ACTIVATIONS = {
    "hardshrink": (
        lambda: ttnn.UnaryWithParam(ttnn.UnaryOpType.HARDSHRINK, 16.0),
        lambda x: torch.nn.functional.hardshrink(x, lambd=16.0),
    ),
    "threshold": (
        lambda: ttnn.UnaryWithParam(ttnn.UnaryOpType.THRESHOLD, 0.0, -1.0),
        lambda x: torch.nn.functional.threshold(x, 0.0, -1.0),
    ),
    "square": (
        lambda: ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE),
        torch.square,
    ),
}


def run_test_linear_impl(
    device,
    torch_input,
    weight_input,
    bias_input,
    tt_input,
    tt_weight,
    tt_bias,
    M_block_size,
    K_block_size,
    N_block_size,
    subblock_h,
    subblock_w,
    activation=None,
    math_fidelity=ttnn.MathFidelity.HiFi2,
    fp32_acc=True,
    core_grid=None,
    throttle_level=None,
    dst_full_sync=False,
):
    core_grid = core_grid or device.compute_with_storage_grid_size()

    activation_fn = None
    if activation == "gelu":
        activation_fn = (ttnn.UnaryOpType.GELU, False)
    elif activation in FUSED_PARAM_ACTIVATIONS:
        activation_fn = FUSED_PARAM_ACTIVATIONS[activation][0]()
    else:
        assert activation is None, f"Unsupported activation: {activation}"

    with torch.no_grad():
        torch_output = torch_input @ weight_input
        if bias_input is not None:
            torch_output = torch_output + bias_input

        if activation == "gelu":
            torch_output = torch.nn.functional.gelu(torch_output)
        elif activation in FUSED_PARAM_ACTIVATIONS:
            torch_output = FUSED_PARAM_ACTIVATIONS[activation][1](torch_output)

    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=math_fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_acc,
        packer_l1_acc=True,
        dst_full_sync_en=dst_full_sync,
    )
    if throttle_level is not None:
        compute_config.throttle_level = throttle_level

    matmul_config = ttnn.MinimalMatmulConfig(
        M_block_size=M_block_size,
        K_block_size=K_block_size,
        N_block_size=N_block_size,
        subblock_h=subblock_h,
        subblock_w=subblock_w,
        compute_with_storage_grid_size=core_grid,
    )
    tt_output = ttnn.experimental.minimal_matmul(
        tt_input,
        tt_weight,
        bias_tensor=tt_bias,
        fused_activation=activation_fn,
        compute_kernel_config=compute_config,
        config=matmul_config,
    )
    tt_output = ttnn.to_torch(tt_output)
    check_result = assert_quality(torch_output, tt_output)
    return check_result


def run_test_linear(
    device,
    M,
    K,
    N,
    M_block_size,
    K_block_size,
    N_block_size,
    subblock_h,
    subblock_w,
    use_bias=False,
    activation=None,
    math_fidelity=ttnn.MathFidelity.HiFi2,
    fp32_acc=True,
    dtype=ttnn.bfloat16,
    weight_dtype=None,
    bias_dtype=None,
    core_grid=None,
    dst_full_sync=False,
):
    logger.info(f"Running test_linear with M={M}, K={K}, N={N}")
    torch_dtype = torch.float32

    torch_input = torch.randn((M, K), dtype=torch_dtype)
    weight_input = torch.randn((K, N), dtype=torch_dtype)
    bias_input = None
    if use_bias:
        bias_input = torch.randn((1, N), dtype=torch_dtype)

    # Prepare TT tensors
    tt_input = ttnn.from_torch(torch_input, dtype=dtype, device=device, layout=ttnn.TILE_LAYOUT)
    tt_weight = ttnn.from_torch(weight_input, dtype=weight_dtype or dtype, device=device, layout=ttnn.TILE_LAYOUT)
    tt_bias = None
    if use_bias:
        tt_bias = ttnn.from_torch(bias_input, dtype=bias_dtype or dtype, device=device, layout=ttnn.TILE_LAYOUT)

    return run_test_linear_impl(
        device=device,
        torch_input=torch_input,
        weight_input=weight_input,
        bias_input=bias_input,
        tt_input=tt_input,
        tt_weight=tt_weight,
        tt_bias=tt_bias,
        M_block_size=M_block_size,
        K_block_size=K_block_size,
        N_block_size=N_block_size,
        subblock_h=subblock_h,
        subblock_w=subblock_w,
        activation=activation,
        math_fidelity=math_fidelity,
        fp32_acc=fp32_acc,
        core_grid=core_grid,
        dst_full_sync=dst_full_sync,
    )


@pytest.mark.parametrize(
    "M, K, N",
    [(4096, 4096, 4096)],
)
@pytest.mark.parametrize(
    "M_block_size, K_block_size, N_block_size, subblock_h, subblock_w",
    [(8, 8, 8, 2, 2)],
)
def test_linear(device, M, K, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w):
    check_result = run_test_linear(
        device,
        M,
        K,
        N,
        M_block_size,
        K_block_size,
        N_block_size,
        subblock_h,
        subblock_w,
    )
    assert check_result["pcc"] > 0.999_500
    assert check_result["relative_rmse"] < 0.02


@pytest.mark.parametrize("subblock_h, subblock_w", [(2, 4), (4, 2)])
def test_linear_fp32_dest_full_sync(device, subblock_h, subblock_w):
    check_result = run_test_linear(
        device, 1024, 1024, 1024, 8, 8, 8, subblock_h, subblock_w, fp32_acc=True, dst_full_sync=True
    )
    assert check_result["pcc"] > 0.999_500
    assert check_result["relative_rmse"] < 0.02


# The row count is a runtime quantity: one program serves every MiniMax-H3 packed length at the DiT's
# proj_out / audio_proj_out shapes (K=5376, N=96 / 32); a width change must miss.
H3_PROJ_OUT_TILE_ROWS = (148, 74, 287, 427, 470)


@pytest.mark.parametrize("K, N", [(5376, 96), (5376, 32)], ids=["proj_out", "audio_proj_out"])
def test_linear_flat_cache_across_rows(device, K, N):
    torch.manual_seed(0)
    weights = {N: torch.randn((K, N), dtype=torch.float32), N + 32: torch.randn((K, N + 32), dtype=torch.float32)}
    tt_weights = {
        n: ttnn.from_torch(w, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT) for n, w in weights.items()
    }
    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    # get_matmul_config's generic fallback: 8x8x8 with N_block clipped to the subblock for N < 8 tiles.
    matmul_config = ttnn.MinimalMatmulConfig(
        M_block_size=8,
        K_block_size=8,
        N_block_size=2,
        subblock_h=2,
        subblock_w=2,
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
    )
    pcc_by_rows = {}

    def run(variant):
        rows, n = variant
        torch_input = torch.randn((rows, K), dtype=torch.float32)
        tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
        tt_output = ttnn.experimental.minimal_matmul(
            tt_input, tt_weights[n], compute_kernel_config=compute_config, config=matmul_config
        )
        result = assert_quality(torch_input @ weights[n], ttnn.to_torch(tt_output))
        assert result["pcc"] > 0.999_500, f"rows={rows} N={n}: PCC {result['pcc']}"
        pcc_by_rows[(rows, n)] = result["pcc"]

    variants = [(tile_rows * 32, N) for tile_rows in H3_PROJ_OUT_TILE_ROWS] + [(H3_PROJ_OUT_TILE_ROWS[0] * 32, N + 32)]
    entries = assert_program_cache_flat(device, run, variants, warm_index=0, miss_indices=(len(variants) - 1,))
    logger.debug(f"program cache entries after the sweep: {entries}; PCC per (rows, N): {pcc_by_rows}")


# Correctness guard for the granular output-writer path (write_block_sync_granular): each row's
# write-source reads out of the cb_out slot must be flushed before cb_pop_front releases it back to
# the compute producer, otherwise the producer can repack the freed slot while the writes are still
# reading it (WAR on the output CB) and corrupt the output. This shape drives the output-writer core
# through the granular-write path and turns an ordering regression there into a PCC failure; the WAR
# is timing-masked, so this is a value-correctness guard, not a deterministic reproducer.
@pytest.mark.parametrize(
    "M, K, N",
    [(4096, 512, 2048)],
)
@pytest.mark.parametrize(
    "M_block_size, K_block_size, N_block_size, subblock_h, subblock_w",
    [(8, 8, 8, 2, 2)],
)
def test_linear_granular_write_ordering(
    device, M, K, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w
):
    check_result = run_test_linear(
        device,
        M,
        K,
        N,
        M_block_size,
        K_block_size,
        N_block_size,
        subblock_h,
        subblock_w,
    )

    assert check_result["pcc"] > 0.999_500, f'Expected PCC > 0.999500, got {check_result["pcc"]}'
    assert check_result["relative_rmse"] < 0.02, f'Expected relative RMSE < 0.02, got {check_result["relative_rmse"]}'


@pytest.mark.parametrize(
    "M, Ka, Kb, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w",
    [
        # Realistic FLUX.2 proj_out shape (per device): in0 = [attn 768 | mlp 2304] -> 96 K-tiles.
        # k_split (Ka/32 = 24) aligns to K_block (8) -> no K-block straddles the seam.
        (1152, 768, 2304, 768, 8, 8, 8, 2, 2),
        # Seam falls INSIDE a K-block: k_split=3 tiles, K_block=4 -> block [0,4) is part x_a (0..2),
        # part x_b (3). Exercises the per-tile source switch across the boundary.
        (256, 96, 160, 128, 4, 4, 4, 2, 2),
        # M < N -> transpose_core_grid=False, so in0 is the output-writer + mcaster AND the two-source
        # reader in the same kernel (the config MMRS uses). M=256, Ka=768(24t), Kb=2304(72t), N=768.
        (256, 768, 2304, 768, 8, 8, 8, 2, 2),
    ],
    ids=["proj_out_aligned", "seam_in_block", "transpose_false_in0_writer"],
)
def test_linear_fused_concat(device, M, Ka, Kb, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w):
    """Fused concatenation of in0 over K: minimal_matmul([x_a, x_b], weight) (a 2-element input list)
    must equal matmul(concat([x_a, x_b], -1), weight) without materializing the concat. The split point
    is x_a's K width; weight is [Ka+Kb, N] in matching K order."""
    torch_dtype = torch.float32
    torch.manual_seed(0)
    x_a = torch.randn((M, Ka), dtype=torch_dtype)
    x_b = torch.randn((M, Kb), dtype=torch_dtype)
    weight = torch.randn((Ka + Kb, N), dtype=torch_dtype)

    with torch.no_grad():
        torch_output = torch.cat([x_a, x_b], dim=-1) @ weight

    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    matmul_config = ttnn.MinimalMatmulConfig(
        M_block_size=M_block_size,
        K_block_size=K_block_size,
        N_block_size=N_block_size,
        subblock_h=subblock_h,
        subblock_w=subblock_w,
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
    )

    tt_x_a = ttnn.from_torch(x_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    tt_x_b = ttnn.from_torch(x_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    tt_weight = ttnn.from_torch(weight, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)

    tt_output = ttnn.experimental.minimal_matmul(
        [tt_x_a, tt_x_b],  # 2-element list -> virtual concat of in0 over K (concat-free)
        tt_weight,
        compute_kernel_config=compute_config,
        config=matmul_config,
    )
    tt_output_torch = ttnn.to_torch(tt_output)

    result = assert_quality(torch_output, tt_output_torch)
    assert result["pcc"] > 0.999_000
    assert result["relative_rmse"] < 0.02


@pytest.mark.parametrize(
    "M, Ka, Kb, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w",
    [
        # Ka=94 (Ka%32=30 != 0, padded to 96=3t), Kb=20 (Kb%32=20 != 0, padded to 32=1t).
        # Total K_padded=128=4t. Weight is per-segment tile-padded (device_count=1).
        (256, 94, 20, 128, 4, 4, 4, 2, 2),
        # Ka=752 (Ka%32=16 != 0, padded to 768=24t), Kb=100 (Kb%32=4 != 0, padded to 128=4t).
        # K_tiles=28, K_block_size=4 (divides 28).
        (256, 752, 100, 128, 4, 4, 4, 2, 2),
    ],
    ids=["small_non_aligned", "large_non_aligned"],
)
def test_linear_fused_concat_non_aligned(
    device, M, Ka, Kb, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w
):
    """Fused concat with non-tile-aligned segment K (Ka % 32 != 0 and/or Kb % 32 != 0).

    The weight is built via prepare_weight_for_concatenated_input (device_count=1) which inserts
    zero-padding rows at each segment's tile boundary.  The golden is exact matmul of the
    concatenated logical activations against the original (un-padded) weight; the padding rows
    must contribute zero to the contraction to match.
    """
    from models.tt_dit.utils.tensor import prepare_weight_for_concatenated_input

    torch_dtype = torch.float32
    torch.manual_seed(42)
    x_a = torch.randn((M, Ka), dtype=torch_dtype)
    x_b = torch.randn((M, Kb), dtype=torch_dtype)
    # Reference weight in [K, N] form (un-padded); golden uses the logical entries only.
    weight_ref = torch.randn((Ka + Kb, N), dtype=torch_dtype)

    with torch.no_grad():
        torch_output = torch.cat([x_a, x_b], dim=-1) @ weight_ref

    # Build per-segment tile-padded weight: transpose to [N, K], prep, transpose back to [K_padded, N].
    weight_padded = prepare_weight_for_concatenated_input(weight_ref.T, [Ka, Kb], device_count=1).T

    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    matmul_config = ttnn.MinimalMatmulConfig(
        M_block_size=M_block_size,
        K_block_size=K_block_size,
        N_block_size=N_block_size,
        subblock_h=subblock_h,
        subblock_w=subblock_w,
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
    )

    tt_x_a = ttnn.from_torch(x_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    tt_x_b = ttnn.from_torch(x_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    tt_weight = ttnn.from_torch(weight_padded, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)

    tt_output = ttnn.experimental.minimal_matmul(
        [tt_x_a, tt_x_b],
        tt_weight,
        compute_kernel_config=compute_config,
        config=matmul_config,
    )
    tt_output_torch = ttnn.to_torch(tt_output)

    result = assert_quality(torch_output, tt_output_torch)
    assert result["pcc"] > 0.999_000
    assert result["relative_rmse"] < 0.02


@pytest.mark.parametrize(
    "M, K, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w",
    [(512, 512, 512, 1, 1, 1, 1, 1)],
)
@pytest.mark.parametrize("use_bias", [True, False], ids=["with_bias", "without_bias"])
@pytest.mark.parametrize(
    "math_fidelity",
    [ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4],
    ids=["LoFi", "HiFi2", "HiFi4"],
)
@pytest.mark.parametrize("fp32_acc", [True, False], ids=["fp32_acc", "fp16_acc"])
@pytest.mark.parametrize(
    "dtype",
    [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32],
    ids=["bf16", "bf8b", "bf4b", "fp32"],
)
def test_linear_dtype_compute_config(
    device,
    M,
    K,
    N,
    M_block_size,
    K_block_size,
    N_block_size,
    subblock_h,
    subblock_w,
    use_bias,
    math_fidelity,
    fp32_acc,
    dtype,
):
    check_result = run_test_linear(
        device,
        M,
        K,
        N,
        M_block_size,
        K_block_size,
        N_block_size,
        subblock_h,
        subblock_w,
        use_bias=use_bias,
        math_fidelity=math_fidelity,
        fp32_acc=fp32_acc,
        dtype=dtype,
    )

    PCC_THRESHOLD = 0.999_500
    RMSE_THRESHOLD = 0.02
    if dtype in [ttnn.bfloat8_b, ttnn.bfloat16, ttnn.float32] and math_fidelity == ttnn.MathFidelity.LoFi:
        RMSE_THRESHOLD = 0.04
    if dtype == ttnn.bfloat4_b:
        PCC_THRESHOLD = 0.97
        RMSE_THRESHOLD = 0.26
    assert check_result["pcc"] > PCC_THRESHOLD
    assert check_result["relative_rmse"] < RMSE_THRESHOLD


@pytest.mark.parametrize("M", [32, 96, 320, 4096])
@pytest.mark.parametrize("K", [32, 96, 320, 4096])
@pytest.mark.parametrize("N", [32, 96, 320, 4096])
@pytest.mark.parametrize(
    "M_block_size, K_block_size, N_block_size, subblock_h, subblock_w",
    [(8, 8, 8, 2, 2)],
)
def test_linear_block_padding(device, M, K, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w):
    check_result = run_test_linear(device, M, K, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w)
    assert check_result["pcc"] > 0.999_500
    assert check_result["relative_rmse"] < 0.02


@pytest.mark.parametrize("M,K,N", [(255, 255, 255)])
@pytest.mark.parametrize(
    "M_block_size, K_block_size, N_block_size, subblock_h, subblock_w",
    [(1, 1, 1, 1, 1)],
)
def test_linear_tile_padding(device, M, K, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w):
    check_result = run_test_linear(device, M, K, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w)
    assert check_result["pcc"] > 0.999_500
    assert check_result["relative_rmse"] < 0.02


@pytest.mark.parametrize("act_dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32], ids=["bf16", "bf8b", "fp32"])
@pytest.mark.parametrize("weight_dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32], ids=["bf16", "bf8b", "fp32"])
@pytest.mark.parametrize("bias_dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32], ids=["bf16", "bf8b", "fp32"])
def test_linear_dtypes(device, act_dtype, weight_dtype, bias_dtype):
    M, K, N = 256, 256, 256
    M_block_size, K_block_size, N_block_size, subblock_h, subblock_w = 1, 1, 1, 1, 1
    check_result = run_test_linear(
        device,
        M,
        K,
        N,
        M_block_size,
        K_block_size,
        N_block_size,
        subblock_h,
        subblock_w,
        dtype=act_dtype,
        weight_dtype=weight_dtype,
        bias_dtype=bias_dtype,
    )
    assert check_result["pcc"] > 0.999_500
    assert check_result["relative_rmse"] < 0.02


@pytest.mark.parametrize(
    "core_grid",
    [ttnn.CoreCoord(2, 2), ttnn.CoreCoord(4, 4), ttnn.CoreCoord(2, 4), ttnn.CoreCoord(4, 2)],
    ids=["core_grid_2x2", "core_grid_4x4", "core_grid_2x4", "core_grid_4x2"],
)
def test_linear_core_grid(device, core_grid):
    M, K, N = 256, 256, 256
    M_block_size, K_block_size, N_block_size, subblock_h, subblock_w = 1, 1, 1, 1, 1
    check_result = run_test_linear(
        device, M, K, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w, core_grid=core_grid
    )
    assert check_result["pcc"] > 0.999_500
    assert check_result["relative_rmse"] < 0.02


# On Wormhole with more than 48 cores and a non-zero throttle level, the compute kernel is built with
# MM_THROTTLE. These activations' SFPU bodies walk Dest two rows at a time, advancing it through ADDR_MOD_6
# outside that define and explicitly under it; the fused activation runs after every matmul block.
@pytest.mark.parametrize("fp32_acc", [True, False], ids=["fp32_acc", "bf16_acc"])
@pytest.mark.parametrize("activation", list(FUSED_PARAM_ACTIVATIONS))
def test_linear_throttled_fused_activation(device, activation, fp32_acc):
    grid = device.compute_with_storage_grid_size()
    if not is_wormhole_b0() or grid.x * grid.y <= 48:
        pytest.skip("matmul throttling (MM_THROTTLE) applies only to Wormhole with more than 48 cores")
    M, K, N = 1024, 1024, 1024
    # bf16-exact operands and HiFi4 make the device matmul match the torch reference up to accumulation
    # order, so no output lands on the other side of an activation's cut-off by rounding alone.
    torch_input = torch.randn((M, K), dtype=torch.float32).bfloat16().float()
    weight_input = torch.randn((K, N), dtype=torch.float32).bfloat16().float()
    check_result = run_test_linear_impl(
        device=device,
        torch_input=torch_input,
        weight_input=weight_input,
        bias_input=None,
        tt_input=ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
        tt_weight=ttnn.from_torch(weight_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
        tt_bias=None,
        M_block_size=2,
        K_block_size=2,
        N_block_size=2,
        subblock_h=2,
        subblock_w=2,
        activation=activation,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_acc=fp32_acc,
        throttle_level=ttnn.ThrottleLevel(1),
    )
    assert check_result["pcc"] > 0.999_500
    # bf16 Dest rounds the matmul output enough to flip about 0.3% of outputs across hardshrink's jump at
    # |x| = lambda, which costs ~0.03 relative RMSE with the activation computed exactly.
    max_relative_rmse = 0.04 if activation == "hardshrink" and not fp32_acc else 0.02
    assert check_result["relative_rmse"] < max_relative_rmse


@pytest.mark.parametrize(
    "M, K, N",
    [(4096, 4096, 4096)],
)
@pytest.mark.parametrize("B", [2, 3])
@pytest.mark.parametrize("T", [4, 5])
@pytest.mark.parametrize(
    "M_block_size, K_block_size, N_block_size, subblock_h, subblock_w",
    [(8, 8, 8, 2, 2)],
)
def test_linear_batch_broadcast(
    device, B, T, M, K, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w
):
    torch_input = torch.randn((B, T, M, K), dtype=torch.float32)
    weight_input = torch.randn((K, N), dtype=torch.float32)
    bias_input = torch.randn((1, N), dtype=torch.float32)

    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    tt_weight = ttnn.from_torch(weight_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    tt_bias = ttnn.from_torch(bias_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)

    check_result = run_test_linear_impl(
        device=device,
        torch_input=torch_input,
        weight_input=weight_input,
        bias_input=bias_input,
        tt_input=tt_input,
        tt_weight=tt_weight,
        tt_bias=tt_bias,
        M_block_size=M_block_size,
        K_block_size=K_block_size,
        N_block_size=N_block_size,
        subblock_h=subblock_h,
        subblock_w=subblock_w,
    )
    assert check_result["pcc"] > 0.999_500
    assert check_result["relative_rmse"] < 0.02


@pytest.mark.parametrize(
    "M, K, N",
    [
        (9472, 5120, 1280),
        (9472, 5120, 3456),
        (9472, 3456, 5120),
    ],
)
@pytest.mark.parametrize(
    "M_block_size, K_block_size, N_block_size, subblock_h, subblock_w",
    [(8, 8, 8, 2, 2)],
)
def test_linear_padded_wan_shapes(device, M, K, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w):
    check_result = run_test_linear(device, M, K, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w)
    assert check_result["pcc"] > 0.999_500
    assert check_result["relative_rmse"] < 0.02


# An odd subblock_w would split a gate / up tile pair across two DST subblocks, so without a bias it falls back from the
# pack-thread SwiGLU to the swiglu_block epilogue (fp32 DST holds 4 tiles, hence subblock_h=1 there). out_N=384 gives 24
# interleaved N tiles, which 6- and 2-tile N blocks divide.
@pytest.mark.parametrize(
    "out_N, N_block_size, subblock_h, subblock_w",
    [(256, 8, 2, 2), (384, 6, 1, 3), (384, 2, 1, 1)],
    ids=["sbw2", "sbw3", "sbw1"],
)
@pytest.mark.parametrize("use_bias", [False, True], ids=["no_bias", "bias"])
@pytest.mark.parametrize("gate_is_first", [False, True], ids=["up_gate", "gate_up"])
def test_linear_swiglu(device, gate_is_first, use_bias, out_N, N_block_size, subblock_h, subblock_w):
    """fuse_swiglu=True: silu(gate)*up with both [up|gate] and [gate|up] weight layouts."""
    M, K = 256, 256  # weight is [K, 2*out_N]; output is [M, out_N]
    two_N = 2 * out_N
    torch_dtype = torch.float32

    torch_input = torch.randn((M, K), dtype=torch_dtype)
    weight_input = torch.randn((K, two_N), dtype=torch_dtype)
    bias_input = torch.randn((1, two_N), dtype=torch_dtype) if use_bias else None

    with torch.no_grad():
        full = torch_input @ weight_input
        if bias_input is not None:
            full = full + bias_input
        if gate_is_first:
            gate, up = torch.chunk(full, 2, dim=-1)
        else:
            up, gate = torch.chunk(full, 2, dim=-1)
        golden = torch.nn.functional.silu(gate) * up

    weight_il = prepare_for_fused_swiglu(weight_input, ndev=1, gate_is_first=gate_is_first)
    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    tt_weight = ttnn.from_torch(weight_il, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    tt_bias = None
    if use_bias:
        bias_il = prepare_for_fused_swiglu(bias_input, ndev=1, gate_is_first=gate_is_first)
        tt_bias = ttnn.from_torch(bias_il, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)

    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    matmul_config = ttnn.MinimalMatmulConfig(
        M_block_size=8,
        K_block_size=8,
        N_block_size=N_block_size,
        subblock_h=subblock_h,
        subblock_w=subblock_w,
        compute_with_storage_grid_size=ttnn.CoreCoord(4, 4),
    )

    tt_output = ttnn.experimental.minimal_matmul(
        tt_input,
        tt_weight,
        bias_tensor=tt_bias,
        compute_kernel_config=compute_config,
        config=matmul_config,
        fuse_swiglu=True,
    )

    tt_output = ttnn.to_torch(tt_output)
    result = assert_quality(golden, tt_output)
    logger.info(f"gate_is_first={gate_is_first}, use_bias={use_bias}, subblock_w={subblock_w}: PCC={result['pcc']:.7f}")
    assert result["pcc"] > 0.9999, f"PCC {result['pcc']:.7f}"


@pytest.mark.parametrize(
    "output_dtype, max_relative_rmse",
    # Measured on Blackhole: bf16 out 0.00236 (0.00514 if it took the block-float sigmoid); bfp8 out 0.01132 with the
    # block-float sigmoid, 0.01179 with silu_tile's.
    [(ttnn.bfloat16, 0.0035), (ttnn.bfloat8_b, 0.0125)],
    ids=["bf16_out", "bfp8_out"],
)
def test_linear_swiglu_bf16_dest(device, output_dtype, max_relative_rmse):
    """fuse_swiglu=True without fp32_dest_acc_en: the sigmoid depends on the output format (swiglu_sfpu.hpp).

    A block-float output gets a cheaper sigmoid whose error its 7-bit mantissas hide; a bf16 output keeps silu_tile's.
    One-hot weight columns copy bf16 input columns into gate and up exactly, so the error measured is the SwiGLU's
    alone (a random weight's bf16 DST accumulation error would swamp the sigmoid's). The gate sits at std ~2, where the
    sigmoid is neither saturated nor linear.
    """
    torch.manual_seed(0)
    M, K, out_N = 512, 256, 512

    torch_input = (torch.randn((M, K), dtype=torch.float32) * 2.0).bfloat16().float()
    columns = torch.randint(0, K, (2 * out_N,))
    weight_input = torch.nn.functional.one_hot(columns, K).T.float()  # [K, 2N]: column j copies input column columns[j]
    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    tt_weight = ttnn.from_torch(
        prepare_for_fused_swiglu(weight_input, ndev=1), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT
    )

    with torch.no_grad():
        up, gate = torch.chunk(torch_input @ weight_input, 2, dim=-1)
        golden = torch.nn.functional.silu(gate) * up

    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=True,
    )
    matmul_config = ttnn.MinimalMatmulConfig(
        M_block_size=8,
        K_block_size=8,
        N_block_size=8,
        subblock_h=2,
        subblock_w=2,
        compute_with_storage_grid_size=ttnn.CoreCoord(4, 4),
    )
    tt_output = ttnn.experimental.minimal_matmul(
        tt_input,
        tt_weight,
        compute_kernel_config=compute_config,
        config=matmul_config,
        dtype=output_dtype,
        fuse_swiglu=True,
    )

    result = assert_quality(golden, ttnn.to_torch(tt_output).float())
    logger.info(f"{output_dtype}: PCC={result['pcc']:.7f}, relative RMSE={result['relative_rmse']:.5f}")
    assert result["relative_rmse"] < max_relative_rmse, f"relative RMSE {result['relative_rmse']:.5f}"


def swiglu_oai_golden(gate, up, alpha=1.702, limit=7.0):
    gate = gate.clamp(max=limit)
    return gate * torch.sigmoid(alpha * gate) * (up.clamp(min=-limit, max=limit) + 1)


# sbw2 takes the in-loop path, sbw3 the epilogue; the 0.6 weight scale puts about half the values past the clamps.
# CI runs one case of each path.
SWIGLU_OAI_CASES = [
    pytest.param(*shape, use_bias, fp32_dest, id=f"{dest_id}-{bias_id}-{shape_id}")
    for shape_id, shape in {"sbw2": (256, 8, 2, 2), "sbw3": (384, 6, 1, 3)}.items()
    for bias_id, use_bias in {"no_bias": False, "bias": True}.items()
    for dest_id, fp32_dest in {"fp32_dest": True, "bf16_dest": False}.items()
    if os.environ.get("CI") != "true"
    or (shape_id, use_bias, fp32_dest) in {("sbw2", False, True), ("sbw3", True, False)}
]


@pytest.mark.parametrize("out_N, N_block_size, subblock_h, subblock_w, use_bias, fp32_dest", SWIGLU_OAI_CASES)
def test_linear_swiglu_oai(device, out_N, N_block_size, subblock_h, subblock_w, use_bias, fp32_dest):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("swiglu_oai is not supported on Quasar")
    torch.manual_seed(0)
    M, K = 256, 256
    torch_input = torch.randn((M, K), dtype=torch.float32).bfloat16().float()
    weight_input = (torch.randn((K, 2 * out_N), dtype=torch.float32) * 0.6).bfloat16().float()
    bias_input = torch.randn((1, 2 * out_N), dtype=torch.float32).bfloat16().float() if use_bias else None

    with torch.no_grad():
        full = torch_input @ weight_input
        if bias_input is not None:
            full = full + bias_input
        up, gate = torch.chunk(full, 2, dim=-1)
        golden = swiglu_oai_golden(gate, up)

    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    tt_weight = ttnn.from_torch(
        prepare_for_fused_swiglu(weight_input, ndev=1), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT
    )
    tt_bias = None
    if use_bias:
        tt_bias = ttnn.from_torch(
            prepare_for_fused_swiglu(bias_input, ndev=1), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT
        )
    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_dest,
        packer_l1_acc=True,
    )
    matmul_config = ttnn.MinimalMatmulConfig(
        M_block_size=8,
        K_block_size=4,
        N_block_size=N_block_size,
        subblock_h=subblock_h,
        subblock_w=subblock_w,
        compute_with_storage_grid_size=ttnn.CoreCoord(4, 4),
    )
    tt_output = ttnn.experimental.minimal_matmul(
        tt_input,
        tt_weight,
        bias_tensor=tt_bias,
        compute_kernel_config=compute_config,
        config=matmul_config,
        fuse_swiglu=True,
        swiglu_oai=True,
    )

    result = assert_quality(golden, ttnn.to_torch(tt_output).float())
    logger.info(f"bias={use_bias} sbw={subblock_w} fp32_dest={fp32_dest}: {result}")
    assert result["pcc"] > 0.9999, f"PCC {result['pcc']:.7f}"
    assert result["relative_rmse"] < (0.01 if fp32_dest else 0.02), f"relative RMSE {result['relative_rmse']:.5f}"


def test_linear_swiglu_oai_needs_fuse_swiglu(device, expect_error):
    tt_input = ttnn.from_torch(torch.randn((32, 64)), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    tt_weight = ttnn.from_torch(torch.randn((64, 64)), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    with expect_error(RuntimeError, "swiglu_oai requires fuse_swiglu"):
        ttnn.experimental.minimal_matmul(tt_input, tt_weight, swiglu_oai=True)


def _cache_hit_config(device, block_size=1, subblock=1, core_grid=None):
    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    matmul_config = ttnn.MinimalMatmulConfig(
        M_block_size=block_size,
        K_block_size=block_size,
        N_block_size=block_size,
        subblock_h=subblock,
        subblock_w=subblock,
        compute_with_storage_grid_size=core_grid or device.compute_with_storage_grid_size(),
    )
    return compute_config, matmul_config


def _assert_cache_hit_repatches(device, dispatch, make_inputs, golden, label):
    """Run `dispatch` twice on freshly allocated buffers of one hashed configuration.

    `make_inputs()` yields one (tt_args, torch_args) set; `dispatch` returns torch outputs, `golden` the expected.
    Set A stays alive while B is allocated, so B gets fresh addresses: a slot the override forgets still reads A.

    A third dispatch back on set A catches the mirror-image bug, where a slot is patched once and
    then frozen at the second dispatch's address.
    """
    device.enable_program_cache()
    device.clear_program_cache()

    tt_a, torch_a = make_inputs()
    out_a = dispatch(tt_a)
    entries = device.num_program_cache_entries()
    assert entries == 1, f"{label}: expected 1 cache entry after the first dispatch, got {entries}"
    for i, (got, want) in enumerate(zip(out_a, golden(torch_a))):
        result = assert_quality(want, got)
        assert result["pcc"] > 0.999, f"{label}: cache-miss output[{i}] PCC {result['pcc']:.7f}"

    # tt_a stays referenced, so set B cannot be handed set A's addresses.
    tt_b, torch_b = make_inputs()
    out_b = dispatch(tt_b)
    assert device.num_program_cache_entries() == 1, (
        f"{label}: the second dispatch has the same hashed configuration and must reuse the cached "
        "program. A new entry means something address- or allocation-dependent leaked into "
        "compute_program_hash."
    )
    for i, (got, want) in enumerate(zip(out_b, golden(torch_b))):
        result = assert_quality(want, got)
        assert result["pcc"] > 0.999, (
            f"{label}: cache-hit output[{i}] PCC {result['pcc']:.7f} -- the cache hit did not "
            "re-patch every buffer address, so a kernel read or wrote the first dispatch's buffers."
        )

    out_a_again = dispatch(tt_a)
    assert device.num_program_cache_entries() == 1, f"{label}: third dispatch must also be a cache hit"
    for i, (got, want) in enumerate(zip(out_a_again, golden(torch_a))):
        result = assert_quality(want, got)
        assert result["pcc"] > 0.999, (
            f"{label}: re-dispatch on the first input set gave PCC {result['pcc']:.7f} -- addresses "
            "are patched once and then frozen instead of on every dispatch."
        )

    # Clear the entries this helper added, but leave the cache ENABLED: that is the state a freshly
    # opened device has, and with a module-scoped device, exiting disabled would silently disable it
    # for every later test in the file - including the perf gate, whose warm-up would warm nothing.
    device.clear_program_cache()


def test_program_cache_hit_bias(device):
    """in0 / in1 / bias / output addresses must all be re-patched on a cache hit."""
    M, K, N = 256, 256, 256
    compute_config, matmul_config = _cache_hit_config(device)

    def make_inputs():
        torch_input = torch.randn((M, K), dtype=torch.float32)
        weight_input = torch.randn((K, N), dtype=torch.float32)
        bias_input = torch.randn((1, N), dtype=torch.float32)
        return (
            (
                ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(weight_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(bias_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
            ),
            (torch_input, weight_input, bias_input),
        )

    def dispatch(tt_args):
        tt_input, tt_weight, tt_bias = tt_args
        return [
            ttnn.to_torch(
                ttnn.experimental.minimal_matmul(
                    tt_input,
                    tt_weight,
                    bias_tensor=tt_bias,
                    compute_kernel_config=compute_config,
                    config=matmul_config,
                )
            )
        ]

    def golden(torch_args):
        torch_input, weight_input, bias_input = torch_args
        with torch.no_grad():
            return [torch_input @ weight_input + bias_input]

    _assert_cache_hit_repatches(device, dispatch, make_inputs, golden, "bias")


def test_program_cache_hit_fused_concat(device):
    """The two-source in0 path additionally carries the optional input's address (kIn0SecondSourceIdx)."""
    # Same shape/blocking as the seam_in_block case of test_linear_fused_concat.
    M, Ka, Kb, N = 256, 96, 160, 128
    compute_config, matmul_config = _cache_hit_config(device, block_size=4, subblock=2)

    def make_inputs():
        x_a = torch.randn((M, Ka), dtype=torch.float32)
        x_b = torch.randn((M, Kb), dtype=torch.float32)
        weight = torch.randn((Ka + Kb, N), dtype=torch.float32)
        return (
            (
                ttnn.from_torch(x_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(x_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(weight, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
            ),
            (x_a, x_b, weight),
        )

    def dispatch(tt_args):
        tt_x_a, tt_x_b, tt_weight = tt_args
        return [
            ttnn.to_torch(
                ttnn.experimental.minimal_matmul(
                    [tt_x_a, tt_x_b],
                    tt_weight,
                    compute_kernel_config=compute_config,
                    config=matmul_config,
                )
            )
        ]

    def golden(torch_args):
        x_a, x_b, weight = torch_args
        with torch.no_grad():
            return [torch.cat([x_a, x_b], dim=-1) @ weight]

    _assert_cache_hit_repatches(device, dispatch, make_inputs, golden, "fused_concat")


def test_program_cache_hit_fused_concat_refuses_logical_row_mismatch(device, expect_error):
    """The row-free hash drops both logical row counts, so a prefix and a suffix that only agree once padded
    (255 and 225 rows, both eight tile rows) reach the cached program; the hit validator must refuse them as
    the miss validator does, instead of feeding the suffix's padding to live activation rows."""
    M, Ka, Kb, N = 256, 96, 160, 128
    compute_config, matmul_config = _cache_hit_config(device, block_size=4, subblock=2)

    def to_device(shape):
        return ttnn.from_torch(torch.randn(shape), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)

    def dispatch(rows_a, rows_b):
        return ttnn.experimental.minimal_matmul(
            [to_device((rows_a, Ka)), to_device((rows_b, Kb))],
            to_device((Ka + Kb, N)),
            compute_kernel_config=compute_config,
            config=matmul_config,
        )

    device.enable_program_cache()
    device.clear_program_cache()
    dispatch(M, M)
    assert device.num_program_cache_entries() == 1
    with expect_error(
        RuntimeError,
        r"minimal_matmul fused concat: second-input rows \(225 logical, 256 folded\) must match the activation rows",
    ):
        dispatch(M - 1, M - 31)
    device.clear_program_cache()


@pytest.mark.parametrize("chunks", [2, 4])
def test_program_cache_hit_split_outputs(device, chunks):
    """Split outputs put N output addresses at the tail of every in0/in1 arg list."""
    M, K, N = 256, 256, 512
    compute_config, matmul_config = _cache_hit_config(device)

    def make_inputs():
        torch_input = torch.randn((M, K), dtype=torch.float32)
        weight_input = torch.randn((K, N), dtype=torch.float32)
        return (
            (
                ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(weight_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
            ),
            (torch_input, weight_input),
        )

    def dispatch(tt_args):
        tt_input, tt_weight = tt_args
        tt_chunks = ttnn.experimental.minimal_matmul_split(
            tt_input,
            tt_weight,
            chunks=chunks,
            dim=-1,
            compute_kernel_config=compute_config,
            config=matmul_config,
        )
        assert len(tt_chunks) == chunks
        return [ttnn.to_torch(c) for c in tt_chunks]

    def golden(torch_args):
        torch_input, weight_input = torch_args
        with torch.no_grad():
            return list(torch.chunk(torch_input @ weight_input, chunks, dim=-1))

    _assert_cache_hit_repatches(device, dispatch, make_inputs, golden, f"split_{chunks}")


def test_program_cache_hit_fused_ternary(device):
    """The fused-addcmul path adds ternary_a / ternary_b addresses ahead of the output tail."""
    # Same shape/blocking as test_dit_minimal_matmul_addcmul_fused_basic.
    M, K, N = 256, 512, 1024
    scalar = 1.0
    compute_config, matmul_config = _cache_hit_config(device, block_size=8, subblock=2)

    def make_inputs():
        torch_input = torch.randn((M, K), dtype=torch.float32)
        weight_input = torch.randn((K, N), dtype=torch.float32)
        addcmul_a = torch.randn((M, N), dtype=torch.float32)
        addcmul_b = torch.randn((1, N), dtype=torch.float32)
        return (
            (
                ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(weight_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(addcmul_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(addcmul_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
            ),
            (torch_input, weight_input, addcmul_a, addcmul_b),
        )

    def dispatch(tt_args):
        tt_input, tt_weight, tt_addcmul_a, tt_addcmul_b = tt_args
        return [
            ttnn.to_torch(
                ttnn.experimental.dit_minimal_matmul_addcmul_fused(
                    tt_input,
                    tt_weight,
                    scalar,
                    tt_addcmul_a,
                    tt_addcmul_b,
                    compute_kernel_config=compute_config,
                    config=matmul_config,
                )
            )
        ]

    def golden(torch_args):
        torch_input, weight_input, addcmul_a, addcmul_b = torch_args
        with torch.no_grad():
            return [torch.addcmul(addcmul_a, torch_input @ weight_input, addcmul_b, value=scalar)]

    _assert_cache_hit_repatches(device, dispatch, make_inputs, golden, "fused_ternary")


@pytest.mark.parametrize(
    "input_shape",
    [(2, 1, 256, 512), (2, 256, 512), (8, 1, 32, 512)],
    ids=["rank4_batch2", "rank3_batch2", "rank4_batch8_one_tile_row"],
)
@pytest.mark.parametrize("full_gate", [False, True], ids=["broadcast_gate", "full_gate"])
def test_program_cache_hit_fused_ternary_batched(device, input_shape, full_gate):
    """A batched activation folds its upper dims into the rows the kernels see; the row checks and the
    gate's broadcast flag must fold the residual and the gate the same way, which a rank-2 case cannot
    tell apart. One tile row per batch is the edge where an unfolded flag would broadcast a full gate."""
    *batch, M, K = input_shape
    N = 1024
    scalar = 1.0
    compute_config, matmul_config = _cache_hit_config(device, block_size=8, subblock=2)
    gate_shape = (*batch, M, N) if full_gate else (1,) * len(batch) + (1, N)

    def make_inputs():
        torch_input = torch.randn((*batch, M, K), dtype=torch.float32)
        weight_input = torch.randn((K, N), dtype=torch.float32)
        addcmul_a = torch.randn((*batch, M, N), dtype=torch.float32)
        addcmul_b = torch.randn(gate_shape, dtype=torch.float32)
        return (
            (
                ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(weight_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(addcmul_a, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(addcmul_b, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT),
            ),
            (torch_input, weight_input, addcmul_a, addcmul_b),
        )

    def dispatch(tt_args):
        tt_input, tt_weight, tt_addcmul_a, tt_addcmul_b = tt_args
        return [
            ttnn.to_torch(
                ttnn.experimental.dit_minimal_matmul_addcmul_fused(
                    tt_input,
                    tt_weight,
                    scalar,
                    tt_addcmul_a,
                    tt_addcmul_b,
                    compute_kernel_config=compute_config,
                    config=matmul_config,
                )
            )
        ]

    def golden(torch_args):
        torch_input, weight_input, addcmul_a, addcmul_b = torch_args
        with torch.no_grad():
            return [torch.addcmul(addcmul_a, torch_input @ weight_input, addcmul_b, value=scalar)]

    shape_id = "x".join(str(d) for d in input_shape)
    gate_id = "full_gate" if full_gate else "broadcast_gate"
    _assert_cache_hit_repatches(device, dispatch, make_inputs, golden, f"fused_ternary_batched_{shape_id}_{gate_id}")


def test_fused_ternary_per_batch_gate_refused(device, expect_error):
    """A [B, 1, 1, N] gate would be broadcast from its first batch only, so the op refuses it up front."""
    B, M, K, N = 2, 256, 512, 1024
    compute_config, matmul_config = _cache_hit_config(device, block_size=8, subblock=2)

    def to_device(shape):
        return ttnn.from_torch(torch.randn(shape), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)

    tt_input, tt_weight = to_device((B, 1, M, K)), to_device((K, N))
    tt_addcmul_a, tt_addcmul_b = to_device((B, 1, M, N)), to_device((B, 1, 1, N))
    with expect_error(RuntimeError, "fused_ternary_input_b broadcasts over the rows only when every upper dim is 1"):
        ttnn.experimental.dit_minimal_matmul_addcmul_fused(
            tt_input,
            tt_weight,
            1.0,
            tt_addcmul_a,
            tt_addcmul_b,
            compute_kernel_config=compute_config,
            config=matmul_config,
        )


def test_run_performance(device):
    core_grid = ttnn.CoreCoord(8, 8)
    M, K, N = 4096, 4096, 4096
    M_block_size, K_block_size, N_block_size, subblock_h, subblock_w = 8, 8, 8, 2, 2
    check_result = run_test_linear(
        device, M, K, N, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w, core_grid=core_grid
    )
    assert check_result["pcc"] > 0.999_500
    assert check_result["relative_rmse"] < 0.02


# The real-time profiler's D2H socket needs host IOMMU on Blackhole (no hugepage fallback), and
# ETH-dispatch SKUs (N300) cannot supply records at all, so this gate runs on the BH viommu job.
@pytest.mark.requires_host_iommu
@pytest.mark.skipif(not is_blackhole(), reason="perf gate measured on Blackhole")
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_performance(device):
    # Measured in-process with the real-time profiler. Running this under the Tracy
    # profiler instead costs a subprocess launch, its own device open and a CSV
    # post-process - ~300s to time a matmul that takes microseconds.
    require_realtime_profiler("minimal_matmul perf checks")
    core_grid = ttnn.CoreCoord(8, 8)
    core_count = core_grid.x * core_grid.y
    M, K, N = 4096, 4096, 4096

    torch_input = torch.randn((M, K), dtype=torch.float32)
    weight_input = torch.randn((K, N), dtype=torch.float32)
    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)
    tt_weight = ttnn.from_torch(weight_input, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)

    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    matmul_config = ttnn.MinimalMatmulConfig(
        M_block_size=8,
        K_block_size=8,
        N_block_size=8,
        subblock_h=2,
        subblock_w=2,
        compute_with_storage_grid_size=core_grid,
    )

    def run_matmul():
        return ttnn.experimental.minimal_matmul(
            tt_input,
            tt_weight,
            compute_kernel_config=compute_config,
            config=matmul_config,
        )

    def warm_then_measure():
        # The warm-up keeps kernel compilation out of the measured dispatch. It runs INSIDE the
        # profiler window on purpose: its record is published asynchronously, so dispatching it
        # before the callback is registered does not keep it out of the window, and the measured
        # dispatch then has to be identified rather than assumed to be the only record.
        run_matmul()
        return run_matmul()

    _, records = profile_realtime_program(device, warm_then_measure, collect_all=True)
    assert len(records) == 2, (
        f"expected the warm-up and the measured dispatch, got {len(records)} record(s): {records}. "
        "An unattributed record set would grade whichever dispatch happened to land first."
    )
    # runtime_id increases with dispatch order, so the measured dispatch is the later of the two.
    record = max(records, key=lambda record: record["runtime_id"])
    duration_ns = record["duration_ns"]
    expected_ns = perf_model(M, K, N, core_count, 2)

    util = expected_ns / duration_ns
    logger.info(f"Utilization: {util*100:.1f}%")

    if ttnn.device.is_blackhole():
        expected_util = 0.895
    else:
        expected_util = 0.582

    tolerance = 0.02
    assert (
        util > expected_util - tolerance
    ), f"Utilization {util:.1f}% is less than expected {expected_util:.1f}% by more than {tolerance:.1f}%"
    assert (
        util < expected_util + tolerance
    ), f"Utilization {util:.1f}% is greater than expected {expected_util:.1f}% by more than {tolerance:.1f}%"


TABLE_CONFIGS = [
    (512, 512, 512),
    (512, 1024, 1024),
    (512, 1024, 2048),
    (1024, 1024, 1024),
    (1024, 1024, 2048),
    (1024, 2048, 2048),
    (2048, 2048, 2048),
    (2048, 2048, 3072),
    (2048, 3072, 3072),
    (3072, 3072, 3072),
    (3072, 3072, 4096),
    (3072, 4096, 4096),
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),
]


@pytest.mark.skip()
@pytest.mark.parametrize(
    "M, K, N",
    TABLE_CONFIGS,
)
@pytest.mark.parametrize("fp32_acc", [True, False], ids=["fp32_acc", "bf16_acc"])
@pytest.mark.parametrize(
    "math_fidelity",
    [ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4],
    ids=["LoFi", "HiFi2", "HiFi4"],
)
@pytest.mark.parametrize(
    "dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["dtype_bf16", "dtype_bf8b", "dtype_bf4b"]
)
def test_perf_table_sweep(device, M, K, N, fp32_acc, math_fidelity, dtype):
    logger.info(f"Running test_linear with M={M}, K={K}, N={N}")
    torch_execution_dtype = torch.float32
    torch_dtype = torch.bfloat16

    torch_input = torch.randn((M, K), dtype=torch_dtype).to(torch_execution_dtype)
    weight_input = torch.randn((K, N), dtype=torch_dtype).to(torch_execution_dtype)

    # Prepare TT tensors
    tt_input = ttnn.from_torch(torch_input, dtype=dtype, device=device, layout=ttnn.TILE_LAYOUT)
    tt_weight = ttnn.from_torch(weight_input, dtype=dtype, device=device, layout=ttnn.TILE_LAYOUT)

    with torch.no_grad():
        torch_output = torch_input @ weight_input

    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=math_fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_acc,
        packer_l1_acc=True,
    )

    core_grid = device.compute_with_storage_grid_size()
    subblocks = [(2, 2)] if fp32_acc else [(2, 4), (4, 2)]

    m_block_sizes = [2, 4, 8, 16]
    n_block_sizes = [2, 4, 8, 16]
    k_block_sizes = [2, 4, 8, 16]

    from itertools import product

    for M_block_size, K_block_size, N_block_size, (subblock_h, subblock_w) in product(
        m_block_sizes, k_block_sizes, n_block_sizes, subblocks
    ):
        if (M_block_size < subblock_h) or (N_block_size < subblock_w):
            continue
        if (M_block_size % subblock_h) != 0 or (N_block_size % subblock_w) != 0:
            continue
        logger.info(
            f"Running minimal_matmul with M_block_size={M_block_size}, K_block_size={K_block_size}, N_block_size={N_block_size}, subblock_h={subblock_h}, subblock_w={subblock_w}"
        )

        matmul_config = ttnn.MinimalMatmulConfig(
            M_block_size=M_block_size,
            K_block_size=K_block_size,
            N_block_size=N_block_size,
            subblock_h=subblock_h,
            subblock_w=subblock_w,
            compute_with_storage_grid_size=core_grid,
        )
        try:
            tt_output = ttnn.experimental.minimal_matmul(
                input_tensor=tt_input,
                weight_tensor=tt_weight,
                bias_tensor=None,
                compute_kernel_config=compute_config,
                config=matmul_config,
            )
            tt_output = ttnn.to_torch(tt_output)
            check_result = assert_quality(torch_output, tt_output)
        except Exception as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            logger.error(
                f"Error running minimal_matmul with M_block_size={M_block_size}, K_block_size={K_block_size}, N_block_size={N_block_size}, subblock_h={subblock_h}, subblock_w={subblock_w}"
            )


def perf_model(M, K, N, core_count, fidelity_div):
    mm_flops = 2 * M * K * N
    core_flop_per_cycle = 2 * 8 * 16 * 16
    core_flop_per_cycle_with_fidelity = core_flop_per_cycle / fidelity_div
    chip_flop_per_cycle = core_flop_per_cycle_with_fidelity * core_count
    ideal_cycles = mm_flops / chip_flop_per_cycle
    ideal_ns = ideal_cycles
    if ttnn.device.is_blackhole():
        ideal_ns = ideal_ns / 1.3
    return ideal_ns


def post_process_ops_log(
    output_logs_subdir, float_columns=None, columns=None, sum_vals=True, op_name="", has_signposts=False
):
    filename = get_latest_ops_log_filename(output_logs_subdir)
    import pandas as pd

    df = pd.read_csv(filename)

    if has_signposts:
        # there are explicit start and stop points in the model we want to measure between
        markers = df[df["OP TYPE"] == "signpost"]["OP CODE"]
        start = markers[markers == "start"].index[0]
        stop = markers[markers == "stop"].index[0]
        df = df.iloc[start + 1 : stop]
    if op_name != "":
        df = df[df["OP CODE"] == op_name]

    results = {}
    if float_columns:
        assert (
            type(float_columns) == list
        ), f"Bad columns name type, requested columns should be of type list but {type(float_columns)} was provided"
        for col in float_columns:
            df_filtered = df[df[col] != "-"]
            if sum_vals:
                results[col] = df_filtered[col].astype(float).sum()
            else:
                results[col] = df_filtered[col].astype(float).to_numpy()
    if columns:
        assert (
            type(columns) == list
        ), f"Bad columns name type, requested columns should be of type list but {type(columns)} was provided"
        for col in columns:
            df_filtered = df[df[col] != "-"]
            results[col] = df_filtered[col]
    else:
        results = df
    return results


@pytest.mark.skip()
@pytest.mark.parametrize(
    "fidelity, dtype, fp32_acc",
    [
        ("HiFi2", "dtype_bf16", "fp32_acc"),
        ("HiFi2", "dtype_bf16", "bf16_acc"),
        ("HiFi4", "dtype_bf16", "bf16_acc"),
        ("HiFi2", "dtype_bf8b", "bf16_acc"),
        ("LoFi", "dtype_bf8b", "bf16_acc"),
        ("LoFi", "dtype_bf4b", "bf16_acc"),
    ],
    ids=[
        "HiFi2_bf16_fp32_acc",
        "HiFi2_bf16_bf16_acc",
        "HiFi4_bf16_bf16_acc",
        "HiFi2_bf8b_bf16_acc",
        "LoFi_bf8b_bf16_acc",
        "LoFi_bf4b_bf16_acc",
    ],
)
def test_create_perf_table(fidelity, dtype, fp32_acc):
    fidelity_div = {
        "HiFi2": 2,
        "HiFi4": 4,
        "LoFi": 1,
    }[fidelity]
    perf_results = []
    expected_results = []
    attrs_results = []
    subdir = "ttnn_linear_performance"
    for M, K, N in TABLE_CONFIGS:
        float_cols = ["CORE COUNT", "DEVICE KERNEL DURATION [ns]"]
        cols = ["ATTRIBUTES"]
        command = f"pytest tests/ttnn/nightly/unit_tests/operations/experimental/test_minimal_matmul.py::test_perf_table_sweep[{dtype}-{fidelity}-{fp32_acc}-M={M}-K={K}-N={N}]"

        run_device_profiler(command, subdir, device_analysis_types=["device_kernel_duration"])
        r = post_process_ops_log(
            subdir, float_columns=float_cols, columns=cols, op_name="", sum_vals=False, has_signposts=False
        )

        core_count = int(r["CORE COUNT"][0])
        duration_ns = int(r["DEVICE KERNEL DURATION [ns]"].min())
        duration_arg_min = int(r["DEVICE KERNEL DURATION [ns]"].argmin())
        attrs = r["ATTRIBUTES"][duration_arg_min].split("'config': ")[1].split("'fused_")[0]

        expected_ns = perf_model(M, K, N, core_count, fidelity_div)

        perf_results.append(duration_ns)
        expected_results.append(expected_ns)
        attrs_results.append(attrs)

    # Pretty summary table
    config_details = f"DTYPE: {dtype}, FP32 ACC: {fp32_acc}, FIDELITY: {fidelity}"
    header = "| M, K, N | math util (%) | measured perf (ms) | attributes |"
    sep = "|---|---:|---:|---:|"
    print(config_details)
    print(header)
    print(sep)
    for idx in range(len(TABLE_CONFIGS)):
        M, K, N = TABLE_CONFIGS[idx]
        measured_ns = perf_results[idx]
        ideal_ns = expected_results[idx]
        attrs = attrs_results[idx]

        if measured_ns is None or ideal_ns is None or measured_ns == 0:
            measured_ms_str = "-"
            util_str = "-"
            attrs_str = "-"
        else:
            measured_ms = measured_ns / 1e6
            # Assume 1 cycle ≈ 1 ns for ideal estimate already returned from perf_model
            math_util = (ideal_ns / measured_ns) * 100.0
            attrs_str = attrs

            measured_ms_str = f"{measured_ms:.3f}"
            util_str = f"{math_util:.1f}"

        print(f"| ({M}, {K}, {N}) | {util_str} | {measured_ms_str} | {attrs_str} |")
