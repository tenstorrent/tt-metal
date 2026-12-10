# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""rms_norm against torch on the calls Llama 3.2 1B and Qwen3-VL make, and the calls the op refuses."""

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.generated.rms_norm import rms_norm

# Both models normalise a bfloat16 input in tile layout with a bfloat16 row-major weight [1, 1, W / 32, 32] held in
# DRAM, and take the result where the input is. Each call is (shape, epsilon, where the input is): "DRAM" or "L1" for
# an interleaved input, or the number of cores an L1 input is width-sharded over.
MODEL_CALLS = [
    ((1, 1, 1024, 2048), 1e-5, "DRAM"),  # Llama 3.2 1B, a prefill of 1,024 tokens at the hidden width
    ((1, 1, 32, 2048), 1e-5, 32),  # Llama 3.2 1B decode, 32 users: shards of 2 tiles
    ((1, 1, 32, 2560), 1e-6, 20),  # Qwen3-VL decode at the hidden width: shards of 4 tiles
    ((1, 1, 8, 128), 1e-6, "L1"),  # Qwen3-VL decode, the head width on the 8 key and value heads
    ((1, 1, 32, 128), 1e-6, "L1"),  # Qwen3-VL decode, the head width on the 32 query heads
    ((1, 1, 4096, 2560), 1e-6, "DRAM"),  # Qwen3-VL on 4,096 tokens at the hidden width
    ((1, 32, 4096, 128), 1e-6, "DRAM"),  # Qwen3-VL on 4,096 tokens, the head width on 32 heads
    ((1, 8, 4096, 128), 1e-6, "DRAM"),  # Qwen3-VL on 4,096 tokens, the head width on 8 heads
]

# The calls the models' own tests make without a compute config, the decode shapes interleaved in DRAM among them.
DEFAULT_CONFIG_CALLS = [
    ((1, 1, 32, 2048), 1e-5, "DRAM"),
    ((1, 1, 32, 2560), 1e-6, "DRAM"),
    ((1, 1, 8, 128), 1e-6, "L1"),
    ((1, 1, 32, 128), 1e-6, "L1"),
]

# The compute config the models' norm modules pass: HiFi2 and the 32-bit accumulator.
MODEL_CONFIG = ttnn.ComputeConfigDescriptor(
    math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False
)


def _call_id(call):
    shape, _, where = call
    return "x".join(map(str, shape)) + (f"-{where}" if isinstance(where, str) else f"-width{where}")


def _width_sharded(device, shape, cores):
    """The L1 memory config of `shape` width-sharded over `cores` cores, taken row by row from the grid's corner, and
    the program config that states those shards, as the models pass it."""
    grid = device.compute_with_storage_grid_size()
    rows, shard_width = shape[-2], shape[-1] // cores
    memory_config = ttnn.create_sharded_memory_config(
        shape=(rows, shard_width),
        core_grid=ttnn.num_cores_to_corerangeset(cores, grid, row_wise=True),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    block_w = shard_width // 32
    program_config = ttnn.LayerNormShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=(min(cores, grid.x), -(-cores // grid.x)),
        subblock_w=max(n for n in (1, 2, 3, 4) if block_w % n == 0),
        block_h=rows // 32,
        block_w=block_w,
        inplace=False,
    )
    return memory_config, program_config


def _run(device, shape, epsilon, where, compute_kernel_config, pcc):
    torch.manual_seed(42)
    width = shape[-1]
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    gamma = torch.randn((1, 1, width // 32, 32), dtype=torch.float32).to(torch.bfloat16)

    arguments = {}
    if isinstance(where, str):
        memory_config = {"DRAM": ttnn.DRAM_MEMORY_CONFIG, "L1": ttnn.L1_MEMORY_CONFIG}[where]
    else:
        memory_config, program_config = _width_sharded(device, shape, where)
        arguments = {"memory_config": memory_config, "program_config": program_config}
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    weight = ttnn.from_torch(gamma, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    out = rms_norm(t, epsilon=epsilon, weight=weight, compute_kernel_config=compute_kernel_config, **arguments)

    assert tuple(out.shape) == shape
    assert out.dtype == ttnn.bfloat16
    assert out.layout == ttnn.TILE_LAYOUT
    assert out.memory_config() == t.memory_config()
    x64 = x.double()
    expected = x64 * torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + epsilon) * gamma.double().reshape(-1)
    assert_with_pcc(expected, ttnn.to_torch(out).double(), pcc)


@pytest.mark.parametrize("shape, epsilon, where", MODEL_CALLS, ids=[_call_id(c) for c in MODEL_CALLS])
def test_rms_norm_matches_torch(device, shape, epsilon, where):
    _run(device, shape, epsilon, where, MODEL_CONFIG, pcc=0.999)


@pytest.mark.parametrize("shape, epsilon, where", DEFAULT_CONFIG_CALLS, ids=[_call_id(c) for c in DEFAULT_CONFIG_CALLS])
def test_rms_norm_default_config_matches_torch(device, shape, epsilon, where):
    """Without a compute config the op computes with the 16-bit accumulator: the PCC the models' tests ask of it."""
    _run(device, shape, epsilon, where, None, pcc=0.99)


def test_rms_norm_default_call(device):
    """`rms_norm(x)`: no weight, epsilon 1e-12, the result where the input is."""
    torch.manual_seed(0)
    x = torch.randn((1, 1, 32, 64), dtype=torch.float32).to(torch.bfloat16)
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    out = rms_norm(t)

    assert out.memory_config() == t.memory_config()
    x64 = x.double()
    expected = x64 * torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    assert_with_pcc(expected, ttnn.to_torch(out).double(), 0.99)


def test_rms_norm_refuses_malformed_calls(device, expect_error):
    x = torch.zeros((1, 1, 32, 64), dtype=torch.bfloat16)
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    narrow = ttnn.from_torch(
        torch.zeros((1, 1, 1, 32), dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    with expect_error(ValueError, "a row-major `weight` must be"):
        rms_norm(t, weight=narrow)
    other_shape = ttnn.from_torch(
        torch.zeros((1, 1, 32, 32), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error(ValueError, "`residual_input_tensor` must be a tile-layout tensor of the input's shape"):
        rms_norm(t, residual_input_tensor=other_shape)
    with expect_error(ValueError, "Welford's algorithm is not supported"):
        rms_norm(t, program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True))
    with expect_error(TypeError, "memory_config must be a ttnn.MemoryConfig or None"):
        rms_norm(t, memory_config="L1")


def test_rms_norm_refuses_unsupported_calls(device, expect_error):
    """A well-formed call outside what the op supports is refused by name, before anything runs on the device."""
    x = torch.zeros((1, 1, 32, 64), dtype=torch.bfloat16)
    row_major = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(UnsupportedAxisValue, "rms_norm: layout="):
        rms_norm(row_major)
    integers = ttnn.from_torch(x.to(torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(UnsupportedAxisValue, "rms_norm: dtype="):
        rms_norm(integers)
