# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Single-chip correctness for ttnn.experimental.deepseek_moe_fast_reduce_nc (sum over a non-tile dim, keepdim,
then the last dim split into width slices) and for its fused variant on a 1x1 mesh, which shares the writer.
"""

import random

import pytest
import torch

import ttnn

pytestmark = pytest.mark.use_module_device

L1_ND_SHARDED = ttnn.MemoryConfig(
    ttnn.BufferType.L1,
    ttnn.NdShardSpec(
        ttnn.Shape([1, 1, 32, 128]),
        ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))]),
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
    ),
)


def _to_device(torch_tensor, device, dtype, memory_config):
    return ttnn.from_torch(
        torch_tensor, device=device, layout=ttnn.TILE_LAYOUT, dtype=dtype, memory_config=memory_config
    )


def _check(outputs, golden_slices, dtype):
    assert len(outputs) == len(golden_slices)
    for i, (tt_out, golden) in enumerate(zip(outputs, golden_slices)):
        result = ttnn.to_torch(tt_out).float()
        assert result.shape == golden.shape, f"slice {i}: shape {result.shape} != {golden.shape}"
        if dtype == ttnn.bfloat16:
            # Inputs are exact in bf16 and accumulate in fp32 dest: the only error is the bf16 output rounding.
            torch.testing.assert_close(result, golden, rtol=2**-7, atol=2**-7, msg=lambda m: f"slice {i}: {m}")
        else:
            # bfloat8_b output: 7 mantissa bits under the exponent shared by 16 values.
            atol = golden.abs().max().item() * 2**-6
            torch.testing.assert_close(result, golden, rtol=2**-6, atol=atol, msg=lambda m: f"slice {i}: {m}")


def _run_fast_reduce_nc(device, shape, dim, split_size, dtype, input_memory_config, output_memory_config, **kwargs):
    torch_input = torch.rand(shape, dtype=torch.bfloat16) * 2 - 1
    tt_input = _to_device(torch_input, device, dtype, input_memory_config)
    # Reference from the values the device holds (bfloat8_b quantizes the input).
    device_input = ttnn.to_torch(tt_input).float()
    golden = device_input.sum(dim=dim, keepdim=True)
    golden_slices = list(torch.split(golden, split_size, dim=-1))

    outputs = ttnn.experimental.deepseek_moe_fast_reduce_nc(
        tt_input, dim, split_size=split_size, output_memory_config=output_memory_config, **kwargs
    )
    _check(outputs, golden_slices, dtype)


@pytest.mark.parametrize(
    "shape, dim, split_size",
    [
        ([8, 1, 32, 2048], 0, 256),  # DeepSeek ring sum: 8 slices
        ([8, 1, 32, 1024], 0, 128),
        ([8, 1, 32, 7168], 0, 7168),  # one slice; more output tiles than cores (two core groups)
        ([6, 2, 64, 512], 0, 256),  # several inner tiles per reduced tile
        ([2, 7, 32, 256], 1, 128),  # reduce dim 1, granularity 7
        ([3, 9, 64, 128], 1, 64),  # granularity 3
        ([2, 3, 5, 32, 64], 2, 32),  # rank 5, granularity 5
        ([1, 1, 32, 4160], 0, 2080),  # nothing to reduce, 130 output tiles
    ],
    ids=["ds_8x2048_s8", "8x1024_s8", "8x7168_s1", "6x2x64x512_s2", "dim1_k7", "dim1_k9", "rank5_dim2", "k1_130t"],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bf8b"])
def test_deepseek_moe_fast_reduce_nc(device, shape, dim, split_size, dtype):
    torch.manual_seed(1234)
    _run_fast_reduce_nc(device, shape, dim, split_size, dtype, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize(
    "input_memory_config, output_memory_config",
    [
        (ttnn.L1_MEMORY_CONFIG, L1_ND_SHARDED),  # DeepSeek ring sum configuration
        (ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
        (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
    ],
    ids=["l1_to_l1_nd_sharded", "l1_to_l1", "dram_to_l1", "l1_to_dram"],
)
def test_deepseek_moe_fast_reduce_nc_memory_configs(device, input_memory_config, output_memory_config):
    torch.manual_seed(1234)
    _run_fast_reduce_nc(device, [8, 1, 32, 2048], 0, 256, ttnn.bfloat16, input_memory_config, output_memory_config)


def test_deepseek_moe_fast_reduce_nc_bf16_dest(device):
    torch.manual_seed(1234)
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=False
    )
    shape, dim, split_size = [4, 1, 32, 1024], 0, 512
    # Small integers: exact in a bf16 dest too.
    torch_input = torch.randint(-8, 8, shape).to(torch.bfloat16)
    tt_input = _to_device(torch_input, device, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    golden = torch_input.float().sum(dim=dim, keepdim=True)
    outputs = ttnn.experimental.deepseek_moe_fast_reduce_nc(
        tt_input, dim, split_size=split_size, compute_kernel_config=compute_kernel_config
    )
    for tt_out, golden_slice in zip(outputs, torch.split(golden, split_size, dim=-1)):
        assert torch.equal(ttnn.to_torch(tt_out).float(), golden_slice)


def test_deepseek_moe_fast_reduce_nc_program_cache(device):
    # The second and third calls hit the program cache with new input and output buffers.
    torch.manual_seed(1234)
    device.clear_program_cache()
    num_cache_entries = device.num_program_cache_entries()
    for _ in range(3):
        _run_fast_reduce_nc(
            device, [8, 1, 32, 2048], 0, 256, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
        )
    assert device.num_program_cache_entries() == num_cache_entries + 1


def _fused_golden(activation, scores, indices, mapping, cluster_axis, num_shared_experts, shared_expert_scale):
    # On a 1x1 mesh an expert is on axis when its owning device has column 0 (cluster_axis 0, always) or row 0
    # (cluster_axis 1, i.e. device 0).
    owner_device = mapping[0, indices.long()]
    on_axis = owner_device % 1 == 0 if cluster_axis == 0 else owner_device == 0
    gated_scores = torch.where(on_axis, scores, torch.zeros_like(scores)).float()
    num_routed_experts = scores.shape[-1]
    routed = (activation[:num_routed_experts].float() * gated_scores.permute(3, 1, 0, 2)).sum(dim=0, keepdim=True)
    shared_scale = torch.tensor(shared_expert_scale, dtype=torch.bfloat16).float()
    shared = (activation[num_routed_experts:].float() * shared_scale).sum(dim=0, keepdim=True)
    return routed + shared if num_shared_experts > 0 else routed


@pytest.mark.parametrize("tokens", [1, 3, 32, 40])
@pytest.mark.parametrize(
    "num_shared_experts, shared_expert_scale", [(0, 1.0), (2, 0.25)], ids=["no_shared", "2_shared"]
)
@pytest.mark.parametrize("cluster_axis", [0, 1])
@pytest.mark.parametrize("hidden_size, split_size", [(7168, 7168), (2048, 512)], ids=["h7168_s1", "h2048_s4"])
def test_deepseek_moe_fast_reduce_nc_fused(
    device, tokens, num_shared_experts, shared_expert_scale, cluster_axis, hidden_size, split_size
):
    torch.manual_seed(2005)
    random.seed(2005)
    select_experts_k, experts = 8, 16
    activation = torch.rand((select_experts_k + num_shared_experts, 1, tokens, hidden_size), dtype=torch.bfloat16) - 0.5
    scores = torch.rand((tokens, 1, 1, select_experts_k), dtype=torch.bfloat16)
    scores = scores / scores.sum(dim=-1, keepdim=True)
    indices = torch.empty((tokens, 1, 1, select_experts_k), dtype=torch.int32)
    for t in range(tokens):
        indices[t, 0, 0, :] = torch.tensor(random.sample(range(experts), select_experts_k), dtype=torch.int32)
    # Half of the experts on device 0, half on device 1: with cluster_axis 1 the slots routed to device 1 are off axis.
    mapping = (torch.arange(experts, dtype=torch.int32) // (experts // 2)).reshape(1, experts)

    def to_device(tensor, layout, dtype, memory_config):
        return ttnn.from_torch(tensor, device=device, layout=layout, dtype=dtype, memory_config=memory_config)

    tt_activation = to_device(activation, ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
    tt_scores = to_device(scores, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    tt_indices = to_device(indices, ttnn.ROW_MAJOR_LAYOUT, ttnn.uint16, ttnn.DRAM_MEMORY_CONFIG)
    tt_mapping = to_device(mapping, ttnn.ROW_MAJOR_LAYOUT, ttnn.uint16, ttnn.DRAM_MEMORY_CONFIG)

    outputs = ttnn.experimental.deepseek_moe_fast_reduce_nc_fused(
        tt_activation,
        tt_indices,
        tt_mapping,
        reduce_dim=0,
        split_size=split_size,
        cluster_axis=cluster_axis,
        output_memory_config=ttnn.L1_MEMORY_CONFIG,
        scores_tensor=tt_scores,
        num_shared_experts=num_shared_experts,
        shared_expert_scale=shared_expert_scale,
    )

    golden = _fused_golden(activation, scores, indices, mapping, cluster_axis, num_shared_experts, shared_expert_scale)
    golden_slices = list(torch.split(golden, split_size, dim=-1))
    assert len(outputs) == len(golden_slices)
    for i, (tt_out, golden_slice) in enumerate(zip(outputs, golden_slices)):
        result = ttnn.to_torch(tt_out).float()
        assert result.shape == golden_slice.shape
        # bf16 products (scores and activations are bf16 in SRC registers) accumulated in fp32 dest.
        torch.testing.assert_close(result, golden_slice, rtol=2**-6, atol=2**-6, msg=lambda m: f"slice {i}: {m}")
