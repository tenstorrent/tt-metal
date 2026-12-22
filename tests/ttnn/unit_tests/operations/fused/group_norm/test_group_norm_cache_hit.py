# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Program-cache hits that must rewrite state: epsilon is not part of the program hash (it is a runtime argument), and
the shard-backed CBs must be re-pointed even when a new tensor lands at a freed tensor's address. Each call checks
its own output against torch and the cache holds a single program.
"""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
    TOLERANCES,
    block_shard_memory_config,
    check_output,
    create_ttnn_input_tensor,
    torch_group_norm,
)

# 1.0 vs 1e-5 moves the output by far more than the bf16 tolerance; 1e-5 vs the 1e-12 default would not.
EPSILONS = (1.0, 1e-5, 1.0)

CASES = [
    pytest.param((1, 1, 256, 640), 32, None, ttnn.TILE_LAYOUT, id="interleaved_tile"),
    pytest.param((1, 1, 1024, 1280), 32, (8, 8), ttnn.TILE_LAYOUT, id="block_sharded_tile_8x8"),
    pytest.param((1, 1, 1024, 1280), 32, (8, 8), ttnn.ROW_MAJOR_LAYOUT, id="block_sharded_rm_8x8"),
]


def _affine(C, device, seed):
    torch.manual_seed(seed)
    gamma = torch.randn((1, 1, 1, C), dtype=torch.float32).to(torch.bfloat16)
    beta = torch.randn((1, 1, 1, C), dtype=torch.float32).to(torch.bfloat16)
    tt_gamma = create_ttnn_input_tensor(gamma, device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    tt_beta = create_ttnn_input_tensor(beta, device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    return gamma, beta, tt_gamma, tt_beta


def _memory_config(shape, grid, layout, device):
    if grid is None:
        return None
    return block_shard_memory_config(shape, grid, layout=layout, dtype=ttnn.bfloat16, device=device)


@pytest.mark.parametrize("shape, num_groups, grid, layout", CASES)
def test_cache_hit_rewrites_eps_and_buffers(device, shape, num_groups, grid, layout):
    C = shape[-1]
    memory_config = _memory_config(shape, grid, layout, device)

    device.clear_program_cache()
    previous_affine = None
    for i, eps in enumerate(EPSILONS):
        # New gamma / beta values each call, allocated while the previous ones are still live, so they sit at other
        # addresses: a hit that kept the first call's gamma / beta addresses reads stale values.
        gamma, beta, tt_gamma, tt_beta = _affine(C, device, seed=i)
        if previous_affine is not None:
            for t in previous_affine:
                ttnn.deallocate(t)
        previous_affine = (tt_gamma, tt_beta)
        # Scaled down so the variance is comparable to eps = 1.0 and the eps term is visible in the output.
        torch_input = (0.5 * torch.randn(shape, dtype=torch.float32)).to(torch.bfloat16)
        expected = torch_group_norm(torch_input, num_groups, gamma=gamma, beta=beta, eps=eps)
        tt_input = create_ttnn_input_tensor(
            torch_input, device, dtype=ttnn.bfloat16, layout=layout, memory_config=memory_config
        )
        tt_output = ttnn.group_norm(tt_input, num_groups, weight=tt_gamma, bias=tt_beta, epsilon=eps, inplace=False)
        check_output(
            tt_output,
            expected,
            shape=list(shape),
            dtype=ttnn.bfloat16,
            expected_layout=layout,
            tolerance=TOLERANCES[ttnn.bfloat16],
        )
        # Freed before the next call, so the next input can land at the same address.
        ttnn.deallocate(tt_output)
        ttnn.deallocate(tt_input)
    assert device.num_program_cache_entries() == 1


@pytest.mark.parametrize("shape, num_groups, grid, layout", CASES)
def test_affine_presence_is_a_separate_program(device, shape, num_groups, grid, layout):
    # gamma / beta presence is in the program hash: a call without them after one with them compiles its own program
    # instead of hitting the affine one, and each output matches torch.
    C = shape[-1]
    memory_config = _memory_config(shape, grid, layout, device)
    gamma, beta, tt_gamma, tt_beta = _affine(C, device, seed=0)

    device.clear_program_cache()
    for with_affine in (True, False, True):
        torch_input = (3 * torch.randn(shape, dtype=torch.float32) + 5).to(torch.bfloat16)
        expected = torch_group_norm(
            torch_input, num_groups, gamma=gamma if with_affine else None, beta=beta if with_affine else None, eps=1e-5
        )
        tt_input = create_ttnn_input_tensor(
            torch_input, device, dtype=ttnn.bfloat16, layout=layout, memory_config=memory_config
        )
        tt_output = ttnn.group_norm(
            tt_input,
            num_groups,
            weight=tt_gamma if with_affine else None,
            bias=tt_beta if with_affine else None,
            epsilon=1e-5,
            inplace=False,
        )
        check_output(
            tt_output,
            expected,
            shape=list(shape),
            dtype=ttnn.bfloat16,
            expected_layout=layout,
            tolerance=TOLERANCES[ttnn.bfloat16],
        )
        ttnn.deallocate(tt_output)
        ttnn.deallocate(tt_input)
    assert device.num_program_cache_entries() == 2
