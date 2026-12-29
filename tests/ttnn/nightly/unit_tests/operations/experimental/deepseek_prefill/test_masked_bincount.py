# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Cache-hit and layout coverage for ttnn.experimental.deepseek_prefill.masked_bincount.

The histogram must follow the buffers of the current call. A program-cache hit that
kept the first call's addresses would count the wrong expert ids or the wrong mask.
ROW_MAJOR indices (one page per token row) must count exactly what the TILE path counts.
"""

import pytest
import torch

import ttnn

# Every test in this module takes the function-scoped `device` fixture without
# parametrizing device_params, so the device is opened once per module rather than
# once per test.
pytestmark = pytest.mark.use_module_device


def _golden(indices, mask, n_routed_experts, num_experts_per_token):
    counts = torch.zeros(n_routed_experts, dtype=torch.int64)
    selected = indices[:, :num_experts_per_token].reshape(-1)
    for expert_idx in selected.tolist():
        if expert_idx < n_routed_experts and mask[expert_idx] >= 0:
            counts[expert_idx] += 1
    return counts


def _run(
    device,
    indices,
    mask,
    n_routed_experts,
    num_experts_per_token,
    layout=ttnn.TILE_LAYOUT,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
):
    tt_indices = ttnn.from_torch(
        indices.to(torch.int16), dtype=ttnn.uint16, layout=layout, device=device, memory_config=memory_config
    )
    tt_mask = ttnn.from_torch(mask, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    output = ttnn.experimental.deepseek_prefill.masked_bincount(
        tt_indices, tt_mask, n_routed_experts, num_experts_per_token
    )
    return [tt_indices, tt_mask, output], ttnn.to_torch(output).reshape(-1).to(torch.int64)


def test_masked_bincount_program_cache_hit_patches_addresses(device):
    grid = device.compute_with_storage_grid_size()
    if grid.x < 8 or grid.y < 8:
        pytest.skip("masked_bincount places work on a fixed 8x8 core grid")

    device.enable_program_cache()
    n_routed_experts = 8
    num_experts_per_token = 6
    tokens = 64
    mask = torch.tensor([0, 0, -1, 1, -1, 2, 0, 3], dtype=torch.int32)
    retained = []
    histograms = []
    entries_after_miss = None
    # Column 0 is present, column 2 is masked. The last column is the sentinel index and must not be counted.
    patterns = (0, 2)

    for fill in patterns:
        indices = torch.full((tokens, num_experts_per_token), fill, dtype=torch.int64)
        indices[:, -1] = n_routed_experts
        before = device.num_program_cache_entries()
        buffers, actual = _run(device, indices, mask, n_routed_experts, num_experts_per_token)
        if entries_after_miss is None:
            entries_after_miss = device.num_program_cache_entries()
            assert entries_after_miss > before
        else:
            assert device.num_program_cache_entries() == entries_after_miss
        retained.extend(buffers)
        expected = _golden(indices, mask, n_routed_experts, num_experts_per_token)
        assert torch.equal(actual, expected)
        histograms.append(actual.clone())

    assert not torch.equal(histograms[0], histograms[1])


@pytest.mark.parametrize("memory_config", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG], ids=["l1", "dram"])
@pytest.mark.parametrize(
    "tokens,num_experts_per_token",
    [(64, 6), (96, 4), (640, 8)],
    ids=["narrow_rows", "mid_tile_ranges", "ergo"],
)
def test_masked_bincount_row_major_matches_tile(device, tokens, num_experts_per_token, memory_config):
    n_routed_experts = 256
    generator = torch.Generator().manual_seed(tokens)
    # n_routed_experts is the pad-row sentinel.
    indices = torch.randint(0, n_routed_experts + 1, (tokens, num_experts_per_token), generator=generator)
    mask = torch.randint(-1, 4, (n_routed_experts,), generator=generator, dtype=torch.int32)
    expected = _golden(indices, mask, n_routed_experts, num_experts_per_token)
    retained = []
    for layout in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        buffers, actual = _run(
            device, indices, mask, n_routed_experts, num_experts_per_token, layout=layout, memory_config=memory_config
        )
        retained.extend(buffers)
        assert torch.equal(actual, expected), f"{layout} histogram differs from the reference"
