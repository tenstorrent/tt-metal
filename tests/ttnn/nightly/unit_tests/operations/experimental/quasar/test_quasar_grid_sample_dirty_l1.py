# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Bilinear grid_sample and rotate (quasar copies) on L1 that an earlier program left full of NaN.
#
# On Quasar each bilinear weights page is a full 1x16 row, but the readers write only the 4 corner weights, so the
# rest of the row must be zeroed at kernel start. If it isn't, whatever is left in that L1 is multiplied into the
# result, and a NaN stays NaN even against the zero-padded input rows. On a fresh device that memory is zero (and in
# the OFT suite it only went wrong after an int32 cumsum), so these cases first fill every free byte of L1 with NaN,
# free it again, and then check the result is finite and matches the reference.

import pytest
import torch
import ttnn
from ttnn.operations.pool import golden_grid_sample
from tests.ttnn.utils_for_testing import assert_with_pcc

pytestmark = pytest.mark.use_module_device

INPUT_SHAPE = (1, 12, 40, 256)  # N, H, W, C (OFT 1/32-scale features)
ROWS, K = 64, 7  # grid rows, points batched per row


def _fill_free_l1_with_nan(device):
    """Fill all free L1 with bf16 NaN, then free it. Kernel buffers (DFBs) come from that same space, so the next
    program's DFBs start out full of NaN."""
    l1 = ttnn.L1_MEMORY_CONFIG
    width = 2048  # 4 KB row-major pages
    num_banks = device.compute_with_storage_grid_size().x * device.compute_with_storage_grid_size().y
    # Each fill stops on the allocator's out-of-memory error and fails if L1 holds more than it has room for.
    l1_free = ttnn.get_max_worker_l1_unreserved_size(device)
    held = []
    try:
        for rows_per_bank in (64, 1):  # 256 KB per bank, then 4 KB per bank to fill the gaps
            for _ in range(l1_free // (rows_per_bank * width * 2) + 2):
                try:
                    held.append(
                        ttnn.from_torch(
                            torch.full((1, 1, rows_per_bank * num_banks, width), float("nan"), dtype=torch.bfloat16),
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=device,
                            memory_config=l1,
                        )
                    )
                except RuntimeError as e:
                    assert "Out of Memory" in str(e), e
                    break
            else:
                pytest.fail(f"L1 never filled with {rows_per_bank} rows per bank")
        assert held, "could not allocate any L1"
    finally:
        for t in held:
            ttnn.deallocate(t)


def _check(expected, actual):
    assert torch.isfinite(actual).all(), "output has NaN / Inf: unwritten weights were not zeroed"
    assert_with_pcc(expected, actual, pcc=0.999)


def _check_rotate(expected, actual):
    assert torch.isfinite(actual).all(), "output has NaN / Inf: unwritten weights were not zeroed"
    # Same bilinear tolerance as test_quasar_rotate.py (fixed-point coordinates).
    assert torch.allclose(expected, actual, atol=1.0, rtol=0.01)


@pytest.mark.parametrize("sharded_grid", [False, True], ids=["interleaved_grid", "sharded_grid"])
def test_grid_sample_bilinear_after_dirty_l1(device, sharded_grid):
    _fill_free_l1_with_nan(device)

    torch.manual_seed(1)
    torch_input = (torch.rand(INPUT_SHAPE) * 100).to(torch.bfloat16)
    grid = torch.rand(1, ROWS, K, 2) * 2 - 1
    expected = golden_grid_sample(torch_input, grid, mode="bilinear", align_corners=False)  # (1, ROWS, K, C)
    expected = expected.reshape(1, 1, ROWS, K * INPUT_SHAPE[-1])

    grid_host = ttnn.prepare_grid_sample_grid(
        ttnn.from_torch(grid, dtype=ttnn.float32), list(INPUT_SHAPE), padding_mode="zeros", output_dtype=ttnn.bfloat16
    )
    grid_host = ttnn.reshape(grid_host, (1, 1, ROWS, 6 * K))
    grid_device = ttnn.to_device(grid_host, device)
    if sharded_grid:
        grid_device = ttnn.to_memory_config(
            grid_device,
            ttnn.create_sharded_memory_config(
                (ROWS // 2, 6 * K),
                ttnn.CoreGrid(y=1, x=2),
                ttnn.ShardStrategy.HEIGHT,
                ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            ),
        )
    input_device = ttnn.from_torch(
        torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    output = ttnn.experimental.quasar.grid_sample(
        input_device, grid_device, use_precomputed_grid=True, batch_output_channels=True
    )
    _check(expected, ttnn.to_torch(output))


def test_rotate_bilinear_after_dirty_l1(device):
    _fill_free_l1_with_nan(device)

    torch.manual_seed(2)
    torch_input = torch.randn(INPUT_SHAPE, dtype=torch.bfloat16)
    expected = ttnn.get_golden_function(ttnn.rotate)(torch_input, angle=30.0, interpolation_mode="bilinear")

    input_device = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    output = ttnn.experimental.quasar.rotate(input_device, angle=30.0, interpolation_mode="bilinear")
    _check_rotate(expected, ttnn.to_torch(output))
