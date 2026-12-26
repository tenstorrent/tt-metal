# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.move of a long prefill's DRAM activation (DecoderLayer's defragmenting move, tt/layer.py) with L1 nearly full of
resident buffers (as the DFlash runners keep): the move must succeed and keep the data, in each of its paths (same
address, a non-overlapping copy, an overlapping move that cannot stage in L1). layer.py calls ttnn.move with no
fallback (the move deallocates its input before it builds the program, so a failed move cannot hand the input back):
this checks that resident L1 does not make it fail.
"""

import pytest
import torch

import ttnn

from ..test_factory import parametrize_mesh_with_fabric

CHUNK = [1, 1, 32 * 120, 32 * 16]  # 64 KB of bf16 tiles per L1 bank (120 banks)


def _fill_l1(mesh_device):
    """Resident L1 chunks until the next one does not fit, then one chunk freed: < 128 KB free per bank below the
    lowest resident buffer."""
    held = []
    for _ in range(64):
        try:
            held.append(ttnn.empty(CHUNK, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.L1_MEMORY_CONFIG))
        except RuntimeError:
            break
    else:
        pytest.fail("L1 did not fill up")
    assert len(held) > 4
    ttnn.deallocate(held.pop())
    return held


@parametrize_mesh_with_fabric([(1, 1)])
@pytest.mark.parametrize("hole", [0, 2, 0.5], ids=["same-address", "copy", "overlap"])
def test_move_with_resident_l1(mesh_device, device_params, hole):
    S, W = 16384, 1024  # 32 MB: 270 KB per L1 bank, more than the free L1 (no staging of the whole tensor)
    held = _fill_l1(mesh_device)
    low = mesh_device.lowest_occupied_compute_l1_address()
    dram = ttnn.DRAM_MEMORY_CONFIG
    below = None
    if hole:  # a DRAM block right below the input, freed before the move: the output lands in it
        below = ttnn.empty([1, 1, int(S * hole), W], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, dram)
    x = torch.randn(1, 1, S, W).bfloat16()
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, memory_config=dram)
    addr = t.buffer_address()
    if below is not None:
        assert below.buffer_address() < addr
        ttnn.deallocate(below)
    moved = ttnn.move(t)
    assert moved.is_allocated()
    if hole:
        assert moved.buffer_address() < addr, "the move reallocated the tensor lower"
    assert torch.equal(ttnn.to_torch(moved), x)
    assert mesh_device.lowest_occupied_compute_l1_address() == low
    ttnn.deallocate(moved)
    for h in held:
        ttnn.deallocate(h)
