# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 8: g6_zeros runs on ONE sub-device while a sub-device manager with two sub-devices is loaded.

ttnn's own tests (test_binary_composite.py::test_*_requires_cores_when_sub_devices_loaded) call ttnn.zeros with
such a manager loaded. A program whose cores span two sub-devices fails at enqueue ("Programs must be executed
on a single sub-device"), so the writer cores must all come from one sub-device (sub-device 0). Each form is
written over a freed range poisoned with ones (so the zeros come from the device program, not a fresh
allocation), launches exactly one program, and its plan's writer cores lie inside sub-device 0. After the
manager is cleared the plan is the unrestricted one again.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_zeros import g6_zeros
from ttnn.operations.g6_zeros.g6_zeros import g6_zeros_plan

BF16, FP32 = ttnn.bfloat16, ttnn.float32
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG


def _crs(*ranges):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*a), ttnn.CoreCoord(*b)) for a, b in ranges})


def _split(grid, layout):
    """(sub-device 0 cores, sub-device 1 cores)."""
    gx, gy = grid.x, grid.y
    if layout == "row0":  # as ttnn's test: the first grid row, then the rest
        return _crs(((0, 0), (gx - 1, 0))), _crs(((0, 1), (gx - 1, gy - 1)))
    # "4cores": fewer cores than DRAM banks / L1 writers (each core then writes several banks' runs)
    return _crs(((0, 0), (3, 0))), _crs(((4, 0), (gx - 1, 0)), ((0, 1), (gx - 1, gy - 1)))


def _height_sharded_l1_column0(num_shards):
    """Shards on cores (0, 0) .. (0, num_shards - 1): they span both sub-devices."""
    spec = ttnn.ShardSpec(_crs(((0, 0), (0, num_shards - 1))), [32, 64], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)


def _height_sharded_dram(num_banks):
    spec = ttnn.ShardSpec(_crs(((0, 0), (num_banks - 1, 0))), [64, 64], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, spec)


FORMS = [
    ("bf16-tile-32x32", [1, 1, 32, 32], dict(dtype=BF16, layout=TILE)),
    ("bf16-tile-1024x1024", [1, 1, 1024, 1024], dict(dtype=BF16, layout=TILE)),
    ("bf16-rm-4x3x2560", [4, 3, 2560], dict(dtype=BF16, layout=RM)),
    ("bf16-tile-l1", [1, 1, 512, 128], dict(dtype=BF16, layout=TILE, memory_config=L1)),
    ("fp32-rm-l1", [2, 40, 96], dict(dtype=FP32, layout=RM, memory_config=L1)),
    ("hs-l1-spanning", [1, 1, 128, 64], dict(dtype=BF16, layout=TILE, memory_config=_height_sharded_l1_column0(4))),
    ("hs-dram", [1, 1, 256, 64], dict(dtype=BF16, layout=TILE, memory_config=_height_sharded_dram(4))),
]


def _cores_in(plan_report):
    return {(c.x, c.y) for c in ttnn.corerange_to_cores(_parse(plan_report["core_ranges"]))}


def _parse(core_ranges_str):
    # "{[0-0 - 3-0], [1-2 - 1-2]}" (x-y - x-y) -> CoreRangeSet
    import re

    ranges = []
    for x0, y0, x1, y1 in re.findall(r"\[(\d+)-(\d+) - (\d+)-(\d+)\]", core_ranges_str):
        ranges.append(((int(x0), int(y0)), (int(x1), int(y1))))
    return _crs(*ranges)


@pytest.mark.parametrize("split", ["row0", "4cores"])
@pytest.mark.parametrize("shape, kwargs", [pytest.param(f[1], f[2], id=f[0]) for f in FORMS])
def test_g6_zeros_one_sub_device(device, shape, kwargs, split):
    grid = device.compute_with_storage_grid_size()
    first, rest = _split(grid, split)
    first_cores = {(c.x, c.y) for c in ttnn.corerange_to_cores(first)}
    mc = kwargs.get("memory_config", DRAM)
    dtype, layout = kwargs["dtype"], kwargs["layout"]
    unrestricted = g6_zeros_plan(shape, dtype, device, layout=layout, memory_config=mc)

    manager = device.create_sub_device_manager([ttnn.SubDevice([first]), ttnn.SubDevice([rest])], 0)
    device.load_sub_device_manager(manager)
    try:
        report = g6_zeros_plan(shape, dtype, device, layout=layout, memory_config=mc)
        writers = _cores_in(report)
        assert writers and writers <= first_cores, f"writers {sorted(writers)} leave sub-device 0"

        ttnn.deallocate(g6_zeros(shape, device=device, **kwargs))  # builds the program first
        tdt = torch.float32
        dirty = ttnn.from_torch(
            torch.ones(shape, dtype=tdt), dtype=dtype, layout=layout, device=device, memory_config=mc
        )
        address = dirty.buffer_address()
        ttnn.deallocate(dirty)
        device.enable_program_cache()
        device.clear_program_cache()
        out = g6_zeros(shape, device=device, **kwargs)
        assert device.num_program_cache_entries() == 1, "expected exactly one program"
        assert out.buffer_address() == address, "output did not reuse the poisoned range; case is vacuous"
        result = ttnn.to_torch(out)
        assert list(result.shape) == list(shape)
        assert int((result.float() != 0).sum().item()) == 0
        assert out.memory_config() == mc
        ttnn.deallocate(out)
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)

    # Without a loaded manager the plan is the unrestricted one again (same cores, same cache key).
    assert g6_zeros_plan(shape, dtype, device, layout=layout, memory_config=mc) == unrestricted
    out = g6_zeros(shape, device=device, **kwargs)
    assert int((ttnn.to_torch(out).float() != 0).sum().item()) == 0
