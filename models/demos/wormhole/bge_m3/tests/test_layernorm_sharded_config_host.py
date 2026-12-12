# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the B1/S512 sharded LayerNorm grid selection.

The sharded LayerNorm spans a full 8x8 CoreRange, so a device with fewer rows
(Wormhole N300, 8x7) or columns cannot allocate it and must take the
interleaved path. No device is opened: the fake device only reports its grid.
"""

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import ttnn

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

try:
    import ttnn.device  # noqa: F401
except ModuleNotFoundError:
    _device_module = types.ModuleType("ttnn.device")
    _device_module.is_blackhole = lambda device: False
    sys.modules["ttnn.device"] = _device_module
    ttnn.device = _device_module

from models.demos.wormhole.bge_m3.tt import optimizations


def _fake_device(grid_x, grid_y):
    return SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=grid_x, y=grid_y))


def _record_constructors(monkeypatch):
    seen = {}

    class CoreCoord:
        def __init__(self, x, y):
            self.x, self.y = x, y

    class CoreRange:
        def __init__(self, start, end):
            self.start, self.end = start, end

    class CoreRangeSet:
        def __init__(self, ranges):
            self.ranges = ranges

    class CoreGrid:
        def __init__(self, *, y, x):
            self.x, self.y = x, y
            seen["core_grid"] = (x, y)

    class ShardSpec:
        def __init__(self, grid, shard_shape, orientation):
            self.grid = grid
            self.shard_shape = shard_shape
            self.orientation = orientation
            seen["shard_spec"] = self

    class MemoryConfig:
        def __init__(self, layout, buffer_type, shard_spec):
            seen["memory_config"] = (layout, buffer_type, shard_spec)

    class LayerNormShardedMultiCoreProgramConfig:
        def __init__(self, **kwargs):
            seen["program_config"] = kwargs

    monkeypatch.setattr(optimizations.ttnn, "CoreCoord", CoreCoord)
    monkeypatch.setattr(optimizations.ttnn, "CoreRange", CoreRange)
    monkeypatch.setattr(optimizations.ttnn, "CoreRangeSet", CoreRangeSet)
    monkeypatch.setattr(optimizations.ttnn, "CoreGrid", CoreGrid)
    monkeypatch.setattr(optimizations.ttnn, "ShardSpec", ShardSpec)
    monkeypatch.setattr(optimizations.ttnn, "MemoryConfig", MemoryConfig)
    monkeypatch.setattr(
        optimizations.ttnn, "LayerNormShardedMultiCoreProgramConfig", LayerNormShardedMultiCoreProgramConfig
    )
    monkeypatch.setattr(optimizations.ttnn, "TensorMemoryLayout", SimpleNamespace(BLOCK_SHARDED="BLOCK_SHARDED"))
    monkeypatch.setattr(optimizations.ttnn, "BufferType", SimpleNamespace(L1="L1"))
    monkeypatch.setattr(optimizations.ttnn, "ShardOrientation", SimpleNamespace(ROW_MAJOR="ROW_MAJOR"))
    return seen


def test_sharded_grid_needs_eight_rows_and_columns():
    assert optimizations._layernorm_sharded_grid(_fake_device(8, 8)) == (8, 8)
    assert optimizations._layernorm_sharded_grid(_fake_device(11, 10)) == (8, 8)
    assert optimizations._layernorm_sharded_grid(_fake_device(13, 10)) == (8, 8)
    assert optimizations._layernorm_sharded_grid(_fake_device(8, 7)) is None
    assert optimizations._layernorm_sharded_grid(_fake_device(7, 8)) is None
    assert optimizations._layernorm_sharded_grid(_fake_device(2, 1)) is None
    assert optimizations._layernorm_sharded_grid(None) is None


def test_narrow_grid_falls_back_without_building_configs(monkeypatch):
    def _unexpected(*args, **kwargs):
        raise AssertionError("sharded config built for a grid that cannot hold it")

    monkeypatch.setattr(optimizations.ttnn, "CoreGrid", _unexpected)
    monkeypatch.setattr(optimizations.ttnn, "CoreRangeSet", _unexpected)
    assert optimizations._layernorm_sharded_config(512, 1, _fake_device(8, 7)) == (None, None)
    assert optimizations._layernorm_sharded_config(512, 1, _fake_device(7, 8)) == (None, None)


def test_8x8_grid_builds_the_unchanged_8x8_config(monkeypatch):
    seen = _record_constructors(monkeypatch)
    program_config, sharded_mem = optimizations._layernorm_sharded_config(512, 1, _fake_device(8, 8))
    assert program_config is not None and sharded_mem is not None
    assert seen["core_grid"] == (8, 8)
    shard_spec = seen["shard_spec"]
    core_range = shard_spec.grid.ranges.pop()
    assert (core_range.start.x, core_range.start.y) == (0, 0)
    assert (core_range.end.x, core_range.end.y) == (7, 7)
    assert shard_spec.shard_shape == [64, 128]
    assert shard_spec.orientation == "ROW_MAJOR"
    assert seen["memory_config"] == ("BLOCK_SHARDED", "L1", shard_spec)
    assert seen["program_config"]["compute_with_storage_grid_size"] == (8, 8)
    assert seen["program_config"]["subblock_w"] == 4
    assert seen["program_config"]["block_h"] == 2
    assert seen["program_config"]["block_w"] == 4


def test_other_shapes_stay_interleaved_on_8x8():
    assert optimizations._layernorm_sharded_config(8192, 1, _fake_device(8, 8)) == (None, None)
    assert optimizations._layernorm_sharded_config(512, 8, _fake_device(8, 8)) == (None, None)
    assert optimizations._layernorm_sharded_config(128, 1, _fake_device(8, 8)) == (None, None)
