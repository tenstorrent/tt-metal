# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3: every call style of ttnn.empty, with every shape type and rank.

Grid: call style (all keywords in the spec order / another order / shape as a
keyword / 5 positionals / 4 positionals + memory_config= / 2 positionals +
keywords / device only) x shape type (tuple, list, ttnn.Shape, torch.Size) x
shape (ranks 1..6, zero-volume) x dtype x layout x memory config (DRAM, L1).
Each call runs through stock ``ttnn.empty`` and through ``gen_empty`` on the
same device; outcomes must agree: both return the same TensorSpec (shape,
padded shape, dtype, layout, memory config), storage type and tensor topology,
with no device program, or both raise the same error kind.

Before Refinement 3 every all-keyword spelling went to the spec's Phase 0
gate, so ``gen_empty(ttnn.Shape([1, 2, 3, 50]), dtype=, layout=, device=,
memory_config=)`` raised ValueError (1242 of 3024 grid calls mismatched).

The one deliberate exception (spec conflict, recorded in changelog.md): the
spec's own cell — a plain list/tuple shape with dtype bfloat16, layout TILE
and all four keywords — keeps the spec's Validation ValueErrors (rank != 4, a
zero dim, a placement other than DRAM interleaved / L1 width-sharded), which
test_gen_empty.py and the golden suite pin. Those calls are checked for the
ValueError here instead of against ttnn.empty.
"""

import itertools

import pytest
import torch

import ttnn
from ttnn.operations.gen_empty import gen_empty

_SHAPES = [
    [50],
    [3, 50],
    [2, 3, 50],
    [1, 2, 3, 50],
    [1, 1, 2, 3, 50],
    [1, 1, 1, 2, 3, 50],
    [0],
    [4, 0, 32],
    [1, 0, 1, 64],
]
_SHAPE_TYPES = {"tuple": tuple, "list": list, "Shape": ttnn.Shape, "Size": torch.Size}
_DTYPES = [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.int32]
_LAYOUTS = [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]
_MCS = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}


def _styles(shape, dt, lay, dev, mc):
    return {
        "kw_spec_order": ((shape,), dict(dtype=dt, layout=lay, device=dev, memory_config=mc)),
        "kw_other_order": ((shape,), dict(device=dev, memory_config=mc, layout=lay, dtype=dt)),
        "kw_shape": ((), dict(shape=shape, dtype=dt, layout=lay, device=dev, memory_config=mc)),
        "pos5": ((shape, dt, lay, dev, mc), {}),
        "pos4_mc_kw": ((shape, dt, lay, dev), dict(memory_config=mc)),
        "pos2_kw": ((shape, dt), dict(layout=lay, device=dev, memory_config=mc)),
        "device_only": ((shape,), dict(device=dev)),
    }


_STYLE_NAMES = list(_styles(None, None, None, None, None))


def _outcome(fn, args, kwargs):
    try:
        t = fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        for kind in (TypeError, ValueError, RuntimeError):
            if isinstance(exc, kind):
                return ("err", kind)
        return ("err", type(exc))
    try:
        assert t.storage_type() == ttnn.StorageType.DEVICE
        return (
            "ok",
            t.spec,
            tuple(t.shape),
            tuple(t.padded_shape),
            t.dtype,
            t.layout,
            t.memory_config(),
            repr(t.tensor_topology()),
        )
    finally:
        ttnn.deallocate(t)


def _spec_cell(style, shape, dt, lay):
    """The spec's own cell (kept on the spec's Validation, see module doc)."""
    return (
        style in ("kw_spec_order", "kw_other_order", "kw_shape")
        and type(shape) in (tuple, list)
        and dt is ttnn.bfloat16
        and lay is ttnn.TILE_LAYOUT
    )


def _spec_valid(shape, mc):
    return len(shape) == 4 and all(d >= 1 for d in shape) and mc == ttnn.DRAM_MEMORY_CONFIG


@pytest.mark.parametrize("shape_type", list(_SHAPE_TYPES))
@pytest.mark.parametrize("style", _STYLE_NAMES)
def test_call_style_matches_ttnn_empty(device, style, shape_type, monkeypatch):
    n_programs = device.num_program_cache_entries()
    bad = []
    for dims, dt, lay, mcn in itertools.product(_SHAPES, _DTYPES, _LAYOUTS, _MCS):
        shape = _SHAPE_TYPES[shape_type](dims)
        mc = _MCS[mcn]
        args, kwargs = _styles(shape, dt, lay, device, mc)[style]
        with monkeypatch.context() as m:
            m.setattr(ttnn, "empty", lambda *a, **k: (_ for _ in ()).throw(AssertionError("delegated to ttnn.empty")))
            ours = _outcome(gen_empty, args, kwargs)
        if _spec_cell(style, shape, dt, lay) and not _spec_valid(dims, mc):
            if ours != ("err", ValueError):
                bad.append((dims, dt, lay, mcn, "spec cell: expected ValueError", ours))
            continue
        stock = _outcome(ttnn.empty, args, kwargs)
        if ours != stock:
            bad.append((dims, dt, lay, mcn, stock, ours))
    assert device.num_program_cache_entries() == n_programs, "a device program was launched"
    assert not bad, f"{len(bad)} mismatches, first: {bad[:3]}"


def test_reported_refusal_shape_object(device):
    """The probe of 9 Dec 2026: ttnn.Shape + all four keywords, and ttnn's own
    Shape([50]) form."""
    for dims in ([1, 2, 3, 50], [50]):
        kwargs = dict(
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ours = gen_empty(ttnn.Shape(dims), **kwargs)
        ref = ttnn.empty(ttnn.Shape(dims), **kwargs)
        assert ours.spec == ref.spec and tuple(ours.shape) == tuple(dims)
        assert ours.buffer_address() != ref.buffer_address()
        ttnn.deallocate(ours)
        ttnn.deallocate(ref)


def test_sharded_shape_object(device):
    """Sharded memory configs through the ttnn.Shape keyword path."""
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 3))})
    mcs = [
        ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [32, 512], ttnn.ShardOrientation.ROW_MAJOR),
        ),
        ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [32, 512], ttnn.ShardOrientation.ROW_MAJOR),
        ),
    ]
    for dims, mc in (([1, 1, 32, 20480], mcs[0]), ([32, 20480], mcs[0]), ([1, 40 * 32, 512], mcs[1])):
        kwargs = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
        assert _outcome(gen_empty, (ttnn.Shape(dims),), kwargs) == _outcome(ttnn.empty, (ttnn.Shape(dims),), kwargs)
