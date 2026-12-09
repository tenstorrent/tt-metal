# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 2: gen_empty answers every ttnn.empty call itself.

Each case is one call form (positional args + keywords). It is run once
through stock ``ttnn.empty`` and once through ``gen_empty``, on the same device,
and the two outcomes must agree:
  * both return: same TensorSpec (shape, padded shape, dtype, layout, memory
    config), same storage type, same tensor topology, distinct buffers, and
    neither launches a device program;
  * both raise: the same exception kind (TypeError / RuntimeError / ...).

While gen_empty runs, ``ttnn.empty`` is replaced by a tripwire, so a delegation
to the native op fails the test.

Sources of the call forms:
  * ttnn_unit_test_refusals.md (the four refused forms, first sample of each);
  * every ``ttnn.empty(`` call in tests/ttnn/unit_tests (rewritten here with
    the same argument spelling);
  * a grid of the documented forms: every dtype x layout, ranks 0..8,
    zero-volume shapes, DRAM / L1, interleaved / height / width / block
    sharded, positional and keyword spellings, defaults, and the error forms.

Deliberate exception: the SPEC call form (shape + all four keywords) keeps the
spec's Validation ValueErrors (rank != 4, a zero dim, a placement other than
DRAM interleaved / L1 width-sharded) — pinned by test_gen_empty.py and the
golden suite. Those requests are checked against the spec in
test_spec_form_keeps_validation; the same requests spelled any other way are
in the grid and match ttnn.empty.
"""

import numpy as np
import pytest
import torch

import ttnn
from ttnn.operations.gen_empty import gen_empty

_BF, _F32 = ttnn.bfloat16, ttnn.float32
_TILE, _RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
_DRAM, _L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
_TML = ttnn.TensorMemoryLayout


class _Device:
    """Placeholder replaced by the device fixture at run time."""


DEV = _Device()


def _sharded(layout, end, shard, buffer_type=ttnn.BufferType.L1, orient=ttnn.ShardOrientation.ROW_MAJOR):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*end))})
    return ttnn.MemoryConfig(layout, buffer_type, ttnn.ShardSpec(grid, list(shard), orient))


def _case(*args, **kwargs):
    return (args, kwargs)


CASES = {
    # --- ttnn_unit_test_refusals.md (first sample of each refused form) ---
    "refusal_pos4": _case((1, 1, 32, 32), _BF, _TILE, DEV),
    "refusal_pos5": _case((1, 1, 32, 32), _BF, _TILE, DEV, _DRAM),
    "refusal_shape_obj_rm": _case(ttnn.Shape([1, 256]), device=DEV, dtype=_BF, layout=_RM),
    "refusal_device_only": _case((2, 1, 16, 32), device=DEV),
    # --- the ttnn.empty( calls of tests/ttnn/unit_tests ---
    "group_norm_device_only": _case((1, 1, 64, 320), device=DEV),
    "group_norm_kw": _case((1, 1, 32, 320), device=DEV, dtype=_BF, layout=_TILE),
    "dst_math_clear_f32": _case((4, 1, 32, 32), dtype=_F32, layout=_TILE, device=DEV),
    "squeeze_shape_obj": _case(ttnn.Shape([1, 1, 32, 64]), layout=_TILE, device=DEV, dtype=_BF),
    "creation_pos5": _case((2, 3, 64, 96), _BF, _TILE, DEV, _DRAM),
    "fusion_rank2": _case((32, 32), dtype=_BF, layout=_TILE, device=DEV),
    "sampling_list_pos4": _case([1, 1, 32, 32], _BF, _TILE, DEV),
    # --- shapes: ranks, zero volume, sequence types ---
    "rank0": _case((), device=DEV),
    "rank0_tile": _case((), device=DEV, layout=_TILE),
    "rank1": _case((64,), device=DEV),
    "rank1_tile": _case((64,), device=DEV, layout=_TILE),
    "rank2_odd": _case((3, 5), device=DEV),
    "rank3_tile": _case((1, 1, 5120), device=DEV, layout=_TILE),
    "rank5_tile": _case((1, 2, 3, 4, 5), device=DEV, layout=_TILE),
    "rank6_rm": _case((1, 1, 2, 3, 4, 8), device=DEV),
    "rank8_rm": _case((1, 1, 1, 1, 1, 2, 3, 4), device=DEV),
    "zero_dim_tile": _case((1, 0, 1, 64), device=DEV, layout=_TILE),
    "zero_rank1_rm": _case((0,), device=DEV),
    "zero_last_rm": _case((2, 0), device=DEV),
    "list_shape": _case([1, 2, 32, 64], device=DEV),
    "torch_size": _case(torch.Size([1, 1, 32, 32]), device=DEV, layout=_TILE),
    "numpy_ints": _case((np.int64(1), np.int32(2), 32, 64), device=DEV),
    "bool_dim": _case((1, True, 1, 64), device=DEV),
    # --- placements ---
    "l1_interleaved_tile": _case((1, 1, 1, 5120), _BF, _TILE, DEV, _L1),
    "l1_interleaved_rm_kw": _case((1, 1, 7, 33), device=DEV, memory_config=_L1),
    "l1_width_sharded_c3_pos": _case(
        (1, 1, 32, 20480), _BF, _TILE, DEV, _sharded(_TML.WIDTH_SHARDED, (9, 3), (32, 512))
    ),
    "l1_height_sharded": _case(
        (1, 1, 256, 64), layout=_TILE, device=DEV, memory_config=_sharded(_TML.HEIGHT_SHARDED, (7, 0), (32, 64))
    ),
    "l1_height_sharded_rm": _case(
        (1, 1, 16, 64), device=DEV, memory_config=_sharded(_TML.HEIGHT_SHARDED, (7, 0), (2, 64))
    ),
    "l1_block_sharded": _case(
        (1, 1, 64, 64), layout=_TILE, device=DEV, memory_config=_sharded(_TML.BLOCK_SHARDED, (1, 1), (32, 32))
    ),
    "l1_block_sharded_col": _case(
        (1, 1, 64, 128),
        layout=_TILE,
        device=DEV,
        memory_config=_sharded(_TML.BLOCK_SHARDED, (1, 3), (32, 32), orient=ttnn.ShardOrientation.COL_MAJOR),
    ),
    "dram_width_sharded": _case(
        (1, 1, 32, 256),
        layout=_TILE,
        device=DEV,
        memory_config=_sharded(_TML.WIDTH_SHARDED, (7, 0), (32, 32), buffer_type=ttnn.BufferType.DRAM),
    ),
    # --- error forms: ttnn.empty raises, so must gen_empty (same kind) ---
    "err_bfp8_rm": _case((1, 1, 32, 32), device=DEV, dtype=ttnn.bfloat8_b),
    "err_bfp4_rm": _case((1, 1, 32, 32), ttnn.bfloat4_b, _RM, DEV),
    "err_ws_not_covering": _case((1, 1, 32, 20480), _BF, _TILE, DEV, _sharded(_TML.WIDTH_SHARDED, (9, 3), (32, 256))),
    "err_ws_bad_height": _case((1, 1, 32, 20480), _BF, _TILE, DEV, _sharded(_TML.WIDTH_SHARDED, (9, 3), (64, 512))),
    "err_sharded_no_spec": _case(
        (1, 1, 32, 64), device=DEV, memory_config=ttnn.MemoryConfig(_TML.WIDTH_SHARDED, ttnn.BufferType.L1)
    ),
    "err_neg_dim": _case((1, -1, 1, 64), device=DEV),
    "err_float_dim": _case((1, 1.0, 1, 64), device=DEV),
    "err_shape_int": _case(5, device=DEV),
    "err_shape_str": _case("12", device=DEV),
    "err_no_device": _case((1, 1, 32, 32)),
    "err_device_none": _case((1, 1, 32, 32), device=None),
    "err_dtype_none": _case((1, 1, 32, 32), device=DEV, dtype=None),
    "err_layout_none": _case((1, 1, 32, 32), device=DEV, layout=None),
    "err_mc_none": _case((1, 1, 32, 32), device=DEV, memory_config=None),
    "err_out_kw": _case((1, 1, 32, 32), device=DEV, out=None),
    "err_output_tensor_kw": _case((1, 1, 32, 32), device=DEV, output_tensor=None),
    "err_too_many_pos": _case((1, 1, 32, 32), _BF, _TILE, DEV, _DRAM, None),
    "err_dup_dtype": _case((1, 1, 32, 32), _BF, device=DEV, dtype=_BF),
}

# every dtype x layout, positional and keyword spellings
_DTYPES = [_BF, _F32, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint8, ttnn.uint16, ttnn.uint32, ttnn.int8, ttnn.int32]
for _dt in _DTYPES:
    for _lay in (_TILE, _RM):
        _tag = f"{_dt.name.lower()}_{'tile' if _lay == _TILE else 'rm'}"
        CASES[f"grid_{_tag}_kw"] = _case((2, 3, 40, 70), dtype=_dt, layout=_lay, device=DEV)
        CASES[f"grid_{_tag}_pos_l1"] = _case((1, 64, 96), _dt, _lay, DEV, _L1)
        # the spec spelling (all four keywords) on a well-formed request
        CASES[f"grid_{_tag}_spec_form"] = _case((1, 1, 32, 64), dtype=_dt, layout=_lay, device=DEV, memory_config=_DRAM)


def _resolve(value, device):
    return device if value is DEV else value


def _outcome(fn, args, kwargs, device):
    args = tuple(_resolve(a, device) for a in args)
    kwargs = {k: _resolve(v, device) for k, v in kwargs.items()}
    try:
        return "ok", fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        return "err", exc


def _err_kind(exc):
    for kind in (TypeError, ValueError, RuntimeError):
        if isinstance(exc, kind):
            return kind
    return type(exc)


def _topology(t):
    get = getattr(t, "tensor_topology", None)
    return repr(get()) if get is not None else None


@pytest.mark.parametrize("name", list(CASES))
def test_gen_empty_matches_ttnn_empty(device, name, monkeypatch):
    args, kwargs = CASES[name]
    n_programs = device.num_program_cache_entries()

    stock = _outcome(ttnn.empty, args, kwargs, device)

    def tripwire(*_a, **_k):
        raise AssertionError("gen_empty delegated to ttnn.empty")

    with monkeypatch.context() as m:
        m.setattr(ttnn, "empty", tripwire)
        ours = _outcome(gen_empty, args, kwargs, device)

    try:
        assert ours[0] == stock[0], f"{name}: ttnn.empty -> {stock}, gen_empty -> {ours}"
        if stock[0] == "err":
            assert _err_kind(ours[1]) is _err_kind(stock[1]), f"{name}: {stock[1]!r} vs {ours[1]!r}"
            return
        a, b = stock[1], ours[1]
        assert isinstance(b, ttnn.Tensor)
        assert b.spec == a.spec, f"{name}: spec {b.spec} != {a.spec}"
        assert tuple(b.shape) == tuple(a.shape)
        assert tuple(b.padded_shape) == tuple(a.padded_shape)
        assert b.dtype == a.dtype and b.layout == a.layout
        assert b.memory_config() == a.memory_config()
        assert b.storage_type() == a.storage_type() == ttnn.StorageType.DEVICE
        assert _topology(b) == _topology(a)
        if all(int(d) > 0 for d in a.padded_shape):
            assert b.buffer_address() != a.buffer_address(), "storage shared with the stock result"
        assert device.num_program_cache_entries() == n_programs, "a device program was launched"
    finally:
        for kind, value in (stock, ours):
            if kind == "ok":
                ttnn.deallocate(value)


SPEC_FORM_VALIDATION = {
    "rank3": dict(shape=(1, 1, 5120), memory_config=_DRAM),
    "zero_dim": dict(shape=(1, 0, 1, 5120), memory_config=_DRAM),
    "l1_interleaved": dict(shape=(1, 1, 1, 5120), memory_config=_L1),
}


@pytest.mark.parametrize("kind", list(SPEC_FORM_VALIDATION))
def test_spec_form_keeps_validation(device, kind, expect_error):
    """The spec spelling keeps the spec's ValueError; the ttnn.empty spellings
    of the same request (positional) are answered like ttnn.empty."""
    req = SPEC_FORM_VALIDATION[kind]
    with expect_error(ValueError, ""):
        gen_empty(req["shape"], dtype=_BF, layout=_TILE, device=device, memory_config=req["memory_config"])
    out = gen_empty(req["shape"], _BF, _TILE, device, req["memory_config"])
    ref = ttnn.empty(req["shape"], _BF, _TILE, device, req["memory_config"])
    assert out.spec == ref.spec
    ttnn.deallocate(out)
    ttnn.deallocate(ref)
