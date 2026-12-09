# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_cat:aten_cat``.

Every test calls the operation through the ``aten_cat_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (``aten_cat(tensors, dim, *, memory_config=None) -> ttnn.Tensor``, ``torch.cat`` bit for bit):
- Inputs: a list or tuple of TILE, interleaved device tensors of one dtype (bfloat16, float32, int32) and one buffer
  type, 1 to 64 of them with elements; inputs with no elements (a 1-D ``(0,)`` tensor, or one of the others' rank and
  sizes with 0 along ``dim``) are skipped, as torch skips them. ``dim`` is an int in ``[-rank, rank)``.
- Output: one new tensor (never an input's buffer, also for a single input), the inputs' dtype, TILE, interleaved, in
  ``memory_config`` (default DRAM); every element has its input element's bits, and its tile padding is zeros even
  when the inputs' padding holds NaN. Inputs are not modified. The source dispatches exactly one ``ttnn.generic_op``.
- Refusals: a malformed call raises ``ValueError`` (not a list, a non-tensor element, no input with elements, mixed
  dtypes (empty inputs included), dim out of range or not an int, mixed ranks, sizes that differ outside dim, a sharded
  input or output). A well-formed call outside SUPPORTED raises ``UnsupportedAxisValue`` (a non-TILE input, a dtype
  outside bfloat16 / float32 / int32, more than 64 inputs with elements, inputs in different buffer types).
  ``ExcludedCell`` is unreachable: EXCLUSIONS is empty. A refused call dispatches nothing and adds no cache entry.
- Program variants (from the op's documented regimes): whole tiles along dim (``tile_runs``, padding across dim zeroed
  when the output has some), rows (h) or columns (w) shifted within tiles when an input starts or ends mid-tile
  (``assemble``), a single input as a copy. Sizes along dim and the shift are runtime values: every decode step of a
  KV append ``(1, 8, r, 128) + (1, 8, 1, 128)`` along -2 shares one program. Dtype, regime and the layout of the
  output on the grid are program-defining.

Golden coverage cut: ``test_golden_cut.py`` (every SUPPORTED axis value, the smallest and largest golden INPUTS,
checked with the golden suite's own reference and exact check).
"""

from __future__ import annotations

import contextlib
import importlib
import os
import sys

import pytest
import ttnn
from loguru import logger

# --------------------------------------------------------------------------- route selection (written by the driver)

SOURCE_ENTRY = "ttnn.operations.aten_cat:aten_cat"
MODE_ENV = "TT_PRE_MIGRATION_MODE"
ENTRY_ENV = "TT_PRE_MIGRATION_ENTRY"


def _resolve(spec):
    module_name, sep, name = spec.partition(":")
    if not sep or not module_name or not name:
        raise pytest.UsageError(f"{ENTRY_ENV} must be module.path:callable, got {spec!r}")
    module = importlib.import_module(module_name)
    fn = getattr(module, name, None)
    if fn is None or not callable(fn):
        raise pytest.UsageError(f"{spec} does not resolve to a callable")
    return module, fn


def _selection():
    mode = os.environ.get(MODE_ENV, "source") or "source"
    entry = os.environ.get(ENTRY_ENV, "")
    if mode == "source":
        if entry and entry != SOURCE_ENTRY:
            raise pytest.UsageError(f"source mode runs {SOURCE_ENTRY} only, but {ENTRY_ENV}={entry!r}")
        return mode, SOURCE_ENTRY
    if mode == "native":
        if not entry:
            raise pytest.UsageError(f"native mode requires {ENTRY_ENV}=module.path:callable")
        if entry == SOURCE_ENTRY:
            raise pytest.UsageError(f"native mode needs the op's registered entry, not the source path {SOURCE_ENTRY}")
        return mode, entry
    raise pytest.UsageError(f"{MODE_ENV} must be 'source' or 'native', got {mode!r}")


def _generic_op_owners():
    """Every (owner, attribute) through which the tested call path can reach ``ttnn.generic_op``."""
    original = ttnn.generic_op
    owners = [(ttnn, "generic_op")]
    for name, module in list(sys.modules.items()):
        if module is None or module is ttnn:
            continue
        if name.startswith("ttnn.operations.aten_cat") or name.startswith("ttnn._ttnn.operations.generic"):
            if getattr(module, "generic_op", None) is original:
                owners.append((module, "generic_op"))
    return original, owners


@contextlib.contextmanager
def _patched_generic_op(replacement):
    original, owners = _generic_op_owners()
    patched = []
    try:
        for owner, attr in owners:
            try:
                setattr(owner, attr, replacement(original))
            except (AttributeError, TypeError):
                continue
            patched.append((owner, attr))
        yield
    finally:
        for owner, attr in reversed(patched):
            setattr(owner, attr, original)


class _Entry:
    """The single call point for the operation under test. ``last_dispatches`` is how many
    ``ttnn.generic_op`` calls the last source call made (0 on the native route)."""

    def __init__(self, mode, spec, module, fn):
        self.mode = mode
        self.spec = spec
        self.module = module
        self.fn = fn
        self.calls = 0
        self.generic_dispatches = 0
        self.last_dispatches = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.mode == "native":
            return self._call_native(*args, **kwargs)
        return self._call_source(*args, **kwargs)

    def _call_source(self, *args, **kwargs):
        seen = []

        def spy(original):
            def forward(*a, **k):
                seen.append(1)
                return original(*a, **k)

            return forward

        with _patched_generic_op(spy):
            try:
                return self.fn(*args, **kwargs)
            finally:
                self.last_dispatches = len(seen)
                self.generic_dispatches += len(seen)

    def _call_native(self, *args, **kwargs):
        def forbid(_original):
            def raise_(*_a, **_k):
                raise AssertionError("native aten_cat must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_cat_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_cat acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import math

import torch
from ttnn.operations._op_contract import UnsupportedAxisValue

TILE = 32
DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG
BF16, F32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.int32
TORCH_DTYPE = {BF16: torch.bfloat16, F32: torch.float32, I32: torch.int32}
# The inputs' tile padding holds a value no case's data holds, so padding copied into the output shows.
POISON = {BF16: float("nan"), F32: float("nan"), I32: -(2.0**30)}
# What the DRAM / L1 the output is about to take holds before a branch case: padding never written shows.
STALE = {BF16: float("-inf"), F32: float("-inf"), I32: 1515870720.0}


def _host_values(shape, dtype, k, seed):
    """Input `k` of a call, different for every input and every seed, so a misplaced or stale element shows.
    float32 holds coordinates (the element index and the input in the high bits, exact below 2^24)."""
    g = torch.Generator().manual_seed(1009 * seed + k)
    n = math.prod(shape)
    if dtype == I32:
        v = torch.randint(-(2**31), 2**31, (n,), generator=g, dtype=torch.int64).to(torch.int32)
    elif dtype == F32:
        idx = torch.arange(n, dtype=torch.int64) % (1 << 18)
        tag = (k + 13 * seed) % 63 + 1
        v = (idx + tag * (1 << 18)).to(torch.float32) * (-1.0 if k % 2 else 1.0) / 1024.0
    else:
        v = (torch.randn(n, generator=g) * (k + 1) + 0.25 * seed).to(torch.bfloat16)
    return v.reshape(shape)


def _upload(device, host, dtype, memory_config=DRAM, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(
        host,
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config,
        pad_value=POISON[dtype],
        preserve_nan_values=True,
    )


def _make_call(device, shapes, dtype, seed, memory_config=DRAM):
    """Host and device inputs of one call; shapes with no elements become empty device tensors."""
    host = [_host_values(tuple(s), dtype, k, seed) for k, s in enumerate(shapes)]
    return host, [_upload(device, h, dtype, memory_config) for h in host]


def _dirty(device, shape, dtype, memory_config):
    """Fill the memory the output is about to take with STALE: a buffer of its size, freed at once."""
    junk = ttnn.from_torch(
        torch.full(tuple(shape), STALE[dtype], dtype=TORCH_DTYPE[dtype]),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
        pad_value=STALE[dtype],
    )
    ttnn.deallocate(junk)


def _ceil_tile(n):
    return -(-n // TILE) * TILE


def _same_bits(got, want):
    if want.dtype == torch.bfloat16:
        return torch.equal(got.contiguous().view(torch.int16), want.contiguous().view(torch.int16))
    if want.dtype == torch.float32:
        return torch.equal(got.contiguous().view(torch.int32), want.contiguous().view(torch.int32))
    return torch.equal(got, want)


def _first_mismatch(got, want):
    diff = got != want
    idx = tuple(int(i) for i in torch.nonzero(diff)[0]) if bool(diff.any()) else None
    return f"{int(diff.sum())} of {diff.numel()} elements differ; first at {idx}: got {got[idx]!r}, want {want[idx]!r}"


def _padding(out, shape):
    """Every element of the output's padded readback outside its logical shape (a 1-D output is one row of 2-D)."""
    padded = out.cpu().to_torch_with_padded_shape()
    logical = [1] + list(shape) if len(shape) == 1 else list(shape)
    inside = torch.zeros(padded.shape, dtype=torch.bool)
    inside[tuple(slice(0, d) for d in logical)] = True
    return padded[~inside]


def _check_output(out, want, dtype, memory_config, tt_inputs):
    """The output's spec, placement and every element's bits against torch's cat; zeros in its tile padding; a buffer
    of its own (never an input's, also for one input)."""
    assert isinstance(out, ttnn.Tensor), f"one ttnn.Tensor expected, got {type(out).__name__}"
    assert list(out.shape) == list(want.shape), f"shape {list(out.shape)} != {list(want.shape)}"
    assert out.dtype == dtype, f"dtype {out.dtype} != {dtype}"
    assert out.layout == ttnn.TILE_LAYOUT, f"layout {out.layout}"
    assert ttnn.is_tensor_storage_on_device(out), "the output must stay on the device"
    config = out.memory_config()
    assert config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"memory layout {config.memory_layout}"
    assert config.buffer_type == (memory_config or DRAM).buffer_type, f"buffer type {config.buffer_type}"
    padded = list(out.padded_shape)
    assert padded[-1] == _ceil_tile(want.shape[-1]), f"padded shape {padded}"
    if want.dim() >= 2:
        assert padded[-2] == _ceil_tile(want.shape[-2]) and padded[:-2] == list(want.shape[:-2]), padded
    for k, t in enumerate(tt_inputs):
        if t.logical_volume():
            assert out.buffer_address() != t.buffer_address(), f"the output is input {k}'s buffer"
    got = ttnn.to_torch(out)
    assert got.dtype == want.dtype, f"readback dtype {got.dtype} != {want.dtype}"
    got = got.reshape(want.shape)
    assert _same_bits(got, want), _first_mismatch(got, want)
    pad = _padding(out, list(want.shape))
    bad = pad != 0  # NaN != 0 too; -0.0 counts as zero
    assert not bool(bad.any()), f"{int(bad.sum())} of {pad.numel()} padding elements not zero: {pad[bad][:4].tolist()}"


def _check_inputs_untouched(host, tt_inputs):
    for k, (h, t) in enumerate(zip(host, tt_inputs)):
        if h.numel():
            got = ttnn.to_torch(t).reshape(h.shape)
            assert _same_bits(got, h), f"input {k} changed: {_first_mismatch(got, h)}"


def _assert_one_dispatch(op):
    # The source plans in Python and dispatches exactly one ttnn.generic_op per call; the native route makes none.
    if op.mode == "source":
        assert op.last_dispatches == 1, f"{op.last_dispatches} generic_op dispatches"


def _fresh_program_cache(device):
    device.enable_program_cache()
    device.clear_program_cache()
    assert device.num_program_cache_entries() == 0


def _counted(device, op, *args, **kwargs):
    """The op's result and the program-cache entries the op call alone added (setup and readback are outside)."""
    before = device.num_program_cache_entries()
    out = op(*args, **kwargs)
    return out, device.num_program_cache_entries() - before


def _case(case_id, shapes, dim, dtype, *, out=None, inp=DRAM):
    return pytest.param([tuple(s) for s in shapes], dim, dtype, out, inp, id=case_id)


def _kwargs(out_mc):
    return {} if out_mc is None else {"memory_config": out_mc}


# ---- one representative case per program variant (op_requirements.md regimes), each against torch.cat ----
# p150b grid: up to 110 cores, the output pages split in contiguous ranges, 8-tile blocks per core.
BRANCHES = [
    # tile_runs (whole tiles along dim), no padding across dim
    _case("runs_outer_2_tiles", [(1, 1, 32, 32), (1, 1, 32, 32)], 1, BF16),  # 2 output tiles: most cores idle
    _case("runs_outer_dim_minus_rank", [(2, 1, 32, 32), (1, 1, 32, 32)], -4, BF16),  # dim = -rank, the lowest legal
    _case("runs_outer_batch_interleave", [(2, 3, 32, 64), (2, 5, 32, 64)], 1, F32),  # a batch before dim interleaves
    _case("runs_h_multi_block", [(1, 8, 1024, 128), (1, 8, 128, 128)], -2, BF16),  # 1152 tiles: >8 per core, partial
    _case("runs_w_two_page_runs", [(1, 16, 128, 64), (1, 16, 128, 64)], -1, BF16),  # rotary_q
    _case("runs_w_unequal_positive_dim", [(1, 2, 64, 128), (1, 2, 64, 64)], 3, I32),  # dim = rank - 1
    _case("runs_w_many_3", [(1, 32, 256), (1, 32, 128), (1, 32, 128)], -1, BF16),  # fused qkv, rank 3
    _case("runs_h_64_inputs", [(1, 1, 32, 32)] * 64, -2, BF16),  # the most inputs
    # tile_runs with the output's padding across dim zeroed (alignment non_aligned)
    _case("runs_w_partial_rows", [(1, 16, 15, 64), (1, 16, 15, 64)], -1, BF16),  # rotary_q_15
    _case("runs_w_one_row", [(1, 1, 64), (1, 1, 64)], -1, F32),  # rotary table at decode
    _case("runs_h_partial_cols", [(1, 2, 64, 80), (1, 2, 32, 80)], -2, I32),
    _case("runs_outer_partial_both", [(2, 15, 50), (1, 15, 50)], 0, BF16),
    # assemble along h: rows shifted within tiles
    _case("asm_h_one_tile", [(1, 1, 15, 32), (1, 1, 1, 32)], -2, BF16),  # one output tile: one core
    _case("asm_h_decode_even", [(1, 8, 46, 128), (1, 8, 1, 128)], -2, BF16),  # the new row at row 14 of a tile
    _case("asm_h_decode_odd", [(1, 8, 47, 128), (1, 8, 1, 128)], -2, BF16),  # ... at row 15 (not 64 B-congruent)
    _case("asm_h_multi_block", [(1, 8, 1000, 128), (1, 8, 100, 128)], -2, BF16),  # 1120 tiles, seam and end mid-tile
    _case("asm_h_partial_cols", [(1, 4, 46, 80), (1, 4, 1, 80)], -2, BF16),  # partial face rows across dim
    _case("asm_h_f32_seam_and_end", [(1, 8, 15, 128), (1, 8, 15, 128)], -2, F32),
    _case("asm_h_i32_five_seams", [(64, 113), (97, 113), (33, 113), (32, 113), (15, 113)], -2, I32),
    _case("asm_h_rows_along_dim0", [(1, 46), (1, 46), (1, 46)], 0, BF16),  # torch.stack of three vectors
    # assemble along w: column segments shifted within tiles
    _case("asm_w_16B_shift", [(1, 2, 128, 16), (1, 2, 128, 16)], -1, BF16),  # 32 B shift, the output aligned
    _case("asm_w_odd_shift", [(2, 32, 50), (2, 32, 30)], -1, BF16),  # seam at column 18 (36 B), end mid-tile
    _case("asm_w_three_straddle", [(1, 2, 15, 20), (1, 2, 15, 30), (1, 2, 15, 13)], -1, F32),
    _case("asm_w_size1_rank5", [(1, 4, 16, 32, 1), (1, 4, 16, 32, 1)], -1, BF16),  # torch.stack(dim=-1), 2 columns
    _case("asm_w_i32_one_row", [(1, 46), (1, 1)], -1, I32),  # generate()'s input_ids: a 56 B shift
    _case("asm_w_rank1", [(5,), (40,)], 0, I32),  # a 1-D input counts as one row
    # one input: a copy into a new buffer
    _case("one_aligned", [(1, 8, 128, 128)], -2, BF16),
    _case("one_partial", [(1, 8, 15, 128)], -2, F32),
    # memory configs: an explicit DRAM output, an L1 output, L1 inputs
    _case("dram_out_explicit", [(1, 2, 64, 64), (1, 2, 32, 64)], -2, BF16, out=DRAM),
    _case("l1_out_asm_h", [(1, 8, 46, 128), (1, 8, 1, 128)], -2, BF16, out=L1),
    _case("l1_out_asm_w_f32", [(1, 2, 128, 16), (1, 2, 128, 16)], -1, F32, out=L1),
    _case("l1_in_runs_w", [(1, 2, 64, 64), (1, 2, 64, 32)], -1, BF16, inp=L1),
    _case("l1_in_l1_out_asm_w", [(1, 2, 32, 48), (1, 2, 32, 16)], -1, I32, inp=L1, out=L1),
]


@pytest.mark.parametrize(("shapes", "dim", "dtype", "out_mc", "in_mc"), BRANCHES)
def test_branch(device, aten_cat_op, shapes, dim, dtype, out_mc, in_mc):
    host, tt = _make_call(device, shapes, dtype, seed=1, memory_config=in_mc)
    want = torch.cat(host, dim)
    _dirty(device, want.shape, dtype, out_mc or DRAM)
    out = aten_cat_op(tt, dim, **_kwargs(out_mc))
    _assert_one_dispatch(aten_cat_op)
    _check_output(out, want, dtype, out_mc, tt)
    _check_inputs_untouched(host, tt)


# ---- inputs with no elements, containers, one tensor passed several times ----


@pytest.mark.parametrize(
    ("shape", "dim", "dtype"),
    [
        pytest.param((1, 2, 46, 64), -2, BF16, id="asm_h_bf16"),
        pytest.param((1, 32, 64), -1, F32, id="runs_w_f32"),
    ],
)
def test_inputs_without_elements_are_skipped(device, aten_cat_op, shape, dim, dtype):
    # torch skips a 1-D (0,) tensor (HF's cat([torch.tensor([]), k], -2)) and tensors of the others' rank with no
    # elements along dim; the op drops them before planning, so they never change the result.
    d = dim % len(shape)
    hollow_shape = shape[:d] + (0,) + shape[d + 1 :]
    x_h, y_h = _host_values(shape, dtype, 0, 2), _host_values(shape, dtype, 1, 2)
    flat_h, hollow_h = _host_values((0,), dtype, 2, 2), _host_values(hollow_shape, dtype, 3, 2)
    x, y, flat, hollow = (_upload(device, h, dtype) for h in (x_h, y_h, flat_h, hollow_h))
    calls = {
        "flat first, one input": ([flat, x], [flat_h, x_h]),
        "hollow between": ([x, hollow, y], [x_h, hollow_h, y_h]),
        "every kind around": ([hollow, x, flat, y, hollow], [hollow_h, x_h, flat_h, y_h, hollow_h]),
        "a tuple": ((y, flat, x), [y_h, flat_h, x_h]),
    }
    for what, (tensors, hosts) in calls.items():
        out = aten_cat_op(tensors, dim)
        _assert_one_dispatch(aten_cat_op)
        _check_output(out, torch.cat(hosts, dim), dtype, None, list(tensors))


@pytest.mark.parametrize(
    ("shape", "dim", "dtype", "times"),
    [
        pytest.param((1, 32, 64), -1, F32, 2, id="rotary_table_f32_x2"),  # cat((freqs, freqs), -1)
        pytest.param((1, 2, 15, 64), -2, BF16, 3, id="asm_h_bf16_x3"),  # every seam mid-tile
        pytest.param((1, 1, 32, 32), 1, I32, 64, id="runs_outer_i32_x64"),  # the most inputs, one buffer
    ],
)
def test_one_tensor_passed_several_times(device, aten_cat_op, shape, dim, dtype, times):
    host = _host_values(shape, dtype, 0, 4)
    x = _upload(device, host, dtype)
    out = aten_cat_op([x] * times, dim)
    _assert_one_dispatch(aten_cat_op)
    _check_output(out, torch.cat([host] * times, dim), dtype, None, [x])
    _check_inputs_untouched([host], [x])


# ---- refusals: the contract (ValueError) and SUPPORTED (UnsupportedAxisValue); nothing dispatched or cached ----

REFUSALS = [
    ("not_a_list", ValueError, "list"),
    ("empty_list", ValueError, "elements"),
    ("torch_tensor_in_list", ValueError, "ttnn.Tensor"),
    ("no_input_has_elements", ValueError, "elements"),
    ("dtypes_differ", ValueError, "dtype"),
    ("empty_input_of_other_dtype", ValueError, "dtype"),  # torch.cat would promote; the op refuses
    ("dim_equal_to_rank", ValueError, "dim"),
    ("dim_below_minus_rank", ValueError, "dim"),
    ("dim_float", ValueError, "dim"),
    ("dim_bool", ValueError, "dim"),
    ("ranks_differ", ValueError, "rank"),
    ("sizes_differ_outside_dim", ValueError, "shape"),
    ("empty_input_sizes_differ_outside_dim", ValueError, "shape"),  # only a 1-D (0,) input is exempt
    ("sharded_input", ValueError, "sharded"),
    ("sharded_output", ValueError, "sharded"),
    ("row_major_inputs", UnsupportedAxisValue, "layout"),
    ("one_row_major_input", UnsupportedAxisValue, "layout"),
    ("bfloat8_b", UnsupportedAxisValue, "dtype"),
    ("65_inputs", UnsupportedAxisValue, "n_inputs"),  # 64 is the most (test_branch[runs_h_64_inputs])
    ("buffer_types_differ", UnsupportedAxisValue, "buffer type"),
]


def _refused_calls(device):
    """name -> a maker of (tensors, dim, kwargs) for each refused call; tensors are made only for the call tried."""

    def up(shape, dtype=BF16, k=0, memory_config=DRAM, layout=ttnn.TILE_LAYOUT):
        return _upload(device, _host_values(shape, dtype, k, 7), dtype, memory_config, layout)

    x = up((1, 2, 32, 64))
    height_sharded = ttnn.create_sharded_memory_config(
        (32, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
    )
    rm = ttnn.ROW_MAJOR_LAYOUT
    return {
        "not_a_list": lambda: (x, 0, {}),
        "empty_list": lambda: ([], 0, {}),
        "torch_tensor_in_list": lambda: ([x, torch.zeros((1, 2, 32, 64), dtype=torch.bfloat16)], 0, {}),
        "no_input_has_elements": lambda: ([up((0,)), up((1, 2, 0, 64))], -2, {}),
        "dtypes_differ": lambda: ([x, up((1, 2, 32, 64), F32, 1)], 0, {}),
        "empty_input_of_other_dtype": lambda: ([up((0,), F32), x, x], 0, {}),
        "dim_equal_to_rank": lambda: ([x, x], 4, {}),
        "dim_below_minus_rank": lambda: ([x, x], -5, {}),
        "dim_float": lambda: ([x, x], 1.0, {}),
        "dim_bool": lambda: ([x, x], True, {}),
        "ranks_differ": lambda: ([x, up((2, 32, 64), k=1)], 0, {}),
        "sizes_differ_outside_dim": lambda: ([x, up((1, 2, 32, 32), k=1)], -2, {}),
        "empty_input_sizes_differ_outside_dim": lambda: ([up((1, 2, 0, 32)), x], -2, {}),
        "sharded_input": lambda: (
            [up((1, 1, 64, 64), memory_config=height_sharded), up((1, 1, 64, 64), k=1, memory_config=height_sharded)],
            -2,
            {},
        ),
        "sharded_output": lambda: ([x, x], -2, {"memory_config": height_sharded}),
        "row_major_inputs": lambda: ([up((1, 2, 32, 64), layout=rm), up((1, 2, 32, 64), k=1, layout=rm)], -1, {}),
        "one_row_major_input": lambda: ([x, up((1, 2, 32, 64), k=1, layout=rm)], -1, {}),
        "bfloat8_b": lambda: (
            [ttnn.from_torch(torch.randn(1, 2, 32, 64), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)]
            * 2,
            -1,
            {},
        ),
        "65_inputs": lambda: ([x] * 65, -2, {}),
        "buffer_types_differ": lambda: ([x, up((1, 2, 32, 64), k=1, memory_config=L1)], -2, {}),
    }


@pytest.mark.parametrize(("name", "error", "keyword"), REFUSALS, ids=[r[0] for r in REFUSALS])
def test_refusal(device, aten_cat_op, expect_error, name, error, keyword):
    tensors, dim, kwargs = _refused_calls(device)[name]()
    before = device.num_program_cache_entries()
    with expect_error(error, keyword):
        aten_cat_op(tensors, dim, **kwargs)
    assert aten_cat_op.last_dispatches == 0, "a refused call must dispatch nothing"
    assert device.num_program_cache_entries() == before, "a refused call must add no program"


# ---- program cache: misses, proven hits on fresh buffers, program-defining changes ----

HIT_VARIANTS = [
    _case("runs_h_multi_block", [(1, 8, 1024, 128), (1, 8, 128, 128)], -2, BF16),
    _case("runs_outer_f32", [(2, 3, 32, 64), (2, 5, 32, 64)], 1, F32),
    _case("runs_w_partial_rows", [(1, 16, 15, 64), (1, 16, 15, 64)], -1, BF16),
    _case("asm_h_decode_even", [(1, 8, 46, 128), (1, 8, 1, 128)], -2, BF16),
    _case("asm_h_multi_block", [(1, 8, 1000, 128), (1, 8, 100, 128)], -2, BF16),
    _case("asm_h_partial_cols_l1_out", [(1, 4, 46, 80), (1, 4, 1, 80)], -2, BF16, out=L1),
    _case("asm_h_many_64", [(1, 8, 16, 128)] * 64, -2, BF16),  # paged KV: every odd input starts mid-tile
    _case("asm_w_16B_shift", [(1, 2, 128, 16), (1, 2, 128, 16)], -1, BF16),
    _case("asm_w_odd_shift_i32", [(2, 32, 50), (2, 32, 30)], -1, I32),
    _case("one_partial_f32", [(1, 8, 15, 128)], -2, F32),
    _case("l1_in_runs_w", [(1, 2, 64, 64), (1, 2, 64, 32)], -1, BF16, inp=L1),
]


@pytest.mark.parametrize(("shapes", "dim", "dtype", "out_mc", "in_mc"), HIT_VARIANTS)
def test_cache_hit_on_fresh_buffers(device, aten_cat_op, shapes, dim, dtype, out_mc, in_mc):
    # The same call three times on new data in new buffers (all kept alive): one program (a miss), then two hits that
    # must read the current inputs and write the current output, without touching an earlier output.
    _fresh_program_cache(device)
    calls = []
    for i in range(3):
        host, tt = _make_call(device, shapes, dtype, seed=10 + i, memory_config=in_mc)
        out, added = _counted(device, aten_cat_op, tt, dim, **_kwargs(out_mc))
        assert added == (1 if i == 0 else 0), f"call {i} added {added} program cache entries"
        _assert_one_dispatch(aten_cat_op)
        _check_output(out, torch.cat(host, dim), dtype, out_mc, tt)
        calls.append((host, tt, out))
    addresses = [t.buffer_address() for _, tt, _ in calls for t in tt] + [o.buffer_address() for *_, o in calls]
    assert len(set(addresses)) == len(addresses), "every call must run on buffers of its own"
    for host, tt, out in calls:
        _check_output(out, torch.cat(host, dim), dtype, out_mc, tt)


def test_decode_steps_share_one_program(device, aten_cat_op):
    # DynamicCache.update at decode: the cached length grows by one row per step. Sizes along dim and the new row's
    # shift are runtime values (op_requirements.md: one program per decode step), so only the first step compiles.
    # 46 and 47 cached rows take the two documented paths of the new row (a 64 B-congruent row, the next one not);
    # 63 + 1 makes the output end on a tile boundary. Every output stays 2 tile rows tall (64 output tiles).
    _fresh_program_cache(device)
    held = []
    for i, rows in enumerate((46, 47, 48, 55, 62, 63)):
        host, tt = _make_call(device, [(1, 8, rows, 128), (1, 8, 1, 128)], BF16, seed=20 + i)
        out, added = _counted(device, aten_cat_op, tt, -2)
        assert added == (1 if i == 0 else 0), f"{rows} cached rows added {added} program cache entries"
        _check_output(out, torch.cat(host, -2), BF16, None, tt)
        held.append((tt, out))


def test_decode_chain_reads_its_own_output(device, aten_cat_op):
    # Integration: each step's output is the next step's cache (its zero padding is what the next call reads).
    _fresh_program_cache(device)
    cache_h = _host_values((1, 8, 46, 128), BF16, 0, 30)
    cache = _upload(device, cache_h, BF16)
    for step in range(4):
        tok_h = _host_values((1, 8, 1, 128), BF16, 1, 31 + step)
        tok = _upload(device, tok_h, BF16)
        out, added = _counted(device, aten_cat_op, [cache, tok], -2)
        assert added == (1 if step == 0 else 0), f"step {step} added {added} program cache entries"
        cache_h = torch.cat([cache_h, tok_h], -2)
        _check_output(out, cache_h, BF16, None, [cache, tok])
        cache = out


def test_output_feeds_a_matmul_over_its_padding(device, aten_cat_op):
    # Integration: stock ops read the output's tile padding. A matmul over K = 80 multiplies the 16 padding columns
    # of every tile; NaN there (the inputs' padding holds NaN) would make every product NaN.
    host, tt = _make_call(device, [(1, 1, 46, 80), (1, 1, 1, 80)], BF16, seed=40)
    out = aten_cat_op(tt, -2)
    g = torch.Generator().manual_seed(41)
    w_h = torch.randn((80, 64), generator=g).to(torch.bfloat16)
    w = ttnn.from_torch(w_h, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(ttnn.matmul(out, w)).float().reshape(1, 1, 47, 64)
    want = torch.cat(host, -2).float() @ w_h.float()
    assert bool(torch.isfinite(got).all()), "the matmul read non-finite padding"
    pcc = torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1].item()
    assert pcc >= 0.99, f"pcc {pcc}"


def _seq_call(device, spec, seed):
    """(tensors, dim, kwargs, want, dtype, out_mc) of one call of a sequence spec, on fresh data."""
    shapes, dim, dtype, out_mc, same = spec
    if same:  # one tensor passed for every input
        h = _host_values(shapes[0], dtype, 0, seed)
        x = _upload(device, h, dtype)
        host, tt = [h] * len(shapes), [x] * len(shapes)
    else:
        host, tt = _make_call(device, shapes, dtype, seed)
    return tt, dim, _kwargs(out_mc), torch.cat(host, dim), dtype, out_mc


def _spec(shapes, dim, dtype=BF16, out_mc=None, same=False):
    return ([tuple(s) for s in shapes], dim, dtype, out_mc, same)


_DECODE = [(1, 8, 46, 128), (1, 8, 1, 128)]
_W2 = [(1, 2, 32, 64), (1, 2, 32, 64)]

# A -> B -> A -> B with fresh data every call: B's first call adds `b_added` programs, every later call none.
SEQUENCES = [
    # The element size sizes every page and copy: a program-defining field.
    pytest.param(_spec(_DECODE, -2), _spec(_DECODE, -2, F32), 1, id="dtype_bf16_f32"),
    # The same output (1, 2, 64, 64): seams on tile rows (tile_runs) or mid-tile (assemble), which the host selects
    # as separate program variants.
    pytest.param(_spec(_W2, -2), _spec([(1, 2, 46, 64), (1, 2, 18, 64)], -2), 1, id="regime_runs_assemble"),
    # memory_config absent -> L1 -> absent: where the output lives.
    pytest.param(_spec(_W2, -1), _spec(_W2, -1, out_mc=L1), 1, id="output_dram_l1"),
    # The same output tile grid (8 tiles) with and without padding across dim (rows 18..31 zeroed).
    pytest.param(_spec(_W2, -1), _spec([(1, 2, 18, 64), (1, 2, 18, 64)], -1), 1, id="padding_across_dim"),
    # Two or three inputs into the same output (1, 2, 32, 128).
    pytest.param(_spec(_W2, -1), _spec([(1, 2, 32, 64), (1, 2, 32, 32), (1, 2, 32, 32)], -1), 1, id="n_inputs_2_3"),
    # The same whole-tile output (1, 2, 64, 64) built along w or along h: tile_runs maps runs of whole tiles on the
    # host and passes them at run time, so the dim they run along is not program-defining (measured on the source).
    pytest.param(_spec([(1, 2, 64, 32), (1, 2, 64, 32)], -1), _spec(_W2, -2), 0, id="cat_dim_w_h"),
    # The same call with dim's other sign: one canonical dim, one program.
    pytest.param(_spec(_W2, -1), _spec(_W2, 3), 0, id="dim_sign"),
    # Inputs with no elements present -> absent: they are dropped before planning.
    pytest.param(
        _spec(_DECODE, -2), _spec([(0,), (1, 8, 46, 128), (1, 8, 0, 128), (1, 8, 1, 128)], -2), 0, id="empty_inputs"
    ),
    # Two buffers or one buffer passed twice: the per-input table holds an address per input either way.
    pytest.param(_spec(_W2, -1), _spec(_W2, -1, same=True), 0, id="separate_shared_inputs"),
]


@pytest.mark.parametrize(("spec_a", "spec_b", "b_added"), SEQUENCES)
def test_cache_sequence(device, aten_cat_op, spec_a, spec_b, b_added):
    _fresh_program_cache(device)
    held = []
    for i, (spec, expected) in enumerate(((spec_a, 1), (spec_b, b_added), (spec_a, 0), (spec_b, 0))):
        tt, dim, kwargs, want, dtype, out_mc = _seq_call(device, spec, seed=60 + i)
        out, added = _counted(device, aten_cat_op, tt, dim, **kwargs)
        assert added == expected, f"call {i} ({'AB'[i % 2]}) added {added} program cache entries, expected {expected}"
        _assert_one_dispatch(aten_cat_op)
        _check_output(out, want, dtype, out_mc, tt)
        held.append((tt, out))


def test_refusal_on_a_warm_cache(device, aten_cat_op, expect_error):
    # valid -> invalid -> valid: a warmed call still refuses (the contract, then SUPPORTED) before any program is
    # looked up, and the next valid call hits and reads its own inputs.
    _fresh_program_cache(device)
    host, tt = _make_call(device, _DECODE, BF16, seed=50)
    out, added = _counted(device, aten_cat_op, tt, -2)
    assert added == 1
    _check_output(out, torch.cat(host, -2), BF16, None, tt)
    mixed = [tt[0], _upload(device, _host_values((1, 8, 1, 128), F32, 1, 51), F32)]
    with expect_error(ValueError, "dtype"):
        aten_cat_op(mixed, -2)
    assert aten_cat_op.last_dispatches == 0
    row_major = [_upload(device, h, BF16, layout=ttnn.ROW_MAJOR_LAYOUT) for h in host]
    with expect_error(UnsupportedAxisValue, "layout"):
        aten_cat_op(row_major, -2)
    assert aten_cat_op.last_dispatches == 0
    assert device.num_program_cache_entries() == 1, "refused calls must add no program"
    host2, tt2 = _make_call(device, _DECODE, BF16, seed=52)
    out2, added = _counted(device, aten_cat_op, tt2, -2)
    assert added == 0
    _check_output(out2, torch.cat(host2, -2), BF16, None, tt2)
    _check_output(out, torch.cat(host, -2), BF16, None, tt)
