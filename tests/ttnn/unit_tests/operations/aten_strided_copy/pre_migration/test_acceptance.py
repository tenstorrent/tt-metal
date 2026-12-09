# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_strided_copy:aten_strided_copy``.

Every test calls the operation through the ``aten_strided_copy_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (``aten_strided_copy(src, size, stride, storage_offset=0, *, memory_config=None) -> ttnn.Tensor``):
    out[i_0, ..., i_{n-1}] = flat(src)[storage_offset + sum_k i_k * stride[k]], bit for bit: torch.as_strided over the
    flat storage, made contiguous. flat(src) runs over src's logical elements (its tile padding is not storage).
    - src: bfloat16 | float32 | int32, TILE layout with 32 x 32 tiles, interleaved (DRAM; L1 is not refused).
    - size / stride: any int sequence, 1..8 dims, every size >= 1, every stride >= 0, storage_offset >= 0, and the
      view must stay inside the storage (its last element < numel).
    - Output: one new device tensor, shape `size`, src's dtype, TILE, zeros in its tile padding, on src's device, in
      `memory_config` (interleaved; default DRAM). src is never written.
    - One device program per call (one ``ttnn.generic_op`` dispatch on the source route); a repeated call of the same
      view on fresh buffers hits the program cache.
    - Refusals: a malformed view (length mismatch, rank outside [1, 8], a size < 1, a negative stride or offset, an
      element past the storage) and a sharded src or output memory_config raise ValueError, checked before any support
      check; an unsupported dtype, a ROW_MAJOR src or a tile shape other than 32 x 32 raise NotImplementedError
      (``UnsupportedAxisValue``, the support refusal torch-tt falls back on). No program runs for a refused call.
    Every view kind (rows, slice, expand, transpose, general) at every alignment (tile_aligned, h_non_aligned,
    w_non_aligned) in every dtype is supported (SUPPORTED equals the golden TARGET; EXCLUSIONS is empty).

The planner-branch cases (test_view_matches_torch) reach each program variant through the public callable's inputs:
the whole-tile copy (one core, many cores, many blocks per core with a partial last block), the one-row views, the
head split / merge row shuffle, the other row gathers (windows, steps, a repeated row), the repeat walk, the transpose
stage over each pre-transpose regime, the element gathers (face-granular and odd shifts, with a repeat, rank 1) and the
general per-element gather, in DRAM and L1 output placement and from an L1 src. The golden coverage cut lives in
test_golden_cut.py.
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

SOURCE_ENTRY = "ttnn.operations.aten_strided_copy:aten_strided_copy"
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
        if name.startswith("ttnn.operations.aten_strided_copy") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_strided_copy must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_strided_copy_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_strided_copy acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import torch  # noqa: E402

from tests.ttnn.unit_tests.operations.aten_strided_copy.pre_migration.strided_copy_helpers import (  # noqa: E402
    DTYPE_IDS,
    VIEWS,
    assert_bits_equal,
    assert_view_output,
    make_storage,
    padded_host,
    reference,
    to_device,
    view_inputs,
)

BF16, F32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.int32
L1 = ttnn.L1_MEMORY_CONFIG


def _entries(device):
    return device.num_program_cache_entries()


def _assert_dispatches(op, n):
    # The source route runs one ttnn.generic_op per successful call and none for a refused one; the native route's
    # guard forbids any.
    if op.mode == "source":
        assert op.last_dispatches == n, f"expected {n} ttnn.generic_op dispatch(es), got {op.last_dispatches}"


def _call(op, device, src, size, stride, offset, memory_config=None):
    """One call of the op, measured: (output, program-cache entries it added). Setup and readback stay outside."""
    kwargs = {} if memory_config is None else {"memory_config": memory_config}
    before = _entries(device)
    out = op(src, size, stride, offset, **kwargs)
    return out, _entries(device) - before


def _same_buffer(a, b):
    return a.memory_config().buffer_type == b.memory_config().buffer_type and a.buffer_address() == b.buffer_address()


# --------------------------------------------------------------------------- planner branches


def _case(name, dtype, out_mc=None, src_mc=None):
    tag = "-l1_out" if out_mc is not None else ""
    tag += "-l1_src" if src_mc is not None else ""
    return pytest.param(name, dtype, out_mc, src_mc, id=f"{name}-{DTYPE_IDS[dtype]}{tag}")


# One representative per program variant the public inputs select (strided_copy_helpers.VIEWS names each view's tags).
PLANNER_CASES = [
    # whole-tile copy: one core; partial tiles in both dims; several cores; several blocks per core with a partial last
    # block (8192 tiles); rank 8 in 4-byte tiles; an offset slice
    _case("tiny_identity", BF16),
    _case("identity_unaligned", BF16),
    _case("llama_head_split", BF16),
    _case("llama_prefill_big", BF16),
    _case("rank8", I32),
    _case("rotary_half_hi", BF16),
    # one valid row per output tile (decode views, a row picked mid-tile, a rank-1 view ending at the storage's end)
    _case("llama_head_split_decode", BF16),
    _case("qwen3_head_split_decode", BF16),
    _case("last_token", BF16),
    _case("rotary_half_lo_decode", F32),
    _case("last_elem", BF16),
    # head split / merge row shuffle, incl. a partial last row block (40 tokens) and 4-byte rows
    _case("qwen3_head_split", BF16),
    _case("qwen3_head_split", F32),
    _case("qwen3_head_split_t40", BF16),
    _case("head_merge", BF16),
    # the other row gathers: a window starting mid-tile, a step over rows, a row repeated inside a tile
    _case("row_window", BF16),
    _case("row_step", I32),
    _case("bias_rows", BF16),
    # the repeat walk (stride-0 dims over whole tiles), incl. a narrowed expand
    _case("repeat_kv", BF16),
    _case("repeat_kv_gqa4", I32),
    _case("kv_window_repeat", BF16),
    # the transpose stage over each pre-transpose path: whole tiles, partial tiles, a window starting mid-tile, a repeat,
    # a head split, an element gather; bfloat16 / float32 / int32 formats
    _case("k_transpose", BF16),
    _case("k_transpose", I32),
    _case("k_transpose_46", F32),
    _case("k_transpose_window", BF16),
    _case("kt_repeat", BF16),
    _case("qk_t_head_split", BF16),
    _case("kt_cols_from_16", I32),
    _case("transpose_2d", F32),
    # element gathers: face-granular shifts, odd shifts, a rank-1 output, a repeat, a single element
    _case("cols_from_16", BF16),
    _case("head_split_dim80", BF16),
    _case("cols_from_3", BF16),
    _case("cols_from_3", F32),
    _case("flat_1d", F32),
    _case("cols16_repeat", BF16),
    _case("single_elem", I32),
    # the general per-element gather: a column step, a permute, an expanded last dim, every stride 0
    _case("step_cols", BF16),
    _case("nhwc_to_nchw", I32),
    _case("expand_last", BF16),
    _case("all_zero_strides", F32),
    # L1 interleaved output on each kind of path
    _case("llama_head_split", BF16, out_mc=L1),
    _case("qwen3_head_split", BF16, out_mc=L1),
    _case("repeat_kv", BF16, out_mc=L1),
    _case("k_transpose", F32, out_mc=L1),
    _case("cols_from_3", I32, out_mc=L1),
    _case("step_cols", BF16, out_mc=L1),
    # L1 interleaved src (not refused: only a sharded src is)
    _case("llama_head_split", BF16, src_mc=L1),
    _case("qwen3_head_split", BF16, src_mc=L1),
    _case("k_transpose", BF16, src_mc=L1),
]


@pytest.mark.parametrize("name,dtype,out_mc,src_mc", PLANNER_CASES)
def test_view_matches_torch(device, aten_strided_copy_op, name, dtype, out_mc, src_mc):
    """The view, bit for bit, on a first call (a program-cache miss: one program) and on a repeated call with a fresh
    src of other data (a hit), the first call's tensors kept alive; src is never written."""
    storage, src, size, stride, offset = view_inputs(name, dtype, device, seed=1, memory_config=src_mc)
    src_before = padded_host(src)

    out, added = _call(aten_strided_copy_op, device, src, size, stride, offset, out_mc)
    _assert_dispatches(aten_strided_copy_op, 1)
    assert added == 1, f"the first call must build exactly one program (it added {added} cache entries)"
    assert_view_output(out, reference(storage, size, stride, offset), dtype=dtype, device=device, memory_config=out_mc)
    assert not _same_buffer(out, src), "the output must be a new buffer, not src's"
    assert_bits_equal(padded_host(src), src_before, "src (padded readback) after the call")

    storage2, src2, *_ = view_inputs(name, dtype, device, seed=2, memory_config=src_mc)
    out2, added = _call(aten_strided_copy_op, device, src2, size, stride, offset, out_mc)
    _assert_dispatches(aten_strided_copy_op, 1)
    assert added == 0, f"a repeated view on fresh buffers must hit the program cache (it added {added} entries)"
    assert not _same_buffer(src2, src) and not _same_buffer(out2, out), "the repeated call must run on new buffers"
    assert_view_output(
        out2, reference(storage2, size, stride, offset), dtype=dtype, device=device, memory_config=out_mc
    )
    # the first output is still the first call's result
    assert_bits_equal(
        ttnn.to_torch(out), reference(storage, size, stride, offset), "first output after the second call"
    )


# --------------------------------------------------------------------------- program cache sequences


@pytest.mark.parametrize(
    "name,dtype",
    [
        pytest.param("llama_head_split", BF16, id="tile_copy"),
        pytest.param("qwen3_head_split", BF16, id="row_shuffle"),
        pytest.param("qwen3_head_split_decode", F32, id="one_row"),
        pytest.param("repeat_kv", I32, id="repeat"),
        pytest.param("k_transpose_window", BF16, id="transpose_window"),
        pytest.param("cols_from_3", BF16, id="element_segment"),
        pytest.param("nhwc_to_nchw", I32, id="general"),
    ],
)
def test_cache_fresh_buffers_reuse_one_program(device, aten_strided_copy_op, name, dtype):
    """A -> new A -> new A: the same view over three live srcs of different data. One program is built, then reused;
    every output follows its own src and lands in its own buffer."""
    live = []
    for i in range(3):
        storage, src, size, stride, offset = view_inputs(name, dtype, device, seed=10 + i)
        out, added = _call(aten_strided_copy_op, device, src, size, stride, offset)
        assert added == (1 if i == 0 else 0), f"call {i} added {added} cache entries"
        assert_view_output(out, reference(storage, size, stride, offset), dtype=dtype, device=device)
        live.append((src, out))
    assert len({s.buffer_address() for s, _ in live}) == 3, "the three srcs must be live, distinct buffers"
    assert len({o.buffer_address() for _, o in live}) == 3, "every call must write a buffer of its own"


def test_cache_program_switch_and_return(device, aten_strided_copy_op):
    """A -> B -> C -> A -> B -> C over three program variants (whole-tile copy, transpose stage, element gather): each
    is built once, and each comes back as a hit with the right result."""
    seq = ["llama_head_split", "k_transpose", "cols_from_3"] * 2
    for i, name in enumerate(seq):
        storage, src, size, stride, offset = view_inputs(name, BF16, device, seed=20 + i)
        out, added = _call(aten_strided_copy_op, device, src, size, stride, offset)
        assert added == (1 if i < 3 else 0), f"step {i} ({name}) added {added} cache entries"
        assert_view_output(out, reference(storage, size, stride, offset), dtype=BF16, device=device)


def test_cache_dtype_switch_and_return(device, aten_strided_copy_op):
    """bfloat16 -> float32 -> int32 -> back: a dtype may need its own program (tile size, data format), at most one each;
    returning to a dtype already seen is a hit."""
    seq = [BF16, F32, I32, BF16, F32, I32]
    for i, dtype in enumerate(seq):
        storage, src, size, stride, offset = view_inputs("rotary_half_hi", dtype, device, seed=30 + i)
        out, added = _call(aten_strided_copy_op, device, src, size, stride, offset)
        if i == 0:
            assert added == 1, f"the first call added {added} cache entries"
        elif i < 3:
            assert added in (0, 1), f"{dtype} added {added} cache entries"
        else:
            assert added == 0, f"returning to {dtype} added {added} cache entries"
        assert_view_output(out, reference(storage, size, stride, offset), dtype=dtype, device=device)


@pytest.mark.parametrize(
    "src_shape,size,stride,offsets",
    [
        # a window of whole rows of tiles at rows 0, 96, 32 (tile_aligned: the whole-tile copy from another base tile)
        pytest.param((1, 256, 128), [1, 64, 128], [32768, 128, 1], [0, 96 * 128, 32 * 128, 0], id="tile_copy_rows"),
        # columns 3.., 5.., 7.. of every row (odd element shifts: the element gather)
        pytest.param((1, 64, 128), [1, 64, 120], [8192, 128, 1], [3, 5, 7, 3], id="element_shift"),
        # one token picked from a 15-token prompt at rows 14, 3, 9 (a decode-loop pattern: the one-row path)
        pytest.param((1, 15, 1024), [1, 1024], [15360, 1], [14 * 1024, 3 * 1024, 9 * 1024, 14 * 1024], id="one_row"),
    ],
)
def test_cache_storage_offset_changes(device, aten_strided_copy_op, src_shape, size, stride, offsets):
    """storage_offset a -> b -> c -> a with the same size and stride: every output follows its offset; the offset may
    or may not be part of the program (at most one new entry per new offset), and returning to `a` is a hit."""
    storage = make_storage(src_shape, BF16, seed=40)
    src = to_device(storage, device, BF16)
    seen = set()
    for i, offset in enumerate(offsets):
        out, added = _call(aten_strided_copy_op, device, src, size, stride, offset)
        if i == 0:
            assert added == 1, f"the first call added {added} cache entries"
        elif offset in seen:
            assert added == 0, f"returning to storage_offset={offset} added {added} cache entries"
        else:
            assert added in (0, 1), f"storage_offset={offset} added {added} cache entries"
        seen.add(offset)
        assert_view_output(out, reference(storage, size, stride, offset), dtype=BF16, device=device)


def test_cache_memory_config_switch(device, aten_strided_copy_op):
    """default (DRAM) -> L1 -> explicit DRAM -> default -> L1: the output lands where asked each time; the L1 placement
    may need its own program (at most one), the explicit DRAM config is the default's program."""
    seq = [(None, {1}), (L1, {0, 1}), (ttnn.DRAM_MEMORY_CONFIG, {0}), (None, {0}), (L1, {0})]
    for i, (mc, allowed) in enumerate(seq):
        storage, src, size, stride, offset = view_inputs("qwen3_head_split", BF16, device, seed=50 + i)
        out, added = _call(aten_strided_copy_op, device, src, size, stride, offset, mc)
        assert added in allowed, f"step {i} (memory_config={mc}) added {added} cache entries"
        assert_view_output(out, reference(storage, size, stride, offset), dtype=BF16, device=device, memory_config=mc)


def test_cache_refusals_between_valid_calls(device, aten_strided_copy_op, expect_error):
    """valid -> invalid -> invalid -> valid: a warmed op still refuses (and builds and runs nothing for it), and the
    next valid call is a hit with the right result."""
    storage, src, size, stride, offset = view_inputs("qwen3_head_split", BF16, device, seed=60)
    out, added = _call(aten_strided_copy_op, device, src, size, stride, offset)
    assert added == 1
    assert_view_output(out, reference(storage, size, stride, offset), dtype=BF16, device=device)

    before = _entries(device)
    with expect_error(ValueError, "storage"):
        aten_strided_copy_op(src, size, stride, 1)  # a whole-storage permutation shifted by one: past the end
    _assert_dispatches(aten_strided_copy_op, 0)
    rm = ttnn.from_torch(storage, dtype=BF16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(NotImplementedError, "layout"):
        aten_strided_copy_op(rm, size, stride, offset)
    _assert_dispatches(aten_strided_copy_op, 0)
    assert _entries(device) == before, "a refused call must not build a program"

    storage2, src2, *_ = view_inputs("qwen3_head_split", BF16, device, seed=61)
    out2, added = _call(aten_strided_copy_op, device, src2, size, stride, offset)
    assert added == 0, f"the valid call after the refusals added {added} cache entries"
    assert_view_output(out2, reference(storage2, size, stride, offset), dtype=BF16, device=device)


# --------------------------------------------------------------------------- memory effects


def test_one_src_many_views(device, aten_strided_copy_op):
    """Several views of one live src, the same view twice: each call writes a new output (never src, never an earlier
    output), and src stays as it was."""
    src_shape = VIEWS["k_transpose"][0]
    storage = make_storage(src_shape, BF16, seed=70)
    src = to_device(storage, device, BF16)
    src_before = padded_host(src)
    outs = []
    for name in ("k_transpose", "repeat_kv", "kv_window_repeat", "k_transpose_window", "k_transpose"):
        shape, size, stride, offset = VIEWS[name]
        assert tuple(shape) == tuple(src_shape)
        out = aten_strided_copy_op(src, list(size), list(stride), offset)
        _assert_dispatches(aten_strided_copy_op, 1)
        assert_view_output(out, reference(storage, size, stride, offset), dtype=BF16, device=device)
        outs.append((name, size, stride, offset, out))
    assert len({o.buffer_address() for *_, o in outs}) == len(outs), "every call must write a buffer of its own"
    assert all(not _same_buffer(o, src) for *_, o in outs)
    for name, size, stride, offset, out in outs:  # no later call overwrote an earlier output
        assert_bits_equal(ttnn.to_torch(out), reference(storage, size, stride, offset), f"{name} output at the end")
    assert_bits_equal(padded_host(src), src_before, "src (padded readback) after every call")


# --------------------------------------------------------------------------- API


def test_defaults_and_keywords(device, aten_strided_copy_op):
    """storage_offset defaults to 0 and memory_config to DRAM interleaved; every argument can be given by keyword."""
    storage, src, size, stride, offset = view_inputs("llama_head_split", BF16, device, seed=80)
    assert offset == 0
    expected = reference(storage, size, stride, 0)
    out = aten_strided_copy_op(src, size, stride)
    assert_view_output(out, expected, dtype=BF16, device=device)
    out = aten_strided_copy_op(src, size, stride, memory_config=None)
    assert_view_output(out, expected, dtype=BF16, device=device)

    storage, src, size, stride, offset = view_inputs("rotary_half_hi", BF16, device, seed=81)
    assert offset == 64
    expected = reference(storage, size, stride, offset)
    out = aten_strided_copy_op(src, size, stride, offset)
    assert_view_output(out, expected, dtype=BF16, device=device)
    out = aten_strided_copy_op(src, size=size, stride=stride, storage_offset=offset)
    assert_view_output(out, expected, dtype=BF16, device=device)
    out = aten_strided_copy_op(src=src, size=size, stride=stride, storage_offset=offset, memory_config=L1)
    assert_view_output(out, expected, dtype=BF16, device=device, memory_config=L1)


def test_size_and_stride_sequence_types(device, aten_strided_copy_op):
    """size and stride are any int sequence: a list, a tuple, a torch.Size (what torch's view metadata hands over)."""
    storage, src, size, stride, offset = view_inputs("k_transpose_46", BF16, device, seed=90)
    expected = reference(storage, size, stride, offset)
    for sz, st in ((list(size), list(stride)), (tuple(size), tuple(stride)), (torch.Size(size), tuple(stride))):
        out = aten_strided_copy_op(src, sz, st, offset)
        assert_view_output(out, expected, dtype=BF16, device=device)


# --------------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    "size,stride,offset,message",
    [
        pytest.param([64, 128], [128], 0, "stride", id="len_mismatch"),
        pytest.param([], [], 0, "rank", id="rank_0"),
        pytest.param([1] * 7 + [64, 128], [8192] * 7 + [128, 1], 0, "rank", id="rank_9"),
        pytest.param([0, 128], [128, 1], 0, "size", id="zero_size"),
        pytest.param([64, 128], [128, -1], 127, "stride", id="negative_stride"),
        pytest.param([64, 128], [128, 1], -1, "storage_offset", id="negative_offset"),
        pytest.param([64, 128], [128, 1], 64, "storage", id="offset_past_storage"),
        pytest.param([64, 128], [129, 1], 0, "storage", id="stride_past_storage"),
    ],
)
def test_malformed_view_raises_value_error(device, aten_strided_copy_op, expect_error, size, stride, offset, message):
    """A malformed view is the caller's bug: ValueError (never the NotImplementedError torch-tt falls back on), with no
    program built or run. src holds 8192 elements."""
    _, src, *_ = view_inputs("row_window", BF16, device, seed=100)  # src (1, 64, 128)
    before = _entries(device)
    with expect_error(ValueError, message):
        aten_strided_copy_op(src, size, stride, offset)
    _assert_dispatches(aten_strided_copy_op, 0)
    assert _entries(device) == before


def test_views_just_inside_the_limits(device, aten_strided_copy_op):
    """The edges the refusals border on: rank 8, rank 1, a view ending at the last storage element, the largest legal
    offset with size 1 everywhere, every stride 0."""
    for name, dtype in (
        ("rank8", BF16),
        ("last_elem", F32),
        ("single_elem", BF16),
        ("all_zero_strides", I32),
    ):
        storage, src, size, stride, offset = view_inputs(name, dtype, device, seed=110)
        out = aten_strided_copy_op(src, size, stride, offset)
        assert_view_output(out, reference(storage, size, stride, offset), dtype=dtype, device=device)
    # a 1-element storage: the smallest one, read whole
    storage = make_storage((1, 1), BF16, seed=111)
    src = to_device(storage, device, BF16)
    out = aten_strided_copy_op(src, [1], [1], 0)
    assert_view_output(out, reference(storage, [1], [1], 0), dtype=BF16, device=device)


def _height_sharded_l1(shard_rows, cols, cores):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores - 1, 0))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [shard_rows, cols], ttnn.ShardOrientation.ROW_MAJOR),
    )


def _src_for(kind, device):
    """(src, memory_config kwarg) of a refusal case over a (1, 64, 128) storage."""
    x = make_storage((1, 64, 128), BF16, seed=120)
    finite = torch.randn(1, 64, 128)
    if kind == "sharded_src":
        return (
            ttnn.from_torch(
                x, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_height_sharded_l1(32, 128, 2)
            ),
            None,
        )
    if kind == "sharded_output":
        return to_device(x, device, BF16), _height_sharded_l1(32, 128, 2)
    if kind in ("row_major_src", "malformed_row_major_src"):
        return ttnn.from_torch(x, dtype=BF16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device), None
    if kind == "bfloat8_b_src":
        return ttnn.from_torch(finite, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device), None
    if kind == "uint32_src":
        ints = torch.randint(0, 1 << 20, (1, 64, 128), dtype=torch.int32)
        return ttnn.from_torch(ints, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device), None
    if kind == "tile_16x32_src":
        return ttnn.from_torch(x, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile((16, 32))), None
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind,error,message,stride",
    [
        pytest.param("sharded_src", ValueError, "sharded|interleaved", [128, 1], id="sharded_src"),
        pytest.param("sharded_output", ValueError, "sharded|interleaved", [128, 1], id="sharded_output"),
        pytest.param("row_major_src", NotImplementedError, "layout", [128, 1], id="row_major_src"),
        pytest.param("bfloat8_b_src", NotImplementedError, "dtype", [128, 1], id="bfloat8_b_src"),
        pytest.param("uint32_src", NotImplementedError, "dtype", [128, 1], id="uint32_src"),
        pytest.param("tile_16x32_src", NotImplementedError, "tile", [128, 1], id="tile_16x32_src"),
        # a malformed view is reported as such even on a src the op would not support: ValueError comes first
        pytest.param("malformed_row_major_src", ValueError, "stride", [128, -1], id="malformed_before_support"),
    ],
)
def test_src_and_placement_refusals(device, aten_strided_copy_op, expect_error, kind, error, message, stride):
    """Refused srcs and placements: a sharded src or output is a caller error (ValueError); an unsupported dtype,
    layout or tile shape is a support refusal (NotImplementedError). Nothing is built or run."""
    src, mc = _src_for(kind, device)
    offset = 127 if stride[-1] < 0 else 0
    kwargs = {} if mc is None else {"memory_config": mc}
    before = _entries(device)
    with expect_error(error, message):
        aten_strided_copy_op(src, [1, 64, 128][-len(stride) :], stride, offset, **kwargs)
    _assert_dispatches(aten_strided_copy_op, 0)
    assert _entries(device) == before


# --------------------------------------------------------------------------- integration


def test_output_feeds_a_matmul_over_its_padded_dim(device, aten_strided_copy_op):
    """K^T over 46 cache slots, [1, 8, 128, 46], as matmul's first operand: its inner dim ends mid-tile, so its tile
    padding meets the second operand's; anything but zeros there (src's NaN fill above all) poisons the product."""
    torch.manual_seed(0)
    k = torch.randn(1, 8, 64, 128).to(torch.bfloat16)
    v = torch.randn(1, 8, 46, 128).to(torch.bfloat16)
    _, size, stride, offset = VIEWS["k_transpose_46"]
    src = to_device(k, device, BF16)
    kt = aten_strided_copy_op(src, list(size), list(stride), offset)
    expected_kt = reference(k, size, stride, offset)
    assert_bits_equal(ttnn.to_torch(kt), expected_kt, "K^T")
    tt_v = ttnn.from_torch(v, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(ttnn.matmul(kt, tt_v)).float()
    want = expected_kt.float() @ v.float()
    assert list(got.shape) == [1, 8, 128, 128]
    assert bool(torch.isfinite(got).all()), "the product holds NaN / inf: the output's tile padding is not zero"
    pcc = torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1].item()
    assert pcc >= 0.995, f"PCC {pcc}"
