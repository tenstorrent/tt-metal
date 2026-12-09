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

Contract under test (the public callable and its support contract; nothing of its planner):
    aten_strided_copy(src, size, stride, storage_offset=0, *, memory_config=None) -> ttnn.Tensor
    out[i_0, ..., i_{n-1}] = flat(src)[storage_offset + sum_k i_k * stride[k]], bit for bit, i.e.
    torch.as_strided(flat(src), size, stride, storage_offset).contiguous(). flat(src) runs over src's logical elements
    (its tile padding is not storage). The output is a new tensor of shape ``size``, src's dtype, TILE layout,
    interleaved in ``memory_config`` (default DRAM), with zeros in its tile padding; src is never written. One
    ``ttnn.generic_op`` dispatch per source call, and a repeated call of the same view hits the program cache.
    Supported: bfloat16 / float32 / int32, TILE (32x32 tiles), interleaved src (DRAM or L1), every view kind
    (rows, expand, slice, transpose, general) at every alignment (tile_aligned, h_non_aligned, w_non_aligned).
    Refusals: a malformed view raises ValueError (len(size) != len(stride); rank outside [1, 8]; a size < 1; a
    negative stride or storage_offset; an element past the storage; a sharded src or output memory_config). An
    unsupported tensor raises NotImplementedError (the registry's UnsupportedAxisValue: a dtype or layout outside
    SUPPORTED, a tile shape other than 32x32). EXCLUSIONS is empty, so ExcludedCell is unreachable, as are the
    unbuilt-regime and transpose-format errors (validate refuses every input that would reach them).

Cases: test_view covers every planner branch the public entry reaches (tile copy, the light one-row path, the head
split / merge row shuffle, row gathers, the repeat copy, transposes over each data-movement regime and the transposed
window, face- and sub-face element gathers, general views) with the cache sequence A -> new A -> new A on each;
the cache tests cover regime, dtype, storage_offset and output-placement transitions and a refused call between two
valid ones; the refusal table covers every reachable raise. test_golden_cut.py holds the golden coverage cut.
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

from aten_strided_copy_pm_cases import (  # noqa: E402  (this directory, put on sys.path by conftest.py)
    BF16,
    DRAM,
    F32,
    I32,
    L1,
    VIEWS,
    assert_exact,
    make_storage,
    padded_snapshot,
    reference,
    to_src,
)


def _reset_cache(device):
    """A known start: the program cache enabled and empty."""
    device.enable_program_cache()
    device.clear_program_cache()
    assert device.num_program_cache_entries() == 0


def _call(op, device, *args, **kwargs):
    """One call of the operation and the program-cache entries it alone added (setup and readback stay outside)."""
    before = device.num_program_cache_entries()
    out = op(*args, **kwargs)
    return out, device.num_program_cache_entries() - before


def _assert_one_dispatch(op):
    # The source plans in Python and launches exactly one ttnn.generic_op per call (the op's contract: no op chain).
    assert op.mode == "native" or op.last_dispatches == 1, f"expected 1 generic_op dispatch, got {op.last_dispatches}"


def _run_view(op, device, view, dtype, *, seed=0, src_memory_config=DRAM, memory_config=None, storage_offset=None):
    """Build a fresh src for `view` (new buffer, new data), call the op, check it bit for bit. Returns
    (src, out, program-cache delta of the call)."""
    src_shape, size, stride, offset = VIEWS[view]
    offset = offset if storage_offset is None else storage_offset
    storage = make_storage(src_shape, dtype, seed)
    src = to_src(storage, dtype, device, src_memory_config)
    before = padded_snapshot(src)
    kwargs = {} if memory_config is None else {"memory_config": memory_config}
    out, delta = _call(op, device, src, list(size), list(stride), offset, **kwargs)
    _assert_one_dispatch(op)
    assert_exact(out, reference(storage, size, stride, offset), dtype, (memory_config or DRAM).buffer_type)
    assert torch.equal(padded_snapshot(src), before), "the op wrote its source tensor (values or tile padding)"
    if out.memory_config().buffer_type == src.memory_config().buffer_type:
        assert out.buffer_address() != src.buffer_address(), "the output must be a new allocation, not src"
    return src, out, delta


# One case per planner branch the public entry reaches (the branch comes from the view's kind and alignment, see
# aten_strided_copy_pm_cases.VIEWS), each dtype and both placements represented. Columns: view, dtype, src memory
# config, output memory_config (None: the default, DRAM).
VIEW_CASES = [
    # tile_copy: every output tile is one src tile
    pytest.param("single_tile", BF16, DRAM, None, id="tile_copy-one_tile-bf16"),
    pytest.param("llama_head_split", BF16, DRAM, None, id="tile_copy-head_split-bf16"),
    pytest.param("llama_head_split_2k", BF16, DRAM, None, id="tile_copy-multi_block_per_core-bf16"),
    pytest.param("identity_unaligned", F32, DRAM, None, id="tile_copy-partial_tiles-f32"),
    pytest.param("rank1_slice", BF16, DRAM, None, id="tile_copy-rank1_slice-bf16"),
    pytest.param("rank8_permute", I32, DRAM, None, id="tile_copy-rank8-i32"),
    pytest.param("size1_dim_odd_stride", BF16, DRAM, None, id="tile_copy-size1_dim_any_stride-bf16"),
    pytest.param("llama_head_split", BF16, DRAM, L1, id="tile_copy-l1_output-bf16"),
    pytest.param("llama_head_split", F32, L1, None, id="tile_copy-l1_src-f32"),
    # one valid row per output tile (decode head splits, last-token and single-row selects)
    pytest.param("llama_head_split_decode", F32, DRAM, None, id="row_light-tile_aligned_decode-f32"),
    pytest.param("qwen3_head_split_decode", BF16, DRAM, None, id="row_light-row_gather_decode-bf16"),
    pytest.param("last_token", BF16, DRAM, None, id="row_light-last_token-bf16"),
    pytest.param("repeat_kv_decode", BF16, DRAM, None, id="row_light-repeat_decode-bf16"),
    pytest.param("qwen3_head_split_decode", I32, DRAM, L1, id="row_light-l1_output-i32"),
    # head split / merge row gathers (the row shuffle), including a partial last 16-row block
    pytest.param("qwen3_head_split_t40", BF16, DRAM, None, id="row_shuffle-head_split_t40-bf16"),
    pytest.param("head_merge", I32, DRAM, None, id="row_shuffle-head_merge-i32"),
    # row_gather proper: windows, a row repeated inside a tile, overlapping windows crossing a src row end
    pytest.param("rows_window", BF16, DRAM, None, id="row_gather-window-bf16"),
    pytest.param("bias_rows", BF16, DRAM, None, id="row_gather-repeated_row-bf16"),
    pytest.param("overlapping_windows", F32, DRAM, None, id="row_gather-overlapping_windows-f32"),
    # tile_copy_repeat: a stride-0 dim over whole tiles
    pytest.param("repeat_kv_gqa4", BF16, DRAM, None, id="tile_copy_repeat-gqa4-bf16"),
    pytest.param("kv_window_repeat", F32, DRAM, None, id="tile_copy_repeat-narrowed-f32"),
    # transposes over each data-movement regime, and the transposed window
    pytest.param("k_transpose_46", BF16, DRAM, None, id="tile_transpose-partial_tiles-bf16"),
    pytest.param("repeat_kv_transpose", F32, DRAM, None, id="tile_transpose-over_repeat-f32"),
    pytest.param("head_split_kt", BF16, DRAM, None, id="tile_transpose-over_row_gather-bf16"),
    pytest.param("k_transpose_window", BF16, DRAM, None, id="transpose_window-bf16"),
    pytest.param("k_transpose_window", I32, DRAM, L1, id="transpose_window-l1_output-i32"),
    pytest.param("cols_from_16_transpose", BF16, DRAM, None, id="element_gather_tile-transpose-bf16"),
    # element gathers: runs that start mid-tile at a face (16-element) shift and at a sub-face shift
    pytest.param("head_split_dim80", BF16, DRAM, None, id="element_gather_tile-face_shift-bf16"),
    pytest.param("cols_from_5", F32, DRAM, None, id="element_gather_tile-sub_face_shift-f32"),
    pytest.param("last_element", I32, DRAM, None, id="element_gather_tile-last_storage_element-i32"),
    # general views: a step along the last dim, a column read as a row
    pytest.param("step_cols", F32, DRAM, None, id="element_gather_general-step-f32"),
    pytest.param("column_select", BF16, DRAM, None, id="element_gather_general-column-bf16"),
]


@pytest.mark.parametrize(("view", "dtype", "src_mc", "out_mc"), VIEW_CASES)
def test_view(aten_strided_copy_op, device, view, dtype, src_mc, out_mc):
    """A -> new A -> new A: the first call compiles the view's one program, the next two hit it on new src and output
    buffers with new data (earlier tensors kept alive, so every buffer address differs); every output is bit-exact."""
    _reset_cache(device)
    kept, deltas = [], []
    for seed in range(3):
        src, out, delta = _run_view(
            aten_strided_copy_op, device, view, dtype, seed=seed, src_memory_config=src_mc, memory_config=out_mc
        )
        kept.append((src, out))
        deltas.append(delta)
    # One program per view (a single device program per call); the shape, strides, dtype and placements are equal,
    # so the later calls reuse it, with only buffer addresses and data changed.
    assert deltas == [1, 0, 0], f"program-cache deltas {deltas}: expected a miss then two hits"
    assert len({s.buffer_address() for s, _ in kept}) == 3, "the three sources must be distinct live buffers"
    assert len({o.buffer_address() for _, o in kept}) == 3, "the three outputs must be distinct live buffers"


def test_cache_regime_switch_and_return(aten_strided_copy_op, device):
    """A -> B -> C -> A -> B over three planner branches: each new branch compiles its own program; returning to an
    earlier one reuses it (fresh buffers each call)."""
    _reset_cache(device)
    views = ["llama_head_split", "k_transpose", "qwen3_head_split_decode", "llama_head_split", "k_transpose"]
    deltas = []
    kept = []
    for seed, view in enumerate(views):
        src, out, delta = _run_view(aten_strided_copy_op, device, view, BF16, seed=seed)
        kept.append((src, out))
        deltas.append(delta)
    assert deltas == [1, 1, 1, 0, 0], f"program-cache deltas {deltas}"


def test_cache_dtype_switch(aten_strided_copy_op, device):
    """bfloat16 -> float32 -> int32 -> bfloat16 -> int32 on one view. bfloat16 -> float32 needs a new program (2-KiB vs
    4-KiB tile pages and another data format); float32 -> int32 has equal page sizes, so a port may share or split
    that program; every return to a compiled dtype is a hit."""
    _reset_cache(device)
    deltas = []
    kept = []
    for seed, dtype in enumerate([BF16, F32, I32, BF16, I32]):
        src, out, delta = _run_view(aten_strided_copy_op, device, "rotary_half_hi_small", dtype, seed=seed)
        kept.append((src, out))
        deltas.append(delta)
    assert deltas[0] == 1 and deltas[1] == 1, f"program-cache deltas {deltas}: bfloat16 and float32 each compile"
    assert deltas[2] in (0, 1), f"program-cache deltas {deltas}"
    assert deltas[3:] == [0, 0], f"program-cache deltas {deltas}: returns to a compiled dtype must hit"


# Same src shape, size and stride; only storage_offset differs (a per-call scalar). The source passes the offset as a
# runtime value: one program serves every offset of a view (measured on the source: a hit, delta 0, in all four
# branches, including the mid-tile row and window shifts). Decode moves these offsets every step (the last token, a
# growing cache window), so a recompile per offset is a regression. A hit must still follow its own offset: a stale
# offset shows as a wrong window in the bit-exact check.
OFFSET_PAIRS = [
    pytest.param("rotary_half_hi_small", "rotary_half_lo_small", id="tile_copy-64_to_0"),
    pytest.param("last_token", "token_3", id="row_light-row14_to_row3"),
    pytest.param("rows_window", "rows_window_16", id="row_gather-row8_to_row16"),
    pytest.param("k_transpose_window", "k_transpose_window_12", id="transpose_window-slot8_to_slot12"),
]


@pytest.mark.parametrize(("view_a", "view_b"), OFFSET_PAIRS)
def test_cache_storage_offset_change(aten_strided_copy_op, device, view_a, view_b):
    a, b = VIEWS[view_a], VIEWS[view_b]
    assert a[:3] == b[:3] and a[3] != b[3], "the pair must differ in storage_offset only"
    _reset_cache(device)
    deltas = []
    kept = []
    for seed, view in enumerate([view_a, view_b, view_a, view_b]):
        src, out, delta = _run_view(aten_strided_copy_op, device, view, BF16, seed=seed)
        kept.append((src, out))
        deltas.append(delta)
    assert deltas == [1, 0, 0, 0], f"program-cache deltas {deltas}: a new storage_offset must reuse the program"


def test_cache_output_memory_config(aten_strided_copy_op, device, record_property):
    """default (DRAM) -> L1 -> explicit DRAM -> L1 -> default: each output lands where asked, interleaved; the default
    and an explicit DRAM_MEMORY_CONFIG are the same placement (one program). The source compiles a second program for
    the L1 output (measured: delta 1: its program depends on the output buffer type); a port that serves both
    placements with one program is also correct, so the L1 call may hit or miss."""
    _reset_cache(device)
    deltas = []
    kept = []
    for seed, mc in enumerate([None, L1, DRAM, L1, None]):
        src, out, delta = _run_view(aten_strided_copy_op, device, "llama_head_split", BF16, seed=seed, memory_config=mc)
        kept.append((src, out))
        deltas.append(delta)
    record_property("l1_output_cache_delta", deltas[1])
    assert deltas[0] == 1 and deltas[1] in (0, 1), f"program-cache deltas {deltas}"
    assert deltas[2:] == [0, 0, 0], f"program-cache deltas {deltas}"


def test_cache_valid_invalid_valid(aten_strided_copy_op, device, expect_error):
    """invalid (cold) -> valid -> invalid (warm) -> valid: a refused call dispatches nothing and compiles nothing, even
    with the view's program cached; the next valid call still hits and is exact."""
    _reset_cache(device)
    src_shape, size, stride, _ = VIEWS["llama_head_split_decode"]
    src = to_src(make_storage(src_shape, BF16), BF16, device)

    def refused():
        before = device.num_program_cache_entries()
        with expect_error(ValueError, "(?i)storage"):  # offset 1: the last element is one past the storage
            aten_strided_copy_op(src, list(size), list(stride), 1)
        assert aten_strided_copy_op.mode == "native" or aten_strided_copy_op.last_dispatches == 0
        assert device.num_program_cache_entries() == before, "a refused call must not compile a program"

    refused()
    _, out_a, delta_a = _run_view(aten_strided_copy_op, device, "llama_head_split_decode", BF16, seed=1)
    refused()
    _, out_b, delta_b = _run_view(aten_strided_copy_op, device, "llama_head_split_decode", BF16, seed=2)
    assert (delta_a, delta_b) == (1, 0), f"program-cache deltas {(delta_a, delta_b)}"


def test_argument_forms(aten_strided_copy_op, device):
    """size / stride as list, tuple or torch.Size; storage_offset positional, keyword or omitted (default 0): the same
    view, the same result, the same program."""
    _reset_cache(device)
    src_shape, size, stride, offset = VIEWS["rotary_half_hi_small"]
    storage = make_storage(src_shape, BF16)
    src = to_src(storage, BF16, device)
    expected = reference(storage, size, stride, offset)
    forms = [
        ((src, list(size), list(stride), offset), {}),
        ((src, tuple(size), tuple(stride)), {"storage_offset": offset}),
        ((src, torch.Size(size), list(stride), offset), {"memory_config": None}),
    ]
    deltas = []
    for args, kwargs in forms:
        out, delta = _call(aten_strided_copy_op, device, *args, **kwargs)
        _assert_one_dispatch(aten_strided_copy_op)
        assert_exact(out, expected, BF16)
        deltas.append(delta)
    assert deltas == [1, 0, 0], f"program-cache deltas {deltas}"
    # storage_offset omitted: the default is 0, here the low half of the same rows
    src_shape, size, stride, offset = VIEWS["rotary_half_lo_small"]
    assert offset == 0
    out, _ = _call(aten_strided_copy_op, device, src, list(size), list(stride))
    assert_exact(out, reference(storage, size, stride), BF16)


def test_output_outlives_source(aten_strided_copy_op, device):
    """The output is storage of its own: freeing src leaves it intact."""
    src_shape, size, stride, offset = VIEWS["identity_unaligned"]
    storage = make_storage(src_shape, BF16)
    src = to_src(storage, BF16, device)
    out = aten_strided_copy_op(src, list(size), list(stride), offset)
    ttnn.deallocate(src)
    assert_exact(out, reference(storage, size, stride, offset), BF16)


def test_output_feeds_matmul(aten_strided_copy_op, device):
    """A consumer that reads tile padding: a matmul over K = 50 (not a tile multiple) of a clone of a storage whose
    padding is poisoned with NaN. NaN in the output's padding would reach every result (NaN * 0 = NaN)."""
    torch.manual_seed(0)
    storage = torch.randn((2, 46, 50), dtype=torch.float32).to(torch.bfloat16)
    weight = torch.randn((50, 32), dtype=torch.float32).to(torch.bfloat16)
    src = to_src(storage, BF16, device)
    out = aten_strided_copy_op(src, [2, 46, 50], [2300, 50, 1], 0)
    w = ttnn.from_torch(weight, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(ttnn.matmul(out, w)).float()
    expected = storage.float() @ weight.float()
    assert not torch.isnan(got).any(), "NaN reached the matmul: the output's tile padding is not zero"
    pcc = torch.corrcoef(torch.stack([got.flatten(), expected.flatten()]))[0, 1].item()
    rel_rms = ((got - expected).pow(2).mean().sqrt() / expected.pow(2).mean().sqrt()).item()
    assert pcc >= 0.995 and rel_rms <= 0.04, f"bfloat16 matmul of the copy: pcc {pcc:.5f}, relative rms {rel_rms:.4f}"


# --------------------------------------------------------------------------- refusals

_REFUSAL_SHAPE = (1, 64, 128)  # 8192 elements
_VALID_VIEW = ([64, 128], [128, 1], 0)


def _refusal_src(device, *, dtype=BF16, layout=ttnn.TILE_LAYOUT, tile=None, memory_config=DRAM):
    storage = torch.randn(_REFUSAL_SHAPE, dtype=torch.float32)
    kwargs = {} if tile is None else {"tile": tile}
    return ttnn.from_torch(storage, dtype=dtype, layout=layout, device=device, memory_config=memory_config, **kwargs)


def _height_sharded():
    return ttnn.create_sharded_memory_config(
        (32, 128),
        core_grid=ttnn.CoreGrid(y=1, x=2),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )


# id -> (exception, message regex, src builder kwargs, (size, stride, storage_offset), op kwargs)
# ValueError: a malformed view or placement (the caller's bug). NotImplementedError: a well-formed call the op does not
# support (the registry's UnsupportedAxisValue; torch-tt on ttnn falls back on it).
REFUSALS = [
    pytest.param(ValueError, "(?i)stride", {}, ([64, 128], [128], 0), {}, id="len_size_ne_len_stride"),
    pytest.param(ValueError, "(?i)rank", {}, ([], [], 0), {}, id="rank_0"),
    pytest.param(ValueError, "(?i)rank", {}, ([1] * 7 + [64, 128], [8192] * 7 + [128, 1], 0), {}, id="rank_9"),
    pytest.param(ValueError, "(?i)size", {}, ([0, 128], [128, 1], 0), {}, id="size_0"),
    pytest.param(ValueError, "(?i)stride", {}, ([64, 128], [128, -1], 127), {}, id="negative_stride"),
    pytest.param(ValueError, "(?i)offset", {}, ([64, 128], [128, 1], -1), {}, id="negative_storage_offset"),
    pytest.param(ValueError, "(?i)storage", {}, ([64, 128], [128, 1], 1), {}, id="one_past_the_storage"),
    pytest.param(ValueError, "(?i)shard", {"memory_config": "sharded"}, _VALID_VIEW, {}, id="sharded_src"),
    pytest.param(ValueError, "(?i)shard", {}, _VALID_VIEW, {"memory_config": "sharded"}, id="sharded_output"),
    pytest.param(NotImplementedError, "(?i)dtype", {"dtype": ttnn.bfloat8_b}, _VALID_VIEW, {}, id="dtype_bfloat8_b"),
    pytest.param(
        NotImplementedError, "(?i)layout", {"layout": ttnn.ROW_MAJOR_LAYOUT}, _VALID_VIEW, {}, id="layout_row_major"
    ),
    pytest.param(NotImplementedError, "(?i)tile", {"tile": (16, 32)}, _VALID_VIEW, {}, id="tile_16x32"),
]


@pytest.mark.parametrize(("error", "message", "src_kwargs", "view", "op_kwargs"), REFUSALS)
def test_refusal(aten_strided_copy_op, device, expect_error, error, message, src_kwargs, view, op_kwargs):
    """Every reachable refusal, each with everything else valid: the documented exception type, a message naming the
    offending field, no dispatch and no compiled program."""
    _reset_cache(device)
    src_kwargs = dict(src_kwargs)
    if src_kwargs.get("memory_config") == "sharded":
        src_kwargs["memory_config"] = _height_sharded()
    if "tile" in src_kwargs:
        src_kwargs["tile"] = ttnn.Tile(src_kwargs["tile"])
    op_kwargs = {k: (_height_sharded() if v == "sharded" else v) for k, v in op_kwargs.items()}
    src = _refusal_src(device, **src_kwargs)
    size, stride, offset = view
    with expect_error(error, message):
        aten_strided_copy_op(src, size, stride, offset, **op_kwargs)
    assert aten_strided_copy_op.mode == "native" or aten_strided_copy_op.last_dispatches == 0, "a refusal dispatched"
    assert device.num_program_cache_entries() == 0, "a refused call must not compile a program"
