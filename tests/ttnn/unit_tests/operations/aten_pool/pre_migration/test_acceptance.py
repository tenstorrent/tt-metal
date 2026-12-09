# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_pool:aten_pool``.

Every test calls the operation through the ``aten_pool_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (the public callable and its support contract only; no planner or descriptor module is read):

    aten_pool(x, *, mode, kernel_size=None, stride=None, padding=None, dilation=None, ceil_mode=False,
              count_include_pad=True, divisor_override=None, output_size=None, return_indices=False,
              memory_config=None)

- PyTorch's pooling over x's last nd dims (nd = 2 or 3), x batched (N, C, *spatial) or unbatched (C, *spatial):
  mode "max" / "avg" (kernel_size, stride None or [] = kernel, padding in [0, k // 2], dilation (max only),
  ceil_mode, count_include_pad and divisor_override (avg only, non-zero, negative allowed)), "adaptive_avg" /
  "adaptive_max" (output_size only). x: TILE, bfloat16 / float32 (every mode) or int32 (max only), DRAM or L1
  interleaved; tile padding of any value never reaches a result.
- Returns the values (x's dtype, TILE, torch's output shape, memory_config or DRAM interleaved), or
  (values, indices) with return_indices (max modes only): int32 flat indices into each input plane / volume,
  torch's first maximum in row-major window order. Fresh output buffers; x is not modified; every output's tile
  padding is zero. One device program per call (the source dispatches ttnn.generic_op once).
- Accuracy (the op's agreed convention, its golden suite's): max values and indices exact; averages float32 math
  rounded once (pool_reference.py's per-output bound), PCC >= 0.9999.
- Refusals: ValueError for every contract check (a type mismatch caught by a C++ binding may surface as
  TypeError: accepted only for non-bool flags, non-int sequences / scalars and a non-str mode; a torch tensor as x
  stays ValueError, as the golden regression test demands). NotImplementedError (the support refusal) for an
  axis value outside SUPPORTED (a ROW_MAJOR x) and for a geometry whose one output tile's input footprint does
  not fit L1.
- Program cache: one entry per program; a call of the same spec on fresh buffers and data hits (0 new entries);
  a new kernel variant (mode, dtype, return_indices) or geometry adds exactly 1; an equivalent spelling of the
  same call (stride None / [] / kernel, default padding / dilation, memory_config None / DRAM) hits; returning to
  an earlier configuration hits; a changed divisor_override / count_include_pad / batch / buffer type adds 0 or
  1 (the source compiles them in; a port may pass them at run time); a refused call adds nothing.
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

SOURCE_ENTRY = "ttnn.operations.aten_pool:aten_pool"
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
        if name.startswith("ttnn.operations.aten_pool") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_pool must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_pool_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_pool acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import torch

from tests.ttnn.unit_tests.operations.aten_pool.pre_migration.pool_reference import (
    Case,
    check_result,
    check_untouched,
    make_x,
    reference,
    to_device,
)

BF16, F32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.int32
L1 = ttnn.L1_MEMORY_CONFIG


def K(mode, **kwargs):
    return {"mode": mode, **kwargs}


def _k3s2p1(mode="max", **kwargs):
    return K(mode, kernel_size=[3, 3], stride=[2, 2], padding=[1, 1], **kwargs)


# One case per program variant (MAX_BF16[_IDX], MAX_F32[_IDX], MAX_I32[_IDX], AVG_BF16, AVG_F32), regime
# (separable_gather; depth_fold for 3-D; ragged_restride for adaptive bins of unequal size; global_window for an
# average over a whole plane of at most 16 x 16), window edge (inside, padded, ceil_mode overhang, dilated, ragged)
# and work split (whole planes; band / chunk cuts of planes that do not fit L1 or would leave most cores idle; halo
# cuts of padded windows; several blocks per core), each through the public call's inputs only.
BRANCH_CASES = [
    # --- max, bfloat16, 2-D (separable_gather)
    # one plane, one output tile: a single block on a single core
    Case("max_bf16_one_tile", (1, 1, 64, 64), BF16, K("max", kernel_size=[2, 2])),
    # tile-aligned planes, windows that tile the plane (k = s): free cuts down to one output tile per block
    Case("max_bf16_aligned_planes", (1, 8, 128, 128), BF16, K("max", kernel_size=[2, 2])),
    # unbatched (C, H, W) x, a rectangular window given as a tuple
    Case("max_bf16_unbatched_rect", (32, 64, 128), BF16, K("max", kernel_size=(2, 4))),
    # the window is the whole plane: a 1 x 1 output (the smallest output a window allows)
    Case("max_bf16_whole_plane", (1, 4, 8, 8), BF16, K("max", kernel_size=[8, 8])),
    # overlapping windows across tile boundaries of non-aligned planes, with indices
    Case(
        "max_bf16_overlap_idx", (1, 16, 47, 47), BF16, K("max", kernel_size=[3, 3], stride=[2, 2], return_indices=True)
    ),
    # tied maxima in nearly every window: torch's first maximum in row-major window order
    Case(
        "max_bf16_ties_idx", (1, 4, 64, 64), BF16, K("max", kernel_size=[4, 4], return_indices=True), values="small_int"
    ),
    # padded taps on x's tile padding and the ceil_mode overhang
    Case("max_bf16_padded_ceil_idx", (1, 8, 30, 30), BF16, _k3s2p1(ceil_mode=True, return_indices=True)),
    # padding at its limit k // 2 with an even kernel
    Case("max_bf16_pad_half_k4", (1, 4, 20, 20), BF16, K("max", kernel_size=[4, 4], stride=[3, 3], padding=[2, 2])),
    # --- max, float32 / int32 (32-bit datapath)
    # dilated windows with padding, distinct values (an index error cannot hide behind a tie)
    Case(
        "max_f32_dilated_idx",
        (2, 3, 20, 20),
        F32,
        K("max", kernel_size=[3, 3], stride=[1, 1], padding=[1, 1], dilation=[2, 2], return_indices=True),
        values="distinct",
    ),
    Case("max_f32_padded", (1, 4, 40, 40), F32, _k3s2p1()),
    # int32 labels with values past 2^24 (a max through float32 would merge them)
    Case("max_i32_labels", (2, 4, 50, 50), I32, K("max", kernel_size=[2, 2]), values="labels"),
    Case("max_i32_padded_idx", (2, 4, 40, 40), I32, _k3s2p1(return_indices=True)),
    # --- 3-D (depth_fold)
    Case("max_bf16_3d_idx", (1, 4, 4, 32, 32), BF16, K("max", kernel_size=[2, 2, 2], return_indices=True)),
    # unbatched (C, D, H, W) x, padded windows
    Case(
        "max_f32_3d_unbatched_padded",
        (4, 6, 16, 16),
        F32,
        K("max", kernel_size=[3, 3, 3], stride=[2, 2, 2], padding=[1, 1, 1]),
    ),
    # --- avg (AVG_BF16 / AVG_F32)
    Case("avg_bf16_padded", (1, 8, 35, 35), BF16, K("avg", kernel_size=[3, 3], stride=[1, 1], padding=[1, 1])),
    # count_include_pad False with ceil_mode: the last row / column of windows hold one element
    Case(
        "avg_bf16_ceil_real_elements",
        (2, 4, 15, 15),
        BF16,
        K("avg", kernel_size=[2, 2], stride=[2, 2], ceil_mode=True, count_include_pad=False),
    ),
    Case("avg_bf16_divisor_negative", (1, 4, 20, 20), BF16, _k3s2p1("avg", divisor_override=-3)),
    Case(
        "avg_f32_3d_padded",
        (1, 4, 6, 20, 20),
        F32,
        K("avg", kernel_size=[3, 3, 3], stride=[2, 2, 2], padding=[1, 1, 1]),
    ),
    # a window over the whole <= 16 x 16 plane through mode avg (global_window)
    Case("avg_bf16_whole_plane", (1, 16, 12, 12), BF16, K("avg", kernel_size=[12, 12])),
    # --- adaptive
    # the global average pool (global_window): ResNet's 7 x 7, the 16 x 16 limit, and 17 x 17 just past it
    Case("adaptive_avg_bf16_global_7", (1, 64, 7, 7), BF16, K("adaptive_avg", output_size=[1, 1])),
    Case("adaptive_avg_f32_global_16", (2, 32, 16, 16), F32, K("adaptive_avg", output_size=[1, 1])),
    Case("adaptive_avg_bf16_global_17", (1, 8, 17, 17), BF16, K("adaptive_avg", output_size=[1, 1])),
    # bins of unequal size on both axes (ragged_restride)
    Case("adaptive_avg_bf16_ragged", (2, 6, 10, 9), BF16, K("adaptive_avg", output_size=[4, 5])),
    Case(
        "adaptive_max_f32_ragged_idx",
        (2, 3, 7, 11),
        F32,
        K("adaptive_max", output_size=[4, 5], return_indices=True),
        values="distinct",
    ),
    # bins that are clipped uniform windows (13 -> 4: k 4, s 3)
    Case("adaptive_max_bf16_uniform_bins", (1, 32, 13, 13), BF16, K("adaptive_max", output_size=[4, 4])),
    # output sizes that divide the input's (k = s = n / o)
    Case("adaptive_avg_bf16_divisible", (1, 8, 64, 64), BF16, K("adaptive_avg", output_size=[16, 16])),
    Case(
        "adaptive_max_bf16_3d_ragged_idx",
        (1, 4, 5, 7, 9),
        BF16,
        K("adaptive_max", output_size=[2, 3, 4], return_indices=True),
    ),
    Case("adaptive_avg_f32_3d", (1, 4, 4, 8, 8), F32, K("adaptive_avg", output_size=[2, 2, 2])),
    # --- work split
    # one plane too big for one block: cut into bands (and chunks) over the grid, several blocks per core
    Case("max_bf16_bands_1024", (1, 1, 1024, 1024), BF16, K("max", kernel_size=[2, 2])),
    # one wide plane: cut into column chunks
    Case("max_bf16_chunks_64x8192", (1, 1, 64, 8192), BF16, K("max", kernel_size=[2, 2])),
    # one tall plane: cut into bands
    Case("max_bf16_tall_4096x64", (1, 1, 4096, 64), BF16, K("max", kernel_size=[2, 2])),
    # bands of padded overlapping windows: halo tile rows re-read per cut
    Case("max_bf16_halo_bands_padded", (1, 2, 512, 512), BF16, _k3s2p1()),
    # more planes than cores: several padded blocks per core
    Case(
        "avg_bf16_multi_block_cores",
        (1, 160, 28, 28),
        BF16,
        K("avg", kernel_size=[3, 3], stride=[1, 1], padding=[1, 1]),
    ),
    Case("max_bf16_multi_block_idx", (2, 96, 28, 28), BF16, K("max", kernel_size=[2, 2], return_indices=True)),
    # --- placement: x and both outputs in L1
    Case(
        "max_bf16_idx_l1",
        (1, 8, 30, 30),
        BF16,
        _k3s2p1(ceil_mode=True, return_indices=True, memory_config=L1),
        x_memory_config=L1,
    ),
]
CASES_BY_ID = {c.id: c for c in BRANCH_CASES}
assert len(CASES_BY_ID) == len(BRANCH_CASES), "duplicate case ids"


def _expect_one_program(op):
    """One call is one device program: the source dispatches ttnn.generic_op exactly once (native: none)."""
    if op.mode == "source":
        assert op.last_dispatches == 1, f"expected one ttnn.generic_op dispatch, got {op.last_dispatches}"


def _expect_no_program(op):
    if op.mode == "source":
        assert op.last_dispatches == 0, f"a refused call dispatched {op.last_dispatches} programs"


def _call(op, device, xd, kwargs):
    """The call, and how many program-cache entries it added (measured around the call only: no setup, no
    readback)."""
    before = device.num_program_cache_entries()
    result = op(xd, **kwargs)
    delta = device.num_program_cache_entries() - before
    _expect_one_program(op)
    return result, delta


def _fresh(case, device, seed, shape=None, x_memory_config="case"):
    shape = case.shape if shape is None else shape
    x = make_x(shape, case.dtype, case.values, seed=seed)
    mem = case.x_memory_config if x_memory_config == "case" else x_memory_config
    return x, to_device(x, device, case.dtype, mem)


def _first_output(result):
    return result[0] if isinstance(result, (tuple, list)) else result


# --------------------------------------------------------------------------- one case per branch


@pytest.mark.parametrize("case", BRANCH_CASES, ids=lambda c: c.id)
def test_branch(aten_pool_op, device, case):
    x, xd = _fresh(case, device, seed=case.seed)
    result, delta = _call(aten_pool_op, device, xd, case.kwargs)
    assert delta == 1, f"the first call of a configuration builds one program, added {delta}"
    check_result(result, x, case, memory_config=case.kwargs.get("memory_config"), x_device=xd)
    check_untouched(xd, x)


def test_output_feeds_another_op(aten_pool_op, device):
    # The values are an ordinary TILE tensor for the next op (and the indices an ordinary int32 one).
    case = CASES_BY_ID["max_bf16_overlap_idx"]
    x, xd = _fresh(case, device, seed=1)
    values, indices = aten_pool_op(xd, **case.kwargs)
    ref_v, ref_i = reference(x, case.kwargs)
    doubled = ttnn.add(values, values)
    assert torch.equal(ttnn.to_torch(doubled).reshape(ref_v.shape), (ref_v.float() * 2).to(torch.bfloat16))
    shifted = ttnn.add(indices, indices)
    assert torch.equal(ttnn.to_torch(shifted).reshape(ref_i.shape), ref_i * 2)


# --------------------------------------------------------------------------- program cache sequences

FRESH_BUFFER_CASES = [
    "max_bf16_padded_ceil_idx",
    "max_i32_padded_idx",
    "max_f32_dilated_idx",
    "avg_bf16_padded",
    "adaptive_avg_bf16_global_7",
    "adaptive_max_f32_ragged_idx",
    "max_bf16_3d_idx",
    "max_bf16_bands_1024",
    "max_bf16_idx_l1",
]


@pytest.mark.parametrize("case_id", FRESH_BUFFER_CASES)
def test_hits_on_fresh_buffers_and_data(aten_pool_op, device, case_id):
    # A -> new A -> new A: the same spec on new inputs and outputs (earlier ones kept alive, so every buffer is at a
    # new address) and new data. Buffer addresses are per-call values, never part of the program: 1, 0, 0 entries.
    # A stale address or a result of an earlier call fails the reference check.
    case = CASES_BY_ID[case_id]
    held, deltas = [], []
    for seed in (21, 22, 23):
        x, xd = _fresh(case, device, seed=seed)
        result, delta = _call(aten_pool_op, device, xd, case.kwargs)
        deltas.append(delta)
        check_result(result, x, case, memory_config=case.kwargs.get("memory_config"), x_device=xd)
        held.append((xd, result))
    assert deltas == [1, 0, 0], f"program cache entries added per call: {deltas}"
    assert len({xd.buffer_address() for xd, _ in held}) == 3, "the inputs did not get fresh buffers"
    outs = [t for _, r in held for t in (r if isinstance(r, (tuple, list)) else (r,))]
    assert len({t.buffer_address() for t in outs}) == len(outs), "an output buffer was reused while still alive"


def test_equivalent_spellings_share_one_program(aten_pool_op, device):
    # torch's defaults resolved: stride None / [] / the kernel, padding None / zeros, dilation None / ones,
    # ceil_mode False, return_indices False, memory_config None / DRAM interleaved are one call and one program.
    base = Case("spelling", (1, 4, 40, 40), BF16, K("max", kernel_size=[2, 2]))
    spellings = [
        K("max", kernel_size=[2, 2]),
        K("max", kernel_size=(2, 2), stride=None, padding=None, dilation=None, ceil_mode=False, return_indices=False),
        K("max", kernel_size=[2, 2], stride=[]),
        K("max", kernel_size=[2, 2], stride=[2, 2], padding=[0, 0], dilation=[1, 1], memory_config=None),
        K("max", kernel_size=[2, 2], memory_config=ttnn.DRAM_MEMORY_CONFIG),
    ]
    deltas = []
    for seed, kwargs in enumerate(spellings):
        x, xd = _fresh(base, device, seed=seed)
        result, delta = _call(aten_pool_op, device, xd, kwargs)
        deltas.append(delta)
        check_result(result, x, base, x_device=xd)
    assert deltas == [1, 0, 0, 0, 0], f"program cache entries added per spelling: {deltas}"

    avg = Case("avg_spelling", (1, 4, 40, 40), BF16, K("avg", kernel_size=[3, 3], stride=[1, 1], padding=[1, 1]))
    deltas = []
    for seed, extra in enumerate(({}, {"count_include_pad": True, "divisor_override": None, "ceil_mode": False})):
        x, xd = _fresh(avg, device, seed=seed)
        result, delta = _call(aten_pool_op, device, xd, {**avg.kwargs, **extra})
        deltas.append(delta)
        check_result(result, x, avg, x_device=xd)
    assert deltas == [1, 0], f"program cache entries added per avg spelling: {deltas}"


def test_variants_switch_and_return(aten_pool_op, device):
    # A -> B -> ... -> A: each kernel variant (mode, dtype, return_indices) and regime is its own program (one new
    # entry each); returning to a variant already built reuses its program (0) and is still correct.
    shape = (1, 4, 40, 40)
    seq = [
        (Case("max_bf16", shape, BF16, _k3s2p1()), 1),
        (Case("max_bf16_idx", shape, BF16, _k3s2p1(return_indices=True)), 1),
        (Case("avg_bf16", shape, BF16, _k3s2p1("avg")), 1),
        (Case("max_f32", shape, F32, _k3s2p1()), 1),
        (Case("max_i32", shape, I32, _k3s2p1()), 1),
        (Case("adaptive_max_bf16_ragged", shape, BF16, K("adaptive_max", output_size=[7, 7])), 1),
        (Case("max_bf16", shape, BF16, _k3s2p1()), 0),
        (Case("avg_bf16", shape, BF16, _k3s2p1("avg")), 0),
        (Case("adaptive_max_bf16_ragged", shape, BF16, K("adaptive_max", output_size=[7, 7])), 0),
        (Case("max_bf16_idx", shape, BF16, _k3s2p1(return_indices=True)), 0),
    ]
    got = []
    for seed, (case, _) in enumerate(seq):
        x, xd = _fresh(case, device, seed=seed)
        result, delta = _call(aten_pool_op, device, xd, case.kwargs)
        got.append(delta)
        check_result(result, x, case, x_device=xd)
    assert got == [d for _, d in seq], f"program cache entries added per call: {got}"


def test_geometry_switch_and_return(aten_pool_op, device):
    # The window geometry shapes the program (each change below changes the windows or the output size): one new
    # entry each, none on returning to the first.
    shape = (1, 4, 40, 40)
    seq = [
        K("max", kernel_size=[2, 2]),
        _k3s2p1(),
        _k3s2p1(ceil_mode=True),
        K("max", kernel_size=[3, 3], stride=[1, 1], padding=[1, 1], dilation=[2, 2]),
        K("max", kernel_size=[2, 2]),
    ]
    got = []
    for seed, kwargs in enumerate(seq):
        case = Case(f"geometry_{seed}", shape, BF16, kwargs)
        x, xd = _fresh(case, device, seed=seed)
        result, delta = _call(aten_pool_op, device, xd, kwargs)
        got.append(delta)
        check_result(result, x, case, x_device=xd)
    assert got == [1, 1, 1, 1, 0], f"program cache entries added per call: {got}"


def test_divisor_scalars_follow_each_call(aten_pool_op, device):
    # scalar a -> b -> a: every result follows its own divisor_override / count_include_pad. The source compiles
    # both into the program (a new value: 1 entry); a port may pass them at run time (0). A value already seen
    # never adds one.
    seq = [
        {},
        {"divisor_override": 2},
        {"divisor_override": -3},
        {"divisor_override": 2},
        {},
        {"count_include_pad": False},
        {},
        {"count_include_pad": False},
    ]
    seen, got = set(), []
    for seed, extra in enumerate(seq):
        kwargs = _k3s2p1("avg", ceil_mode=True, **extra)
        case = Case(f"divisor_{seed}", (1, 4, 20, 20), BF16, kwargs)
        x, xd = _fresh(case, device, seed=seed)
        result, delta = _call(aten_pool_op, device, xd, kwargs)
        check_result(result, x, case, x_device=xd)
        key = tuple(sorted(extra.items()))
        if not seen:
            assert delta == 1, f"the first call added {delta} entries"
        elif key in seen:
            assert delta == 0, f"{extra or 'defaults'} again added {delta} entries"
        else:
            assert delta in (0, 1), f"{extra} added {delta} entries"
        seen.add(key)
        got.append(delta)


def test_indices_absent_present_absent(aten_pool_op, device):
    # The optional indices output: values -> (values, indices) -> values -> (values, indices), new data each call:
    # the indices variant is its own program (1), then both are reused (0), and the indices are always this call's.
    shape = (1, 4, 40, 40)
    seq = [(False, 1), (True, 1), (False, 0), (True, 0)]
    got = []
    for seed, (ri, _) in enumerate(seq):
        case = Case(f"indices_{ri}", shape, BF16, _k3s2p1(return_indices=ri))
        x, xd = _fresh(case, device, seed=seed)
        result, delta = _call(aten_pool_op, device, xd, case.kwargs)
        got.append(delta)
        check_result(result, x, case, x_device=xd)
    assert got == [d for _, d in seq], f"program cache entries added per call: {got}"


def test_memory_configs_switch_and_return(aten_pool_op, device):
    # Output and input placement (DRAM / L1 interleaved): each result lands where memory_config says (DRAM when
    # None) and is correct. A placement already seen reuses its program; None and explicit DRAM are the same call.
    base = CASES_BY_ID["max_bf16_padded_ceil_idx"]
    dram = ttnn.DRAM_MEMORY_CONFIG
    seq = [
        (None, dram, "first"),
        (L1, dram, "new"),
        (dram, dram, "same"),  # == the first call
        (L1, dram, "same"),
        (None, L1, "new"),
        (L1, L1, "new"),
        (None, dram, "same"),
        (None, L1, "same"),
    ]
    for seed, (out_mem, x_mem, expect) in enumerate(seq):
        kwargs = dict(base.kwargs)
        if out_mem is not None:
            kwargs["memory_config"] = out_mem
        x, xd = _fresh(base, device, seed=seed, x_memory_config=x_mem)
        result, delta = _call(aten_pool_op, device, xd, kwargs)
        check_result(result, x, base, memory_config=out_mem, x_device=xd)
        check_untouched(xd, x)
        if expect == "first":
            assert delta == 1, f"the first call added {delta} entries"
        elif expect == "same":
            assert delta == 0, f"call {seed} (out {out_mem}, x {x_mem}) repeats a placement but added {delta}"
        else:
            assert delta in (0, 1), f"call {seed} added {delta} entries"


def test_batch_change_and_return(aten_pool_op, device):
    # Another plane count (batch) on the same geometry: correct either way; back to the first shape is a hit.
    case = CASES_BY_ID["max_bf16_padded_ceil_idx"]
    got = []
    for seed, shape in enumerate(((1, 8, 30, 30), (2, 8, 30, 30), (1, 8, 30, 30), (2, 8, 30, 30))):
        c = Case(f"batch_{seed}", shape, BF16, case.kwargs)
        x, xd = _fresh(c, device, seed=seed)
        result, delta = _call(aten_pool_op, device, xd, c.kwargs)
        got.append(delta)
        check_result(result, x, c, x_device=xd)
    assert got[0] == 1 and got[1] in (0, 1) and got[2:] == [0, 0], f"program cache entries added per call: {got}"


def test_valid_invalid_valid(aten_pool_op, device, expect_error):
    # A warmed configuration still refuses an invalid call (no program built, no dispatch), and the next valid call
    # reuses the warm program with the new data.
    case = CASES_BY_ID["max_bf16_padded_ceil_idx"]
    x, xd = _fresh(case, device, seed=1)
    result, delta = _call(aten_pool_op, device, xd, case.kwargs)
    assert delta == 1
    check_result(result, x, case, x_device=xd)
    for bad in ({"padding": [2, 2]}, {"stride": [0, 2]}, {"mode": "avg"}):  # avg takes no return_indices
        before = device.num_program_cache_entries()
        with expect_error(ValueError, "padding|stride|indices"):
            aten_pool_op(xd, **{**case.kwargs, **bad})
        _expect_no_program(aten_pool_op)
        assert device.num_program_cache_entries() == before, "a refused call built a program"
    x2, xd2 = _fresh(case, device, seed=2)
    result, delta = _call(aten_pool_op, device, xd2, case.kwargs)
    assert delta == 0, f"the valid call after the refusals added {delta} entries"
    check_result(result, x2, case, x_device=xd2)


# --------------------------------------------------------------------------- refusals


def _sharded_config():
    return ttnn.create_sharded_memory_config(
        (64, 64), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
    )


def _refusal_x(kind, device):
    def up(shape, dtype=BF16):
        return to_device(make_x(shape, dtype, seed=5), device, dtype)

    if kind == "bf16_4d":
        return up((2, 3, 8, 8))
    if kind == "i32_4d":
        return up((2, 3, 8, 8), I32)
    if kind == "bf16_2d":
        return up((8, 8))
    if kind == "bf16_3d":
        return up((3, 8, 8))
    if kind == "bf16_5d":
        return up((1, 2, 3, 8, 8))
    if kind == "uint16":
        return ttnn.from_torch(
            torch.zeros(2, 3, 8, 8, dtype=torch.int32), dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device
        )
    if kind == "bfloat8_b":
        return ttnn.from_torch(torch.randn(2, 3, 32, 32), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    if kind == "torch":
        return torch.zeros(2, 3, 8, 8)
    if kind == "sharded":
        return ttnn.from_torch(
            torch.randn(1, 1, 128, 64).to(torch.bfloat16),
            dtype=BF16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=_sharded_config(),
        )
    if kind == "row_major":
        return ttnn.from_torch(
            torch.randn(2, 3, 8, 8).to(torch.bfloat16), dtype=BF16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
        )
    if kind == "zero_dim":
        return ttnn.from_torch(
            torch.zeros(1, 0, 8, 8, dtype=torch.bfloat16), dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device
        )
    if kind == "f32_1024":
        return up((1, 1, 1024, 1024), F32)
    raise ValueError(kind)


VE = ValueError
VE_OR_TE = (ValueError, TypeError)  # a type mismatch a C++ binding catches before the op's own check
NIE = NotImplementedError
K2 = {"kernel_size": [2, 2]}

# (id, x, kwargs, exception, message pattern): one per refusal of the current contract.
REFUSALS = [
    ("mode_unknown", "bf16_4d", K("min", **K2), VE, "mode"),
    ("mode_not_str", "bf16_4d", {"mode": 1, **K2}, VE_OR_TE, "mode"),
    ("x_torch_tensor", "torch", K("max", **K2), VE, "Tensor"),
    ("x_uint16", "uint16", K("max", **K2), VE, "bfloat16|dtype"),
    ("x_bfloat8_b", "bfloat8_b", K("max", **K2), VE, "bfloat16|dtype"),
    ("return_indices_not_bool", "bf16_4d", K("max", return_indices=1, **K2), VE_OR_TE, "return_indices"),
    ("count_include_pad_not_bool", "bf16_4d", K("avg", count_include_pad=1, **K2), VE_OR_TE, "count_include_pad"),
    ("ceil_mode_not_bool", "bf16_4d", K("max", ceil_mode=1, **K2), VE_OR_TE, "ceil_mode"),
    ("avg_with_indices", "bf16_4d", K("avg", return_indices=True, **K2), VE, "indices"),
    ("adaptive_avg_with_indices", "bf16_4d", K("adaptive_avg", output_size=[2, 2], return_indices=True), VE, "indices"),
    ("avg_of_int32", "i32_4d", K("avg", **K2), VE, "int32|float|dtype"),
    ("adaptive_avg_of_int32", "i32_4d", K("adaptive_avg", output_size=[2, 2]), VE, "int32|float|dtype"),
    ("adaptive_max_of_int32", "i32_4d", K("adaptive_max", output_size=[2, 2]), VE, "int32|float|dtype"),
    ("x_sharded", "sharded", K("max", **K2), VE, "sharded"),
    ("memory_config_sharded", "bf16_4d", K("max", memory_config="sharded", **K2), VE, "sharded"),
    ("max_without_kernel_size", "bf16_4d", K("max"), VE, "kernel_size"),
    ("max_with_output_size", "bf16_4d", K("max", output_size=[2, 2], **K2), VE, "output_size"),
    ("kernel_size_int", "bf16_4d", K("max", kernel_size=2), VE_OR_TE, "kernel_size"),
    ("kernel_size_float", "bf16_4d", K("max", kernel_size=[2.0, 2]), VE_OR_TE, "kernel_size"),
    ("kernel_size_1d", "bf16_4d", K("max", kernel_size=[2]), VE, "kernel_size"),
    ("kernel_size_4d", "bf16_4d", K("max", kernel_size=[2, 2, 2, 2]), VE, "kernel_size"),
    ("kernel_size_zero", "bf16_4d", K("max", kernel_size=[0, 2]), VE, "kernel_size"),
    ("stride_length", "bf16_4d", K("max", stride=[2], **K2), VE, "stride"),
    ("stride_zero", "bf16_4d", K("max", stride=[0, 2], **K2), VE, "stride"),
    ("padding_past_half_kernel", "bf16_4d", K("max", kernel_size=[3, 3], padding=[2, 2]), VE, "padding"),
    ("padding_negative", "bf16_4d", K("max", padding=[-1, 0], **K2), VE, "padding"),
    ("padding_length", "bf16_4d", K("max", padding=[1], **K2), VE, "padding"),
    ("dilation_zero", "bf16_4d", K("max", dilation=[0, 1], **K2), VE, "dilation"),
    ("avg_with_dilation", "bf16_4d", K("avg", dilation=[2, 2], **K2), VE, "dilation"),
    ("avg_divisor_override_zero", "bf16_4d", K("avg", divisor_override=0, **K2), VE, "divisor_override"),
    ("avg_divisor_override_float", "bf16_4d", K("avg", divisor_override=2.5, **K2), VE_OR_TE, "divisor_override"),
    ("max_with_divisor_override", "bf16_4d", K("max", divisor_override=2, **K2), VE, "divisor_override"),
    ("adaptive_without_output_size", "bf16_4d", K("adaptive_max"), VE, "output_size"),
    ("adaptive_with_kernel_size", "bf16_4d", K("adaptive_avg", output_size=[2, 2], **K2), VE, "kernel_size"),
    ("adaptive_with_stride", "bf16_4d", K("adaptive_max", output_size=[2, 2], stride=[1, 1]), VE, "stride"),
    ("output_size_1d", "bf16_4d", K("adaptive_avg", output_size=[2]), VE, "output_size"),
    ("output_size_zero", "bf16_4d", K("adaptive_max", output_size=[0, 3]), VE, "output_size"),
    ("x_rank_2_for_2d", "bf16_2d", K("max", **K2), VE, "rank"),
    ("x_rank_5_for_2d", "bf16_5d", K("max", **K2), VE, "rank"),
    ("x_rank_3_for_3d", "bf16_3d", K("max", kernel_size=[2, 2, 2]), VE, "rank"),
    ("output_below_one", "bf16_4d", K("max", kernel_size=[9, 9]), VE, "output size|too small"),
    ("x_dim_of_size_0", "zero_dim", K("max", **K2), VE, "size 0"),
    # support refusals (NotImplementedError: torch-tt falls back)
    ("x_row_major", "row_major", K("max", **K2), NIE, "layout"),
    # one output tile reads 32 x 32 input tiles (stride 32): its footprint cannot be staged in L1
    ("footprint_past_l1", "f32_1024", K("max", kernel_size=[2, 2], stride=[32, 32]), NIE, "L1"),
]


@pytest.mark.parametrize(
    ("x_kind", "kwargs", "error", "pattern"), [r[1:] for r in REFUSALS], ids=[r[0] for r in REFUSALS]
)
def test_refusal(aten_pool_op, device, expect_error, x_kind, kwargs, error, pattern):
    x = _refusal_x(x_kind, device)
    kwargs = dict(kwargs)
    if kwargs.get("memory_config") == "sharded":
        kwargs["memory_config"] = _sharded_config()
    before = device.num_program_cache_entries()
    with expect_error(error, pattern):
        aten_pool_op(x, **kwargs)
    _expect_no_program(aten_pool_op)
    assert device.num_program_cache_entries() == before, "a refused call built a program"
