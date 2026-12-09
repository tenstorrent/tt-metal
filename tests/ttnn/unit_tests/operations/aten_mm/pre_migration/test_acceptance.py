# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_mm:aten_mm``.

Every test calls the operation through the ``aten_mm_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (``ttnn.operations.aten_mm:aten_mm``)
    aten_mm(a, b, *, transpose_a=False, transpose_b=False, bias=None, compute_kernel_config=None) -> ttnn.Tensor
    C = op(A) @ op(B) (+ bias added to every row): A logical (..., M, K), stored (..., K, M) with transpose_a; B
    logical (K, N) or (..., K, N), stored (N, K) / (..., N, K) with transpose_b. A batched B (a leading dim > 1) must
    have A's leading dims (leading 1s ignored); an unbatched B is shared by every batch of A. The output is a new
    tensor of shape broadcast(A lead, B lead) + (M, N), A's dtype, TILE, DRAM interleaved, on A's device; the inputs
    are not modified. bias: None or a (N,) / (1, N) device tensor of A's dtype and layout, DRAM interleaved.
    compute_kernel_config: a ``ttnn.ComputeConfigDescriptor``; None means HiFi4, float32 DEST accumulation,
    half-sync DEST. Supported: bfloat16 and float32, TILE, both transposes, tile-aligned or not, single or batched
    B, with or without bias; garbage in the operands' tile padding does not reach the result.
    Refusals: contract violations raise ValueError before any support check (a wrong argument type may also surface
    as TypeError from a bound signature); unsupported axis values (another dtype or layout) raise
    NotImplementedError (``UnsupportedAxisValue``). EXCLUSIONS is empty, so no ``ExcludedCell`` is reachable.
    No refusal dispatches a program or adds a program-cache entry.
    Source route: exactly one ``ttnn.generic_op`` dispatch per successful call.
    Program cache: one entry per distinct program; fresh buffers and new data hit; dtype, transposes, bias presence,
    math fidelity and DEST sync mode select programs; returning to an earlier configuration hits.

Files: ``test_acceptance.py`` (planner branches, output/memory contract, refusals, cache sequences, integration) and
``test_golden_cut.py`` (every SUPPORTED axis value and the golden INPUTS, with the golden reference and tolerances).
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

SOURCE_ENTRY = "ttnn.operations.aten_mm:aten_mm"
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
        if name.startswith("ttnn.operations.aten_mm") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_mm must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_mm_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_mm acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

# Imports of the cases section (the route selection above is the driver's and stays as written).
from dataclasses import replace  # noqa: E402

import torch  # noqa: E402

from tests.ttnn.unit_tests.operations.aten_mm.pre_migration.aten_mm_cases import (  # noqa: E402
    NAN,
    TORCH_DTYPE,
    Case,
    check_result,
    compute_config,
    fresh_program_cache,
    make_call,
    to_device,
)

BF16, F32 = ttnn.bfloat16, ttnn.float32


def _assert_one_dispatch(op):
    # The source route makes exactly one generic_op dispatch per successful call; the native route none (its guard
    # fails any generic_op call made while the entry runs).
    expected = 1 if op.mode == "source" else 0
    assert op.last_dispatches == expected, f"{op.mode} route made {op.last_dispatches} generic_op dispatches"


def _run(op, call):
    out = op(*call.args, **call.kwargs)
    _assert_one_dispatch(op)
    return out


def _measured(device, fn):
    """``fn()`` and the program-cache entries it added (measured around the operation call only)."""
    before = device.num_program_cache_entries()
    result = fn()
    return result, device.num_program_cache_entries() - before


# --------------------------------------------------------------------------- planner branches
#
# One representative call per planner branch, reached through the public inputs only (dtype, shapes, flags, bias,
# compute config). The branch each one is chosen for comes from the op's documented regimes; the suite checks the
# result, not the plan. Every case is compared with the float64 torch reference (aten_mm_cases.py).

BRANCH_CASES = [
    # minimum work
    Case("bf16_min_1x1x1", (1, 1), (1, 1), branch="one output tile, one K tile, every dim padded"),
    Case("bf16_one_tile", (32, 32), (32, 32), branch="one output tile, aligned: the single-core minimum"),
    Case("f32_min_1x1x1_bias", (1, 1), (1, 1), F32, bias="n", branch="float32 engine minimum, bias"),
    # bfloat16, 1-D block maps (whole K per block, A multicast along block-rows)
    Case("bf16_prefill_1d", (128, 1024), (1024, 3072), branch="unsplit 1-D map: 384 output tiles, never split-K"),
    Case(
        "bf16_prefill_1d_tb_bias_hifi2",
        (128, 1024),
        (1024, 3072),
        tb=True,
        bias="n",
        fidelity="HiFi2",
        branch="1-D map, transposed-B pages, bias, the PoC's HiFi2",
    ),
    Case(
        "bf16_wide_n_decode_tb_bias",
        (1, 1024),
        (1024, 16384),
        tb=True,
        bias="1n",
        branch="M = 1, 512 output tiles: more blocks than cores",
    ),
    Case("bf16_full_sync", (256, 512), (512, 256), full_sync=True, branch="full-sync DEST: larger blocks"),
    # bfloat16 split-K (the output fills at most half the grid, K >= 16 tiles): fp32 partials combined on a root core
    Case("bf16_splitk_one_tile", (32, 4096), (4096, 32), branch="split-K on every grid (one output tile)"),
    Case(
        "bf16_splitk_decode_tb_bias",
        (1, 1024),
        (1024, 1024),
        tb=True,
        bias="1n",
        branch="split-K decode, the bias added once by the root",
    ),
    Case(
        "bf16_splitk_ta_ragged_k_bias",
        (20, 1000),
        (1000, 30),
        ta=True,
        bias="n",
        branch="split-K with transpose_a (in-L1 transpose) and a partial last K tile",
    ),
    # batches
    Case("bf16_batched_b_attention", (16, 128, 64), (16, 64, 128), branch="batched B: the batch axis unfolded"),
    Case(
        "bf16_batched_b_ta_tb_ragged_bias",
        (3, 40, 50),
        (3, 50, 70),
        ta=True,
        tb=True,
        bias="1n",
        branch="batched B, both transposes, every dim ragged, the bias on every batch",
    ),
    Case("bf16_batched_b_rank4", (2, 3, 32, 64), (2, 3, 64, 96), branch="batched B over two leading dims"),
    Case(
        "bf16_fold_3d_ragged_m_tb",
        (2, 15, 1024),
        (1024, 512),
        tb=True,
        branch="shared B, batch folded into M with per-image M padding",
    ),
    Case("bf16_fold_rank4_shared_b", (2, 3, 64, 96), (96, 64), branch="shared B, two leading dims folded"),
    Case(
        "bf16_b_leading_one_batched",
        (2, 32, 64),
        (1, 2, 64, 32),
        branch="batched B spelled with a leading 1: output (1, 2, M, N)",
    ),
    Case("bf16_b_rank3_unit_batch", (64, 96), (1, 96, 64), branch="an unbatched B of rank 3: output (1, M, N)"),
    # bfloat16 2-D block maps (A along block-rows, B along block-columns; shared B, unsplit)
    Case(
        "bf16_2d_resident_tb_bias",
        (4096, 640),
        (640, 640),
        tb=True,
        bias="n",
        branch="2-D map, whole-K panels resident (SDXL attention projection)",
    ),
    Case("bf16_2d_resident_cube_ta", (1024, 1024), (1024, 1024), ta=True, branch="2-D resident map, transpose_a"),
    Case(
        "bf16_2d_ragged_dirty_bias",
        (1000, 1000),
        (1000, 1000),
        tb=True,
        bias="1n",
        dirty=NAN,
        branch="2-D map, ragged M / N / K, NaN in every operand's tile padding",
    ),
    Case(
        "bf16_2d_rows_ragged_bias_hifi3",
        (1970, 768),
        (768, 3072),
        tb=True,
        bias="n",
        fidelity="HiFi3",
        branch="2-D streamed rows (B resident, A row slices, an M stream per core), ragged M",
    ),
    Case(
        "bf16_2d_rows_large_b",
        (256, 2048),
        (2048, 2048),
        tb=True,
        branch="2-D streamed rows with a large resident B panel",
    ),
    Case("bf16_2d_kstream", (2048, 2048), (2048, 2048), tb=True, branch="2-D K-streamed panels (long K)"),
    Case(
        "bf16_2d_kstream_s2_ragged_bias_hifi3",
        (1500, 1280),
        (1280, 5120),
        tb=True,
        bias="1n",
        fidelity="HiFi3",
        branch="2-D K-streamed panels, several blocks per core on wide N, ragged M",
    ),
    Case(
        "bf16_2d_kstream_ta",
        (2048, 2048),
        (2048, 2048),
        ta=True,
        branch="2-D K-streamed panels with transposed A windows",
    ),
    # garbage in the tile padding (the op fills K padding itself)
    Case("bf16_dirty_nan_tb", (15, 1000), (1000, 50), tb=True, dirty=NAN, branch="K-pad fill, NaN garbage"),
    Case(
        "bf16_dirty_finite_ta_bias",
        (40, 70),
        (70, 90),
        ta=True,
        bias="1n",
        dirty=7.0,
        branch="K-pad fill of a stored-transposed A (finite garbage), dirty bias padding rows",
    ),
    # float32 engine (SFPU rank-1 updates, fp32 accumulators resident in DEST)
    Case("f32_rank1_tb_ragged", (100, 300), (300, 200), F32, tb=True, branch="float32 engine, ragged M / K / N"),
    Case("f32_long_k_splitk", (64, 4096), (4096, 64), F32, branch="float32 split-K with a combine tree"),
    Case(
        "f32_splitk_ta_bias",
        (32, 4096),
        (4096, 32),
        F32,
        ta=True,
        bias="n",
        branch="float32 split-K, A read transposed, the bias added once",
    ),
    Case("f32_batched_tb_bias", (4, 64, 96), (4, 96, 128), F32, tb=True, bias="1n", branch="float32 batched B"),
    Case("f32_fold_3d_ragged_m", (3, 20, 64), (64, 96), F32, branch="float32 folded batch, valid rows per image"),
    Case("f32_full_sync", (96, 256), (256, 160), F32, full_sync=True, branch="float32, full-sync DEST"),
    Case("f32_dirty_nan_ta", (50, 70), (70, 90), F32, ta=True, dirty=NAN, branch="float32 K-pad fill, NaN garbage"),
]
CASES = {c.id: c for c in BRANCH_CASES}


@pytest.mark.parametrize("case", [c.param() for c in BRANCH_CASES])
def test_branch(device, aten_mm_op, case):
    call = make_call(case, device)
    out = _run(aten_mm_op, call)
    check_result(out, case, call.expected())


# --------------------------------------------------------------------------- output and memory contract


@pytest.mark.parametrize(
    "case",
    [
        CASES[i].param()
        for i in ("bf16_batched_b_ta_tb_ragged_bias", "f32_rank1_tb_ragged", "bf16_b_leading_one_batched")
    ],
)
def test_output_is_new_and_inputs_untouched(device, aten_mm_op, case):
    call = make_call(case, device)
    inputs = call.device_tensors()
    host_before = [ttnn.to_torch(t) for t in inputs]
    specs_before = [(list(t.shape), t.dtype, t.layout, t.memory_config()) for t in inputs]
    out = _run(aten_mm_op, call)
    check_result(out, case, call.expected())
    assert out.buffer_address() not in {t.buffer_address() for t in inputs}, "the output must be a new buffer"
    for t, host, spec in zip(inputs, host_before, specs_before):
        assert (list(t.shape), t.dtype, t.layout, t.memory_config()) == spec, "an input's spec changed"
        assert torch.equal(ttnn.to_torch(t), host), "an input was modified"


def test_explicit_defaults_match_implicit(device, aten_mm_op):
    # transpose_a=False, transpose_b=False, bias=None and the documented default config (HiFi4, fp32 accumulation,
    # half-sync DEST) spelled out give the same result as omitting them, from the same program.
    case = Case("bf16_defaults", (64, 96), (96, 128))
    fresh_program_cache(device)
    implicit = make_call(case, device)
    out_implicit, miss = _measured(device, lambda: _run(aten_mm_op, implicit))
    explicit = make_call(case, device, explicit_defaults=True)
    assert set(explicit.kwargs) == {"transpose_a", "transpose_b", "bias", "compute_kernel_config"}
    out_explicit, hit = _measured(device, lambda: _run(aten_mm_op, explicit))
    assert (miss, hit) == (1, 0), f"program-cache deltas {(miss, hit)}"
    check_result(out_implicit, case, implicit.expected())
    assert torch.equal(ttnn.to_torch(out_implicit), ttnn.to_torch(out_explicit))


def test_flags_are_keyword_only(device, aten_mm_op, expect_error):
    call = make_call(Case("bf16_kw_only", (32, 64), (64, 32)), device)
    with expect_error(TypeError, "positional|incompatible|argument"):
        aten_mm_op(call.a, call.b, True)


def test_output_feeds_the_next_call(device, aten_mm_op):
    # F.linear, then the result as the next product's A, plain and as a stored-transposed A: its tile padding (M and N
    # ragged, the bias may sit in its padding rows) must not reach either result.
    first = Case("chain_linear", (15, 1000), (1000, 50), tb=True, bias="n")
    call = make_call(first, device)
    c = _run(aten_mm_op, call)
    check_result(c, first, call.expected())
    C = ttnn.to_torch(c)
    g = torch.Generator().manual_seed(11)

    w2 = (torch.randn(50, 70, generator=g) / 8).to(torch.bfloat16)
    d = aten_mm_op(c, to_device(w2, BF16, device))
    _assert_one_dispatch(aten_mm_op)
    check_result(d, Case("chain_next", (15, 50), (50, 70)), C.double() @ w2.double())

    w3 = (torch.randn(15, 40, generator=g) / 4).to(torch.bfloat16)
    e = aten_mm_op(c, to_device(w3, BF16, device), transpose_a=True)
    _assert_one_dispatch(aten_mm_op)
    check_result(e, Case("chain_ta", (50, 15), (15, 40), ta=True), C.double().transpose(-2, -1) @ w3.double())


# --------------------------------------------------------------------------- refusals
#
# Each current validation rule, one case each, plus the documented order (contract before SUPPORTED). A refusal makes
# no dispatch and adds no program-cache entry. Wrong argument types accept TypeError too: a bound C++ signature
# rejects them at argument conversion, before the op's own check.

TYPE_ERRORS = (ValueError, TypeError)


def _t(device, shape, dtype=BF16, layout=ttnn.TILE_LAYOUT, memory_config=None, on_device=True):
    x = torch.randn(shape).to(TORCH_DTYPE.get(dtype, torch.float32))
    if not on_device:
        return ttnn.from_torch(x, dtype=dtype, layout=layout)
    return ttnn.from_torch(
        x, dtype=dtype, layout=layout, device=device, memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG
    )


def _l1_height_sharded(rows, cols):
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(rows // 32 - 1, 0))})
    spec = ttnn.ShardSpec(cores, [32, cols], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)


def _ab(d, a=(32, 64), b=(64, 32), **kw):
    return (_t(d, a, **kw), _t(d, b, **kw))


REFUSALS = [
    # (id, build(device) -> (args, kwargs), exception, message regex)
    ("a_not_a_tensor", lambda d: ((torch.randn(32, 64), _t(d, (64, 32))), {}), TYPE_ERRORS, "Tensor"),
    ("b_none", lambda d: ((_t(d, (32, 64)), None), {}), TYPE_ERRORS, "Tensor"),
    ("a_rank1", lambda d: ((_t(d, (64,)), _t(d, (64, 32))), {}), ValueError, "rank"),
    ("b_rank1", lambda d: ((_t(d, (32, 64)), _t(d, (64,))), {}), ValueError, "rank"),
    ("dtype_mismatch", lambda d: ((_t(d, (32, 64)), _t(d, (64, 32), F32)), {}), ValueError, "dtype"),
    (
        "layout_mismatch",
        lambda d: ((_t(d, (32, 64)), _t(d, (64, 32), layout=ttnn.ROW_MAJOR_LAYOUT)), {}),
        ValueError,
        "layout",
    ),
    ("k_mismatch", lambda d: (_ab(d, (32, 64), (32, 64)), {}), ValueError, r"\bK\b"),
    # transpose_b makes the stored (64, 32) a logical (32, 64): K 64 against 32
    ("k_mismatch_transpose_b", lambda d: (_ab(d, (32, 64), (64, 32)), {"transpose_b": True}), ValueError, r"\bK\b"),
    # transpose_a makes the stored (32, 64) a logical (64, 32): K 32 against 64
    ("k_mismatch_transpose_a", lambda d: (_ab(d, (32, 64), (64, 32)), {"transpose_a": True}), ValueError, r"\bK\b"),
    ("empty_batch", lambda d: (_ab(d, (0, 32, 64), (64, 32)), {}), ValueError, "empty"),
    ("batched_b_other_batch", lambda d: (_ab(d, (2, 32, 64), (3, 64, 32)), {}), ValueError, "batch"),
    ("batched_b_against_2d_a", lambda d: (_ab(d, (32, 64), (2, 64, 32)), {}), ValueError, "batch"),
    # torch would broadcast (2, 3) against (3,); the op needs a batched B to have A's leading dims
    ("batched_b_broadcast_lead", lambda d: (_ab(d, (2, 3, 32, 64), (3, 64, 32)), {}), ValueError, "batch"),
    ("a_on_host", lambda d: ((_t(d, (32, 64), on_device=False), _t(d, (64, 32))), {}), ValueError, r"\ba\b.*device"),
    ("b_on_host", lambda d: ((_t(d, (32, 64)), _t(d, (64, 32), on_device=False)), {}), ValueError, r"\bb\b.*device"),
    (
        "a_l1_interleaved",
        lambda d: ((_t(d, (32, 64), memory_config=ttnn.L1_MEMORY_CONFIG), _t(d, (64, 32))), {}),
        ValueError,
        r"\ba\b.*DRAM",
    ),
    (
        "b_l1_height_sharded",
        lambda d: ((_t(d, (32, 64)), _t(d, (64, 32), memory_config=_l1_height_sharded(64, 32))), {}),
        ValueError,
        r"\bb\b.*DRAM",
    ),
    (
        "fp32_dest_acc_disabled",
        lambda d: (_ab(d), {"compute_kernel_config": compute_config(fp32_dest_acc_en=False)}),
        ValueError,
        "fp32_dest_acc_en",
    ),
    ("bias_not_a_tensor", lambda d: (_ab(d), {"bias": torch.randn(32)}), TYPE_ERRORS, "Tensor"),
    ("bias_wrong_dtype", lambda d: (_ab(d), {"bias": _t(d, (32,), F32)}), ValueError, r"bias.*dtype"),
    (
        "bias_wrong_layout",
        lambda d: (_ab(d), {"bias": _t(d, (1, 32), layout=ttnn.ROW_MAJOR_LAYOUT)}),
        ValueError,
        r"bias.*layout",
    ),
    ("bias_wrong_length", lambda d: (_ab(d), {"bias": _t(d, (33,))}), ValueError, r"bias.*shape"),
    ("bias_two_rows", lambda d: (_ab(d), {"bias": _t(d, (2, 32))}), ValueError, r"bias.*shape"),
    ("bias_on_host", lambda d: (_ab(d), {"bias": _t(d, (32,), on_device=False)}), ValueError, r"bias.*device"),
    (
        "bias_in_l1",
        lambda d: (_ab(d), {"bias": _t(d, (32,), memory_config=ttnn.L1_MEMORY_CONFIG)}),
        ValueError,
        r"bias.*DRAM",
    ),
    ("unsupported_dtype_bfloat8_b", lambda d: (_ab(d, dtype=ttnn.bfloat8_b), {}), NotImplementedError, "dtype"),
    (
        "unsupported_layout_row_major",
        lambda d: (_ab(d, layout=ttnn.ROW_MAJOR_LAYOUT), {}),
        NotImplementedError,
        "layout",
    ),
    # contract (ValueError) before SUPPORTED (NotImplementedError): row-major operands whose K disagree
    (
        "contract_before_support",
        lambda d: (_ab(d, (32, 64), (32, 64), layout=ttnn.ROW_MAJOR_LAYOUT), {}),
        ValueError,
        r"\bK\b",
    ),
]


@pytest.mark.parametrize(("build", "error", "message"), [pytest.param(*r[1:], id=r[0]) for r in REFUSALS])
def test_refusal(device, aten_mm_op, expect_error, build, error, message):
    args, kwargs = build(device)
    before = device.num_program_cache_entries()
    with expect_error(error, message):
        aten_mm_op(*args, **kwargs)
    assert device.num_program_cache_entries() == before, "a refused call must not build a program"
    assert aten_mm_op.last_dispatches == 0, "a refused call must not dispatch"


# --------------------------------------------------------------------------- program cache
#
# What selects a program (asserted as a miss): dtype (other CB formats and another compute engine), transpose_a /
# transpose_b (reader page order, in-L1 transpose), bias presence (an extra input and the add), math fidelity and the
# DEST sync mode (compute kernel compile settings). Buffer addresses and the data are per-call values (asserted as
# hits). Shape changes may or may not select a new program (the op may pass counts at runtime): they assert only that
# the result is right and that returning to the first configuration hits. Each sequence starts from an empty cache.

CACHE_CASES = [
    "bf16_one_tile",
    "bf16_prefill_1d_tb_bias_hifi2",
    "bf16_splitk_decode_tb_bias",
    "bf16_batched_b_ta_tb_ragged_bias",
    "bf16_2d_resident_tb_bias",
    "bf16_2d_rows_large_b",
    "bf16_2d_kstream_s2_ragged_bias_hifi3",
    "bf16_dirty_nan_tb",
    "f32_splitk_ta_bias",
    "f32_batched_tb_bias",
]


@pytest.mark.parametrize("case", [CASES[i].param() for i in CACHE_CASES])
def test_cache_fresh_buffers_hit(device, aten_mm_op, case):
    # A -> new A -> new A: the first call misses once; the next two hit on new, live buffers (all kept alive, so no
    # address is reused) with new data, and each writes its own output.
    fresh_program_cache(device)
    calls, outs = [], []
    for i in range(3):
        call = make_call(case, device, seed=i + 1)
        out, delta = _measured(device, lambda: _run(aten_mm_op, call))
        assert delta == (1 if i == 0 else 0), f"call {i}: {delta} new program-cache entries"
        check_result(out, case, call.expected())
        calls.append(call)
        outs.append(out)
    addresses = [t.buffer_address() for call, out in zip(calls, outs) for t in (*call.device_tensors(), out)]
    assert len(set(addresses)) == len(addresses), "every call must run on its own live buffers"
    check_result(outs[0], case, calls[0].expected())  # a later hit wrote nothing into an earlier output


_BASE = Case("cache_base", (64, 128), (128, 96))

PROGRAM_FIELDS = [
    # (id, base, variant, the variant must miss)
    ("dtype", _BASE, replace(_BASE, dtype=F32), True),
    ("transpose_a", _BASE, replace(_BASE, ta=True), True),
    ("transpose_b", _BASE, replace(_BASE, tb=True), True),
    ("bias_presence", _BASE, replace(_BASE, bias="n"), True),
    ("math_fidelity", _BASE, replace(_BASE, fidelity="HiFi2"), True),
    ("dst_full_sync", _BASE, replace(_BASE, full_sync=True), True),
    ("f32_bias_presence", replace(_BASE, dtype=F32), replace(_BASE, dtype=F32, bias="1n"), True),
    ("m_tiles", _BASE, replace(_BASE, a=(96, 128)), False),
    ("n_tiles", _BASE, replace(_BASE, b=(128, 160)), False),
    ("batch_count", replace(_BASE, a=(2, 64, 128)), replace(_BASE, a=(3, 64, 128)), False),
    ("batched_b_count", Case("bb", (2, 32, 64), (2, 64, 96)), Case("bb", (4, 32, 64), (4, 64, 96)), False),
    ("bias_spelling", replace(_BASE, bias="n"), replace(_BASE, bias="1n"), False),
    # same tile counts, other valid extents: a hit must not keep the first call's extents
    ("valid_n_in_tile", Case("vn", (32, 64), (64, 40)), Case("vn", (32, 64), (64, 50)), False),
    ("f32_valid_m_in_tile", Case("vm", (20, 64), (64, 40), F32), Case("vm", (25, 64), (64, 40), F32), False),
    (
        "valid_k_in_tile_dirty",
        Case("vk", (32, 1000), (1000, 64), dirty=NAN),
        Case("vk", (32, 1010), (1010, 64), dirty=NAN),
        False,
    ),
    (
        "f32_valid_k_in_tile_dirty",
        Case("vk32", (32, 1000), (1000, 64), F32, dirty=NAN),
        Case("vk32", (32, 1010), (1010, 64), F32, dirty=NAN),
        False,
    ),
]


@pytest.mark.parametrize(("base", "variant", "must_miss"), [pytest.param(*p[1:], id=p[0]) for p in PROGRAM_FIELDS])
def test_cache_program_fields(device, aten_mm_op, base, variant, must_miss):
    # A -> B -> A -> B, fresh operands every call: A misses once, B misses when it selects another program, the
    # returns hit, and every result is right.
    fresh_program_cache(device)
    deltas, keep = [], []
    for i, case in enumerate((base, variant, base, variant)):
        call = make_call(case, device, seed=i + 1)
        out, delta = _measured(device, lambda: _run(aten_mm_op, call))
        check_result(out, case, call.expected())
        deltas.append(delta)
        keep.append((call, out))
    assert deltas[0] == 1 and deltas[2] == 0 and deltas[3] == 0, f"program-cache deltas {deltas}"
    assert deltas[1] == 1 if must_miss else deltas[1] in (0, 1), f"program-cache deltas {deltas}"


BIAS_SEQUENCES = [
    Case("bias_seq_1d", (64, 256), (256, 96), tb=True),
    Case("bias_seq_splitk", (32, 4096), (4096, 32)),
    Case("bias_seq_f32", (64, 128), (128, 96), F32, ta=True),
]


@pytest.mark.parametrize("base", [c.param() for c in BIAS_SEQUENCES])
def test_cache_bias_absent_present_absent(device, aten_mm_op, base):
    # absent -> present -> absent -> present (new bias buffer and values) -> other spelling -> absent: each result
    # uses the bias of its own call (or none).
    fresh_program_cache(device)
    n, one_n = replace(base, bias="n"), replace(base, bias="1n")
    sequence = [(base, 1), (n, 1), (base, 0), (n, 0), (one_n, None), (base, 0), (one_n, 0)]
    keep = []
    for i, (case, expected_delta) in enumerate(sequence):
        call = make_call(case, device, seed=i + 1)
        out, delta = _measured(device, lambda: _run(aten_mm_op, call))
        check_result(out, case, call.expected())
        keep.append((call, out))
        if expected_delta is None:
            assert delta in (0, 1), f"step {i}: {delta} new program-cache entries"
        else:
            assert delta == expected_delta, f"step {i} ({case.bias}): {delta} new program-cache entries"


def test_cache_valid_invalid_valid(device, aten_mm_op, expect_error):
    # A warmed program does not let an invalid call through, and the next valid call still hits.
    case = Case("bf16_valid_invalid", (64, 128), (128, 96), bias="n")
    fresh_program_cache(device)
    call = make_call(case, device, seed=1)
    out, miss = _measured(device, lambda: _run(aten_mm_op, call))
    assert miss == 1
    check_result(out, case, call.expected())

    invalid = [
        ({"bias": _t(device, (97,))}, call.args, r"bias.*shape"),
        ({}, (call.a, _t(device, (96, 96))), r"\bK\b"),
        (
            {**call.kwargs, "compute_kernel_config": compute_config(fp32_dest_acc_en=False)},
            call.args,
            "fp32_dest_acc_en",
        ),
    ]
    for kwargs, args, message in invalid:
        before = device.num_program_cache_entries()
        with expect_error(ValueError, message):
            aten_mm_op(*args, **kwargs)
        assert device.num_program_cache_entries() == before
        assert aten_mm_op.last_dispatches == 0

    again = make_call(case, device, seed=2)
    out2, hit = _measured(device, lambda: _run(aten_mm_op, again))
    assert hit == 0, f"{hit} new program-cache entries after the refusals"
    check_result(out2, case, again.expected())
    check_result(out, case, call.expected())
