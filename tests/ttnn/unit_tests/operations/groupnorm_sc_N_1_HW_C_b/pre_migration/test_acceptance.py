# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.groupnorm_sc_N_1_HW_C_b:groupnorm_sc_N_1_HW_C_b``.

Every test calls the operation through the ``groupnorm_sc_N_1_HW_C_b_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (the public callable as the Python op defines it today):

    groupnorm_sc_N_1_HW_C_b(input_tensor, num_groups, *, gamma=None, beta=None, eps=1e-5, in_place=False,
                            memory_config=None) -> ttnn.Tensor

* Math: GroupNorm over a channels-last (N, 1, HW, C) tensor. Per image and group of C / num_groups consecutive
  channels, y = (x - mean) / sqrt(var + eps) * gamma[c] + beta[c]; gamma / beta are optional (1, 1, 1, C) tensors.
  Checked against torch GroupNorm on the device's own input values (``_gn_common.reference``), with the golden
  suite's per-dtype tolerances (bf16 0.995 / 0.02, fp32 0.999 / 0.01, bf8b 0.99 / 0.10: PCC >= / rel. RMS <=).
* Support (SUPPORTED minus EXCLUSIONS): bf16, fp32 or bf8b (TILE only) input, TILE or ROW_MAJOR, any HW and C on an
  interleaved (DRAM or L1) input; gamma / beta bf16, fp32 or bf8b (TILE only), ROW_MAJOR or TILE, both or gamma
  only, of one dtype and layout. L1 BLOCK_SHARDED (ROW_MAJOR or COL_MAJOR orientation) or HEIGHT_SHARDED input: bf16
  with bf16 ROW_MAJOR gamma / beta, HW and C multiples of 32, even or ragged shards, in place or not.
* Output: the input's shape and dtype, on the device. Interleaved input -> TILE (whatever the input layout),
  interleaved, DRAM (memory_config None or DRAM) or L1 (memory_config=ttnn.L1_MEMORY_CONFIG). Sharded input -> the
  input's layout, memory layout and shard spec (orientation included), in L1. in_place=True (sharded only) writes the
  result over the input's own buffer and returns a tensor on that buffer. Nothing else is written: out of place, the
  input, gamma and beta keep their values.
* Refusals, before anything is dispatched. ValueError: rank != 4; shape[1] != 1; num_groups < 1 or not dividing C;
  gamma / beta not (1, 1, 1, C); eps not > 0; in_place on an interleaved input; a sharded input with a memory_config
  other than its own. NotImplementedError (UnsupportedAxisValue / ExcludedCell from the support contract, or the
  planner): beta without gamma; gamma and beta of different dtype or layout; an unsupported dtype or memory layout
  (WIDTH_SHARDED); a sharded output asked of an interleaved input; an EXCLUSIONS cell (sharded fp32 / bf8b input,
  sharded with TILE / fp32 / bf8b gamma, sharded with HW or C not a multiple of 32); a shard grid with a core that
  holds no rows; a channel slice whose buffers no core's L1 holds.
* Program cache: one program per call (the source: exactly one ``ttnn.generic_op`` dispatch). A new program for a
  new shape, dtype, layout, placement / shard spec, gamma / beta presence or format, num_groups and output buffer
  type; runtime (a cache hit) for every buffer address and its data (input, gamma, beta, output) and for eps
  (op_design.md: eps is a runtime argument).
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

SOURCE_ENTRY = "ttnn.operations.groupnorm_sc_N_1_HW_C_b:groupnorm_sc_N_1_HW_C_b"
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
        if name.startswith("ttnn.operations.groupnorm_sc_N_1_HW_C_b") or name.startswith(
            "ttnn._ttnn.operations.generic"
        ):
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
                raise AssertionError("native groupnorm_sc_N_1_HW_C_b must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def groupnorm_sc_N_1_HW_C_b_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"groupnorm_sc_N_1_HW_C_b acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import torch  # noqa: E402

from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import TOLERANCES  # noqa: E402
from eval.metrics import check_output  # noqa: E402
from tests.ttnn.unit_tests.operations.groupnorm_sc_N_1_HW_C_b.pre_migration._gn_common import (  # noqa: E402
    B8,
    BF16,
    COL_MAJOR,
    DRAM,
    F32,
    HEIGHT,
    L1,
    RM,
    TILE,
    WIDTH,
    Case,
    assert_holds,
    check_contract,
    explicit_shard,
    input_memory_config,
    prepare,
    reference,
    rel_rms,
)


def _call(op, *args, **kwargs):
    """One accepted call. On the source route it is exactly one ``ttnn.generic_op`` dispatch (the op's contract: one
    program per call, no helper op)."""
    out = op(*args, **kwargs)
    if op.mode == "source":
        assert op.last_dispatches == 1, f"one generic_op dispatch per call, got {op.last_dispatches}"
    return out


def _refused(op, expect_error, error, message, *args, **kwargs):
    with expect_error(error, message):
        op(*args, **kwargs)
    if op.mode == "source":
        assert op.last_dispatches == 0, "a refused call must not dispatch anything"


def _run(op, device, case, **extra):
    """Prepare ``case``, call the op once and check the output contract, the values and the memory effects: out of
    place the input, gamma and beta keep their values; in place the input tensor holds the result."""
    p = prepare(case, device)
    in_address = p.tt_x.buffer_address()
    out = _call(op, *p.args(), **p.kwargs(**extra))
    check_contract(out, case=case, mem=p.mem, expected=p.expected, input_address=in_address)
    if case.in_place:
        assert torch.equal(ttnn.to_torch(p.tt_x), ttnn.to_torch(out)), "in place: the input tensor holds the result"
    elif case.dtype != B8:
        assert_holds(p.tt_x, p.x, "the input")
    if case.affine_dtype != B8:
        for t, host, name in ((p.tt_gamma, p.gamma, "gamma"), (p.tt_beta, p.beta, "beta")):
            if t is not None:
                assert_holds(t, host, name)
    return p, out


def _dev(device, shape, *, dtype=BF16, layout=TILE, mem=DRAM, seed=0):
    g = torch.Generator().manual_seed(seed)
    if dtype == ttnn.uint32:
        t = torch.randint(0, 100, shape, generator=g, dtype=torch.int32)
    else:
        t = torch.randn(shape, generator=g)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=mem)


class _Cache:
    """Program-cache entries counted around the op call only (setup and readback are outside the count). Starts from
    an empty, enabled cache."""

    def __init__(self, device):
        device.enable_program_cache()
        device.clear_program_cache()
        assert device.num_program_cache_entries() == 0, "the program cache did not clear"
        self.device = device

    def entries(self):
        return self.device.num_program_cache_entries()

    def call(self, op, *args, **kwargs):
        before = self.entries()
        out = _call(op, *args, **kwargs)
        return out, self.entries() - before


# --------------------------------------------------------------------------- API: defaults, keywords, scalars


def test_minimal_call_uses_the_defaults(device, groupnorm_sc_N_1_HW_C_b_op):
    """Only (input, num_groups): no gamma / beta, eps = 1e-5, out of place, a DRAM interleaved TILE output. The input's
    group variance (~9e-6) is of the order of eps, so the result shows which eps was applied."""
    case = Case((1, 1, 256, 64), 2, affine="no_affine", std=3e-3)
    p = prepare(case, device)
    out = _call(groupnorm_sc_N_1_HW_C_b_op, p.tt_x, 2)
    check_contract(out, case=case, mem=p.mem, expected=p.expected, input_address=p.tt_x.buffer_address())
    for other in (1e-6, 1e-4):
        assert rel_rms(reference(p.x, 2, eps=other), p.expected) > 0.1, "the test input must tell eps values apart"
    assert_holds(p.tt_x, p.x, "the input")


def test_keyword_arguments_and_an_int_eps(device, groupnorm_sc_N_1_HW_C_b_op):
    """Every argument by keyword, the optional ones at their documented defaults, and eps as the Python int 1 (the
    float 1.0: with var ~ 1 it visibly changes the result)."""
    case = Case((1, 1, 128, 128), 4, eps=1.0)
    p = prepare(case, device)
    assert rel_rms(reference(p.x, 4, p.gamma, p.beta, 1e-5), p.expected) > 0.1
    out = _call(
        groupnorm_sc_N_1_HW_C_b_op,
        input_tensor=p.tt_x,
        num_groups=4,
        gamma=p.tt_gamma,
        beta=p.tt_beta,
        eps=1,
        in_place=False,
        memory_config=None,
    )
    check_contract(out, case=case, mem=p.mem, expected=p.expected, input_address=p.tt_x.buffer_address())


@pytest.mark.parametrize("placement", ["dram_interleaved", "l1_interleaved", "block_sharded"])
def test_an_explicit_default_memory_config_is_the_default(device, groupnorm_sc_N_1_HW_C_b_op, placement):
    """memory_config=ttnn.DRAM_MEMORY_CONFIG on an interleaved input (DRAM or L1: the output goes to DRAM either way),
    and a sharded input's own memory config, place the output exactly as memory_config=None does: the same values,
    bit for bit."""
    op = groupnorm_sc_N_1_HW_C_b_op
    case = {
        "dram_interleaved": Case((1, 1, 256, 320), 32),
        "l1_interleaved": Case((1, 1, 505, 1024), 32, placement="L1"),
        "block_sharded": Case((1, 1, 256, 640), 32, layout=RM, placement=(4, 4)),
    }[placement]
    p = prepare(case, device)
    implicit = _call(op, *p.args(), **p.kwargs())
    explicit = _call(op, *p.args(), **p.kwargs(memory_config=p.mem if p.mem.is_sharded() else DRAM))
    for out in (implicit, explicit):
        check_contract(out, case=case, mem=p.mem, expected=p.expected, input_address=p.tt_x.buffer_address())
    assert torch.equal(ttnn.to_torch(implicit), ttnn.to_torch(explicit))


# --------------------------------------------------------------------------- refusals


def _structural_call(which, device):
    """(args, kwargs) of a call that exactly one structural rule refuses; everything else in it is valid."""
    x = _dev(device, (1, 1, 64, 64))
    gamma = _dev(device, (1, 1, 1, 64), layout=RM, seed=1)
    hs_single = explicit_shard((256, 64), (1, 1), HEIGHT, layout=TILE, device=device)
    calls = {
        "rank_3": lambda: ((_dev(device, (1, 64, 64)), 2), {}),
        "shape1_not_1": lambda: ((_dev(device, (1, 2, 32, 64)), 2), {}),
        "num_groups_not_dividing_c": lambda: ((x, 3), {}),
        "num_groups_zero": lambda: ((x, 0), {}),
        "gamma_shape": lambda: ((x, 2), {"gamma": _dev(device, (1, 1, 1, 32), layout=RM)}),
        "beta_shape": lambda: ((x, 2), {"gamma": gamma, "beta": _dev(device, (1, 1, 1, 128), layout=RM)}),
        "eps_zero": lambda: ((x, 2), {"eps": 0.0}),
        "eps_negative": lambda: ((x, 2), {"eps": -1e-5}),
        "eps_nan": lambda: ((x, 2), {"eps": float("nan")}),
        "in_place_dram_interleaved": lambda: ((x, 2), {"in_place": True}),
        "in_place_l1_interleaved": lambda: ((_dev(device, (1, 1, 64, 64), mem=L1), 2), {"in_place": True}),
        "height_sharded_with_l1_interleaved_output": lambda: (
            (_dev(device, (1, 1, 256, 64), mem=hs_single), 4),
            {"memory_config": L1},
        ),
    }
    if which in calls:
        return calls[which]()
    sharded = Case((1, 1, 256, 256), 8, layout=RM, placement=(2, 2))
    xs = _dev(device, sharded.shape, layout=RM, mem=input_memory_config(sharded, device))
    other_spec = input_memory_config(sharded.but(placement=(4, 4)), device)
    return {
        "sharded_with_dram_output": ((xs, 8), {"memory_config": DRAM}),
        "sharded_with_l1_interleaved_output": ((xs, 8), {"memory_config": L1}),
        "sharded_with_another_shard_spec": ((xs, 8), {"memory_config": other_spec}),
        "sharded_in_place_with_dram_output": ((xs, 8), {"in_place": True, "memory_config": DRAM}),
    }[which]


@pytest.mark.parametrize(
    "which, message",
    [
        ("rank_3", r"(?i)rank"),
        ("shape1_not_1", r"(?i)shape\[1\]"),
        ("num_groups_not_dividing_c", r"(?i)num_groups"),
        ("num_groups_zero", r"(?i)num_groups"),
        ("gamma_shape", r"(?i)gamma"),
        ("beta_shape", r"(?i)beta"),
        ("eps_zero", r"(?i)eps"),
        ("eps_negative", r"(?i)eps"),
        ("eps_nan", r"(?i)eps"),
        ("in_place_dram_interleaved", r"(?i)in_place"),
        ("in_place_l1_interleaved", r"(?i)in_place"),
        ("sharded_with_dram_output", r"(?i)memory_config"),
        ("sharded_with_l1_interleaved_output", r"(?i)memory_config"),
        ("sharded_with_another_shard_spec", r"(?i)memory_config"),
        ("sharded_in_place_with_dram_output", r"(?i)memory_config"),
        ("height_sharded_with_l1_interleaved_output", r"(?i)memory_config"),
    ],
)
def test_structural_refusals_raise_value_error(device, groupnorm_sc_N_1_HW_C_b_op, expect_error, which, message):
    args, kwargs = _structural_call(which, device)
    _refused(groupnorm_sc_N_1_HW_C_b_op, expect_error, ValueError, message, *args, **kwargs)


def test_num_groups_must_be_an_int(device, groupnorm_sc_N_1_HW_C_b_op, expect_error):
    """A float num_groups is refused, naming num_groups (the source's ValueError; a typed binding's TypeError is the
    same refusal)."""
    _refused(
        groupnorm_sc_N_1_HW_C_b_op,
        expect_error,
        (ValueError, TypeError),
        r"(?i)num_groups",
        _dev(device, (1, 1, 64, 64)),
        2.0,
    )


def _support_refusal_call(which, device):
    """(args, kwargs) of a structurally valid call outside the support contract."""
    x = _dev(device, (1, 1, 64, 64))
    bf16_rm = _dev(device, (1, 1, 1, 64), layout=RM, seed=1)
    if which == "beta_without_gamma":
        return (x, 2), {"beta": bf16_rm}
    if which == "gamma_beta_dtypes_differ":
        return (x, 2), {"gamma": bf16_rm, "beta": _dev(device, (1, 1, 1, 64), dtype=F32, layout=RM, seed=2)}
    if which == "gamma_beta_layouts_differ":
        return (x, 2), {"gamma": bf16_rm, "beta": _dev(device, (1, 1, 1, 64), layout=TILE, seed=2)}
    if which == "uint32_input":
        return (_dev(device, (1, 1, 64, 64), dtype=ttnn.uint32), 2), {}
    if which == "width_sharded_input":
        mem = explicit_shard((32, 32), (2, 1), WIDTH, layout=TILE, device=device)
        return (_dev(device, (1, 1, 32, 64), mem=mem), 2), {}
    if which == "sharded_output_from_interleaved_input":
        return (x, 2), {"memory_config": input_memory_config(Case((1, 1, 64, 64), 2, placement=(2, 2)), device)}
    if which == "height_sharded_sparse_grid":
        # 4 shards of 1024 rows on a 4x2 grid: four cores hold no rows.
        mem = explicit_shard((1024, 32), (4, 2), HEIGHT, layout=RM)
        return (_dev(device, (1, 1, 4096, 32), layout=RM, mem=mem), 8), {}
    if which == "channel_slice_exceeds_l1":
        # G = 1 makes all 512 channel tiles one statistic slice: one tile row of it alone is 1 MB of bf16.
        return (_dev(device, (1, 1, 32, 16384)), 1), {}
    excluded = {
        "block_sharded_fp32_input": (Case((1, 1, 256, 256), 8, dtype=F32, placement=(2, 2)), None),
        "height_sharded_bf8b_input": (Case((1, 1, 256, 64), 4, dtype=B8, placement=(1, 1, "HS")), None),
        "block_sharded_tile_gamma": (Case((1, 1, 256, 256), 8, layout=RM, placement=(2, 2)), (BF16, TILE)),
        "height_sharded_fp32_gamma": (Case((1, 1, 256, 64), 4, layout=RM, placement=(1, 1, "HS")), (F32, RM)),
        "block_sharded_hw_non_aligned": (Case((1, 1, 1000, 256), 8, layout=RM, placement=(4, 4)), None),
    }
    case, affine = excluded[which]
    xs = _dev(device, case.shape, dtype=case.dtype, layout=case.layout, mem=input_memory_config(case, device))
    kwargs = {}
    if affine is not None:
        C = case.shape[-1]
        kwargs["gamma"] = _dev(device, (1, 1, 1, C), dtype=affine[0], layout=affine[1], seed=1)
        kwargs["beta"] = _dev(device, (1, 1, 1, C), dtype=affine[0], layout=affine[1], seed=2)
    return (xs, case.num_groups), kwargs


@pytest.mark.parametrize(
    "which, message",
    [
        ("beta_without_gamma", r"(?i)beta"),
        ("gamma_beta_dtypes_differ", r"(?i)gamma.*beta"),
        ("gamma_beta_layouts_differ", r"(?i)gamma.*beta"),
        ("uint32_input", r"(?i)dtype"),
        ("width_sharded_input", r"(?i)WIDTH_SHARDED"),
        ("sharded_output_from_interleaved_input", r"(?i)out_mem|memory.?config"),
        ("block_sharded_fp32_input", r"(?i)unsupported"),
        ("height_sharded_bf8b_input", r"(?i)unsupported"),
        ("block_sharded_tile_gamma", r"(?i)unsupported"),
        ("height_sharded_fp32_gamma", r"(?i)unsupported"),
        ("block_sharded_hw_non_aligned", r"(?i)unsupported"),
        ("height_sharded_sparse_grid", r"(?i)sparse"),
        ("channel_slice_exceeds_l1", r"(?i)feasible"),
    ],
)
def test_support_refusals_raise_not_implemented(device, groupnorm_sc_N_1_HW_C_b_op, expect_error, which, message):
    """Outside SUPPORTED, an EXCLUSIONS cell, or a plan no core fits: NotImplementedError (the source's
    UnsupportedAxisValue / ExcludedCell subclass it), before anything is dispatched."""
    args, kwargs = _support_refusal_call(which, device)
    _refused(groupnorm_sc_N_1_HW_C_b_op, expect_error, NotImplementedError, message, *args, **kwargs)


# --------------------------------------------------------------------------- program cache


FRESH_BUFFER_CASES = [
    pytest.param(Case((1, 1, 256, 320), 32), id="dram_tile"),
    pytest.param(Case((2, 1, 100, 128), 4, layout=RM, affine="gamma_only"), id="dram_rm_hw_non_aligned_gamma_only"),
    pytest.param(Case((1, 1, 505, 1024), 32, placement="L1", out_l1=True), id="l1_in_l1_out"),
    pytest.param(Case((1, 1, 256, 640), 32, layout=RM, placement=(4, 4)), id="block_sharded_rm"),
    pytest.param(Case((1, 1, 256, 640), 32, placement=(4, 4), in_place=True), id="block_sharded_tile_in_place"),
    pytest.param(
        Case((1, 1, 2048, 128), 16, layout=RM, placement=(8, 8, "HS"), in_place=True), id="height_sharded_rm_in_place"
    ),
    pytest.param(Case((1, 1, 480, 256), 16, placement=(5, 4, "COL")), id="block_sharded_col_major_tile"),
]


@pytest.mark.parametrize("case", FRESH_BUFFER_CASES)
def test_cache_hits_on_fresh_buffers(device, groupnorm_sc_N_1_HW_C_b_op, case):
    """A -> A -> new A -> new A. The first call compiles the one program; the same call again and calls on fresh tensors
    (other data, other addresses, the earlier tensors kept alive) reuse it. Every result follows its own call's input,
    gamma and beta, and no hit writes an earlier call's buffers."""
    op = groupnorm_sc_N_1_HW_C_b_op
    cache = _Cache(device)
    first = prepare(case, device)
    in_address = first.tt_x.buffer_address()
    out1, d = cache.call(op, *first.args(), **first.kwargs())
    assert d == 1, f"the first call compiles one program, got {d} new entries"
    check_contract(out1, case=case, mem=first.mem, expected=first.expected, input_address=in_address)
    result1 = ttnn.to_torch(out1)

    # A -> A: the same tensors (in place: the input now holds result 1, so the call normalizes that).
    out2, d = cache.call(op, *first.args(), **first.kwargs())
    assert d == 0, f"the same call again must reuse the program, got {d} new entries"
    if case.in_place:
        expected2 = reference(result1.float(), case.num_groups, first.gamma, first.beta, case.eps)
        check_contract(out2, case=case, mem=first.mem, expected=expected2, input_address=in_address)
    else:
        assert out2.buffer_address() != out1.buffer_address(), "each out-of-place call allocates its own output"
        assert torch.equal(ttnn.to_torch(out2), result1), "the same inputs must give the same result"
    result2 = ttnn.to_torch(out2)

    held, inputs_seen = [first, out1, out2], {in_address}
    outputs_seen = {out1.buffer_address(), out2.buffer_address()}
    for seed in (1, 2):
        fresh = prepare(case.but(seed=seed), device)
        address = fresh.tt_x.buffer_address()
        assert address not in inputs_seen, "a fresh input must sit at a new address (the earlier ones are alive)"
        if fresh.tt_gamma is not None:
            assert fresh.tt_gamma.buffer_address() != first.tt_gamma.buffer_address()
        inputs_seen.add(address)
        out, d = cache.call(op, *fresh.args(), **fresh.kwargs())
        assert d == 0, f"fresh tensors of the same spec must reuse the program, got {d} new entries"
        check_contract(out, case=fresh.case, mem=fresh.mem, expected=fresh.expected, input_address=address)
        if not case.in_place:
            assert out.buffer_address() not in outputs_seen, "a hit must write its own new output"
            outputs_seen.add(out.buffer_address())
            assert_holds(fresh.tt_x, fresh.x, "the fresh input")
        held += [fresh, out]

    # The hits on fresh tensors left the first call's buffers alone.
    if case.in_place:
        assert torch.equal(ttnn.to_torch(first.tt_x), result2), "a hit wrote the first call's input buffer"
    else:
        assert torch.equal(ttnn.to_torch(out1), result1), "a hit wrote the first call's output buffer"
        assert_holds(first.tt_x, first.x, "the first input")


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(Case((1, 1, 512, 256), 8), id="dram_tile"),
        pytest.param(Case((1, 1, 256, 640), 32, layout=RM, placement=(4, 4)), id="block_sharded_rm"),
    ],
)
def test_cache_eps_is_a_runtime_value(device, groupnorm_sc_N_1_HW_C_b_op, case):
    """eps 1e-5 -> 1.0 -> 1e-5 -> 1.0 on the same tensors. eps is a runtime argument of the program (op_design.md), so
    the first call compiles and every later one reuses it; each result follows its own eps (var ~ 1, so
    rstd = 1/sqrt(var + eps) differs by ~1/sqrt(2) between the two)."""
    op = groupnorm_sc_N_1_HW_C_b_op
    cache = _Cache(device)
    p = prepare(case, device)
    expected = {eps: reference(p.x, case.num_groups, p.gamma, p.beta, eps) for eps in (1e-5, 1.0)}
    assert rel_rms(expected[1.0], expected[1e-5]) > 0.1
    deltas, held = [], []
    for eps in (1e-5, 1.0, 1e-5, 1.0):
        out, d = cache.call(op, *p.args(), **p.kwargs(eps=eps))
        deltas.append(d)
        check_contract(
            out, case=case.but(eps=eps), mem=p.mem, expected=expected[eps], input_address=p.tt_x.buffer_address()
        )
        held.append(out)
    assert deltas == [1, 0, 0, 0], f"one program for every eps, got new entries per call {deltas}"


def test_cache_affine_presence_transitions(device, groupnorm_sc_N_1_HW_C_b_op):
    """absent -> present -> absent, through gamma only: gamma / beta presence selects the program (op_design.md: CT
    HAS_GAMMA / HAS_BETA), so each form compiles once and every return reuses it with that call's fresh tensors."""
    op = groupnorm_sc_N_1_HW_C_b_op
    cache = _Cache(device)
    steps = [
        ("no_affine", 1),
        ("gamma_beta", 1),
        ("no_affine", 0),
        ("gamma_only", 1),
        ("gamma_beta", 0),
        ("gamma_only", 0),
        ("no_affine", 0),
    ]
    held = []
    for i, (affine, want) in enumerate(steps):
        case = Case((1, 1, 256, 320), 32, affine=affine, seed=i)
        p = prepare(case, device)
        out, d = cache.call(op, *p.args(), **p.kwargs())
        assert d == want, f"step {i} ({affine}): expected {want} new programs, got {d}"
        check_contract(out, case=case, mem=p.mem, expected=p.expected, input_address=p.tt_x.buffer_address())
        held.append((p, out))


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"num_groups": 8}, id="num_groups"),
        pytest.param({"layout": RM}, id="input_layout"),
        pytest.param({"dtype": F32}, id="input_dtype"),
        pytest.param({"shape": (1, 1, 512, 128)}, id="shape"),
        pytest.param({"placement": "L1"}, id="input_buffer_type"),
        pytest.param({"out_l1": True}, id="output_buffer_type"),
        pytest.param({"affine_layout": TILE}, id="gamma_beta_layout"),
        pytest.param({"affine_dtype": F32}, id="gamma_beta_dtype"),
    ],
)
def test_cache_program_defining_field(device, groupnorm_sc_N_1_HW_C_b_op, change):
    """A -> B -> A -> B, one field changed, each call on fresh tensors: B compiles its own program, and the returns to A
    and to B reuse theirs with the current tensors."""
    op = groupnorm_sc_N_1_HW_C_b_op
    cache = _Cache(device)
    a = Case((1, 1, 256, 128), 4)
    b = a.but(**change)
    held = []
    for i, (case, want) in enumerate([(a, 1), (b, 1), (a, 0), (b, 0)]):
        case = case.but(seed=i)
        p = prepare(case, device)
        out, d = cache.call(op, *p.args(), **p.kwargs())
        assert d == want, f"call {i} ({'A' if i % 2 == 0 else 'B'}): expected {want} new programs, got {d}"
        check_contract(out, case=case, mem=p.mem, expected=p.expected, input_address=p.tt_x.buffer_address())
        held.append((p, out))


@pytest.mark.parametrize("first_in_place", [False, True], ids=["separate_first", "shared_first"])
def test_cache_in_place_transitions(device, groupnorm_sc_N_1_HW_C_b_op, first_in_place):
    """separate -> shared -> separate -> shared output buffer (and the reverse) on one block-sharded spec, each call on
    fresh tensors. The first call compiles; the first call of the other form may compile its own program; the later
    calls of both forms reuse theirs. In place returns the input's buffer holding the result; out of place a new
    buffer, and the input keeps its values."""
    op = groupnorm_sc_N_1_HW_C_b_op
    cache = _Cache(device)
    order = [first_in_place, not first_in_place] * 2
    deltas, held = [], []
    for i, in_place in enumerate(order):
        case = Case((1, 1, 256, 640), 32, layout=RM, placement=(4, 4), in_place=in_place, seed=i)
        p = prepare(case, device)
        address = p.tt_x.buffer_address()
        out, d = cache.call(op, *p.args(), **p.kwargs())
        deltas.append(d)
        check_contract(out, case=case, mem=p.mem, expected=p.expected, input_address=address)
        if in_place:
            assert torch.equal(ttnn.to_torch(p.tt_x), ttnn.to_torch(out)), "in place: the input tensor holds the result"
        else:
            assert_holds(p.tt_x, p.x, "the input")
        held.append((p, out))
    assert deltas[0] == 1 and deltas[1] in (0, 1) and deltas[2:] == [0, 0], f"new entries per call {deltas}"


def test_cache_refusals_between_valid_calls(device, groupnorm_sc_N_1_HW_C_b_op, expect_error):
    """valid -> invalid (x4) -> valid: a warmed op still refuses each invalid call before anything is compiled or
    dispatched, and the next valid call reuses the warm program on fresh tensors."""
    op = groupnorm_sc_N_1_HW_C_b_op
    cache = _Cache(device)
    case = Case((1, 1, 256, 320), 32)
    p = prepare(case, device)
    out, d = cache.call(op, *p.args(), **p.kwargs())
    assert d == 1
    check_contract(out, case=case, mem=p.mem, expected=p.expected, input_address=p.tt_x.buffer_address())
    refusals = [
        ((p.tt_x, 32), p.kwargs(eps=0.0), ValueError, r"(?i)eps"),
        ((p.tt_x, 32), p.kwargs(in_place=True), ValueError, r"(?i)in_place"),
        ((p.tt_x, 3), p.kwargs(), ValueError, r"(?i)num_groups"),
        ((p.tt_x, 32), p.kwargs(gamma=None), NotImplementedError, r"(?i)beta"),
    ]
    for args, kwargs, error, message in refusals:
        before = cache.entries()
        _refused(op, expect_error, error, message, *args, **kwargs)
        assert cache.entries() == before, "a refused call must not compile anything"
    fresh = prepare(case.but(seed=1), device)
    out2, d = cache.call(op, *fresh.args(), **fresh.kwargs())
    assert d == 0, f"the call after the refusals must reuse the warm program, got {d} new entries"
    check_contract(
        out2, case=fresh.case, mem=fresh.mem, expected=fresh.expected, input_address=fresh.tt_x.buffer_address()
    )


# --------------------------------------------------------------------------- planner branches and placements

# One HEIGHT_SHARDED input with COL_MAJOR orientation: 12 shards of 64 rows down the columns of a 3x4 grid.
_HS_COL_MAJOR_3X4 = explicit_shard((64, 64), (3, 4), HEIGHT, layout=RM, orientation=COL_MAJOR)

PLANNER_CASES = [
    # DRAM interleaved, bf16, gamma + beta bf16 ROW_MAJOR unless the id says otherwise.
    pytest.param(Case((1, 1, 256, 320), 32), id="cg10_spans_of_two_tiles"),
    pytest.param(Case((1, 1, 1024, 640), 32, layout=RM), id="cg20_rm_tilized_on_device"),
    pytest.param(Case((1, 1, 1024, 32), 8), id="cg4_one_tile_wide"),
    pytest.param(Case((1, 1, 64, 96), 32, layout=RM), id="cg3_odd_group_width_rm"),
    pytest.param(Case((1, 1, 128, 448), 8), id="cg56_seven_tile_span"),
    pytest.param(Case((1, 1, 64, 64), 64), id="cg1_as_many_groups_as_channels"),
    pytest.param(Case((2, 1, 128, 192), 8, layout=RM), id="two_images_cg24_rm"),
    pytest.param(Case((1, 1, 8192, 32), 1), id="combine_fan_in_over_32_cores"),
    pytest.param(Case((1, 1, 64, 4096), 32), id="wide_c_column_slices"),
    pytest.param(Case((1, 1, 16384, 1152), 32), id="refiner_cg36_large"),
    pytest.param(Case((128, 1, 32, 64), 2), id="more_units_than_cores"),
    pytest.param(Case((2, 1, 100, 128), 4, layout=RM), id="hw_non_aligned_rm"),
    pytest.param(Case((1, 1, 5, 640), 32), id="hw_below_16_rows"),
    pytest.param(Case((1, 1, 256, 330), 33), id="c_non_aligned_partial_last_slice"),
    pytest.param(Case((2, 1, 96, 6), 3, layout=RM), id="c_below_16_channels_rm"),
    pytest.param(
        Case((2, 1, 50, 100), 4, dtype=F32, affine_dtype=F32, affine_layout=TILE), id="fp32_hw_and_c_non_aligned"
    ),
    pytest.param(Case((2, 1, 512, 128), 4, dtype=F32, layout=RM, affine_dtype=F32), id="fp32_rm_fp32_gamma_rm"),
    pytest.param(Case((1, 1, 256, 256), 8, dtype=B8, affine_dtype=B8, affine_layout=TILE), id="bf8b_bf8b_gamma"),
    pytest.param(Case((3, 1, 48, 320), 32, dtype=B8), id="bf8b_hw_non_aligned_bf16_gamma"),
    pytest.param(Case((2, 1, 2048, 960), 32, dtype=B8), id="bf8b_two_images_c960"),
    pytest.param(
        Case((2, 1, 4096, 2112), 1, dtype=B8, affine_dtype=B8, affine_layout=TILE), id="bf8b_g1_one_group_of_66_tiles"
    ),
    pytest.param(
        Case((1, 1, 64, 96), 32, layout=RM, affine="gamma_only", affine_dtype=B8, affine_layout=TILE),
        id="bf16_rm_gamma_only_bf8b",
    ),
    pytest.param(Case((1, 1, 256, 320), 32, affine="gamma_only", affine_layout=TILE), id="gamma_only_bf16_tile"),
    pytest.param(Case((2, 1, 128, 192), 8, affine="no_affine"), id="no_affine"),
    pytest.param(Case((1, 1, 505, 1024), 32, placement="L1"), id="l1_interleaved_input_dram_output"),
    pytest.param(Case((1, 1, 1024, 1024), 32, layout=RM, placement="L1", out_l1=True), id="l1_in_l1_out_rm"),
    pytest.param(
        Case((1, 1, 505, 1024), 32, dtype=F32, placement="L1", out_l1=True, affine_dtype=F32, affine_layout=TILE),
        id="fp32_l1_in_l1_out_fp32_gamma_tile",
    ),
    pytest.param(
        Case((1, 1, 505, 1024), 32, dtype=B8, placement="L1", out_l1=True, affine_dtype=B8, affine_layout=TILE),
        id="bf8b_l1_in_l1_out_bf8b_gamma",
    ),
    pytest.param(Case((1, 1, 256, 320), 32, layout=RM, out_l1=True), id="dram_in_l1_out_rm"),
    # L1 sharded, bf16, gamma + beta bf16 ROW_MAJOR.
    pytest.param(Case((1, 1, 256, 640), 32, placement=(4, 4)), id="bs_tile_even_4x4"),
    pytest.param(
        Case((1, 1, 4096, 320), 32, layout=RM, placement=(8, 8), in_place=True), id="bs_rm_narrow_slices_8x8_in_place"
    ),
    pytest.param(Case((1, 1, 4096, 960), 32, placement=(8, 8)), id="bs_tile_padded_last_column_8x8"),
    pytest.param(
        Case((1, 1, 1024, 1280), 32, layout=RM, placement=(8, 7), in_place=True),
        id="bs_rm_padded_last_row_8x7_in_place",
    ),
    pytest.param(
        Case((2, 1, 256, 1280), 32, placement=(8, 3), in_place=True), id="bs_tile_shards_straddle_images_8x3_in_place"
    ),
    pytest.param(Case((1, 1, 1024, 1280), 32, placement=(7, 8)), id="bs_tile_groups_straddle_columns_7x8"),
    pytest.param(Case((2, 1, 1024, 640), 32, layout=RM, placement=(4, 8)), id="bs_rm_two_images_4x8"),
    pytest.param(Case((2, 1, 1024, 512), 32, placement=(8, 4)), id="bs_tile_two_images_8x4"),
    pytest.param(
        Case((1, 1, 2048, 128), 16, layout=RM, placement=(8, 8, "HS"), in_place=True), id="hs_rm_8x8_in_place"
    ),
    pytest.param(Case((2, 1, 384, 64), 8, placement=(4, 3, "HS")), id="hs_tile_unit_wraps_a_grid_row_4x3"),
    pytest.param(
        Case((3, 1, 64, 64), 4, layout=RM, placement=(2, 1, "HS"), in_place=True),
        id="hs_rm_images_straddle_a_core_2x1_in_place",
    ),
    pytest.param(Case((1, 1, 256, 64), 4, placement=(1, 1, "HS")), id="hs_tile_single_core"),
    pytest.param(Case((2, 1, 384, 64), 8, layout=RM, placement=_HS_COL_MAJOR_3X4), id="hs_rm_col_major_3x4"),
    pytest.param(Case((1, 1, 480, 512), 16, placement=(5, 4, "COL")), id="bs_col_major_tile_5x4"),
    pytest.param(
        Case((1, 1, 1024, 1280), 32, layout=RM, placement=(8, 7, "COL"), in_place=True),
        id="bs_col_major_rm_groups_straddle_rows_8x7_in_place",
    ),
]


@pytest.mark.parametrize("case", PLANNER_CASES)
def test_planner_branch(device, groupnorm_sc_N_1_HW_C_b_op, case):
    """One representative input per planner branch / placement: values, output contract and memory effects."""
    _run(groupnorm_sc_N_1_HW_C_b_op, device, case)


@pytest.mark.parametrize("pad", ["columns", "rows"])
def test_tile_padding_never_reaches_the_result(device, groupnorm_sc_N_1_HW_C_b_op, pad):
    """A TILE input that is a logical view over padded tiles whose padding holds NaN: the padding is unspecified, so it
    must reach neither the statistics nor the logical output."""
    shape, num_groups = ((2, 1, 64, 47), 1) if pad == "columns" else ((2, 1, 100, 128), 4)
    N, _, HW, C = shape
    g = torch.Generator().manual_seed(0)
    x = torch.randn(shape, generator=g).to(torch.bfloat16)
    gamma = torch.randn((1, 1, 1, C), generator=g).to(torch.bfloat16)
    beta = torch.randn((1, 1, 1, C), generator=g).to(torch.bfloat16)
    Hp, Cp = -(-HW // 32) * 32, -(-C // 32) * 32
    padded = torch.full((N, 1, Hp, Cp), float("nan"), dtype=torch.bfloat16)
    padded[:, :, :HW, :C] = x
    tt_x = ttnn.from_torch(padded, dtype=BF16, layout=TILE, device=device, memory_config=DRAM)
    tt_x = ttnn.reshape(tt_x, [N, 1, HW, C], [N, 1, Hp, Cp])
    assert tuple(tt_x.shape) == shape
    out = _call(
        groupnorm_sc_N_1_HW_C_b_op,
        tt_x,
        num_groups,
        gamma=ttnn.from_torch(gamma, dtype=BF16, layout=RM, device=device),
        beta=ttnn.from_torch(beta, dtype=BF16, layout=RM, device=device),
    )
    check_contract(out, case=Case(shape, num_groups), mem=DRAM, expected=reference(x, num_groups, gamma, beta))


@pytest.mark.parametrize(
    "shape, num_groups, layout, bar",
    [
        pytest.param((1, 1, 32, 128), 4, TILE, 0.005, id="one_core_per_unit_32x128_g4"),
        pytest.param((1, 1, 4096, 320), 32, TILE, 0.002, id="many_cores_4096x320_g32"),
        pytest.param((2, 1, 1024, 640), 32, RM, 0.0025, id="rm_two_images_1024x640_g32"),
    ],
)
def test_fp32_statistics_with_a_far_first_sample(device, groupnorm_sc_N_1_HW_C_b_op, shape, num_groups, layout, bar):
    """Float32, N(0, 1), every group's first sample (image row 0, the group's first channel) at +3 sigma: a statistic
    taken relative to a sample far from the group mean cancels, and any fp32 -> tf32 truncation of the moments shows.
    The source holds these to the relative-RMS bars of its own precision tests (Refinement 13: the golden
    1x1x32x128 G4 fp32 cell had regressed past 0.01), tighter than the golden fp32 bar."""
    N, _, _, C = shape
    Cg = C // num_groups
    x = torch.randn(shape, generator=torch.Generator().manual_seed(1))
    for n in range(N):
        x[n, 0, 0, ::Cg] = 3.0
    expected = reference(x, num_groups)
    tt_x = ttnn.from_torch(x, dtype=F32, layout=layout, device=device, memory_config=DRAM)
    out = _call(groupnorm_sc_N_1_HW_C_b_op, tt_x, num_groups)
    case = Case(shape, num_groups, dtype=F32, layout=layout, affine="no_affine")
    check_contract(
        out, case=case, mem=DRAM, expected=expected, input_address=tt_x.buffer_address(), tolerance=(0.999, bar)
    )
    assert_holds(tt_x, x, "the input")


@pytest.mark.parametrize("layout", [TILE, RM], ids=["tile", "rm"])
def test_structured_groups(device, groupnorm_sc_N_1_HW_C_b_op, layout):
    """Groups whose values vary along one axis only, and a constant group: group 0 is constant (variance 0: the output
    is beta), group 1 varies with the row only, group 2 with the channel only, group 3 is random. A statistic reduced
    over the wrong axis, or a variance that is not exactly 0 for a constant group, shows here."""
    N, HW, C, G = 2, 64, 128, 4
    Cg = C // G
    g = torch.Generator().manual_seed(0)
    x = torch.empty((N, 1, HW, C))
    x[..., 0:Cg] = 0.75
    x[..., Cg : 2 * Cg] = (torch.arange(HW).float() / 8).view(1, 1, HW, 1)
    x[..., 2 * Cg : 3 * Cg] = (torch.arange(Cg).float() / 8).view(1, 1, 1, Cg)
    x[..., 3 * Cg :] = torch.randn((N, 1, HW, Cg), generator=g)
    x = x.to(torch.bfloat16)
    gamma = torch.randn((1, 1, 1, C), generator=g).to(torch.bfloat16)
    beta = torch.randn((1, 1, 1, C), generator=g).to(torch.bfloat16)
    expected = reference(x, G, gamma, beta)
    tt_x = ttnn.from_torch(x, dtype=BF16, layout=layout, device=device, memory_config=DRAM)
    out = _call(
        groupnorm_sc_N_1_HW_C_b_op,
        tt_x,
        G,
        gamma=ttnn.from_torch(gamma, dtype=BF16, layout=RM, device=device),
        beta=ttnn.from_torch(beta, dtype=BF16, layout=RM, device=device),
    )
    case = Case((N, 1, HW, C), G, layout=layout)
    check_contract(out, case=case, mem=DRAM, expected=expected, input_address=tt_x.buffer_address())
    got = ttnn.to_torch(out).float()
    constant = got[..., 0:Cg]
    assert torch.allclose(
        constant, beta.float()[..., 0:Cg].expand_as(constant), atol=0.02
    ), "a constant group gives beta"


def test_an_l1_output_larger_than_l1_is_refused(device, groupnorm_sc_N_1_HW_C_b_op, expect_error):
    """memory_config=ttnn.L1_MEMORY_CONFIG for an output larger than the whole L1 (the golden suite's largest input,
    28 x 6360 x 768 bf16, 273 MB): the output allocation refuses it (RuntimeError, out of memory), nothing is
    dispatched, and the device then runs the next call normally."""
    op = groupnorm_sc_N_1_HW_C_b_op
    shape = (28, 1, 6360, 768)
    tt_x = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), BF16, TILE, device, DRAM)
    _refused(op, expect_error, RuntimeError, r"(?i)out of memory|not enough space", tt_x, 32, memory_config=L1)
    del tt_x
    case = Case((1, 1, 256, 320), 32, out_l1=True)
    _run(op, device, case)


# --------------------------------------------------------------------------- integration


@pytest.mark.parametrize("consumer", ["silu", "groupnorm_again"])
def test_the_output_feeds_the_next_op(device, groupnorm_sc_N_1_HW_C_b_op, consumer):
    """The output (TILE, DRAM, HW % 32 = 4: padded tile rows) as the next op's input: ttnn.silu (the U-Net pattern),
    and this op again with other groups and no affine."""
    op = groupnorm_sc_N_1_HW_C_b_op
    case = Case((2, 1, 100, 128), 4, layout=RM)
    p, out = _run(op, device, case)
    if consumer == "silu":
        y = ttnn.silu(out)
        expected = torch.nn.functional.silu(p.expected)
    else:
        y = _call(op, out, 8)
        expected = reference(ttnn.to_torch(out).float(), 8)
    check_output(y, expected, shape=list(case.shape), dtype=BF16, expected_layout=TILE, tolerance=TOLERANCES[BF16])
