# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.a2a_wkv_b2:a2a_wkv_b2``.

Every test calls the operation through the ``a2a_wkv_b2_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (``a2a_wkv_b2(input_tensor, weight, *, cluster_axis=1, num_links=2,
compute_kernel_config=None) -> ttnn.Tensor``), a fused all-to-all (sequence- to head-sharded) plus per-head
wkv_b2 projection on a 4-chip ring along ``cluster_axis``. For chip r of its ring, with attn_j the input of ring
chip j:  out_r[0, h, T*j + t, :] = attn_j[0, H/n*r + h, t, :] @ W[0, H/n*r + h, :, :].

* Inputs, per chip: attn exactly [1, 96, 160, 512] bfloat16 ROW_MAJOR DRAM-interleaved (distinct per chip);
  W exactly [1, 96, 512, 128] bfloat8_b TILE DRAM-interleaved (replicated). ``compute_kernel_config=None`` means
  HiFi2 / fp32_dest_acc_en=False / math_approx_mode=False; fp32_dest_acc_en must be False; math_fidelity is free.
* Output: a new tensor [1, 24, 640, 128] per chip, bfloat8_b, TILE, L1 interleaved, on the same mesh;
  inputs are not modified. Source: one ``ttnn.generic_op`` per call. Accuracy: golden PCC 0.9995 over all
  chips (fp64 torch reference from the device's bfloat8_b W) plus a uniform-scale bound.
* Refusals (before any dispatch): unsupported dtype/layout/weight_dtype/fp32_dest_acc_en ->
  ``UnsupportedAxisValue`` (a ``NotImplementedError``); wrong attn or W shape, cluster_axis out of range,
  ring axis not 4 chips long, attn or W not DRAM interleaved -> ``ValueError``; num_links != 2 ->
  ``NotImplementedError``. Unreachable through the public inputs today: T % 32 (attn shape is fixed at
  T=160), W/attn mismatch and H % n (both shapes are fixed), "W must be TILE_LAYOUT" (bfloat8_b W is always
  TILE, other W dtypes are refused first), ``ExcludedCell`` (EXCLUSIONS is empty).
* Program cache: the first call adds one program; fresh buffers/data hit; ``None`` and the explicit default
  compute config share one program; math_fidelity selects a program (HiFi2 -> HiFi4 -> HiFi2 = miss, miss,
  hit); a refused call adds nothing and leaves the warmed program usable. Back-to-back calls are
  bit-identical (no cross-call state leaks) and the op replays correctly inside a trace.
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

SOURCE_ENTRY = "ttnn.operations.a2a_wkv_b2:a2a_wkv_b2"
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
        if name.startswith("ttnn.operations.a2a_wkv_b2") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native a2a_wkv_b2 must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def a2a_wkv_b2_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"a2a_wkv_b2 acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import torch  # noqa: E402

from tests.ttnn.unit_tests.operations.a2a_wkv_b2.pre_migration.a2a_pm_common import (  # noqa: E402
    CLUSTER_AXIS,
    MESH_PARAMS,
    NUM_LINKS,
    TRACE_MESH_PARAMS,
    addresses,
    assert_inputs_untouched,
    check_output,
    compute_config,
    host_attn,
    make_case,
    read_back,
)


def _rewrite_attn(mesh_device, case, seed):
    """Write new per-chip attn data into the case's existing device buffer (same address)."""
    new = host_attn(mesh_device, seed)
    shards = [ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT) for t in new]
    before = addresses(case.attn_tt)
    ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, mesh_device.shape), case.attn_tt)
    assert addresses(case.attn_tt) == before
    case.chips, case._expected = new, None


def _mesh(fn):
    for mark in reversed(MESH_PARAMS):
        fn = mark(fn)
    return fn


def _trace_mesh(fn):
    for mark in reversed(TRACE_MESH_PARAMS):
        fn = mark(fn)
    return fn


def _assert_dispatches(op, expected):
    """Source route: how many ttnn.generic_op calls the last call made (the native route makes none)."""
    if op.mode == "source":
        assert op.last_dispatches == expected, f"source made {op.last_dispatches} generic_op calls, expected {expected}"


# ---- API, output contract, memory effects ---------------------------------------------------------------------


@_mesh
def test_defaults_output_contract(mesh_device, a2a_wkv_b2_op, program_cache):
    """All keyword defaults. Output metadata/placement/values on every chip; inputs untouched; output is a new
    allocation distinct from both inputs."""
    case = make_case(mesh_device, seed=0)
    case.expected(mesh_device)
    out, added = program_cache.call(a2a_wkv_b2_op, case.attn_tt, case.w_tt)
    _assert_dispatches(a2a_wkv_b2_op, 1)
    # One fused program on a cold cache (the source's single generic_op; the port's single device operation).
    assert added == 1, f"cold call added {added} program-cache entries"
    assert isinstance(out, ttnn.Tensor)
    assert out.device() is not None and tuple(out.device().shape) == tuple(mesh_device.shape)
    check_output(out, case, mesh_device)
    # The output is L1, the inputs DRAM: a new allocation that cannot alias either input.
    assert out.memory_config().buffer_type == ttnn.BufferType.L1
    assert_inputs_untouched(case)


@_mesh
@pytest.mark.parametrize(
    "scale, kwargs",
    [
        (1.0, {"cluster_axis": CLUSTER_AXIS}),
        (1.0, {"num_links": NUM_LINKS}),
        (0.01, {"cluster_axis": CLUSTER_AXIS, "num_links": NUM_LINKS, "compute_kernel_config": compute_config()}),
        (8.0, {"compute_kernel_config": compute_config()}),
    ],
    ids=["kw_cluster_axis", "kw_num_links", "all_kwargs_small_values", "explicit_config_large_values"],
)
def test_keywords_and_value_ranges(mesh_device, a2a_wkv_b2_op, scale, kwargs):
    """Each keyword passed explicitly (same meaning as the default), with small and large attn magnitudes:
    a scale or precision mishandling shows up against the fp64 reference."""
    case = make_case(mesh_device, seed=1, scale=scale)
    out = a2a_wkv_b2_op(case.attn_tt, case.w_tt, **kwargs)
    _assert_dispatches(a2a_wkv_b2_op, 1)
    check_output(out, case, mesh_device)
    assert_inputs_untouched(case)


@_mesh
def test_math_fidelity_hifi4(mesh_device, a2a_wkv_b2_op):
    """math_fidelity is not a validated axis: HiFi4 is accepted and must be at least as accurate."""
    case = make_case(mesh_device, seed=2)
    out = a2a_wkv_b2_op(case.attn_tt, case.w_tt, compute_kernel_config=compute_config(ttnn.MathFidelity.HiFi4))
    check_output(out, case, mesh_device)


# ---- program cache -----------------------------------------------------------------------------------------


@_mesh
def test_cache_miss_then_hits_on_fresh_buffers(mesh_device, a2a_wkv_b2_op, program_cache):
    """A -> new A -> new A: same metadata, new attn AND new W (different data, different live addresses), all
    kept alive. Buffer addresses are runtime state: the warmed program must be reused and must read the current
    inputs and write the current output."""
    cases, outs = [], []
    for i, seed in enumerate((10, 11, 12)):
        case = make_case(mesh_device, seed=seed)
        case.expected(mesh_device)  # reference/readback before the measured call
        out, added = program_cache.call(a2a_wkv_b2_op, case.attn_tt, case.w_tt)
        _assert_dispatches(a2a_wkv_b2_op, 1)
        assert added == (1 if i == 0 else 0), f"call {i}: added {added} cache entries"
        cases.append(case)
        outs.append(out)
    for prev, cur in zip(cases, cases[1:]):
        assert set(addresses(prev.attn_tt)).isdisjoint(addresses(cur.attn_tt))
        assert set(addresses(prev.w_tt)).isdisjoint(addresses(cur.w_tt))
    for prev, cur in zip(outs, outs[1:]):
        assert set(addresses(prev)).isdisjoint(addresses(cur)), "live outputs share a buffer"
    for case, out in zip(cases, outs):
        check_output(out, case, mesh_device)
        assert_inputs_untouched(case)
    assert program_cache.entries() == 1


@_mesh
def test_cache_hit_same_buffers_new_data(mesh_device, a2a_wkv_b2_op, program_cache):
    """A -> A with the same input buffers rewritten in place: the hit must read the new contents."""
    case = make_case(mesh_device, seed=20)
    out1, added1 = program_cache.call(a2a_wkv_b2_op, case.attn_tt, case.w_tt)
    check_output(out1, case, mesh_device)
    _rewrite_attn(mesh_device, case, 21)
    out2, added2 = program_cache.call(a2a_wkv_b2_op, case.attn_tt, case.w_tt)
    assert (added1, added2) == (1, 0)
    check_output(out2, case, mesh_device)


@_mesh
def test_cache_none_config_equals_explicit_default(mesh_device, a2a_wkv_b2_op, program_cache):
    """compute_kernel_config=None means the default HiFi2 config: None -> explicit default -> None share one
    program."""
    seq = [None, compute_config(), None]
    for i, cfg in enumerate(seq):
        case = make_case(mesh_device, seed=30 + i)
        kwargs = {} if cfg is None else {"compute_kernel_config": cfg}
        out, added = program_cache.call(a2a_wkv_b2_op, case.attn_tt, case.w_tt, **kwargs)
        assert added == (1 if i == 0 else 0), f"step {i}: added {added}"
        check_output(out, case, mesh_device)


@_mesh
def test_cache_math_fidelity_a_b_a(mesh_device, a2a_wkv_b2_op, program_cache):
    """math_fidelity is compiled into the matmul kernel: HiFi2 -> HiFi4 -> HiFi2 is miss, miss, hit, and each
    call follows its own config and current inputs."""
    seq = [ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi2]
    expected_added = [1, 1, 0]
    for i, fid in enumerate(seq):
        case = make_case(mesh_device, seed=40 + i)
        out, added = program_cache.call(
            a2a_wkv_b2_op, case.attn_tt, case.w_tt, compute_kernel_config=compute_config(fid)
        )
        assert added == expected_added[i], f"step {i} ({fid}): added {added}"
        check_output(out, case, mesh_device)
    assert program_cache.entries() == 2


@_mesh
def test_valid_invalid_valid(mesh_device, a2a_wkv_b2_op, program_cache, expect_error):
    """A warmed op still refuses invalid calls (without dispatching or adding programs) and the next valid call
    hits and is correct."""
    case = make_case(mesh_device, seed=50)
    out, added = program_cache.call(a2a_wkv_b2_op, case.attn_tt, case.w_tt)
    assert added == 1
    check_output(out, case, mesh_device)

    before = program_cache.entries()
    with expect_error(NotImplementedError, "num_links"):
        a2a_wkv_b2_op(case.attn_tt, case.w_tt, num_links=1)
    _assert_dispatches(a2a_wkv_b2_op, 0)
    assert program_cache.entries() == before
    attn_l1 = ttnn.to_memory_config(case.attn_tt, ttnn.L1_MEMORY_CONFIG)
    before_l1 = program_cache.entries()  # to_memory_config may add its own program
    with expect_error(ValueError, "(?i)DRAM"):
        a2a_wkv_b2_op(attn_l1, case.w_tt)
    _assert_dispatches(a2a_wkv_b2_op, 0)
    assert program_cache.entries() == before_l1
    ttnn.deallocate(attn_l1)

    case2 = make_case(mesh_device, seed=51)
    case2.expected(mesh_device)
    out2, added2 = program_cache.call(a2a_wkv_b2_op, case2.attn_tt, case2.w_tt)
    assert added2 == 0, f"valid call after refusals added {added2}"
    check_output(out2, case2, mesh_device)


# ---- cross-call state and trace ----------------------------------------------------------------------------


@_mesh
def test_back_to_back_bit_identical(mesh_device, a2a_wkv_b2_op):
    """Two input sets called alternately: each call matches its reference and is bit-identical to the first
    call on the same inputs (semaphores/counters reset, no data leaking between calls, no arrival-order
    dependence)."""
    sets = [make_case(mesh_device, seed=s) for s in (60, 61)]
    first = []
    for case in sets:
        out = a2a_wkv_b2_op(case.attn_tt, case.w_tt)
        first.append(check_output(out, case, mesh_device))
        ttnn.deallocate(out)
    for i in range(6):
        k = i % 2
        out = a2a_wkv_b2_op(sets[k].attn_tt, sets[k].w_tt)
        got = read_back(out)
        ttnn.deallocate(out)
        for chip, (a, b) in enumerate(zip(got, first[k])):
            assert torch.equal(a, b), f"call {i}: chip {chip} differs from the first call on input set {k}"


@_trace_mesh
def test_trace_replay_follows_input_buffer(mesh_device, a2a_wkv_b2_op):
    """Captured in a trace (as the model runs it): replay matches eager bit for bit, and after the input buffer
    is rewritten in place a replay computes from the new data."""
    case = make_case(mesh_device, seed=70)
    eager = a2a_wkv_b2_op(case.attn_tt, case.w_tt)  # compile + any one-time setup, outside the trace
    eager_host = check_output(eager, case, mesh_device)
    ttnn.deallocate(eager)

    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = a2a_wkv_b2_op(case.attn_tt, case.w_tt)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    try:
        for replay in range(2):
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            for chip, (a, b) in enumerate(zip(read_back(traced), eager_host)):
                assert torch.equal(a, b), f"replay {replay}: chip {chip} differs from eager"
        _rewrite_attn(mesh_device, case, 71)
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        check_output(traced, case, mesh_device)
    finally:
        ttnn.release_trace(mesh_device, tid)


# ---- refusals ----------------------------------------------------------------------------------------------

_BAD_INPUTS = [
    # (id, make_case overrides, call kwargs, exception, message regex)
    ("attn_tokens_128", {"attn_shape": (1, 96, 128, 512)}, {}, ValueError, "(?i)attn|input"),
    ("attn_latent_256", {"attn_shape": (1, 96, 160, 256)}, {}, ValueError, "(?i)attn|input"),
    ("attn_heads_92", {"attn_shape": (1, 92, 160, 512)}, {}, ValueError, "(?i)attn|input"),
    ("w_heads_24", {"w_shape": (1, 24, 512, 128)}, {}, ValueError, "(?i)\\bW\\b|weight"),
    ("w_v_64", {"w_shape": (1, 96, 512, 64)}, {}, ValueError, "(?i)\\bW\\b|weight"),
    ("cluster_axis_2", {}, {"cluster_axis": 2}, ValueError, "cluster_axis"),
    ("cluster_axis_neg1", {}, {"cluster_axis": -1}, ValueError, "cluster_axis"),
    ("ring_axis_not_4", {}, {"cluster_axis": 1 - CLUSTER_AXIS}, ValueError, "(?i)4 chips|ring|axis"),
    ("attn_in_l1", {"attn_mem": ttnn.L1_MEMORY_CONFIG}, {}, ValueError, "(?i)attn.*DRAM|DRAM"),
    ("w_in_l1", {"w_mem": ttnn.L1_MEMORY_CONFIG}, {}, ValueError, "(?i)DRAM"),
    ("num_links_1", {}, {"num_links": 1}, NotImplementedError, "num_links"),
    ("num_links_3", {}, {"num_links": 3}, NotImplementedError, "num_links"),
    ("attn_float32", {"attn_dtype": ttnn.float32}, {}, NotImplementedError, "dtype"),
    ("attn_tile_layout", {"attn_layout": ttnn.TILE_LAYOUT}, {}, NotImplementedError, "layout"),
    ("w_bfloat16", {"w_dtype": ttnn.bfloat16}, {}, NotImplementedError, "weight_dtype|dtype"),
    (
        "fp32_dest_acc",
        {},
        {"compute_kernel_config": compute_config(fp32_dest_acc_en=True)},
        NotImplementedError,
        "fp32_dest_acc_en",
    ),
]


@_mesh
@pytest.mark.parametrize("overrides, kwargs, exc, message", [pytest.param(*c[1:], id=c[0]) for c in _BAD_INPUTS])
def test_refused(mesh_device, a2a_wkv_b2_op, program_cache, expect_error, overrides, kwargs, exc, message):
    """Every current refusal, one fault at a time, raised before anything is dispatched or compiled."""
    case = make_case(mesh_device, seed=80, **overrides)
    before = program_cache.entries()
    with expect_error(exc, message):
        a2a_wkv_b2_op(case.attn_tt, case.w_tt, **kwargs)
    _assert_dispatches(a2a_wkv_b2_op, 0)
    assert program_cache.entries() == before, "a refused call compiled a program"
