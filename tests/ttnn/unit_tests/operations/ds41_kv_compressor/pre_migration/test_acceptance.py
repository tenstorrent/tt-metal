# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.ds41_kv_compressor:ds41_kv_compressor``.

Every test calls the operation through the ``ds41_kv_compressor_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract (golden/ds41_kv_compressor.txt, op_design.md "Parameters" / "Tensors"):
    latent, records = ds41_kv_compressor(p, norm_weight, cos, sin, *, valid, eps, bf16_rounding="rne",
                                         compute_kernel_config=None)
    p            [1, 1, rows, 512 * ratio] float32 TILE DRAM interleaved; rows in {256, 512, 640, 1024}, width 1024
                 (ratio 2: [kv | gate], pair pool) or 512 (ratio 1)
    norm_weight  [1, 1, 1, 512] bfloat16 ROW_MAJOR DRAM interleaved
    cos, sin     [1, 1, n, 64] bfloat16 TILE DRAM interleaved, n = rows / ratio
    valid        int in [0, n]; eps > 0; bf16_rounding "rne"; compute config fp32_dest_acc_en=True, no approx mode
    -> latent [1, 1, n, 512] bfloat16 TILE DRAM interleaved (rows >= valid: any content)
       records [1, 1, n, 320] uint8 ROW_MAJOR DRAM interleaved (rows >= valid: all zero); fresh buffers, inputs
       untouched.
    Refusals: a registry axis outside SUPPORTED (p dtype / layout / memory layout / buffer type / width / rows,
    fp32_dest_acc_en, bf16_rounding) -> UnsupportedAxisValue (a NotImplementedError); other contract violations
    (p rank, norm_weight / cos / sin spec, valid, eps, math_approx_mode) -> ValueError (the contract allows
    ValueError or RuntimeError). On the native route a registry refusal may surface as RuntimeError (TT_FATAL).
    EXCLUSIONS is empty (ExcludedCell is unreachable); the planner's "<= P_DEPTH units per core" RuntimeError is
    unreachable through supported inputs (at most 128 8-token units).

Planner branches reached through the inputs: ratio 2 / 1 (a different compute program), the unit count
rows / 8 against the grid (32 units: most cores idle; 128 units: some cores take two units), valid full / 0 /
inside a unit / on a unit boundary. Cache: ratio and rows are program-defining; valid, eps and the tensor
addresses are runtime values (the contract: "the op must not need a new program per valid value").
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

SOURCE_ENTRY = "ttnn.operations.ds41_kv_compressor:ds41_kv_compressor"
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
        if name.startswith("ttnn.operations.ds41_kv_compressor") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native ds41_kv_compressor must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def ds41_kv_compressor_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"ds41_kv_compressor acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import torch  # noqa: E402

import pm_kvc_reference as ref  # noqa: E402
from ttnn.operations._op_contract import UnsupportedAxisValue  # noqa: E402

EPS = 1e-6


def _make(device, rows, ratio, seed, **kw):
    host = ref.make_host(rows, ratio, seed, **kw)
    return host, ref.to_device(host, device)


def _registry_error(op):
    # The contract: a registry-axis refusal is UnsupportedAxisValue (a NotImplementedError). A C++ op reports its
    # checks as RuntimeError (TT_FATAL), so the native route may raise that instead.
    return UnsupportedAxisValue if op.mode == "source" else (NotImplementedError, RuntimeError)


def _contract_error(op, *native_extra):
    # The contract allows ValueError or RuntimeError; the source raises ValueError.
    return ValueError if op.mode == "source" else (ValueError, RuntimeError, *native_extra)


def _assert_one_dispatch(op):
    if op.mode == "source":
        assert op.last_dispatches == 1, f"one generic_op dispatch per call, got {op.last_dispatches}"


def _assert_inputs_untouched(host, tt):
    p, w, cos, sin = host
    assert torch.equal(ttnn.to_torch(tt[0]).reshape(p.shape).float(), p.float()), "p changed"
    assert torch.equal(ttnn.to_torch(tt[1]).reshape(-1).float(), w.float()), "norm_weight changed"
    assert torch.equal(ttnn.to_torch(tt[2]).reshape(cos.shape).float(), cos.float()), "cos changed"
    assert torch.equal(ttnn.to_torch(tt[3]).reshape(sin.shape).float(), sin.float()), "sin changed"


# One case per planner branch reached through the inputs. rows / 8 is the 8-token unit count (32, 64, 80, 128):
# 256 rows leaves most of the grid idle, 1024 rows gives some cores two units. valid: n (full), 0 (every record
# zero), inside a unit (not a multiple of the 4 (r2) / 8 (r1) output rows of a unit), on a unit boundary, n - 1.
CORRECTNESS = [
    pytest.param(256, 2, None, {}, id="r2_256_full_idle_cores"),
    pytest.param(256, 1, 0, {}, id="r1_256_valid0_all_zero_records"),
    pytest.param(640, 2, 303, {"pos0": 4096}, id="r2_640_partial_inside_unit"),
    pytest.param(512, 1, 256, {}, id="r1_512_partial_unit_boundary"),
    pytest.param(1024, 2, None, {"kv_scale": 30.0}, id="r2_1024_full_two_units_per_core"),
    pytest.param(1024, 1, 1023, {"kv_scale": 1e-3}, id="r1_1024_partial_last_row"),
]


@pytest.mark.parametrize("rows, ratio, valid, make_kw", CORRECTNESS)
def test_correctness_outputs_and_memory_effects(device, ds41_kv_compressor_op, rows, ratio, valid, make_kw):
    op = ds41_kv_compressor_op
    n = rows // ratio
    valid = n if valid is None else valid
    host, tt = _make(device, rows, ratio, seed=rows * 10 + ratio, **make_kw)

    latent_t, records_t = op(*tt, valid=valid, eps=EPS)
    _assert_one_dispatch(op)
    latent, records = ref.check_outputs(latent_t, records_t, host, ratio, valid, EPS)
    for t in (latent_t, records_t):
        assert t.device() is not None
    in_addrs = {t.buffer_address() for t in tt}
    out_addrs = {latent_t.buffer_address(), records_t.buffer_address()}
    assert len(out_addrs) == 2 and not (out_addrs & in_addrs), "outputs must be fresh buffers of their own"
    _assert_inputs_untouched(host, tt)

    # A second call on the same inputs (a program-cache hit): fresh output buffers (the first ones still held),
    # byte-identical records and latent rows < valid (the contract's determinism).
    latent2_t, records2_t = op(*tt, valid=valid, eps=EPS)
    _assert_one_dispatch(op)
    assert not ({latent2_t.buffer_address(), records2_t.buffer_address()} & (out_addrs | in_addrs))
    latent2, records2 = ref.read_outputs(latent2_t, records2_t, n)
    assert torch.equal(records2, records)
    assert torch.equal(
        latent2[:valid].to(torch.bfloat16).view(torch.int16), latent[:valid].to(torch.bfloat16).view(torch.int16)
    )


def test_keyword_defaults_and_compute_config(device, ds41_kv_compressor_op):
    """bf16_rounding="rne" and the default compute config spelled out give the defaults' bytes on the defaults'
    program; another supported math fidelity (the compute is SFPU math in fp32 DEST) stays within the contract."""
    op = ds41_kv_compressor_op
    from ttnn.operations.ds41_kv_compressor import default_compute_kernel_config

    rows, ratio = 512, 2
    n = rows // ratio
    host, tt = _make(device, rows, ratio, seed=5)
    base_l, base_r = op(*tt, valid=n - 9, eps=EPS)
    ref.check_outputs(base_l, base_r, host, ratio, n - 9, EPS)
    bl, br = ref.read_outputs(base_l, base_r, n)

    before = device.num_program_cache_entries()
    exp_l, exp_r = op(
        *tt, valid=n - 9, eps=EPS, bf16_rounding="rne", compute_kernel_config=default_compute_kernel_config()
    )
    assert device.num_program_cache_entries() == before, "the default config spelled out is the default program"
    el, er = ref.read_outputs(exp_l, exp_r, n)
    assert torch.equal(er, br) and torch.equal(el[: n - 9], bl[: n - 9])

    hifi4 = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    h_l, h_r = op(*tt, valid=n - 9, eps=EPS, compute_kernel_config=hifi4)
    _assert_one_dispatch(op)
    ref.check_outputs(h_l, h_r, host, ratio, n - 9, EPS)


def test_program_cache_sequence(device, ds41_kv_compressor_op, expect_error):
    """A miss, then proven hits on fresh live buffers with changed runtime values (valid, eps), a program-defining
    change (ratio, rows) and back, and valid -> invalid -> valid on a warm cache. Counts are read around the op call
    only (inputs are built and outputs read back outside the measured window)."""
    op = ds41_kv_compressor_op
    rows, ratio = 256, 2
    n = rows // ratio
    # Three live input sets of the same spec, different data, all held for the whole test.
    sets = [_make(device, rows, ratio, seed=100 + i, pos0=64 * i) for i in range(3)]
    held = []

    def call(tt, **kwargs):
        before = device.num_program_cache_entries()
        out = op(*tt, **kwargs)
        delta = device.num_program_cache_entries() - before
        held.append(out)
        return out, delta

    device.clear_program_cache()
    assert device.num_program_cache_entries() == 0

    # A: miss (one program: one generic_op / one device operation)
    (lt, rt), delta = call(sets[0][1], valid=n, eps=EPS)
    assert delta == 1, f"first call: expected one new program, got {delta}"
    assert device.num_program_cache_entries() > 0, "program cache must be enabled"
    ref.check_outputs(lt, rt, sets[0][0], ratio, n, EPS)

    # new A, new A: same spec, other data and addresses, other valid -> hits; outputs follow the current inputs
    for (host, tt), valid in ((sets[1], n - 5), (sets[2], 0)):
        (lt, rt), delta = call(tt, valid=valid, eps=EPS)
        assert delta == 0, f"fresh buffers / valid={valid} must hit, got {delta} new entries"
        ref.check_outputs(lt, rt, host, ratio, valid, EPS)
    addrs = [a.buffer_address() for out in held for a in out]
    assert len(set(addrs)) == len(addrs), "every held output must have a buffer of its own"

    # eps a -> b -> a: runtime value, the output follows it (0.25 is visible against mean(x^2) ~ 1)
    for eps in (0.25, EPS):
        (lt, rt), delta = call(sets[0][1], valid=n, eps=eps)
        assert delta == 0, f"eps={eps} must hit, got {delta}"
        ref.check_outputs(lt, rt, sets[0][0], ratio, n, eps)

    # A -> B (ratio 1: a different compute program) -> A
    host_b, tt_b = _make(device, rows, 1, seed=200)
    (lt, rt), delta = call(tt_b, valid=rows - 3, eps=EPS)
    assert delta == 1, f"ratio change must build one new program, got {delta}"
    ref.check_outputs(lt, rt, host_b, 1, rows - 3, EPS)
    (lt, rt), delta = call(sets[1][1], valid=n - 1, eps=EPS)
    assert delta == 0, f"back to A must hit, got {delta}"
    ref.check_outputs(lt, rt, sets[1][0], ratio, n - 1, EPS)

    # A -> C (rows 640: another unit count / core set) -> A
    host_c, tt_c = _make(device, 640, ratio, seed=300)
    (lt, rt), delta = call(tt_c, valid=320, eps=EPS)
    assert delta <= 1, f"rows change: at most one new program, got {delta}"
    ref.check_outputs(lt, rt, host_c, ratio, 320, EPS)
    (lt, rt), delta = call(tt_c, valid=100, eps=EPS)
    assert delta == 0, f"C again must hit, got {delta}"
    ref.check_outputs(lt, rt, host_c, ratio, 100, EPS)
    (lt, rt), delta = call(sets[2][1], valid=n, eps=EPS)
    assert delta == 0, f"back to A must hit, got {delta}"
    ref.check_outputs(lt, rt, sets[2][0], ratio, n, EPS)

    # valid -> invalid -> valid on the warm A program
    before = device.num_program_cache_entries()
    with expect_error(_contract_error(op), "valid"):
        op(*sets[0][1], valid=n + 1, eps=EPS)
    assert device.num_program_cache_entries() == before, "a refused call must not build a program"
    (lt, rt), delta = call(sets[0][1], valid=7, eps=EPS)
    assert delta == 0
    ref.check_outputs(lt, rt, sets[0][0], ratio, 7, EPS)


# --------------------------------------------------------------------------- refusals
# Base: rows 256, ratio 2 (n = 128). Each builder returns (args, kwargs) with one field broken.


def _base(device):
    host = ref.make_host(256, 2, seed=9)
    return host, ref.to_device(host, device)


def _sharded_p(device, p):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [32, p.shape[-1]], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ref.p_to_device(p, device, memory_config=mc)


def _with_p(make_p):
    def build(device):
        host, tt = _base(device)
        return (make_p(device, host[0]), *tt[1:]), {"valid": 128, "eps": EPS}

    return build


def _with_arg(index, make):
    def build(device):
        host, tt = _base(device)
        args = list(tt)
        args[index] = make(device, host)
        return tuple(args), {"valid": 128, "eps": EPS}

    return build


def _with_kwargs(**kw):
    def build(device):
        _, tt = _base(device)
        return tt, {"valid": 128, "eps": EPS, **kw}

    return build


def _cfg(fp32_dest_acc_en=True, math_approx_mode=False):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=fp32_dest_acc_en, math_approx_mode=math_approx_mode
    )


L1 = ttnn.L1_MEMORY_CONFIG

REGISTRY_REFUSALS = [
    pytest.param(_with_p(lambda d, p: ref.p_to_device(p, d, dtype=ttnn.bfloat16)), "dtype|float32", id="p_bfloat16"),
    pytest.param(
        _with_p(lambda d, p: ref.p_to_device(p, d, layout=ttnn.ROW_MAJOR_LAYOUT)), "layout|TILE", id="p_row_major"
    ),
    pytest.param(_with_p(lambda d, p: ref.p_to_device(p, d, memory_config=L1)), "buffer_type|DRAM", id="p_l1"),
    pytest.param(_with_p(_sharded_p), "memory_layout|INTERLEAVED|interleaved|shard", id="p_height_sharded"),
    pytest.param(_with_p(lambda d, p: ref.p_to_device(p[:, :768], d)), "ratio|width|1024", id="p_width_768_ratio0"),
    pytest.param(_with_p(lambda d, p: ref.p_to_device(torch.cat([p, p, p[:256]])[:768], d)), "rows", id="p_rows_768"),
    pytest.param(_with_p(lambda d, p: ref.p_to_device(p[:128], d)), "rows", id="p_rows_128"),
    pytest.param(
        _with_kwargs(compute_kernel_config=_cfg(fp32_dest_acc_en=False)), "fp32_dest_acc_en", id="fp32_dest_acc_off"
    ),
    pytest.param(_with_kwargs(bf16_rounding="rtz"), "bf16_rounding", id="bf16_rounding_rtz"),
]


@pytest.mark.parametrize("build, match", REGISTRY_REFUSALS)
def test_registry_axis_refusals(device, ds41_kv_compressor_op, expect_error, build, match):
    op = ds41_kv_compressor_op
    args, kwargs = build(device)
    with expect_error(_registry_error(op), match):
        op(*args, **kwargs)


def _w(**kw):
    return lambda d, h: ref.w_to_device(h[1], d, **kw)


def _table(i, **kw):
    return lambda d, h: ref.table_to_device(h[i], d, **kw)


CONTRACT_REFUSALS = [
    pytest.param(
        _with_kwargs(compute_kernel_config=_cfg(math_approx_mode=True)), "math_approx_mode", (), id="math_approx_mode"
    ),
    pytest.param(
        _with_p(
            lambda d, p: ttnn.from_torch(
                torch.stack([p, p]).reshape(1, 2, 256, 1024),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=d,
                memory_config=ref.DRAM,
            )
        ),
        "p must be|rank|\\[1, 1, rows",
        (),
        id="p_not_1_1_rows_width",
    ),
    pytest.param(_with_arg(1, lambda d, h: ref.w_to_device(h[1][:256], d)), "norm_weight", (), id="w_256_wide"),
    pytest.param(_with_arg(1, _w(dtype=ttnn.float32)), "norm_weight", (), id="w_float32"),
    pytest.param(_with_arg(1, _w(layout=ttnn.TILE_LAYOUT)), "norm_weight|ROW_MAJOR", (), id="w_tile"),
    pytest.param(_with_arg(1, _w(memory_config=L1)), "norm_weight|DRAM", (), id="w_l1"),
    pytest.param(_with_arg(2, lambda d, h: ref.table_to_device(h[2][:64], d)), "cos", (), id="cos_wrong_n"),
    pytest.param(_with_arg(2, _table(2, layout=ttnn.ROW_MAJOR_LAYOUT)), "cos", (), id="cos_row_major"),
    pytest.param(_with_arg(3, _table(3, dtype=ttnn.float32)), "sin", (), id="sin_float32"),
    pytest.param(_with_arg(3, _table(3, memory_config=L1)), "sin", (), id="sin_l1"),
    pytest.param(_with_kwargs(valid=129), "valid", (), id="valid_above_n"),
    pytest.param(_with_kwargs(valid=-1), "valid", (TypeError,), id="valid_negative"),
    pytest.param(_with_kwargs(valid=True), "valid", (TypeError,), id="valid_bool"),
    pytest.param(_with_kwargs(valid=64.0), "valid", (TypeError,), id="valid_float"),
    pytest.param(_with_kwargs(eps=0.0), "eps", (), id="eps_zero"),
    pytest.param(_with_kwargs(eps=-1e-6), "eps", (), id="eps_negative"),
]


@pytest.mark.parametrize("build, match, native_extra", CONTRACT_REFUSALS)
def test_contract_refusals(device, ds41_kv_compressor_op, expect_error, build, match, native_extra):
    op = ds41_kv_compressor_op
    args, kwargs = build(device)
    with expect_error(_contract_error(op, *native_extra), match):
        op(*args, **kwargs)


def test_limits_just_inside_are_accepted(device, ds41_kv_compressor_op):
    """valid = 0 and valid = n are both legal; a tiny positive eps is legal (the model passes 1e-20)."""
    op = ds41_kv_compressor_op
    host, tt = _base(device)
    for valid, eps in ((0, 1e-20), (128, 1e-20)):
        lt, rt = op(*tt, valid=valid, eps=eps)
        ref.check_outputs(lt, rt, host, 2, valid, eps)
