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

Contract under test (``aten_mm(a, b, *, transpose_a=False, transpose_b=False, bias=None, compute_kernel_config=None)``):
    C = op(A) @ op(B) (+ bias): A logical (..., M, K), stored (..., K, M) with ``transpose_a``; B logical (K, N) or
    (..., K, N), stored (N, K) / (..., N, K) with ``transpose_b``. A B whose leading dims are all 1 is shared by every
    batch of A; a batched B has A's leading dims (leading 1s ignored). Output: broadcast leading dims + (M, N),
    ``a.dtype``, TILE, DRAM interleaved, a new buffer per call; the inputs are never written. ``bias``: a (N,) or
    (1, N) row of A's dtype and layout, on device, DRAM interleaved, added to every row. ``compute_kernel_config``: a
    ``ttnn.ComputeConfigDescriptor`` (None: HiFi4, fp32 DEST accumulation, half-sync DEST); fp32 accumulation is
    mandatory. Supported: bfloat16 and float32, TILE layout, both flags, tile-aligned or not, single or batched B, with
    or without bias; EXCLUSIONS is empty, so ``ExcludedCell`` is unreachable.
    Refusals: contract violations raise ``ValueError`` (types, rank, dtype / layout agreement, K, empty operands,
    batched-B leading dims, device placement, DRAM interleaving, fp32 accumulation, bias), checked before the support
    gate, which raises ``UnsupportedAxisValue`` (a dtype or layout outside SUPPORTED). A non-tensor argument may also be
    refused by the binding's argument conversion (``TypeError``) on the native route.
    Accuracy: the golden suite's own reference (float64 ``torch.matmul`` of the logical operands, plus the bias) and
    tolerances (``helpers.tolerance_for``); ``LOWER_FIDELITY_PCC`` for the HiFi2 case.
    Cache: one program per call (``last_dispatches == 1`` on the source); buffer addresses and data are not part of
    the program, so a repeat with fresh buffers hits; dtype, the transpose flags, the bias's presence and the compute
    config select programs. Shape changes may or may not need a new program; their return trip must hit.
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

from dataclasses import dataclass, replace

import torch
from eval.golden_tests.aten_mm.helpers import pytorch_aten_mm, tolerance_for
from eval.metrics import LOWER_FIDELITY_PCC, Tolerance, check_output

from ttnn.operations._op_contract import UnsupportedAxisValue

TILE = 32
BF16, FP32 = ttnn.bfloat16, ttnn.float32
TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}
RM, L1 = ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG


def _ceil_tile(x):
    return -(-x // TILE) * TILE


def _rand(shape, dtype, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g) * scale).to(TORCH_DTYPE.get(dtype, torch.bfloat16))


def _stored(t, transpose):
    """The operand as the caller stores it: its last two dims swapped when the flag is set."""
    return t.transpose(-2, -1).contiguous() if transpose else t


def _to_device(t, device, dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def compute_config(name):
    """The compute configs the cases pass; None is the op's default (HiFi4, fp32 DEST accumulation, half-sync)."""
    if name is None:
        return None
    fidelity, fp32_acc, full_sync = {
        "default_explicit": (ttnn.MathFidelity.HiFi4, True, False),
        "hifi2": (ttnn.MathFidelity.HiFi2, True, False),
        "full_sync": (ttnn.MathFidelity.HiFi4, True, True),
        "no_fp32_acc": (ttnn.MathFidelity.HiFi4, False, False),
    }[name]
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=fp32_acc, dst_full_sync_en=full_sync
    )


@dataclass(frozen=True)
class Mm:
    """One call: logical A (..., M, K), logical B (K, N) / (..., K, N); bias None, "n" ((N,)) or "1n" ((1, N))."""

    dtype: object
    a: tuple
    b: tuple
    transpose_a: bool = False
    transpose_b: bool = False
    bias: str | None = None
    config: str | None = None

    def tolerance(self, expected):
        # HiFi2 is a lower fidelity than the op's HiFi4 default: the shared floor, PCC only.
        if self.config == "hifi2":
            return Tolerance(pcc=LOWER_FIDELITY_PCC)
        return tolerance_for(self.dtype, expected)


@dataclass
class Operands:
    """Host values (logical, as the device holds them) and the device tensors (stored form) of one call."""

    case: Mm
    A: torch.Tensor
    B: torch.Tensor
    bias: torch.Tensor | None
    a: ttnn.Tensor
    b: ttnn.Tensor
    bias_t: ttnn.Tensor | None

    def args(self):
        return (self.a, self.b)

    def kwargs(self):
        kw = {}
        if self.case.transpose_a:
            kw["transpose_a"] = True
        if self.case.transpose_b:
            kw["transpose_b"] = True
        if self.bias_t is not None:
            kw["bias"] = self.bias_t
        if self.case.config is not None:
            kw["compute_kernel_config"] = compute_config(self.case.config)
        return kw

    def tensors(self):
        return [t for t in (self.a, self.b, self.bias_t) if t is not None]

    def expected(self):
        return pytorch_aten_mm(self.A, self.B, self.bias)


def make_operands(device, case, seed):
    n = case.b[-1]
    A = _rand(case.a, case.dtype, seed)
    B = _rand(case.b, case.dtype, seed + 1)
    # The golden suite's bias scale: entries sqrt(K) times smaller than the product's would vanish in bfloat16.
    bias = _rand((n,), case.dtype, seed + 2, scale=4.0) if case.bias else None
    a = _to_device(_stored(A, case.transpose_a), device, case.dtype)
    b = _to_device(_stored(B, case.transpose_b), device, case.dtype)
    bias_t = None
    if bias is not None:
        bias_t = _to_device(bias if case.bias == "n" else bias.reshape(1, n), device, case.dtype)
    return Operands(case, A, B, bias, a, b, bias_t)


def check_against(out, expected, dtype, tolerance=None):
    """The output contract (a device tensor of the broadcast shape, the input dtype, TILE, DRAM interleaved, padded to
    whole tiles) and the values against the float64 CPU reference."""
    shape = list(expected.shape)
    assert isinstance(out, ttnn.Tensor), f"aten_mm must return one ttnn.Tensor, got {type(out)}"
    assert ttnn.is_tensor_storage_on_device(out), "the output must be on device"
    assert out.memory_config() == ttnn.DRAM_MEMORY_CONFIG, f"output memory config {out.memory_config()}"
    padded = shape[:-2] + [_ceil_tile(shape[-2]), _ceil_tile(shape[-1])]
    assert list(out.padded_shape) == padded, f"padded shape {list(out.padded_shape)} != {padded}"
    check_output(
        out,
        expected,
        shape=shape,
        dtype=dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance if tolerance is not None else tolerance_for(dtype, expected),
    )


def check_result(out, ops):
    expected = ops.expected()
    check_against(out, expected, ops.case.dtype, ops.case.tolerance(expected))


def assert_inputs_unchanged(ops):
    assert torch.equal(ttnn.to_torch(ops.a), _stored(ops.A, ops.case.transpose_a)), "aten_mm wrote into a"
    assert torch.equal(ttnn.to_torch(ops.b), _stored(ops.B, ops.case.transpose_b)), "aten_mm wrote into b"
    if ops.bias_t is not None:
        assert torch.equal(ttnn.to_torch(ops.bias_t).reshape(-1), ops.bias), "aten_mm wrote into bias"


def assert_one_dispatch(op):
    # The source plans in Python and dispatches one ttnn.generic_op per call (reader + compute + writer).
    if op.mode == "source":
        assert op.last_dispatches == 1, f"expected one ttnn.generic_op dispatch, got {op.last_dispatches}"


def assert_fresh_buffers(*operand_sets):
    addresses = [t.buffer_address() for ops in operand_sets for t in ops.tensors()]
    assert len(set(addresses)) == len(addresses), f"live inputs share buffers: {addresses}"


def fresh_program_cache(device):
    device.clear_program_cache()
    device.enable_program_cache()
    assert device.num_program_cache_entries() == 0


def counted(device, op, *args, **kwargs):
    """One call of the op and the program-cache entries it added (nothing else runs between the two reads)."""
    before = device.num_program_cache_entries()
    out = op(*args, **kwargs)
    return out, device.num_program_cache_entries() - before


def call(device, op, ops):
    return counted(device, op, *ops.args(), **ops.kwargs())


# --------------------------------------------------------------------------- one case per planner branch
# Each case runs as a miss on an empty program cache, then as a hit on fresh buffers holding new data; both checked
# against the reference, the first output re-read after the second call, every input re-read at the end.
# The branch names come from the op's documented regimes (selected on the host from the shapes and flags).

MATMUL_CASES = [
    # bfloat16, the 1-D schedule: minimum work, edges of the tile and K padding
    pytest.param(Mm(BF16, (1, 1), (1, 1)), id="bf16_1x1x1_smallest"),
    pytest.param(Mm(BF16, (32, 32), (32, 32)), id="bf16_one_tile_idle_cores"),
    pytest.param(Mm(BF16, (40, 1), (1, 70)), id="bf16_k1_k_padding_31_of_32"),
    pytest.param(Mm(BF16, (200, 300), (300, 1000)), id="bf16_uneven_split_ragged_tiles"),
    pytest.param(Mm(BF16, (1, 1024), (1024, 3072), transpose_b=True), id="bf16_decode_m1_a_multicast"),
    pytest.param(Mm(BF16, (128, 1024), (1024, 3072), transpose_b=True), id="bf16_prefill_never_split_k"),
    pytest.param(Mm(BF16, (64, 512), (512, 8192), transpose_b=True), id="bf16_wide_n_many_blocks"),
    # bfloat16 split-K (an output that fills at most half the grid, a long K), combine on the root core
    pytest.param(Mm(BF16, (32, 4096), (4096, 32)), id="bf16_split_k_one_output_tile"),
    pytest.param(Mm(BF16, (32, 2048), (2048, 64), transpose_a=True, bias="n"), id="bf16_split_k_ta_bias"),
    pytest.param(Mm(BF16, (20, 3000), (3000, 40), transpose_b=True), id="bf16_split_k_k_padding_tb"),
    # bfloat16 2-D multicast map: whole-K panels resident
    pytest.param(Mm(BF16, (1024, 1024), (1024, 1024)), id="bf16_mcast2d_cube"),
    pytest.param(Mm(BF16, (4096, 640), (640, 640), transpose_b=True, bias="n"), id="bf16_mcast2d_tb_bias"),
    pytest.param(Mm(BF16, (1000, 1000), (1000, 1000), transpose_b=True, bias="1n"), id="bf16_mcast2d_ragged_bias_1n"),
    pytest.param(Mm(BF16, (1024, 1280), (1280, 1280), transpose_a=True, transpose_b=True), id="bf16_mcast2d_ta_tb"),
    # bfloat16 2-D multicast map, streamed: rows (B resident, A in row slices) and K windows
    pytest.param(Mm(BF16, (8192, 640), (640, 640), transpose_b=True, bias="n"), id="bf16_mcast2d_stream_rows_bias"),
    pytest.param(Mm(BF16, (4096, 2560), (2560, 640), transpose_b=True), id="bf16_mcast2d_k_stream_tb"),
    pytest.param(Mm(BF16, (8192, 640), (640, 640), transpose_a=True, transpose_b=True), id="bf16_mcast2d_k_stream_ta"),
    # bfloat16 batches: batched B (batch axis unfolded) and one shared B (batch folded into M)
    pytest.param(Mm(BF16, (16, 128, 64), (16, 64, 128), transpose_b=True), id="bf16_batched_b_attention_tb"),
    pytest.param(Mm(BF16, (3, 50, 70), (3, 70, 40), transpose_a=True, bias="n"), id="bf16_batched_b_ta_ragged_bias"),
    pytest.param(Mm(BF16, (2, 3, 64, 96), (2, 3, 96, 64)), id="bf16_batched_b_rank4"),
    pytest.param(Mm(BF16, (2, 15, 1024), (1024, 512), transpose_b=True), id="bf16_folded_batch_ragged_m"),
    pytest.param(Mm(BF16, (2, 3, 40, 96), (1, 1, 96, 64)), id="bf16_folded_batch_b_leading_ones"),
    pytest.param(Mm(BF16, (64, 96), (1, 96, 64)), id="bf16_b_rank3_a_rank2_broadcast"),
    pytest.param(Mm(BF16, (1, 2, 64, 96), (2, 96, 64)), id="bf16_batched_b_a_leading_one"),
    # bfloat16 compute configs: fidelity, DEST sync mode, the default spelled out
    pytest.param(Mm(BF16, (128, 1024), (1024, 512), transpose_b=True, config="hifi2"), id="bf16_hifi2"),
    pytest.param(Mm(BF16, (256, 512), (512, 384), config="full_sync"), id="bf16_full_sync_dest"),
    pytest.param(Mm(BF16, (64, 256), (256, 128), config="default_explicit"), id="bf16_default_config_explicit"),
    # float32 engine (SFPU rank-1 updates, accumulators in DEST), its split-K, valid-row sweep and bias
    pytest.param(Mm(FP32, (32, 32), (32, 32)), id="fp32_one_tile"),
    pytest.param(Mm(FP32, (128, 256), (256, 512)), id="fp32_multi_core"),
    pytest.param(Mm(FP32, (1, 1024), (1024, 1024), transpose_b=True), id="fp32_decode_m1_tb"),
    pytest.param(Mm(FP32, (15, 1000), (1000, 50), transpose_b=True), id="fp32_ragged_rows_k_padding_tb"),
    pytest.param(Mm(FP32, (64, 4096), (4096, 64)), id="fp32_split_k_long_k"),
    pytest.param(Mm(FP32, (100, 200), (200, 300), transpose_a=True, transpose_b=True, bias="n"), id="fp32_ta_tb_bias"),
    pytest.param(Mm(FP32, (4, 40, 64), (4, 64, 72), transpose_a=True, bias="1n"), id="fp32_batched_b_ta_bias_1n"),
    pytest.param(Mm(FP32, (3, 20, 96), (96, 40)), id="fp32_folded_batch_ragged_m"),
    pytest.param(Mm(FP32, (64, 128), (128, 256), config="full_sync"), id="fp32_full_sync_dest"),
]


@pytest.mark.parametrize("case", MATMUL_CASES)
def test_matmul(device, aten_mm_op, case):
    fresh_program_cache(device)
    first = make_operands(device, case, seed=10)
    out1, added = call(device, aten_mm_op, first)
    assert_one_dispatch(aten_mm_op)
    assert added == 1, f"the first call must build one program, added {added}"
    check_result(out1, first)
    held = ttnn.to_torch(out1)

    # Same metadata, new data in new live buffers: the cached program must read the current inputs.
    second = make_operands(device, case, seed=20)
    assert_fresh_buffers(first, second)
    out2, added = call(device, aten_mm_op, second)
    assert_one_dispatch(aten_mm_op)
    assert added == 0, f"a repeat with fresh buffers must hit the program cache, added {added}"
    check_result(out2, second)

    # A new output per call: the second call left the first output alone; no input was written.
    assert out2.buffer_address() != out1.buffer_address()
    assert torch.equal(ttnn.to_torch(out1), held), "the second call changed the first call's output"
    assert_inputs_unchanged(first)
    assert_inputs_unchanged(second)


# --------------------------------------------------------------------------- cache sequences


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(Mm(BF16, (32, 2048), (2048, 96), transpose_b=True, bias="n"), id="bf16_split_k_bias"),
        pytest.param(Mm(BF16, (4096, 640), (640, 640), transpose_b=True, bias="1n"), id="bf16_mcast2d_bias"),
        pytest.param(Mm(FP32, (4, 40, 64), (4, 64, 72), transpose_b=True, bias="n"), id="fp32_batched_b_bias"),
    ],
)
def test_cache_three_calls_on_fresh_buffers(device, aten_mm_op, case):
    # A -> new A -> new A: every call reads its own inputs and writes its own output; all stay alive.
    fresh_program_cache(device)
    calls = []
    for i, seed in enumerate((1, 2, 3)):
        ops = make_operands(device, case, seed)
        out, added = call(device, aten_mm_op, ops)
        assert added == (1 if i == 0 else 0), f"call {i} added {added} programs"
        check_result(out, ops)
        calls.append((ops, out, ttnn.to_torch(out)))
    assert_fresh_buffers(*[ops for ops, _, _ in calls])
    assert len({out.buffer_address() for _, out, _ in calls}) == len(calls)
    for ops, out, held in calls:
        assert torch.equal(ttnn.to_torch(out), held), "a later call changed an earlier output"
        assert_inputs_unchanged(ops)


ROUND_TRIP_BASE = Mm(BF16, (64, 256), (256, 96), transpose_b=True)

# (variant, programs the variant adds). Program-defining fields: the dtype (CB formats, compute engine), the transpose
# flags (reader page order and in-tile transposes are compile-time), the bias's presence (an extra operand and its
# add), the compute config (fidelity and DEST mode are kernel config). Shapes: None, a new program allowed but not
# required (the source passes tile counts at runtime or at compile time per regime; a port may key on the spec).
ROUND_TRIPS = [
    pytest.param(replace(ROUND_TRIP_BASE, dtype=FP32), 1, id="dtype"),
    pytest.param(replace(ROUND_TRIP_BASE, transpose_b=False), 1, id="transpose_b"),
    pytest.param(replace(ROUND_TRIP_BASE, transpose_a=True), 1, id="transpose_a"),
    pytest.param(replace(ROUND_TRIP_BASE, bias="n"), 1, id="bias"),
    pytest.param(replace(ROUND_TRIP_BASE, config="hifi2"), 1, id="math_fidelity"),
    pytest.param(replace(ROUND_TRIP_BASE, config="full_sync"), 1, id="dst_full_sync"),
    pytest.param(replace(ROUND_TRIP_BASE, a=(60, 256)), None, id="m_inside_the_last_tile"),
    pytest.param(replace(ROUND_TRIP_BASE, a=(64, 1024), b=(1024, 96)), None, id="k_extent"),
    pytest.param(replace(ROUND_TRIP_BASE, a=(3, 64, 256)), None, id="batch"),
]


@pytest.mark.parametrize("variant, variant_adds", ROUND_TRIPS)
def test_cache_round_trip(device, aten_mm_op, variant, variant_adds):
    # A -> B -> A -> B: B differs from A in one field; the returns to A and to B reuse their programs.
    fresh_program_cache(device)
    sequence = [(ROUND_TRIP_BASE, 1), (variant, variant_adds), (ROUND_TRIP_BASE, 0), (variant, 0)]
    live = []
    for i, (case, adds) in enumerate(sequence):
        ops = make_operands(device, case, seed=100 + i)
        out, added = call(device, aten_mm_op, ops)
        assert_one_dispatch(aten_mm_op)
        if adds is None:
            assert added in (0, 1), f"step {i} added {added} programs"
        else:
            assert added == adds, f"step {i} ({case}) added {added} programs, expected {adds}"
        check_result(out, ops)
        live.append(ops)
    assert_fresh_buffers(*live)


@pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])
def test_cache_bias_absent_present_absent(device, aten_mm_op, dtype):
    # absent -> present -> absent -> present: the bias branch is its own program; on the hit the bias buffer and its
    # values are the current call's (a stale bias address would add the previous call's bias).
    plain = Mm(dtype, (96, 320), (320, 160), transpose_b=True)
    biased = replace(plain, bias="n")
    fresh_program_cache(device)
    live = []
    for i, (case, adds) in enumerate([(plain, 1), (biased, 1), (plain, 0), (biased, 0)]):
        ops = make_operands(device, case, seed=200 + 10 * i)
        out, added = call(device, aten_mm_op, ops)
        assert added == adds, f"step {i} added {added} programs, expected {adds}"
        check_result(out, ops)
        live.append(ops)
    assert_fresh_buffers(*live)


@pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])
def test_cache_operands_sharing_one_buffer(device, aten_mm_op, dtype):
    # shared -> separate -> shared: x @ x and x @ x^T read one buffer twice; buffer identity is not part of the
    # program, so separate operands of the same spec reuse it, both ways.
    fresh_program_cache(device)
    X = _rand((64, 64), dtype, 1)
    x = _to_device(X, device, dtype)
    A, B = _rand((64, 64), dtype, 2), _rand((64, 64), dtype, 3)
    a, b = _to_device(A, device, dtype), _to_device(B, device, dtype)
    steps = [
        ((x, x), {}, pytorch_aten_mm(X, X), 1),
        ((a, b), {}, pytorch_aten_mm(A, B), 0),
        ((x, x), {"transpose_b": True}, pytorch_aten_mm(X, X.T), 1),
        ((a, b), {"transpose_b": True}, pytorch_aten_mm(A, B.T), 0),
        ((x, x), {}, pytorch_aten_mm(X, X), 0),
    ]
    for i, (args, kwargs, expected, adds) in enumerate(steps):
        out, added = counted(device, aten_mm_op, *args, **kwargs)
        assert added == adds, f"step {i} added {added} programs, expected {adds}"
        check_against(out, expected, dtype)
    assert torch.equal(ttnn.to_torch(x), X), "aten_mm wrote into its shared operand"


def test_cache_bias_sharing_a_buffer(device, aten_mm_op):
    # A (1, K) is also a valid (1, N) bias when N == K: x @ W + x (a residual row). shared -> separate -> shared.
    fresh_program_cache(device)
    W = _rand((64, 64), BF16, 1)
    w = _to_device(W, device, BF16)
    held = []
    for i, (shared, adds) in enumerate([(True, 1), (False, 0), (True, 0)]):
        X = _rand((1, 64), BF16, 10 + i)
        x = _to_device(X, device, BF16)
        if shared:
            bias, bias_t = X.reshape(-1), x
        else:
            bias = _rand((64,), BF16, 20 + i, scale=4.0)
            bias_t = _to_device(bias.reshape(1, 64), device, BF16)
        out, added = counted(device, aten_mm_op, x, w, bias=bias_t)
        assert added == adds, f"step {i} added {added} programs, expected {adds}"
        check_against(out, pytorch_aten_mm(X, W, bias), BF16)
        assert torch.equal(ttnn.to_torch(x), X), "aten_mm wrote into a"
        held.append((x, bias_t))


def test_cache_refusals_between_valid_calls(device, aten_mm_op, expect_error):
    # valid -> invalid -> invalid -> valid: a warmed program does not let an invalid call through, the refusals build
    # nothing and dispatch nothing, and the next valid call still hits.
    case = Mm(BF16, (64, 128), (128, 64), bias="n")
    fresh_program_cache(device)
    first = make_operands(device, case, seed=1)
    out, added = call(device, aten_mm_op, first)
    assert added == 1
    check_result(out, first)

    wrong_bias = _to_device(_rand((65,), BF16, 7), device, BF16)
    before = device.num_program_cache_entries()
    with expect_error(ValueError, "bias"):
        aten_mm_op(first.a, first.b, bias=wrong_bias)
    assert aten_mm_op.last_dispatches == 0
    rm_a = _to_device(first.A, device, BF16, layout=RM)
    rm_b = _to_device(first.B, device, BF16, layout=RM)
    with expect_error(UnsupportedAxisValue, "layout"):
        aten_mm_op(rm_a, rm_b)  # no bias: a TILE bias with row-major operands is a contract error, checked first
    assert aten_mm_op.last_dispatches == 0
    assert device.num_program_cache_entries() == before, "a refused call added a program"

    second = make_operands(device, case, seed=2)
    out, added = call(device, aten_mm_op, second)
    assert added == 0, f"the valid call after the refusals added {added} programs"
    check_result(out, second)


# --------------------------------------------------------------------------- padding and composition


def _with_dirty_padding(t, device, dtype, seed):
    """A device tensor with t's logical values whose tile padding holds large junk: a reshape view of a tensor written
    over its whole padded extent (padding left as it is)."""
    shape = list(t.shape)
    padded = shape[:-2] + [_ceil_tile(shape[-2]), _ceil_tile(shape[-1])]
    full = _rand(padded, dtype, seed, scale=100.0)
    full[..., : shape[-2], : shape[-1]] = t
    whole = _to_device(full, device, dtype)
    view = ttnn.reshape(whole, ttnn.Shape(shape), ttnn.Shape(padded), skip_padding_fill=True)
    assert list(view.shape) == shape and list(view.padded_shape) == padded
    held = ttnn.from_device(view).to_torch_with_padded_shape()
    assert torch.equal(held.to(full.dtype), full), "test setup: the view must keep the junk in its tile padding"
    return view, whole


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(Mm(BF16, (15, 1000), (1000, 50), transpose_b=True, bias="n"), id="bf16_tb_bias"),
        pytest.param(Mm(BF16, (2, 20, 70), (2, 70, 40), transpose_a=True), id="bf16_batched_b_ta"),
        pytest.param(Mm(BF16, (40, 1100), (1100, 72)), id="bf16_split_k"),
        pytest.param(Mm(FP32, (15, 70), (70, 40), transpose_a=True), id="fp32_ta"),
    ],
)
def test_dirty_tile_padding_does_not_reach_the_result(device, aten_mm_op, case):
    # TTNN tensors may carry non-zero tile padding (eltwise outputs do); the op zero-fills K padding itself.
    ops = make_operands(device, case, seed=5)
    a, a_whole = _with_dirty_padding(_stored(ops.A, case.transpose_a), device, case.dtype, seed=50)
    b, b_whole = _with_dirty_padding(_stored(ops.B, case.transpose_b), device, case.dtype, seed=60)
    dirty = replace(ops, a=a, b=b)
    out, _ = call(device, aten_mm_op, dirty)
    check_result(out, dirty)


def test_output_feeds_the_next_call(device, aten_mm_op):
    # An nn.Linear pair on 15 tokens: h = x @ W1^T + b1 (K = 1000, N = 50: ragged tiles, the bias in every row of h's
    # last tile, padding included), then y = h @ W2^T reads h as its A with K = 50.
    X = _rand((15, 1000), BF16, 1)
    W1, W2 = _rand((50, 1000), BF16, 2), _rand((70, 50), BF16, 3)
    b1 = _rand((50,), BF16, 4, scale=4.0)
    x, w1, w2 = (_to_device(t, device, BF16) for t in (X, W1, W2))
    h = aten_mm_op(x, w1, transpose_b=True, bias=_to_device(b1, device, BF16))
    check_against(h, pytorch_aten_mm(X, W1.T, b1), BF16)
    y = aten_mm_op(h, w2, transpose_b=True)
    check_against(y, pytorch_aten_mm(ttnn.to_torch(h), W2.T), BF16)


# --------------------------------------------------------------------------- refusals

RANK = r"(?i)rank|dim"
K_MISMATCH = r"\bK\b|(?i:inner)"
LEADING = r"(?i)batch|leading"
PLACEMENT = r"(?i)device"
DRAM_INTERLEAVED = r"(?i)dram|interleaved"
NOT_A_TENSOR = (ValueError, TypeError)  # the source's own check, or the binding's argument conversion


def _t(device, shape, dtype=BF16, seed=0, **kw):
    return _to_device(_rand(shape, dtype, seed), device, dtype, **kw)


def _host(shape, dtype=BF16):
    return ttnn.from_torch(_rand(shape, dtype, 0), dtype=dtype, layout=ttnn.TILE_LAYOUT)


def _ab(device):
    return (_t(device, (32, 64)), _t(device, (64, 32), seed=1))


# kind -> device -> (args, kwargs, exception type, message pattern). The pattern names the subject of the refusal;
# the wording may change in the port, the exception type may not.
REFUSALS = {
    # contract (ValueError), in the source's checking order
    "a_not_a_tensor": lambda d: ((_rand((32, 64), BF16, 0), _t(d, (64, 32))), {}, NOT_A_TENSOR, "Tensor"),
    "b_not_a_tensor": lambda d: ((_t(d, (32, 64)), _rand((64, 32), BF16, 0)), {}, NOT_A_TENSOR, "Tensor"),
    "a_rank_1": lambda d: ((_t(d, (64,)), _t(d, (64, 32))), {}, ValueError, RANK),
    "b_rank_1": lambda d: ((_t(d, (32, 64)), _t(d, (64,))), {}, ValueError, RANK),
    "dtype_mismatch": lambda d: ((_t(d, (32, 64)), _t(d, (64, 32), FP32)), {}, ValueError, r"(?i)dtype"),
    "layout_mismatch": lambda d: ((_t(d, (32, 64)), _t(d, (64, 32), layout=RM)), {}, ValueError, r"(?i)layout"),
    "k_mismatch": lambda d: ((_t(d, (32, 64)), _t(d, (96, 32))), {}, ValueError, K_MISMATCH),
    "k_mismatch_stored_b_without_transpose_b": lambda d: (
        (_t(d, (32, 64)), _t(d, (48, 64))),
        {},
        ValueError,
        K_MISMATCH,
    ),
    "k_mismatch_through_transpose_a": lambda d: (
        (_t(d, (32, 64)), _t(d, (64, 48))),
        {"transpose_a": True},
        ValueError,
        K_MISMATCH,
    ),
    "empty_m": lambda d: ((_t(d, (0, 64)), _t(d, (64, 32))), {}, ValueError, r"(?i)empty"),
    "empty_batch": lambda d: ((_t(d, (0, 32, 64)), _t(d, (64, 32))), {}, ValueError, r"(?i)empty"),
    "batched_b_other_leading_dims": lambda d: ((_t(d, (2, 32, 64)), _t(d, (3, 64, 32))), {}, ValueError, LEADING),
    "batched_b_unbatched_a": lambda d: ((_t(d, (32, 64)), _t(d, (2, 64, 32))), {}, ValueError, LEADING),
    "a_on_host": lambda d: ((_host((32, 64)), _t(d, (64, 32))), {}, ValueError, PLACEMENT),
    "b_on_host": lambda d: ((_t(d, (32, 64)), _host((64, 32))), {}, ValueError, PLACEMENT),
    "a_in_l1": lambda d: ((_t(d, (32, 64), memory_config=L1), _t(d, (64, 32))), {}, ValueError, DRAM_INTERLEAVED),
    "b_in_l1": lambda d: ((_t(d, (32, 64)), _t(d, (64, 32), memory_config=L1)), {}, ValueError, DRAM_INTERLEAVED),
    "fp32_dest_acc_disabled": lambda d: (
        _ab(d),
        {"compute_kernel_config": compute_config("no_fp32_acc")},
        ValueError,
        "fp32_dest_acc_en",
    ),
    "bias_not_a_tensor": lambda d: (_ab(d), {"bias": _rand((32,), BF16, 0)}, NOT_A_TENSOR, "bias"),
    "bias_other_dtype": lambda d: (_ab(d), {"bias": _t(d, (32,), FP32)}, ValueError, "bias"),
    "bias_row_major": lambda d: (_ab(d), {"bias": _t(d, (32,), layout=RM)}, ValueError, "bias"),
    "bias_length_n_plus_1": lambda d: (_ab(d), {"bias": _t(d, (33,))}, ValueError, "bias"),
    "bias_m_by_n": lambda d: (_ab(d), {"bias": _t(d, (32, 32))}, ValueError, "bias"),
    "bias_2_by_n": lambda d: (_ab(d), {"bias": _t(d, (2, 32))}, ValueError, "bias"),
    "bias_on_host": lambda d: (_ab(d), {"bias": _host((32,))}, ValueError, "bias"),
    "bias_in_l1": lambda d: (_ab(d), {"bias": _t(d, (32,), memory_config=L1)}, ValueError, "bias"),
    # support gate (UnsupportedAxisValue), reached only by inputs that satisfy the contract
    "row_major_operands": lambda d: (
        (_t(d, (32, 64), layout=RM), _t(d, (64, 32), layout=RM)),
        {},
        UnsupportedAxisValue,
        "layout",
    ),
    "bfloat8_b_operands": lambda d: (
        (_t(d, (32, 64), ttnn.bfloat8_b), _t(d, (64, 32), ttnn.bfloat8_b)),
        {},
        UnsupportedAxisValue,
        "dtype",
    ),
    # the contract is checked before the support gate: row-major operands with mismatched K are a contract error
    "contract_before_support_gate": lambda d: (
        (_t(d, (32, 64), layout=RM), _t(d, (96, 32), layout=RM)),
        {},
        ValueError,
        K_MISMATCH,
    ),
}


@pytest.mark.parametrize("kind", list(REFUSALS))
def test_refusal(device, aten_mm_op, expect_error, kind):
    args, kwargs, error, pattern = REFUSALS[kind](device)
    before = device.num_program_cache_entries()
    with expect_error(error, pattern):
        aten_mm_op(*args, **kwargs)
    assert aten_mm_op.last_dispatches == 0, "a refused call must dispatch nothing"
    assert device.num_program_cache_entries() == before, "a refused call must build no program"
