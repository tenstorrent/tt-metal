# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.all_gather_rms_norm:all_gather_rms_norm``.

Every test calls the operation through the ``all_gather_rms_norm_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (public callable ``ttnn.operations.all_gather_rms_norm.all_gather_rms_norm``)::

    all_gather_rms_norm(input_tensor, *, cluster_axis, gamma=None, beta=None, norm_type="rms_norm", epsilon=1e-6,
                        topology=Topology.Linear, num_links=None, compute_kernel_config=None, memory_config=None,
                        output_tensor=None) -> ttnn.Tensor

- Every device of a cluster_axis group of G devices holds its (..., M, W_local) TILE slice; every member returns the
  same (..., M, G * W_local) row: rms_norm (x / sqrt(mean(x^2) + eps) * gamma) or layer_norm
  ((x - mean) / sqrt(var + eps) * gamma + beta) over the FULL gathered row, slices in group-position order. Output
  dtype / layout = the input's. One ``ttnn.generic_op`` per call on the source route.
- gamma / beta: full-W weights replicated on every device, TILE (1, 1, 1, W) or ROW_MAJOR sticks (1, 1, ceil(W/32),
  32), float32 or bfloat16, interleaved; beta needs gamma, layer_norm, and gamma's dtype and layout.
- Supported: dtype float32 / bfloat16 / bfloat8_b (TILE only), fp32_dest_acc_en True / False, rank 2-4, W_local / M
  aligned or not, input DRAM interleaved or L1 HEIGHT / WIDTH sharded, output DRAM / L1 interleaved
  (memory_config) or an L1 HEIGHT / WIDTH shard spec, or a preallocated ``output_tensor`` (written in place and
  returned), cluster_axis 0 / 1, Linear / Ring, num_links 1 / 2 / None (all usable links, at most 2).
- Excluded today (NotImplementedError): float32 with fp32_dest_acc_en=False; bfloat8_b with W_local % 32 != 0.
  Unsupported axis values and placements raise NotImplementedError (the golden harness's xfail contract); argument
  errors raise ValueError; plan errors raise RuntimeError. No refusal dispatches anything or adds a cache entry.
- Program cache: a call with the same program-defining fields (shapes, dtypes, layouts, norm, weights' presence and
  format, placement, topology, links, compute config) on fresh buffers and fresh weight values is a hit and uses the
  current buffers; changing one of those fields is a miss, and returning to it is a hit again.

Mesh: every test runs on the mesh the golden suite runs the (topology, cluster_axis) pair on (conftest.agrn_mesh).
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

SOURCE_ENTRY = "ttnn.operations.all_gather_rms_norm:all_gather_rms_norm"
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


NATIVE_ENTRY = "ttnn:all_gather_rms_norm"  # the registered C++ operation (the Python package re-exports it)


def _selection():
    # The op is native now: by default the suite runs (and checks) the C++ operation; TT_PRE_MIGRATION_MODE=source
    # keeps the generic-route checks for a tree that still has the Python program descriptor.
    mode = os.environ.get(MODE_ENV, "native") or "native"
    entry = os.environ.get(ENTRY_ENV, "") or (NATIVE_ENTRY if mode == "native" else "")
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
        if name.startswith("ttnn.operations.all_gather_rms_norm") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native all_gather_rms_norm must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def all_gather_rms_norm_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"all_gather_rms_norm acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import gc  # noqa: E402

import torch  # noqa: E402

import agrn_pm_lib as lib  # noqa: E402  (conftest puts this directory on sys.path)
from agrn_pm_lib import BF8, BF16, F32, HS, IL, LINEAR, RING, RM, TL, WS, Case  # noqa: E402
from tests.ttnn.unit_tests.operations.all_gather_rms_norm.agrn_ref.helpers import (
    create_ttnn_input_tensor,
    replicate,
)  # noqa: E402


def _dispatched_once(op):
    """The source route dispatches exactly one ttnn.generic_op per call (one fused mesh program)."""
    assert op.last_dispatches == (1 if op.mode == "source" else 0), f"{op.last_dispatches} generic_op calls"


def _separate_storage(out, tx):
    """The output never aliases the input (compared within one buffer type: DRAM and L1 addresses are separate)."""
    if out.memory_config().buffer_type == tx.memory_config().buffer_type:
        assert set(lib.addresses(out)).isdisjoint(lib.addresses(tx)), "output aliases the input"


def _fresh_cache(mesh):
    mesh.clear_program_cache()
    mesh.enable_program_cache()
    assert mesh.num_program_cache_entries() == 0


# =====================================================================================================================
# 1. One representative case per planner branch, reached through the public inputs. Each: values against the torch
#    oracle on every device and slice, output metadata and memory config, one dispatch, the input left untouched.
# =====================================================================================================================

PLANNER_CASES = [
    # interleaved, several tiles per slice: the q_a latent PERF FOCUS call (ROW_MAJOR stick gamma, Ring, 2 links)
    Case((1, 1, 640, 384)),
    # one tile per slice, LayerNorm + gamma + beta: the indexer-k PERF FOCUS call
    Case((1, 1, 640, 32), norm="layer_norm", beta=True),
    # the model's exact indexer call: TILE gamma + beta, HiFi2, 16-bit DEST
    Case((1, 1, 640, 32), norm="layer_norm", gamma=TL, beta=True, fp32_dest=False, fidelity=ttnn.MathFidelity.HiFi2),
    # minimum work: a single tile, no gamma, Linear, 1 link
    Case((1, 1, 32, 32), gamma=None, topology=LINEAR, num_links=1),
    # wide decode row (dense-FFN norm), TILE gamma, Ring, 1 link
    Case((1, 1, 32, 1792), gamma=TL, num_links=1),
    # batched rank 4, float32 end to end, float32 TILE gamma, Linear, 2 links
    Case((2, 1, 128, 256), dtype=F32, gamma=TL, gamma_dtype=F32, topology=LINEAR),
    Case((2, 4, 64, 128), norm="layer_norm", gamma=TL, beta=True),
    # rank 3 and rank 2
    Case(
        (1, 32, 384),
    ),
    Case((640, 384), norm="layer_norm", gamma=None, topology=LINEAR, num_links=1),
    # W_local not a multiple of 32 (slices land at non-tile offsets), with and without M aligned
    Case((1, 1, 17, 50), num_links=1),
    Case((1, 1, 32, 50), dtype=F32, norm="layer_norm", gamma=TL, gamma_dtype=F32, topology=LINEAR),
    Case((2, 1, 128, 100), norm="layer_norm", gamma=TL, beta=True, fp32_dest=False),
    # M not a multiple of 32, W_local aligned; M = 1 (single-user decode)
    Case((1, 1, 100, 512), gamma=TL),
    Case((1, 1, 1, 384), gamma=None),
    # bfloat8_b input with 16-bit DEST (LayerNorm), bf16 gamma mixed with it
    Case((1, 1, 640, 384), dtype=BF8, norm="layer_norm", beta=True, fp32_dest=False),
    # float32 gamma with a bfloat16 input (mixed weight format)
    Case((1, 1, 64, 1000), gamma=RM, gamma_dtype=F32, norm="layer_norm", beta=True, fp32_dest=False),
    # LayerNorm with a large row mean (variance must not cancel), fp32 end to end
    Case((1, 1, 128, 384), dtype=F32, norm="layer_norm", gamma=TL, gamma_dtype=F32, beta=True, topology=LINEAR),
    # HEIGHT_SHARDED input -> sharded output: one tile-row shards; W tail in the shard; a large fp32 row
    Case((1, 1, 640, 384), mem=HS, out="sharded"),
    Case((1, 1, 32, 50), mem=HS, out="sharded", norm="layer_norm", beta=True),
    Case((1, 1, 640, 1536), dtype=F32, mem=HS, out="sharded"),
    Case((1, 1, 640, 384), mem=HS, out="sharded", norm="layer_norm", beta=True, fp32_dest=False),
    # WIDTH_SHARDED input -> sharded output: many shards; LN over several gather tiles; a 1-tile tail member;
    # a ragged last shard; a large R x k pre-combine; one shard (k = 1)
    Case((1, 1, 640, 384), mem=WS, out="sharded"),
    Case((1, 1, 32, 384), mem=WS, out="sharded", norm="layer_norm", beta=True),
    Case((2, 1, 128, 100), mem=WS, out="sharded", norm="layer_norm", beta=True),
    Case((1, 1, 32, 8192), mem=WS, out="sharded"),
    Case((1, 1, 2048, 384), mem=WS, out="sharded", norm="layer_norm", beta=True),
    Case((1, 1, 640, 32), mem=WS, out="sharded", norm="layer_norm", beta=True),
    # L1 interleaved output (the q_a norm's real call), DRAM_MEMORY_CONFIG passed explicitly, a W tail into L1
    Case((1, 1, 640, 384), out="l1"),
    Case((1, 1, 640, 384), out="dram", topology=LINEAR, num_links=1),
    Case((1, 1, 17, 50), out="l1", num_links=1),
    Case((1, 1, 100, 512), out="l1", norm="layer_norm", gamma=TL, beta=True, topology=LINEAR),
    # num_links=None: every usable link (at most 2)
    Case((1, 1, 128, 384), num_links=None),
    # every optional argument left at its default (Linear, epsilon 1e-6, num_links None, HiFi4 + fp32 DEST)
    Case((1, 1, 64, 256), gamma=None, topology=LINEAR, num_links=None, minimal=True),
    Case((1, 1, 64, 256), norm="layer_norm", gamma=TL, beta=True, topology=LINEAR, num_links=None, minimal=True),
    # cluster_axis 0 (a mesh column)
    Case((1, 1, 640, 384), cluster_axis=0),
    Case((1, 1, 64, 128), cluster_axis=0, norm="layer_norm", gamma=TL, beta=True, topology=LINEAR, num_links=1),
    Case((1, 1, 32, 50), cluster_axis=0, out="l1", topology=LINEAR),
    Case((1, 1, 640, 384), cluster_axis=0, mem=WS, out="sharded"),
]


def _axis_param(c, cid=None):
    return pytest.param(c, id=cid or lib.case_id(c), marks=[pytest.mark.agrn_axis(c.cluster_axis)])


@pytest.mark.parametrize("case", [_axis_param(c) for c in PLANNER_CASES])
def test_planner_branch(case, agrn_mesh, all_gather_rms_norm_op):
    mesh = agrn_mesh(case.topology, case.cluster_axis)
    offset = 50.0 if (case.dtype == F32 and case.norm == "layer_norm" and case.shape == (1, 1, 128, 384)) else 0.0
    x = None
    if offset:
        x = lib.stacked_input(mesh, case.shape, case.dtype, seed=3, layer_norm=True, offset=offset)
    b = lib.build(mesh, case, seed=3, x=x)
    out, _ = lib.call(all_gather_rms_norm_op, mesh, b)
    _dispatched_once(all_gather_rms_norm_op)
    lib.check(out, b, mesh=mesh)
    _separate_storage(out, b.tx)
    lib.check_input_untouched(b)


# =====================================================================================================================
# 2. Exact patterns: per-device constants plus a per-row offset, fp32 end to end. A dropped, doubled, foreign or
#    misplaced slice, a mean / variance over W_local instead of W, a gamma / beta applied per slice or misaligned,
#    and any scale or offset error move the values by far more than the bound (max abs error, not just PCC).
# =====================================================================================================================

# (norm, gamma layout or None, beta, W_local, cluster_axis, topology)
PATTERNS = [
    ("rms_norm", None, False, 384, 1, RING),
    ("layer_norm", None, False, 384, 1, LINEAR),
    ("rms_norm", RM, False, 50, 1, RING),
    ("layer_norm", TL, True, 384, 1, RING),
    ("rms_norm", TL, False, 384, 0, RING),
    ("layer_norm", RM, True, 50, 0, LINEAR),
]


def _pattern_id(p):
    norm, gl, beta, w, axis, topo = p
    g = "nog" if gl is None else ("gRM" if gl == RM else "gTL")
    return f"{'ln' if norm == 'layer_norm' else 'rms'}-{g}{'b' if beta else ''}-w{w}-ax{axis}-{topo.name.lower()}"


@pytest.mark.parametrize(
    "pattern", [pytest.param(p, id=_pattern_id(p), marks=[pytest.mark.agrn_axis(p[4])]) for p in PATTERNS]
)
def test_exact_pattern(pattern, agrn_mesh, all_gather_rms_norm_op):
    norm, gamma_layout, with_beta, w_local, axis, topology = pattern
    mesh = agrn_mesh(topology, axis)
    rows, cols = tuple(mesh.shape)
    shape = (1, 1, 64, w_local)
    k = torch.arange(1, rows * cols + 1, dtype=torch.float32).reshape(rows, cols, 1, 1, 1, 1)
    row = (torch.arange(shape[-2], dtype=torch.float32) / 64.0).reshape(1, 1, 1, 1, -1, 1)
    x = (k + row).expand(rows, cols, *shape).contiguous()
    G = (rows, cols)[axis]
    W = G * w_local
    ramp = torch.arange(1, W + 1, dtype=torch.float32) / W
    case = Case(
        shape,
        dtype=F32,
        norm=norm,
        gamma=gamma_layout,
        gamma_dtype=F32,
        beta=with_beta,
        cluster_axis=axis,
        topology=topology,
        num_links=1,
    )
    b = lib.build(mesh, case, x=x, gamma=ramp, beta=-0.5 * ramp)
    out, _ = lib.call(all_gather_rms_norm_op, mesh, b)
    _dispatched_once(all_gather_rms_norm_op)
    # metadata only: PCC is degenerate on near-constant slices; the max-abs bound below is the stricter oracle
    lib.check(out, b, mesh=mesh, values=False)
    for idx, t in enumerate(ttnn.get_device_tensors(out)):
        r, c = divmod(idx, cols)
        got = ttnn.to_torch(t).to(torch.float32)
        want = b.expected[r, c].to(torch.float32)
        err = (got - want).abs().max().item()
        # a dropped / foreign / misplaced slice or weight is off by O(1); 5e-3 is the fp32 rel-RMS order of TOLERANCES
        assert err <= 5e-3 * want.abs().max().item(), f"device ({r},{c}): max abs error {err}"


# =====================================================================================================================
# 3. Preallocated outputs: written in place and returned (same buffer on every device), a garbage prefill fully
#    overwritten, a second call with new data overwrites again; the input is never aliased.
# =====================================================================================================================

PREALLOC = [
    Case((1, 1, 640, 384), out="dram"),
    Case((1, 1, 640, 384), out="l1"),
    Case((1, 1, 17, 50), out="l1", norm="layer_norm", gamma=TL, beta=True, num_links=1),
    Case((1, 1, 640, 384), mem=HS, out="sharded"),
    Case((2, 1, 128, 100), mem=WS, out="sharded", norm="layer_norm", beta=True),
    Case((1, 1, 64, 128), cluster_axis=0, out="dram", topology=LINEAR, num_links=1),
]


@pytest.mark.parametrize("case", [_axis_param(c) for c in PREALLOC])
def test_preallocated_output(case, agrn_mesh, all_gather_rms_norm_op):
    mesh = agrn_mesh(case.topology, case.cluster_axis)
    b1 = lib.build(mesh, case, seed=11)
    buf = lib.garbage_output(mesh, b1, b1.out_mc)
    buf_addr = lib.addresses(buf)
    for seed in (11, 12):
        b = b1 if seed == 11 else lib.build(mesh, case, seed=seed)
        kwargs = {k: v for k, v in b.kwargs.items() if k != "memory_config"}
        out = all_gather_rms_norm_op(b.tx, **kwargs, output_tensor=buf)
        _dispatched_once(all_gather_rms_norm_op)
        assert lib.addresses(out) == buf_addr, "the op must return the provided output_tensor"
        _separate_storage(out, b.tx)
        lib.check(out, b, mesh=mesh)
        lib.check(buf, b, mesh=mesh)
        lib.check_input_untouched(b)


# =====================================================================================================================
# 4. Program cache sequences. Counts are measured around the op call only (inputs, weights and outputs are built
#    before; readback after). One call = one program on both routes (the op is one fused mesh program), so a miss adds
#    exactly one entry.
# =====================================================================================================================

FRESH = [
    Case((1, 1, 128, 384)),  # interleaved, RM gamma, Ring
    Case((1, 1, 17, 50), out="l1", num_links=1),  # W tail into an L1 output
    Case((1, 1, 640, 384), mem=HS, out="sharded"),  # sharded input consumed in place, sharded output
    Case((2, 1, 128, 100), mem=WS, out="sharded", norm="layer_norm", gamma=TL, beta=True),
    Case((1, 1, 64, 128), cluster_axis=0, norm="layer_norm", gamma=TL, beta=True, topology=LINEAR, num_links=1),
]


@pytest.mark.parametrize("case", [_axis_param(c) for c in FRESH])
def test_cache_hits_on_fresh_buffers(case, agrn_mesh, all_gather_rms_norm_op):
    """A -> new A -> new A -> A again: same metadata, new input / gamma / beta values in new live buffers (all kept
    alive, so addresses must differ). The first call misses once; every later call hits and reads the CURRENT buffers
    (a stale address would reproduce the previous result and fail the oracle); earlier outputs stay intact; repeating
    the first call's tensors is bit-identical."""
    mesh = agrn_mesh(case.topology, case.cluster_axis)
    _fresh_cache(mesh)
    built, outs = [], []
    for i, seed in enumerate((21, 22, 23)):
        b = lib.build(mesh, case, seed=seed)
        for prev in built:
            assert set(lib.addresses(b.tx)).isdisjoint(lib.addresses(prev.tx)), "fresh input reused an address"
            if "gamma" in b.kwargs:
                assert set(lib.addresses(b.kwargs["gamma"])).isdisjoint(lib.addresses(prev.kwargs["gamma"]))
        out, delta = lib.call(all_gather_rms_norm_op, mesh, b)
        _dispatched_once(all_gather_rms_norm_op)
        assert delta == (1 if i == 0 else 0), f"call {i}: {delta} new program cache entries"
        for prev in outs:
            assert set(lib.addresses(out)).isdisjoint(lib.addresses(prev))
        built.append(b)
        outs.append(out)
    for b, out in zip(built, outs):
        lib.check(out, b, mesh=mesh)
    first = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(outs[0])]
    again, delta = lib.call(all_gather_rms_norm_op, mesh, built[0])
    assert delta == 0
    for a, bt in zip(first, ttnn.get_device_tensors(again)):
        assert torch.equal(a, ttnn.to_torch(bt)), "the same call twice must be bit-identical"
    lib.check(outs[1], built[1], mesh=mesh)  # a later hit must not write into an earlier output


BASE = Case((1, 1, 64, 384))
# Program-defining fields: each changes kernels, compile-time defines, circular buffers or the core / link plan.
VARIANTS = {
    "norm_layer_norm_beta": BASE.with_(norm="layer_norm", beta=True),  # compute path + a second weight
    "gamma_absent": BASE.with_(gamma=None),  # no weight CB / reader
    "gamma_tile": BASE.with_(gamma=TL),  # weight page format
    "gamma_fp32": BASE.with_(gamma_dtype=F32),  # weight data format
    "input_fp32": BASE.with_(dtype=F32),  # input / output data format
    "input_bf8b": BASE.with_(dtype=BF8),
    "output_l1": BASE.with_(out="l1"),  # output bank walk
    "topology_linear": BASE.with_(topology=LINEAR),  # fabric routing plan
    "num_links_1": BASE.with_(num_links=1),  # port cores
    "dest_16bit": BASE.with_(fp32_dest=False),  # compute config
    "fidelity_hifi2": BASE.with_(fidelity=ttnn.MathFidelity.HiFi2),
    "width_w_tail": BASE.with_(shape=(1, 1, 64, 50)),  # W_local alignment
    "input_height_sharded": BASE.with_(mem=HS, out="sharded"),  # placement
}


@pytest.mark.parametrize("name", list(VARIANTS))
def test_cache_program_variants(name, agrn_mesh, all_gather_rms_norm_op):
    """A -> B -> A -> B with B changing one program-defining field: B misses once, both return as hits, every output
    is correct."""
    mesh = agrn_mesh(RING, 1)
    _fresh_cache(mesh)
    seq = [("A", BASE, 1), ("B", VARIANTS[name], 1), ("A", BASE, 0), ("B", VARIANTS[name], 0)]
    for step, (label, case, want) in enumerate(seq):
        b = lib.build(mesh, case, seed=30 + step)
        out, delta = lib.call(all_gather_rms_norm_op, mesh, b)
        _dispatched_once(all_gather_rms_norm_op)
        assert delta == want, f"step {step} ({label}): {delta} new entries, expected {want}"
        lib.check(out, b, mesh=mesh)


def test_cache_epsilon_follows_each_call(agrn_mesh, all_gather_rms_norm_op):
    """epsilon a -> b -> a -> b on small-magnitude data (eps visibly changes the result). Each output follows its own
    epsilon. Whether epsilon is part of the program is the route's choice (b may miss once), but returning to an
    epsilon already seen must hit."""
    mesh = agrn_mesh(RING, 1)
    _fresh_cache(mesh)
    case = Case((1, 1, 64, 256), dtype=F32, gamma=TL, gamma_dtype=F32)
    x = lib.stacked_input(mesh, case.shape, F32, seed=41, scale=0.05)
    eps_a, eps_b = 1e-6, 1e-2
    deltas = []
    for step, eps in enumerate((eps_a, eps_b, eps_a, eps_b)):
        b = lib.build(mesh, case.with_(epsilon=eps), seed=41, x=x)
        out, delta = lib.call(all_gather_rms_norm_op, mesh, b)
        deltas.append(delta)
        lib.check(out, b, mesh=mesh)
        if step == 0:
            ref_a = b.expected
        if step == 1:
            assert (b.expected - ref_a).abs().max() > 0.1, "test data too large for epsilon to matter"
    assert deltas[0] == 1 and deltas[1] in (0, 1) and deltas[2:] == [0, 0], f"cache deltas {deltas}"


@pytest.mark.parametrize("start", ["allocated", "preallocated"])
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(Case((1, 1, 128, 384), out="dram"), id="dram"),
        pytest.param(Case((1, 1, 128, 384), out="l1"), id="l1"),
        pytest.param(Case((1, 1, 640, 384), mem=HS, out="sharded"), id="height_sharded"),
    ],
)
def test_cache_output_alias_transitions(case, start, agrn_mesh, all_gather_rms_norm_op):
    """allocated <-> preallocated output_tensor transitions, starting either way, with a new preallocated buffer each
    time: the program is shared (only the output address changes), every output lands in the buffer it should."""
    mesh = agrn_mesh(case.topology, case.cluster_axis)
    _fresh_cache(mesh)
    order = ["alloc", "pre", "alloc", "pre"] if start == "allocated" else ["pre", "alloc", "pre", "alloc"]
    keep = []
    for step, mode in enumerate(order):
        b = lib.build(mesh, case, seed=50 + step)
        extra = {}
        if mode == "pre":
            buf = lib.garbage_output(mesh, b, b.out_mc)
            extra["output_tensor"] = buf
        out, delta = lib.call(all_gather_rms_norm_op, mesh, b, **extra)
        _dispatched_once(all_gather_rms_norm_op)
        assert delta == (1 if step == 0 else 0), f"step {step} ({mode}): {delta} new entries"
        if mode == "pre":
            assert lib.addresses(out) == lib.addresses(buf)
        for prev in keep:
            assert set(lib.addresses(out)).isdisjoint(lib.addresses(prev[1]))
        keep.append((b, out))
    for b, out in keep:
        lib.check(out, b, mesh=mesh)


def test_cache_valid_invalid_valid(agrn_mesh, all_gather_rms_norm_op, expect_error):
    """A warmed program does not let invalid calls through: each refusal adds no entry and dispatches nothing, and the
    next valid call still hits and is correct."""
    mesh = agrn_mesh(RING, 1)
    _fresh_cache(mesh)
    b = lib.build(mesh, BASE, seed=60)
    out, delta = lib.call(all_gather_rms_norm_op, mesh, b)
    assert delta == 1
    lib.check(out, b, mesh=mesh)
    b_f32 = lib.build(mesh, BASE.with_(dtype=F32, fp32_dest=False), seed=61)
    bad_out = lib.garbage_output(mesh, lib.build(mesh, BASE.with_(shape=(1, 1, 32, 384)), seed=62), None)
    invalid = [
        (ValueError, "beta is only valid", b, {"beta": b.kwargs["gamma"]}),
        (NotImplementedError, "unsupported combination", b_f32, {}),
        (ValueError, "output_tensor must be", b, {"output_tensor": bad_out}),
        (ValueError, "epsilon must be finite", b, {"epsilon": -1.0}),
    ]
    for exc, msg, bb, extra in invalid:
        before = mesh.num_program_cache_entries()
        with expect_error(exc, msg):
            all_gather_rms_norm_op(bb.tx, **{**bb.kwargs, **extra})
        assert all_gather_rms_norm_op.last_dispatches == 0
        assert mesh.num_program_cache_entries() == before
    b2 = lib.build(mesh, BASE, seed=63)
    out2, delta = lib.call(all_gather_rms_norm_op, mesh, b2)
    assert delta == 0
    lib.check(out2, b2, mesh=mesh)


# =====================================================================================================================
# 5. Refusals: every rule the operation enforces today that a valid tensor can reach. Each raises before anything
#    is dispatched and adds no program-cache entry.
# =====================================================================================================================


def _base(mesh, **kw):
    return lib.build(mesh, Case((1, 1, 64, 128), **kw), seed=70)


def _with(b, **kw):
    return (b.tx,), {**b.kwargs, **kw}


def _rank1(mesh):
    t = ttnn.from_torch(
        torch.randn(64), dtype=BF16, layout=RM, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )
    return (t,), {"cluster_axis": 1}


def _input_like(mesh, b, *, dtype=BF16, layout=TL, memory_config=None, memory_layout=IL):
    return create_ttnn_input_tensor(
        b.x.to(torch.float32),
        mesh,
        dtype=dtype,
        layout=layout,
        memory_config=memory_config,
        memory_layout=memory_layout,
    )


def _input_variant(mesh, **kw):
    b = _base(mesh)
    return (_input_like(mesh, b, **kw),), dict(b.kwargs)


def _weight(mesh, W, *, dtype=BF16, layout=TL, rows=None, memory_layout=IL):
    shape = (1, 1, 1, W) if rows is None else (1, 1, rows, 32)
    return create_ttnn_input_tensor(
        replicate(torch.randn(shape), mesh), mesh, dtype=dtype, layout=layout, memory_layout=memory_layout
    )


def _W(mesh, b):
    return b.out_shape[-1]


def _mc(layout, buffer_type, spec=True):
    if not spec:
        return ttnn.MemoryConfig(layout, buffer_type)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    return ttnn.MemoryConfig(layout, buffer_type, ttnn.ShardSpec(grid, (32, 64), ttnn.ShardOrientation.ROW_MAJOR))


def _whole_grid_height_shard(mesh):
    grid = mesh.compute_with_storage_grid_size()
    n = grid.x * grid.y
    case = Case((1, 1, 32 * n, 32), mem=HS, gamma=None)
    return _with(lib.build(mesh, case, seed=71))


VE, NIE, RTE = ValueError, NotImplementedError, RuntimeError

REFUSALS = {
    # validate(): argument errors (ValueError)
    "rank_1": (VE, "input rank must be >= 2", _rank1),
    "norm_type_unknown": (VE, "unknown norm_type", lambda m: _with(_base(m), norm_type="group_norm")),
    "beta_without_gamma": (
        VE,
        "beta requires gamma",
        lambda m: _with(_base(m, gamma=None), norm_type="layer_norm", beta=_weight(m, _W(m, _base(m)))),
    ),
    "beta_with_rms_norm": (VE, "beta is only valid", lambda m: _with(_base(m), beta=_base(m).kwargs["gamma"])),
    "cluster_axis_2": (VE, "cluster_axis must be 0 or 1", lambda m: _with(_base(m), cluster_axis=2)),
    "epsilon_negative": (VE, "epsilon must be finite", lambda m: _with(_base(m), epsilon=-1e-6)),
    "epsilon_inf": (VE, "epsilon must be finite", lambda m: _with(_base(m), epsilon=float("inf"))),
    "epsilon_nan": (VE, "epsilon must be finite", lambda m: _with(_base(m), epsilon=float("nan"))),
    "epsilon_none": (VE, "epsilon must be finite", lambda m: _with(_base(m), epsilon=None)),
    "gamma_tile_width": (
        VE,
        "gamma shape",
        lambda m: _with(_base(m, gamma=None), gamma=_weight(m, _W(m, _base(m)) - 32)),
    ),
    "gamma_tile_rows": (VE, "gamma shape", lambda m: _with(_base(m, gamma=None), gamma=_weight(m, 32, rows=1))),
    "gamma_sticks_count": (
        VE,
        "gamma shape",
        lambda m: _with(_base(m, gamma=None), gamma=_weight(m, 0, layout=RM, rows=_W(m, _base(m)) // 32 + 1)),
    ),
    "beta_shape": (
        VE,
        "beta shape",
        lambda m: _with(_base(m, gamma=TL), norm_type="layer_norm", beta=_weight(m, _W(m, _base(m)) + 32)),
    ),
    "beta_dtype_differs": (
        VE,
        "beta must have gamma's dtype and layout",
        lambda m: _with(_base(m, gamma=TL), norm_type="layer_norm", beta=_weight(m, _W(m, _base(m)), dtype=F32)),
    ),
    "beta_layout_differs": (
        VE,
        "beta must have gamma's dtype and layout",
        lambda m: _with(
            _base(m, gamma=TL), norm_type="layer_norm", beta=_weight(m, 0, layout=RM, rows=_W(m, _base(m)) // 32)
        ),
    ),
    "output_tensor_shape": (
        VE,
        "output_tensor must be",
        lambda m: _with(_base(m), output_tensor=lib.garbage_output(m, lib.build(m, Case((1, 1, 32, 128))), None)),
    ),
    "output_tensor_dtype": (
        VE,
        "output_tensor must be",
        lambda m: _with(
            _base(m), output_tensor=lib.garbage_output(m, lib.build(m, Case((1, 1, 64, 128), dtype=F32)), None)
        ),
    ),
    # validate(): unsupported axis values and excluded cells (NotImplementedError: UnsupportedAxisValue/ExcludedCell)
    "input_row_major": (NIE, "layout", lambda m: _input_variant(m, layout=RM)),
    "input_bfloat4_b": (NIE, "dtype", lambda m: _input_variant(m, dtype=ttnn.bfloat4_b)),
    "gamma_bfloat8_b": (
        NIE,
        "gamma_dtype",
        lambda m: _with(_base(m, gamma=None), gamma=_weight(m, _W(m, _base(m)), dtype=BF8)),
    ),
    "num_links_3": (NIE, "num_links", lambda m: _with(_base(m), num_links=3)),
    "num_links_0": (NIE, "num_links", lambda m: _with(_base(m), num_links=0)),
    "topology_mesh": (NIE, "topology", lambda m: _with(_base(m), topology=ttnn.Topology.Mesh)),
    "input_block_sharded": (
        NIE,
        "memory_layout",
        lambda m: _input_variant(m, memory_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED),
    ),
    "excluded_fp32_16bit_dest": (
        NIE,
        "unsupported combination",
        lambda m: _with(lib.build(m, Case((1, 1, 64, 128), dtype=F32, fp32_dest=False))),
    ),
    "excluded_bf8b_w_tail": (
        NIE,
        "unsupported combination",
        lambda m: _with(lib.build(m, Case((1, 1, 64, 50), dtype=BF8))),
    ),
    "input_l1_interleaved": (
        NIE,
        "interleaved input must be in DRAM",
        lambda m: _input_variant(m, memory_config=ttnn.L1_MEMORY_CONFIG),
    ),
    "output_l1_small_interleaved": (
        NIE,
        "interleaved output must be in DRAM or L1",
        lambda m: _with(_base(m), memory_config=_mc(IL, ttnn.BufferType.L1_SMALL, spec=False)),
    ),
    "output_block_sharded": (
        NIE,
        "is not supported",
        lambda m: _with(_base(m), memory_config=_mc(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1)),
    ),
    "output_dram_height_sharded": (
        NIE,
        "is not supported",
        lambda m: _with(_base(m), memory_config=_mc(HS, ttnn.BufferType.DRAM)),
    ),
    "output_sharded_without_spec": (
        NIE,
        "needs a shard spec",
        lambda m: _with(_base(m), memory_config=_mc(HS, ttnn.BufferType.L1, spec=False)),
    ),
    "gamma_sharded": (
        NIE,
        "gamma must be interleaved",
        lambda m: _with(_base(m, gamma=None), gamma=_weight(m, _W(m, _base(m)), memory_layout=WS)),
    ),
    # planning: a sharded input that covers the whole worker grid leaves no cores for the fabric ports
    "no_port_cores": (RTE, "port cores needed", _whole_grid_height_shard),
}


@pytest.mark.parametrize("rid", list(REFUSALS))
def test_refusal(rid, agrn_mesh, all_gather_rms_norm_op, expect_error):
    mesh = agrn_mesh(RING, 1)
    exc, msg, make = REFUSALS[rid]
    args, kwargs = make(mesh)
    before = mesh.num_program_cache_entries()
    with expect_error(exc, msg):
        all_gather_rms_norm_op(*args, **kwargs)
    assert all_gather_rms_norm_op.last_dispatches == 0, "a refusal must not dispatch"
    assert mesh.num_program_cache_entries() == before, "a refusal must not add a program-cache entry"


def test_refusal_cluster_axis_of_size_one(agrn_mesh, all_gather_rms_norm_op, expect_error):
    """The group along cluster_axis must have >= 2 devices (on a 1 x N mesh, axis 0 has one)."""
    mesh = agrn_mesh(RING, 1)
    if tuple(mesh.shape)[0] != 1:
        pytest.skip(f"mesh {tuple(mesh.shape)} has no axis of size 1")
    b = _base(mesh)
    with expect_error(ValueError, "cluster_axis 0 has size 1"):
        all_gather_rms_norm_op(b.tx, **{**b.kwargs, "cluster_axis": 0})
    assert all_gather_rms_norm_op.last_dispatches == 0


# =====================================================================================================================
# 6. Integration: the output is an ordinary device tensor another op consumes.
# =====================================================================================================================


def test_output_feeds_next_op(agrn_mesh, all_gather_rms_norm_op):
    mesh = agrn_mesh(RING, 1)
    b = lib.build(mesh, Case((1, 1, 640, 384), out="l1"), seed=80)
    out, _ = lib.call(all_gather_rms_norm_op, mesh, b)
    nxt = ttnn.add(out, out)
    lib.check(nxt, b, mesh=mesh, expected=(b.expected.to(torch.float32) * 2).to(b.expected.dtype))


# =====================================================================================================================
# 7. Scenarios the removed probes reached: persistent per-mesh state across a mesh close / reopen and a shape change;
#    the L1-fit boundaries (a wide HEIGHT shard; a large fp32 output in L1 interleaved).
# =====================================================================================================================


def test_mesh_reopen_and_shape_change(agrn_mesh, _agrn_mesh_cache, all_gather_rms_norm_op):
    """Small shape, larger shape, then the mesh is closed and reopened (same shape, new device objects) and the small
    shape runs again: every call is correct, nothing from the closed mesh is reused."""
    mesh = agrn_mesh(RING, 1)
    small, large = Case((1, 1, 64, 64), gamma=None), Case((1, 1, 640, 384), gamma=None)
    for case in (small, large, small):
        b = lib.build(mesh, case, seed=90)
        out, _ = lib.call(all_gather_rms_norm_op, mesh, b)
        lib.check(out, b, mesh=mesh)
    _agrn_mesh_cache.close()
    mesh = agrn_mesh(RING, 1)
    for case in (small, large):
        b = lib.build(mesh, case, seed=91)
        out, _ = lib.call(all_gather_rms_norm_op, mesh, b)
        _dispatched_once(all_gather_rms_norm_op)
        lib.check(out, b, mesh=mesh)


L1_FIT = [
    # the largest golden row count in float32 into an L1 interleaved output (CB region next to the L1 output pages)
    Case((1, 1, 2048, 1280), dtype=F32, gamma=None, norm="layer_norm", out="l1", topology=LINEAR),
    Case((1, 1, 640, 384), gamma=None, norm="layer_norm", out="l1", topology=LINEAR),
]


@pytest.mark.parametrize("case", [_axis_param(c) for c in L1_FIT])
def test_l1_fit_boundary(case, agrn_mesh, all_gather_rms_norm_op):
    mesh = agrn_mesh(case.topology, case.cluster_axis)
    b = lib.build(mesh, case, seed=95)
    out, _ = lib.call(all_gather_rms_norm_op, mesh, b)
    _dispatched_once(all_gather_rms_norm_op)
    lib.check(out, b, mesh=mesh)


WIDE_HEIGHT_SHARD = Case((128, 8192), dtype=BF8, mem=HS, out="sharded", norm="layer_norm", beta=True, cluster_axis=0)


def _refuse_wide_height_shard(mesh, op, expect_error):
    """A wide HEIGHT shard (8192 bfloat8_b columns per shard row, LayerNorm + beta, its sharded output in L1): the
    op's circular buffers cannot sit below the L1 buffers, so it refuses (UnsupportedAxisValue, NotImplementedError)
    before dispatching, instead of overlapping them."""
    b = lib.build(mesh, WIDE_HEIGHT_SHARD, seed=95)
    before = mesh.num_program_cache_entries()
    with expect_error(NotImplementedError, "circular buffers do not fit"):
        op(b.tx, **b.kwargs)
    assert op.last_dispatches == 0
    assert mesh.num_program_cache_entries() == before


@pytest.mark.agrn_axis(0)
def test_refusal_circular_buffers_do_not_fit(agrn_mesh, _agrn_mesh_cache, all_gather_rms_norm_op, expect_error):
    mesh = agrn_mesh(WIDE_HEIGHT_SHARD.topology, WIDE_HEIGHT_SHARD.cluster_axis)
    try:
        _refuse_wide_height_shard(mesh, all_gather_rms_norm_op, expect_error)
    finally:
        _agrn_mesh_cache.close()  # whatever the refused call left on this mesh must not reach other tests


@pytest.mark.agrn_axis(0)
def test_valid_call_after_cb_fit_refusal(agrn_mesh, _agrn_mesh_cache, all_gather_rms_norm_op, expect_error):
    """A refusal leaves no state behind: after the wide-HEIGHT-shard refusal (and every tensor of it released), a
    small valid call on the same mesh succeeds and is correct. (Source today: the refused call leaves an L1 buffer
    low in L1, at the same address in every run, and every later call on that mesh is refused by the same CB-fit
    check until the mesh is reopened.)"""
    mesh = agrn_mesh(WIDE_HEIGHT_SHARD.topology, WIDE_HEIGHT_SHARD.cluster_axis)
    try:
        _refuse_wide_height_shard(mesh, all_gather_rms_norm_op, expect_error)
        gc.collect()
        b = lib.build(mesh, Case((1, 1, 1, 384), gamma=None, cluster_axis=0, topology=LINEAR, num_links=1), seed=96)
        out, _ = lib.call(all_gather_rms_norm_op, mesh, b)
        _dispatched_once(all_gather_rms_norm_op)
        lib.check(out, b, mesh=mesh)
    finally:
        _agrn_mesh_cache.close()
