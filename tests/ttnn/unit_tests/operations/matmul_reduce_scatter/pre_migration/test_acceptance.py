# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.matmul_reduce_scatter:matmul_reduce_scatter``.

Every test calls the operation through the ``matmul_reduce_scatter_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract (what the operation promises today):
    matmul_reduce_scatter(input_tensor, weight, *, cluster_axis, scatter_dim=-2, topology=Linear, num_links=None,
                          compute_kernel_config=None, memory_config=None, split_width=None, split_memory_config=None)
    Every chip multiplies its A (..., M, K) by its W (K, N) (fp32 accumulation, any math fidelity), the group along
    ``cluster_axis`` sums the partials and the chip at group position p keeps block p of the scattered dim (rows for
    -2, columns for -1; positive dims are canonicalized). Output: bfloat16, TILE, interleaved in ``memory_config``'s
    buffer (DRAM by default), shape A[:-1] + [N] with the scattered dim / G. With ``split_width`` the op returns two
    tensors (lo, hi): each chip's output columns [0, split_width) in ``memory_config`` and the rest in
    ``split_memory_config`` (default: the first's). Inputs are untouched.
    Supported: A bfloat16 / bfloat8_b, W bfloat8_b, TILE, M/K/N multiples of 32, A rank 2-4 with leading dims 1,
    A and W DRAM interleaved, cluster_axis 1, scatter_dim -1 / -2, Linear or Ring (Ring needs a fabric that wraps the
    axis when G >= 3; a 2-chip Ring is the line), num_links 2 (None: what every hop of the group has), outputs DRAM or
    L1 interleaved, the scattered extent a multiple of 32 * G, 0 < split_width < each chip's width, a multiple of 32.
    Refusals: support-axis values outside SUPPORTED raise NotImplementedError (UnsupportedAxisValue); what the call
    or the live cluster cannot satisfy raises ValueError.
    One ``ttnn.generic_op`` dispatch per call (source). Program-defining: shapes, dtypes, scatter_dim, topology, links,
    fidelity / dst sync, split_width, output buffer types. Per call (cache hit): every tensor's address and data.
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

SOURCE_ENTRY = "ttnn.operations.matmul_reduce_scatter:matmul_reduce_scatter"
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
        if name.startswith("ttnn.operations.matmul_reduce_scatter") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native matmul_reduce_scatter must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def matmul_reduce_scatter_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"matmul_reduce_scatter acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import torch

import tests.ttnn.unit_tests.operations.matmul_reduce_scatter.pre_migration.mrs_pre_migration_helpers as h
from tests.ttnn.unit_tests.operations.matmul_reduce_scatter.pre_migration.mrs_pre_migration_helpers import Case

LINE, RING = ttnn.Topology.Linear, ttnn.Topology.Ring
DRAM_MC, L1_MC = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
DRAM, L1 = ttnn.BufferType.DRAM, ttnn.BufferType.L1
BF16, BF8 = ttnn.bfloat16, ttnn.bfloat8_b


def _hifi4():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)


def _hifi2_full_sync():
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, dst_full_sync_en=True
    )


def _call_kwargs(topology=LINE, **kwargs):
    return {"cluster_axis": h.CLUSTER_AXIS, "topology": topology, "num_links": h.NUM_LINKS, **kwargs}


def _dispatched_once(op):
    # source: one ttnn.generic_op dispatch of one mesh program per call (the strip path too); native: none
    if op.mode == "source":
        assert op.last_dispatches == 1, f"expected one generic_op dispatch, got {op.last_dispatches}"


def _entries(mesh):
    return mesh.num_program_cache_entries()


def _run_case(op, mesh, a_shape, w_shape, dtype, scatter_dim, kwargs, *, topology=LINE, seed=0):
    case = Case(mesh, a_shape, w_shape, dtype=dtype, scatter_dim=scatter_dim, seed=seed)
    ta, tw = case.device_inputs()
    out = op(ta, tw, **_call_kwargs(topology=topology, scatter_dim=scatter_dim, **kwargs))
    _dispatched_once(op)
    case.check(
        out,
        buffer_type=h.buffer_type_of(kwargs.get("memory_config")),
        split_width=kwargs.get("split_width"),
        split_buffer_type=(
            h.buffer_type_of(kwargs["split_memory_config"]) if kwargs.get("split_memory_config") is not None else None
        ),
    )
    return case, out


# ------------------------------------------------------------------ one representative call per planner branch
# (id, A shape, W shape, activation dtype, scatter_dim, extra kwargs). Shapes keep M and N multiples of 128 so every
# case runs whether the group along axis 1 has 2 or 4 chips. Weights are always bfloat8_b (the one supported).
LINE_CASES = [
    # rows scattered, bf16 activations, the default DRAM output: the base piece path
    pytest.param((1, 1, 256, 512), (512, 1024), BF16, -2, {}, id="rows_bf16_dram"),
    # columns scattered, block-float activations, L1 output (L1 output pages come out of the plan's L1 budget)
    pytest.param((1, 1, 256, 512), (512, 1024), BF8, -1, {"memory_config": L1_MC}, id="cols_bf8_l1"),
    # A rank 2 and rank 3 (leading dims of 1 are accepted, the output keeps A's rank)
    pytest.param((256, 512), (512, 1024), BF16, -2, {}, id="rank2_rows"),
    pytest.param((1, 256, 512), (512, 1024), BF16, -1, {}, id="rank3_cols"),
    # positive scatter dims are canonicalized: 3 -> -1, 2 -> -2 for a rank-4 A
    pytest.param((1, 1, 256, 512), (512, 1024), BF16, 3, {}, id="scatter_dim_pos3"),
    pytest.param((1, 1, 256, 512), (512, 1024), BF16, 2, {}, id="scatter_dim_pos2"),
    # smallest work: one K tile; one tile row (rows) / one tile column (cols) per chip when G = 4
    pytest.param((1, 1, 128, 32), (32, 128), BF16, -2, {}, id="min_tiles_rows"),
    pytest.param((1, 1, 32, 32), (32, 128), BF16, -1, {}, id="min_tiles_cols"),
    # odd tile counts: K 13 tiles, N 20 tiles, M 12 tiles (partial final blocks)
    pytest.param((1, 1, 384, 416), (416, 640), BF16, -2, {}, id="odd_tiles_rows"),
    # output split, rows scattered: lo in L1, hi in DRAM (the production [q_a | kv_a] placement)
    pytest.param(
        (1, 1, 256, 512),
        (512, 1280),
        BF16,
        -2,
        {"split_width": 1024, "memory_config": L1_MC, "split_memory_config": DRAM_MC},
        id="split_rows_l1_dram",
    ),
    # output split, columns scattered: hi inherits the first output's placement (L1)
    pytest.param(
        (1, 1, 256, 512), (512, 1024), BF16, -1, {"split_width": 64, "memory_config": L1_MC}, id="split_cols_l1"
    ),
    # output split, DRAM lo and L1 hi
    pytest.param(
        (1, 1, 256, 512),
        (512, 1024),
        BF8,
        -2,
        {"split_width": 512, "memory_config": DRAM_MC, "split_memory_config": L1_MC},
        id="split_rows_dram_l1",
    ),
    # compute config: HiFi4, and a caller asking for full DEST sync
    pytest.param((1, 1, 256, 512), (512, 1024), BF16, -2, {"compute_kernel_config": _hifi4()}, id="hifi4_rows"),
    pytest.param(
        (1, 1, 256, 512), (512, 1024), BF16, -1, {"compute_kernel_config": _hifi2_full_sync()}, id="full_sync_cols"
    ),
    # production shapes: Kimi K3 q_a_proj (columns, Linear) and MiMo mlp_down (rows, deep K, HiFi4)
    pytest.param((1, 1, 640, 1792), (1792, 1536), BF16, -1, {}, id="q_a_proj_cols"),
    pytest.param((1, 1, 640, 4096), (4096, 4096), BF16, -2, {"compute_kernel_config": _hifi4()}, id="mlp_down_rows"),
]


@pytest.mark.parametrize("a_shape, w_shape, dtype, scatter_dim, kwargs", LINE_CASES)
def test_linear(matmul_reduce_scatter_op, mrs_line_mesh, a_shape, w_shape, dtype, scatter_dim, kwargs):
    _run_case(matmul_reduce_scatter_op, mrs_line_mesh, a_shape, w_shape, dtype, scatter_dim, kwargs)


def _exact_inputs(mesh, scatter_dim):
    """Integer data whose group sum is exact in bf16 (every partial and subset sum is an integer < 256) and exact in
    bfloat8_b (each 16-wide weight block is constant): A row m has ones at K column 0 and at 1 + (m // 32) % 4;
    W row 0 holds the chip's rank + 1, W row 1 + i holds (i + 1) + 8 * ((n // 32) % 4). A dropped, doubled or foreign
    partial changes the rank term; a row or column block on the wrong chip changes the row / column term."""
    rows, cols = tuple(mesh.shape)
    M, K = 128, 64
    N = 256 if scatter_dim == -2 else 128
    a = torch.zeros((rows, cols, 1, 1, M, K), dtype=torch.float32)
    m = torch.arange(M)
    a[..., :, 0] = 1
    a[..., m, 1 + (m // 32) % 4] = 1
    w = torch.zeros((rows, cols, K, N), dtype=torch.float32)
    w[:, :, 0, :] = (torch.arange(rows * cols, dtype=torch.float32) + 1).reshape(rows, cols, 1)
    col_code = 8 * ((torch.arange(N) // 32) % 4).float()
    for i in range(4):
        w[:, :, 1 + i, :] = (i + 1) + col_code
    return a.to(torch.bfloat16), w.to(torch.bfloat16)


def _run_exact(op, mesh, scatter_dim, topology):
    a, w = _exact_inputs(mesh, scatter_dim)
    expected = h.reference(a, w, scatter_dim)
    ta = h.to_mesh(a, mesh, dtype=BF16)
    tw = h.to_mesh(w, mesh, dtype=BF8)
    out = op(ta, tw, **_call_kwargs(topology=topology, scatter_dim=scatter_dim))
    _dispatched_once(op)
    shape = h.output_shape(list(a.shape[2:]), list(w.shape[2:]), scatter_dim, h.group_size(mesh))
    h.check_meta(out, shape=shape, buffer_type=DRAM, num_devices=mesh.get_num_devices())
    h.check_exact(out, expected)


@pytest.mark.parametrize("scatter_dim", [-2, -1], ids=["rows", "cols"])
def test_linear_exact_contributions(matmul_reduce_scatter_op, mrs_line_mesh, scatter_dim):
    _run_exact(matmul_reduce_scatter_op, mrs_line_mesh, scatter_dim, LINE)


def test_inputs_untouched_and_deterministic(matmul_reduce_scatter_op, mrs_line_mesh):
    op, mesh = matmul_reduce_scatter_op, mrs_line_mesh
    case = Case(mesh, (1, 1, 256, 512), (512, 1024), dtype=BF16, scatter_dim=-1, seed=5)
    ta, tw = case.device_inputs()
    kwargs = _call_kwargs(scatter_dim=-1)
    first = h.per_device(op(ta, tw, **kwargs))
    for _ in range(2):
        again = h.per_device(op(ta, tw, **kwargs))
        for idx, (x, y) in enumerate(zip(first, again)):
            assert torch.equal(x, y), f"device {idx}: output differs between identical calls"
    rows, cols = tuple(mesh.shape)
    for idx, (got_a, got_w) in enumerate(zip(h.per_device(ta), h.per_device(tw))):
        r, c = divmod(idx, cols)
        assert torch.equal(got_a, case.a[r, c].float()), f"device ({r},{c}): the op changed its input A"
        assert torch.equal(got_w, case.w[r, c].float()), f"device ({r},{c}): the op changed its weight"


def _links_per_hop(mesh):
    """The fewest forwarding links of any hop between neighbours along axis 1 (public fabric queries)."""
    rows, cols = tuple(mesh.shape)
    node = lambda r, c: mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c))  # noqa: E731
    counts = []
    for r in range(rows):
        for c in range(cols - 1):
            counts.append(len(ttnn.get_forwarding_link_indices(mesh, node(r, c), node(r, c + 1))))
            counts.append(len(ttnn.get_forwarding_link_indices(mesh, node(r, c + 1), node(r, c))))
    return min(counts)


def test_default_num_links(matmul_reduce_scatter_op, mrs_line_mesh, expect_error):
    # num_links=None resolves to the links every hop of the group has; 2 is the one supported value
    op, mesh = matmul_reduce_scatter_op, mrs_line_mesh
    case = Case(mesh, (1, 1, 256, 512), (512, 1024), scatter_dim=-2, seed=7)
    ta, tw = case.device_inputs()
    kwargs = {"cluster_axis": h.CLUSTER_AXIS, "scatter_dim": -2}
    if _links_per_hop(mesh) == h.NUM_LINKS:
        out = op(ta, tw, **kwargs)  # topology defaults to Linear
        _dispatched_once(op)
        case.check(out)
    else:
        with expect_error(NotImplementedError, "num_links"):
            op(ta, tw, **kwargs)


def test_ring_on_a_line_fabric(matmul_reduce_scatter_op, mrs_line_mesh, expect_error):
    # Ring on a fabric that does not wrap axis 1: refused for G >= 3; a 2-chip ring is the line and runs
    op, mesh = matmul_reduce_scatter_op, mrs_line_mesh
    case = Case(mesh, (1, 1, 256, 512), (512, 1024), scatter_dim=-2, seed=8)
    ta, tw = case.device_inputs()
    kwargs = _call_kwargs(topology=RING, scatter_dim=-2)
    if h.group_size(mesh) >= 3:
        with expect_error(ValueError, "(?i)wrap"):
            op(ta, tw, **kwargs)
    else:
        case.check(op(ta, tw, **kwargs))


# ------------------------------------------------------------------ refusals


def _random_inputs(
    mesh, a_shape, w_shape, *, a_dtype=BF16, w_dtype=BF8, a_layout=ttnn.TILE_LAYOUT, a_mc=None, w_mc=None
):
    a = h.random_stacked(mesh, a_shape, seed=11)
    w = h.random_stacked(mesh, w_shape, seed=12, scale=w_shape[0] ** -0.5)
    if a_dtype == ttnn.float32:
        a = a.float()
    ta = h.to_mesh(a, mesh, dtype=a_dtype, layout=a_layout, memory_config=a_mc)
    tw = h.to_mesh(w, mesh, dtype=w_dtype, memory_config=w_mc)
    return ta, tw


_A, _W = (1, 1, 256, 512), (512, 1024)
_ANY = (ValueError, NotImplementedError)
_SHARDED = ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG

# (id, input builder kwargs, call kwargs over the valid base call, exception type(s), message pattern)
REFUSALS = [
    # support axes (NotImplementedError: UnsupportedAxisValue)
    ("act_float32", {"a_dtype": ttnn.float32}, {}, NotImplementedError, "dtype"),
    ("weight_bfloat16", {"w_dtype": BF16}, {}, NotImplementedError, "weight_dtype"),
    ("act_row_major", {"a_layout": ttnn.ROW_MAJOR_LAYOUT}, {}, NotImplementedError, "layout"),
    ("rows_not_tile_aligned", {"a_shape": (1, 1, 250, 512)}, {}, NotImplementedError, "align"),
    ("num_links_1", {}, {"num_links": 1}, NotImplementedError, "num_links"),
    ("num_links_3", {}, {"num_links": 3}, NotImplementedError, "num_links"),
    ("scatter_dim_0", {}, {"scatter_dim": 0}, NotImplementedError, "scatter_dim"),
    ("scatter_dim_minus3", {}, {"scatter_dim": -3}, NotImplementedError, "scatter_dim"),
    # cluster_axis: outside SUPPORTED and (2) not a mesh axis; which check fires first is not part of the contract
    ("cluster_axis_0", {}, {"cluster_axis": 0}, _ANY, "cluster_axis"),
    ("cluster_axis_2", {}, {"cluster_axis": 2}, _ANY, "cluster_axis"),
    # caller errors (ValueError)
    ("act_leading_dim_2", {"a_shape": (2, 1, 256, 512)}, {}, ValueError, "rank"),
    ("act_rank5", {"a_shape": (1, 1, 1, 256, 512)}, {}, ValueError, "rank"),
    ("weight_k_mismatch", {"w_shape": (256, 1024)}, {}, ValueError, "K"),
    ("weight_rank3", {"w_shape": (1, 512, 1024)}, {}, ValueError, "K"),
    ("act_in_l1", {"a_mc": L1_MC}, {}, ValueError, "DRAM interleaved"),
    ("weight_in_l1", {"w_mc": L1_MC}, {}, ValueError, "DRAM interleaved"),
    ("output_sharded", {}, {"memory_config": _SHARDED}, ValueError, "interleaved"),
    ("split_output_sharded", {}, {"split_width": 512, "split_memory_config": _SHARDED}, ValueError, "interleaved"),
    ("rows_not_divisible", {"a_shape": (1, 1, 96, 512)}, {"scatter_dim": -2}, ValueError, "scatter"),
    ("cols_not_divisible", {"w_shape": (512, 96)}, {"scatter_dim": -1}, ValueError, "scatter"),
    ("split_width_unaligned", {}, {"split_width": 100}, ValueError, "split_width"),
    ("split_width_whole_output", {}, {"split_width": 1024}, ValueError, "split_width"),
    ("split_width_zero", {}, {"split_width": 0}, ValueError, "split_width"),
    ("split_width_negative", {}, {"split_width": -32}, ValueError, "split_width"),
]


@pytest.mark.parametrize("build, call, exc, pattern", [pytest.param(b, c, e, p, id=i) for i, b, c, e, p in REFUSALS])
def test_refusal(matmul_reduce_scatter_op, mrs_line_mesh, expect_error, build, call, exc, pattern):
    build = dict(build)
    ta, tw = _random_inputs(mrs_line_mesh, build.pop("a_shape", _A), build.pop("w_shape", _W), **build)
    kwargs = {**_call_kwargs(scatter_dim=-2), **call}
    before = _entries(mrs_line_mesh)
    with expect_error(exc, pattern):
        matmul_reduce_scatter_op(ta, tw, **kwargs)
    assert _entries(mrs_line_mesh) == before, "a refused call must not build a program"


# ------------------------------------------------------------------ program cache
# Program-defining: shapes, dtypes, scatter_dim, topology / links, fidelity, split_width and the output buffer types.
# Per call (must hit): the input, weight and output buffers and their data. A cold call adds at least one entry (the
# op's own program; the first call on a mesh also sets up persistent state, which builds no program).


def _hit(op, mesh, case, kwargs, *, expect_miss, keep=None):
    ta, tw = case.device_inputs()
    before = _entries(mesh)
    out = op(ta, tw, **kwargs)
    after = _entries(mesh)
    _dispatched_once(op)
    if expect_miss is None:
        pass  # a warm-up call: no cache expectation
    elif expect_miss:
        assert after > before, f"expected a program-cache miss, entries {before} -> {after}"
    else:
        assert after == before, f"expected a program-cache hit, entries {before} -> {after}"
    case.check(
        out,
        buffer_type=h.buffer_type_of(kwargs.get("memory_config")),
        split_width=kwargs.get("split_width"),
        split_buffer_type=(
            h.buffer_type_of(kwargs["split_memory_config"]) if kwargs.get("split_memory_config") is not None else None
        ),
    )
    if keep is not None:
        keep.append((ta, tw, out))
    return ta, tw, out


def _first_address(out):
    return (out[0] if isinstance(out, (list, tuple)) else out).buffer_address()


@pytest.mark.parametrize(
    "a_shape, w_shape, dtype, scatter_dim, extra",
    [
        pytest.param((1, 1, 256, 512), (512, 1024), BF16, -2, {}, id="rows_dram"),
        pytest.param((1, 1, 256, 512), (512, 1024), BF8, -1, {"memory_config": L1_MC}, id="cols_l1"),
        pytest.param(
            (1, 1, 256, 512),
            (512, 1280),
            BF16,
            -2,
            {"split_width": 1024, "memory_config": L1_MC, "split_memory_config": DRAM_MC},
            id="split_rows",
        ),
    ],
)
def test_cache_fresh_buffers_hit(matmul_reduce_scatter_op, mrs_line_mesh, a_shape, w_shape, dtype, scatter_dim, extra):
    # A -> new A -> new A: the same metadata, new data and live addresses; every hit reads the current buffers
    op, mesh = matmul_reduce_scatter_op, mrs_line_mesh
    kwargs = _call_kwargs(scatter_dim=scatter_dim, **extra)
    mesh.clear_program_cache()
    mesh.enable_program_cache()
    live = []
    for i in range(3):
        case = Case(mesh, a_shape, w_shape, dtype=dtype, scatter_dim=scatter_dim, seed=100 + 10 * i)
        _hit(op, mesh, case, kwargs, expect_miss=(i == 0), keep=live)
    for name, k in (("input", 0), ("weight", 1)):
        addrs = {t[k].buffer_address() for t in live}
        assert len(addrs) == len(live), f"the {name} buffers of the calls must be distinct live buffers"
    assert len({_first_address(t[2]) for t in live}) == len(live), "every call writes a fresh output"


# One field at a time over the base call (rows scattered, bf16, DRAM out, HiFi2, no split).
_BASE = ((1, 1, 256, 512), (512, 1024), BF16, -2, {})
SWITCHES = [
    pytest.param(((1, 1, 256, 512), (512, 1024), BF16, -1, {}), id="scatter_dim"),
    pytest.param(((1, 1, 256, 512), (512, 1024), BF8, -2, {}), id="act_dtype"),
    pytest.param(((1, 1, 384, 512), (512, 1024), BF16, -2, {}), id="rows"),
    pytest.param(((1, 1, 256, 1024), (1024, 1024), BF16, -2, {}), id="k"),
    pytest.param(((1, 1, 256, 512), (512, 1024), BF16, -2, {"memory_config": L1_MC}), id="output_l1"),
    pytest.param(((1, 1, 256, 512), (512, 1024), BF16, -2, {"split_width": 512}), id="split"),
    pytest.param(((1, 1, 256, 512), (512, 1024), BF16, -2, {"compute_kernel_config": _hifi4()}), id="fidelity"),
]


@pytest.mark.parametrize("variant", SWITCHES)
def test_cache_switch_and_return(matmul_reduce_scatter_op, mrs_line_mesh, variant):
    # A -> B -> A -> B: B changes one program-defining field (a new program), each return is a hit on fresh buffers
    op, mesh = matmul_reduce_scatter_op, mrs_line_mesh

    def call(spec, seed, expect_miss):
        a_shape, w_shape, dtype, scatter_dim, extra = spec
        case = Case(mesh, a_shape, w_shape, dtype=dtype, scatter_dim=scatter_dim, seed=seed)
        _hit(op, mesh, case, _call_kwargs(scatter_dim=scatter_dim, **extra), expect_miss=expect_miss)

    # one warm-up of each, every tensor dropped, so persistent per-mesh state exists before the counted sequence
    call(_BASE, 1, expect_miss=None)
    call(variant, 2, expect_miss=None)
    mesh.clear_program_cache()
    mesh.enable_program_cache()
    call(_BASE, 3, expect_miss=True)
    call(variant, 4, expect_miss=True)
    call(_BASE, 5, expect_miss=False)
    call(variant, 6, expect_miss=False)


def test_cache_valid_invalid_valid(matmul_reduce_scatter_op, mrs_line_mesh, expect_error):
    # a warmed call still refuses an invalid one, and the next valid call is a hit with the current buffers
    op, mesh = matmul_reduce_scatter_op, mrs_line_mesh
    kwargs = _call_kwargs(scatter_dim=-2)
    mesh.clear_program_cache()
    mesh.enable_program_cache()
    _hit(op, mesh, Case(mesh, _A, _W, seed=21), kwargs, expect_miss=True)
    bad_a, bad_w = _random_inputs(mesh, (1, 1, 96, 512), _W)
    before = _entries(mesh)
    with expect_error(ValueError, "scatter"):
        op(bad_a, bad_w, **kwargs)
    assert _entries(mesh) == before
    _hit(op, mesh, Case(mesh, _A, _W, seed=22), kwargs, expect_miss=False)


# ------------------------------------------------------------------ Ring (last: the ring mesh is a separate fabric)
RING_CASES = [
    # small columns-scattered bf16 call with DRAM output: the low-latency strip design (DeepSeek-V3 q_a_proj)
    pytest.param((1, 1, 640, 1792), (1792, 1536), BF16, -1, {}, id="strip_q_a_proj_cols"),
    # rows scattered at HiFi4 (MiMo o_proj): the ring piece path
    pytest.param((1, 1, 640, 2048), (2048, 4096), BF16, -2, {"compute_kernel_config": _hifi4()}, id="rows_hifi4"),
    # columns scattered with block-float activations and an L1 output: the piece path, not the strip
    pytest.param((1, 1, 640, 1792), (1792, 1536), BF8, -1, {"memory_config": L1_MC}, id="cols_bf8_l1"),
    # the [q_a | kv_a] split (GLM-5.3): lo in L1, hi in DRAM
    pytest.param(
        (1, 1, 640, 1536),
        (1536, 2624),
        BF16,
        -2,
        {"split_width": 2048, "memory_config": L1_MC, "split_memory_config": DRAM_MC},
        id="split_rows_l1_dram",
    ),
    # a small columns-scattered call (fewest tiles per chip on the ring)
    pytest.param((1, 1, 256, 512), (512, 1024), BF16, -1, {}, id="small_cols"),
]


@pytest.mark.parametrize("a_shape, w_shape, dtype, scatter_dim, kwargs", RING_CASES)
def test_ring(matmul_reduce_scatter_op, mrs_ring_mesh, a_shape, w_shape, dtype, scatter_dim, kwargs):
    _run_case(matmul_reduce_scatter_op, mrs_ring_mesh, a_shape, w_shape, dtype, scatter_dim, kwargs, topology=RING)


@pytest.mark.parametrize("scatter_dim", [-2, -1], ids=["rows", "cols"])
def test_ring_exact_contributions(matmul_reduce_scatter_op, mrs_ring_mesh, scatter_dim):
    _run_exact(matmul_reduce_scatter_op, mrs_ring_mesh, scatter_dim, RING)


def test_linear_on_a_ring_fabric(matmul_reduce_scatter_op, mrs_ring_mesh):
    # Linear under a fabric that wraps axis 1 runs (and gives the same sums)
    _run_case(matmul_reduce_scatter_op, mrs_ring_mesh, (1, 1, 256, 512), (512, 1024), BF16, -1, {}, topology=LINE)


@pytest.mark.parametrize(
    "a_shape, w_shape, dtype, scatter_dim, extra",
    [
        pytest.param((1, 1, 640, 1792), (1792, 1536), BF16, -1, {}, id="strip"),
        pytest.param((1, 1, 640, 2048), (2048, 4096), BF16, -2, {}, id="rows"),
    ],
)
def test_ring_cache_fresh_buffers_hit(
    matmul_reduce_scatter_op, mrs_ring_mesh, a_shape, w_shape, dtype, scatter_dim, extra
):
    op, mesh = matmul_reduce_scatter_op, mrs_ring_mesh
    kwargs = _call_kwargs(topology=RING, scatter_dim=scatter_dim, **extra)
    mesh.clear_program_cache()
    mesh.enable_program_cache()
    live = []
    for i in range(3):
        case = Case(mesh, a_shape, w_shape, dtype=dtype, scatter_dim=scatter_dim, seed=200 + 10 * i)
        _hit(op, mesh, case, kwargs, expect_miss=(i == 0), keep=live)
    assert len({t[0].buffer_address() for t in live}) == len(live)
    assert len({_first_address(t[2]) for t in live}) == len(live)
