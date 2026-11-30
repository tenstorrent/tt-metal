# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.indexer_fused:indexer_fused``.

Every test calls the operation through the ``indexer_fused_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (``indexer_fused(hidden_states, qr, wk, k_norm_weight, k_norm_bias, wq_b, weights_proj,
index_kv_cache, slot_idx, kv_actual_global, valid_global, *, layer_idx, num_layers, sp_axis, tp_axis, epsilon=1e-6,
rope_tensors=None, rotation=None, topology=Linear, num_links=None, compute_kernel_config=None)``):
    - Returns ``(q, weights)``: q (1, H, S/G, 128) bfloat8_b TILE, weights (1, 1, S/G, H) bfloat16 TILE, both freshly
      allocated DRAM interleaved on the inputs' mesh (G = the mesh extent along tp_axis). Writes the chunk's keys in
      place into ``index_kv_cache`` slot ``slot*num_layers + layer_idx``, rows [kv_actual_global, ceil32(valid_global));
      every other cache element and every input stays untouched. Positions and slot are read on device.
    - Supported: dtype bfloat16, weight_dtype {bfloat8_b, bfloat16}, TILE, variant {nope, rope_hadamard (rope_tensors +
      rotation)}, fp32_dest_acc_en {False, True}, sp_axis {0, 1}, topology {Linear, Ring (a Ring of G < 3 runs as the
      line)}, num_links {1, 2} (None = every discovered link). Default compute config: HiFi2, fp32 DEST.
    - Refusals: ValueError for caller errors (argument pairing, axes, shapes, dtypes, placement), UnsupportedAxisValue
      (a NotImplementedError) for an axis value outside SUPPORTED; nothing is dispatched on a refusal.
    - One ``ttnn.generic_op`` per source call. Program-defining: shapes, variant, weight dtype, DEST width, sp_axis,
      ring, links. Runtime: buffer addresses, positions / slot (device tensors) -> a fresh-buffer or new-position call
      is a cache hit. layer_idx / epsilon: the outputs follow; returning to a value already seen is a hit.

Not covered here (cannot be reached on this cluster through the public inputs): ``num_links`` above the discovered
link count (every hop here has 2 links), ``ExcludedCell`` (EXCLUSIONS is empty), the planner's L1-fit refusals (no
contract-valid shape overflows), and the fabric-route refusals (every mesh here is opened with wrap links).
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

SOURCE_ENTRY = "ttnn.operations.indexer_fused:indexer_fused"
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
        if name.startswith("ttnn.operations.indexer_fused") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native indexer_fused must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def indexer_fused_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"indexer_fused acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import re  # noqa: E402

import torch  # noqa: E402

from eval.golden_tests.indexer_fused.helpers import NUM_LAYERS, device_torch, sp_tp_of  # noqa: E402
from tests.ttnn.unit_tests.operations.indexer_fused.pre_migration.helpers import (  # noqa: E402
    GLM,
    K31,
    RING_1X4,
    RING_4X1,
    call_args,
    call_checked,
    expected_dispatches,
    inputs_of,
    make_case,
    new_activations,
    run_schedule,
)
from ttnn.operations._op_contract import UnsupportedAxisValue  # noqa: E402

SMALL = inputs_of(128, K31)  # the smallest golden input: one tile-row per TP rank at G = 4, two at G = 2


def _entries(mesh):
    return mesh.num_program_cache_entries()


def _rep(mesh, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _rope(mesh, *, cos_width=64, with_trans=True):
    rope = {
        "cos_matrix": _rep(mesh, torch.randn(1, 1, 256, cos_width)),
        "sin_matrix": _rep(mesh, torch.randn(1, 1, 256, 64)),
    }
    if with_trans:
        rope["trans_matrix"] = _rep(mesh, torch.randn(1, 1, 32, 32))
    return rope


def _rotation(mesh, n=128, dtype=ttnn.bfloat16):
    return _rep(mesh, torch.eye(n).reshape(1, 1, n, n), dtype=dtype)


# --------------------------------------------------------------------------- refusals
# Baseline: SMALL on the system mesh, sp_axis 0 (tp_axis 1). On the 2 x 2 box G = 2, so the per-device shapes are
# hidden (1, 1, 128, 1792), qr (1, 1, 64, 1536), wk (1792, 128), weights_proj (1792, 32), wq_b (1536, 4096). Each row
# changes one thing; `make` returns the call's overrides (positional names or keywords).


def _G(case):
    return case.G


REFUSALS = [
    # (id, make(case, mesh) -> overrides, exception type, message)
    (
        "rope_without_rotation",
        lambda c, m: {"rope_tensors": _rope(m)},
        ValueError,
        "indexer_fused: rope_tensors and rotation must be given together",
    ),
    (
        "rotation_without_rope",
        lambda c, m: {"rotation": _rotation(m)},
        ValueError,
        "indexer_fused: rope_tensors and rotation must be given together",
    ),
    (
        "tp_axis_equals_sp_axis",
        lambda c, m: {"tp_axis": c.sp_axis},
        ValueError,
        "indexer_fused: tp_axis must be 1 - sp_axis",
    ),
    (
        "sp_axis_out_of_range",
        lambda c, m: {"sp_axis": 2, "tp_axis": -1},
        ValueError,
        "indexer_fused: tp_axis must be 1 - sp_axis, got sp_axis=2, tp_axis=-1",
    ),
    ("num_links_3", lambda c, m: {"num_links": 3}, UnsupportedAxisValue, "indexer_fused: num_links=3 not in SUPPORTED"),
    (
        "topology_mesh",
        lambda c, m: {"topology": ttnn.Topology.Mesh},
        UnsupportedAxisValue,
        "indexer_fused: topology=",
    ),
    (
        "hidden_float32",
        lambda c, m: {"hidden_states": _rep(m, torch.randn(1, 1, 128, 1792), dtype=ttnn.float32)},
        UnsupportedAxisValue,
        "indexer_fused: dtype=",
    ),
    (
        "hidden_row_major",
        lambda c, m: {"hidden_states": _rep(m, torch.randn(1, 1, 128, 1792), layout=ttnn.ROW_MAJOR_LAYOUT)},
        UnsupportedAxisValue,
        "indexer_fused: layout=",
    ),
    (
        "wq_b_float32",
        lambda c, m: {"wq_b": _rep(m, torch.randn(1536, 4096), dtype=ttnn.float32)},
        UnsupportedAxisValue,
        "indexer_fused: weight_dtype=",
    ),
    (
        "hidden_batch_2",
        lambda c, m: {"hidden_states": _rep(m, torch.randn(1, 2, 128, 1792))},
        ValueError,
        "indexer_fused: hidden_states must be (1, 1, S, Hs), got [1, 2, 128, 1792]",
    ),
    (
        "hidden_rank_3",
        lambda c, m: {"hidden_states": _rep(m, torch.randn(1, 128, 1792))},
        ValueError,
        "indexer_fused: hidden_states must be (1, 1, S, Hs), got [1, 128, 1792]",
    ),
    (
        "rows_not_whole_tiles_per_tp_rank",
        lambda c, m: {"hidden_states": _rep(m, torch.randn(1, 1, 32 * _G(c) + 32, 1792))},
        ValueError,
        "must split into whole tiles over G=",
    ),
    (
        "hidden_width_not_tile_aligned",
        lambda c, m: {"hidden_states": _rep(m, torch.randn(1, 1, 128, 1800))},
        ValueError,
        "Hs=1800 must be tile-aligned",
    ),
    (
        "wq_b_heads_not_multiple_of_32",
        lambda c, m: {"wq_b": _rep(m, torch.randn(1536, 2048), dtype=ttnn.bfloat8_b)},
        ValueError,
        "indexer_fused: wq_b must be (Q, H*128) with H % 32 == 0, got [1536, 2048]",
    ),
    (
        "wq_b_rank_not_tile_aligned",
        lambda c, m: {"wq_b": _rep(m, torch.randn(1520, 4096), dtype=ttnn.bfloat8_b)},
        ValueError,
        "indexer_fused: wq_b must be (Q, H*128) with H % 32 == 0, got [1520, 4096]",
    ),
    (
        "qr_rows_mismatch",
        lambda c, m: {"qr": _rep(m, torch.randn(1, 1, 128, 1536))},
        ValueError,
        "indexer_fused: qr must be [1, 1, ",
    ),
    (
        "wk_width_mismatch",
        lambda c, m: {"wk": _rep(m, torch.randn(1792, 256), dtype=ttnn.bfloat8_b)},
        ValueError,
        "indexer_fused: wk must be [1792, 128], got [1792, 256]",
    ),
    (
        "weights_proj_heads_mismatch",
        lambda c, m: {"weights_proj": _rep(m, torch.randn(1792, 64))},
        ValueError,
        "indexer_fused: weights_proj must be [1792, 32], got [1792, 64]",
    ),
    (
        "wk_dtype_differs_from_wq_b",
        lambda c, m: {"wk": _rep(m, torch.randn(1792, 128))},
        ValueError,
        "indexer_fused: wk and wq_b must share weight_dtype",
    ),
    (
        "k_norm_weight_row_major",
        lambda c, m: {"k_norm_weight": _rep(m, torch.randn(128), layout=ttnn.ROW_MAJOR_LAYOUT)},
        ValueError,
        "indexer_fused: k_norm_weight must be (128,) TILE",
    ),
    (
        "k_norm_bias_width_64",
        lambda c, m: {"k_norm_bias": _rep(m, torch.randn(64))},
        ValueError,
        "indexer_fused: k_norm_bias must be (128,) TILE",
    ),
    (
        "cache_bfloat16",
        lambda c, m: {"index_kv_cache": _rep(m, torch.randn(4, 1, 192, 128))},
        ValueError,
        "indexer_fused: index_kv_cache must be (U*L, 1, T_local, 128) bfloat8_b TILE in DRAM",
    ),
    (
        "cache_in_l1",
        lambda c, m: {
            "index_kv_cache": _rep(
                m, torch.randn(4, 1, 192, 128), dtype=ttnn.bfloat8_b, memory_config=ttnn.L1_MEMORY_CONFIG
            )
        },
        ValueError,
        "indexer_fused: index_kv_cache must be (U*L, 1, T_local, 128) bfloat8_b TILE in DRAM",
    ),
    (
        "layer_idx_equals_num_layers",
        lambda c, m: {"layer_idx": NUM_LAYERS},
        ValueError,
        "indexer_fused: index_kv_cache must be (U*L, 1, T_local, 128)",
    ),
    (
        "num_layers_does_not_divide_cache",
        lambda c, m: {"num_layers": 3, "layer_idx": 0},
        ValueError,
        "indexer_fused: index_kv_cache must be (U*L, 1, T_local, 128)",
    ),
    (
        "hidden_in_l1",
        lambda c, m: {"hidden_states": _rep(m, torch.randn(1, 1, 128, 1792), memory_config=ttnn.L1_MEMORY_CONFIG)},
        ValueError,
        "indexer_fused: hidden_states must be DRAM interleaved",
    ),
    (
        "weights_proj_in_l1",
        lambda c, m: {"weights_proj": _rep(m, torch.randn(1792, 32), memory_config=ttnn.L1_MEMORY_CONFIG)},
        ValueError,
        "indexer_fused: weights_proj must be DRAM interleaved",
    ),
    (
        "rope_without_trans_matrix",
        lambda c, m: {"rope_tensors": _rope(m, with_trans=False), "rotation": _rotation(m)},
        ValueError,
        "indexer_fused: rope_tensors needs cos_matrix, sin_matrix and trans_matrix",
    ),
    (
        "rope_not_a_dict",
        lambda c, m: {"rope_tensors": [1, 2, 3], "rotation": _rotation(m)},
        ValueError,
        "indexer_fused: rope_tensors needs cos_matrix, sin_matrix and trans_matrix",
    ),
    (
        "rotation_bfloat8_b",
        lambda c, m: {"rope_tensors": _rope(m), "rotation": _rotation(m, dtype=ttnn.bfloat8_b)},
        ValueError,
        "indexer_fused: rotation must be bfloat16 TILE DRAM interleaved",
    ),
    (
        "cos_width_32",
        lambda c, m: {"rope_tensors": _rope(m, cos_width=32), "rotation": _rotation(m)},
        ValueError,
        "indexer_fused: cos_matrix must be [64], got [1, 1, 256, 32]",
    ),
    (
        "rotation_64x64",
        lambda c, m: {"rope_tensors": _rope(m), "rotation": _rotation(m, n=64)},
        ValueError,
        "indexer_fused: rotation must be [128, 128], got [1, 1, 64, 64]",
    ),
]


@pytest.mark.parametrize(("make", "error", "message"), [pytest.param(*r[1:], id=r[0]) for r in REFUSALS])
def test_refusal(indexer_mesh, indexer_fused_op, expect_error, make, error, message):
    case = make_case(indexer_mesh, SMALL, indexer_fused_op)
    args, kwargs = call_args(case, **make(case, indexer_mesh))
    with expect_error(error, re.escape(message)):
        indexer_fused_op(*args, **kwargs)
    assert indexer_fused_op.last_dispatches == 0, "a refused call must dispatch nothing"


def test_valid_invalid_valid(indexer_mesh, indexer_fused_op, expect_error):
    # A warmed program does not let an invalid call through, and the next valid call reuses it and stays correct.
    case = make_case(indexer_mesh, SMALL, indexer_fused_op)
    call_checked(case, indexer_fused_op, 0)
    args, kwargs = call_args(case, qr=_rep(indexer_mesh, torch.randn(1, 1, 128, 1536)))
    before = _entries(indexer_mesh)
    with expect_error(ValueError, re.escape("indexer_fused: qr must be")):
        indexer_fused_op(*args, **kwargs)
    args, kwargs = call_args(case, tp_axis=case.sp_axis)
    with expect_error(ValueError, re.escape("tp_axis must be 1 - sp_axis")):
        indexer_fused_op(*args, **kwargs)
    assert _entries(indexer_mesh) == before, "a refused call must not add a program"
    new_activations(case, seed=7)
    call_checked(case, indexer_fused_op)
    assert _entries(indexer_mesh) == before, "the valid call after a refusal must hit"


# --------------------------------------------------------------------------- planner branches and topologies
# One case per branch the public inputs select: G = 2 vs G = 4 (role tables), Linear vs Ring vs a Ring of 2 devices
# (accepted, runs as the line), one vs two links, sp_axis 0 vs 1, NoPE vs RoPE + Hadamard (Q columns split 64 x 2
# for 32 NoPE heads, 32 x 4 for 32 RoPE heads), the minimum work (SMALL) and the production chunk. Every case runs
# the golden three-chunk schedule (aligned, partial with a non-tile-aligned end, rotated multi-turn start) and checks
# q, weights and the cache write, including untouched rows.

BRANCHES = [
    pytest.param(None, SMALL, {}, id="system-k31_128-sp0-linear-l1-nope-bf8"),
    pytest.param(
        None,
        inputs_of(256, K31),
        dict(sp_axis=1, num_links=2, variant="rope_hadamard", weight_dtype=ttnn.bfloat16, fp32_dest_acc_en=True),
        id="system-k31_256-sp1-linear-l2-rope-bf16-fp32",
    ),
    pytest.param(
        None,
        inputs_of(256, K31),
        dict(topology=ttnn.Topology.Ring, distinct_topology=False),
        id="system-k31_256-ring_of_2_runs_as_line",
    ),
    pytest.param(
        RING_1X4,
        inputs_of(640, K31),
        dict(topology=ttnn.Topology.Ring, num_links=2),
        id="1x4-k31_640-ring-l2-nope-bf8-production",
    ),
    pytest.param(
        RING_4X1,
        inputs_of(640, GLM),
        dict(sp_axis=1, num_links=2, variant="rope_hadamard"),
        id="4x1-glm_640-sp1-linear-l2-rope",
    ),
]


@pytest.mark.timeout(900)
@pytest.mark.parametrize(("mesh_shape", "inputs", "axes"), BRANCHES)
def test_branch(indexer_mesh, indexer_fused_op, mesh_shape, inputs, axes):
    case = make_case(indexer_mesh, inputs, indexer_fused_op, **axes)
    run_schedule(case, indexer_fused_op)


def test_defaults(indexer_mesh, indexer_fused_op):
    # num_links=None (every discovered link), compute_kernel_config=None (HiFi2, fp32 DEST), epsilon omitted (1e-6),
    # topology omitted (Linear): graded at the fp32-DEST tolerances.
    case = make_case(indexer_mesh, SMALL, indexer_fused_op, fp32_dest_acc_en=True)
    case.epsilon = 1e-6
    args, kwargs = call_args(case)
    for name in ("num_links", "compute_kernel_config", "epsilon", "topology", "rope_tensors", "rotation"):
        kwargs.pop(name)
    before = case.read_cache()
    out = indexer_fused_op(*args, **kwargs)
    assert indexer_fused_op.last_dispatches == expected_dispatches(indexer_fused_op)
    case.check(out, 0, before)


# --------------------------------------------------------------------------- program cache


def test_fresh_buffers_hit(indexer_mesh, indexer_fused_op):
    # A -> new A -> new A: the same metadata on new live buffers with new data. Buffer addresses are runtime state:
    # the first call misses, the next two hit, and each output follows its own inputs.
    indexer_mesh.clear_program_cache()
    cases = []
    for seed in range(3):
        case = make_case(indexer_mesh, SMALL, indexer_fused_op, seed=seed)
        cases.append(case)  # kept alive, so no later case can reuse an earlier one's buffers
        before = _entries(indexer_mesh)
        call_checked(case, indexer_fused_op, 0)
        delta = _entries(indexer_mesh) - before
        if seed == 0:
            assert delta >= 1, "the first call must compile its program"
        else:
            assert delta == 0, f"call {seed} on fresh buffers must hit the program cache, added {delta}"
    for name in ("tt_hidden", "tt_qr", "tt_wk", "tt_wq_b", "tt_weights_proj", "tt_cache"):
        addresses = {getattr(c, name).buffer_address() for c in cases}
        assert len(addresses) == len(cases), f"{name}: the cases must use distinct buffers"


def test_positions_and_slot_are_runtime(indexer_mesh, indexer_fused_op):
    # kv_actual_global / valid_global / slot_idx are device tensors rewritten in place between calls (as a traced
    # model does): every later chunk and slot hits, and each writes where its new positions say.
    indexer_mesh.clear_program_cache()
    case = make_case(indexer_mesh, SMALL, indexer_fused_op)
    call_checked(case, indexer_fused_op, 0)
    before = _entries(indexer_mesh)
    for chunk in (1, 2):
        call_checked(case, indexer_fused_op, chunk)
    from eval.golden_tests.indexer_fused.helpers import set_position

    for slot in (0, 1):
        case.slot = slot
        set_position(case.tt_slot, slot, indexer_mesh)
        new_activations(case, seed=20 + slot)
        call_checked(case, indexer_fused_op)
    assert _entries(indexer_mesh) == before, "new positions and slots must not need a new program"


PROGRAM_FIELDS = [
    pytest.param(dict(variant="rope_hadamard"), id="variant"),
    pytest.param(dict(weight_dtype=ttnn.bfloat16), id="weight_dtype"),
    pytest.param(dict(fp32_dest_acc_en=True), id="fp32_dest_acc_en"),
    pytest.param(dict(num_links=2), id="num_links"),
    pytest.param(dict(sp_axis=1), id="sp_axis"),
]


@pytest.mark.parametrize("change", PROGRAM_FIELDS)
def test_program_field_a_b_a(indexer_mesh, indexer_fused_op, change):
    # A -> B -> A with one program-defining field changed (an optional pair absent -> present -> absent for the
    # variant): B compiles its own program, the return to A reuses A's, every call correct on its own fresh data.
    indexer_mesh.clear_program_cache()
    steps = [({}, True), (change, True), ({}, False)]
    keep = []
    for seed, (axes, misses) in enumerate(steps):
        case = make_case(indexer_mesh, SMALL, indexer_fused_op, seed=seed, **axes)
        keep.append(case)
        before = _entries(indexer_mesh)
        call_checked(case, indexer_fused_op, 0)
        delta = _entries(indexer_mesh) - before
        if misses:
            assert delta >= 1, f"step {seed} ({axes}) must compile a program of its own"
        else:
            assert delta == 0, f"the return to A must reuse A's program, added {delta}"


@pytest.mark.parametrize(
    ("field", "values"),
    [pytest.param("layer_idx", (1, 0, 1), id="layer_idx"), pytest.param("epsilon", (1e-5, 0.25, 1e-5), id="epsilon")],
)
def test_scalar_a_b_a(indexer_mesh, indexer_fused_op, field, values, record_property):
    # A scalar the call passes by value: each output follows the current value (epsilon 0.25 visibly changes the
    # normalized keys; layer_idx moves the cache write to another layer, the rest held bit-identical), and a return to
    # a value seen before reuses its program. Whether the new value itself compiles is the route's choice (recorded).
    indexer_mesh.clear_program_cache()
    case = make_case(indexer_mesh, SMALL, indexer_fused_op)
    deltas = []
    for i, value in enumerate(values):
        if field == "layer_idx":
            case.layer = value
        else:
            case.epsilon = value
        new_activations(case, seed=40 + i)
        before = _entries(indexer_mesh)
        call_checked(case, indexer_fused_op, 0)
        deltas.append(_entries(indexer_mesh) - before)
    record_property("cache_deltas", deltas)
    assert deltas[0] >= 1 and deltas[2] == 0, f"cache deltas {deltas}"


def test_outputs_fresh_and_inputs_untouched(indexer_mesh, indexer_fused_op):
    # Each call returns new output buffers (an earlier call's results survive a later call), and the call reads but
    # never writes its inputs (the cache aside, which check_cache grades row by row).
    case = make_case(indexer_mesh, SMALL, indexer_fused_op)
    inputs = {
        "hidden_states": case.tt_hidden,
        "qr": case.tt_qr,
        "wk": case.tt_wk,
        "wq_b": case.tt_wq_b,
        "weights_proj": case.tt_weights_proj,
        "k_norm_weight": case.tt_k_norm_weight,
        "k_norm_bias": case.tt_k_norm_bias,
        "slot_idx": case.tt_slot,
        "kv_actual_global": case.tt_kv_actual,
        "valid_global": case.tt_valid,
    }
    host_before = {n: device_torch(t, case.mesh_shape) for n, t in inputs.items()}
    first = call_checked(case, indexer_fused_op, 0)
    for name, t in inputs.items():
        after = device_torch(t, case.mesh_shape)
        assert all(torch.equal(after[d], host_before[name][d]) for d in after), f"{name} was written by the call"
    first_host = [device_torch(t, case.mesh_shape) for t in first]
    new_activations(case, seed=99)
    second = call_checked(case, indexer_fused_op)
    for a, b in zip(first, second):
        assert a.buffer_address() != b.buffer_address(), "each call must return new output buffers"
    for t, held in zip(first, first_host):
        now = device_torch(t, case.mesh_shape)
        assert all(torch.equal(now[d], held[d]) for d in now), "a later call overwrote an earlier call's output"


# --------------------------------------------------------------------------- exact probes and trace on the 4-ring


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_shape", [RING_1X4])
def test_ring_tp_partials_exact(indexer_mesh, indexer_fused_op, mesh_shape):
    # A dropped, doubled or misplaced TP partial of the 4-device ring reduce-scatter shows as a wrong integer. hidden on
    # TP rank t is (t + 1) in its first 8 columns and weights_proj is 1 in its first 8 rows: every head weight gets
    # 8 * (1 + 2 + 3 + 4) = 80. Rank 0 alone also carries row m's tile index (column 32 + m // 32, weights_proj row
    # 32 + j = j in head 0) and its row within the tile (column 64 + m % 32, row 64 + i = i in head 1), so head 0 of
    # row m is 80 + m // 32 and head 1 is 80 + m % 32: exact bfloat16 integers (< 256), each row of each rank's window
    # identifiable.
    case = make_case(
        indexer_mesh, inputs_of(640, K31), indexer_fused_op, topology=ttnn.Topology.Ring, num_links=2, seed=3
    )
    R, C = case.mesh_shape
    S, Hs = case.shapes["hidden_states"][2:]
    H = case.shapes["weights_proj"][1]
    G = case.G
    m = torch.arange(S)
    hidden = torch.zeros((R, C, 1, 1, S, Hs))
    wproj = torch.zeros((R, C, Hs, H))
    for r in range(R):
        for c in range(C):
            _, t = sp_tp_of(r, c, case.sp_axis)
            hidden[r, c, 0, 0, :, :8] = t + 1
            wproj[r, c, :8] = 1
            wproj[r, c, 32 : 32 + S // 32, 0] = torch.arange(S // 32, dtype=torch.float32)
            wproj[r, c, 64:96, 1] = torch.arange(32, dtype=torch.float32)
            if t == 0:
                hidden[r, c, 0, 0, m, 32 + m // 32] = 1
                hidden[r, c, 0, 0, m, 64 + m % 32] = 1
    case.set_data(hidden=hidden, weights_proj=wproj)
    args, kwargs = call_args(case)
    out = indexer_fused_op(*args, **kwargs)
    assert indexer_fused_op.last_dispatches == expected_dispatches(indexer_fused_op)
    rows = S // G
    base = 8 * G * (G + 1) // 2
    for (r, c), actual in device_torch(out[1], case.mesh_shape).items():
        _, t = sp_tp_of(r, c, case.sp_axis)
        own = torch.arange(t * rows, (t + 1) * rows)
        expected = torch.full((rows, H), float(base))
        expected[:, 0] += (own // 32).float()
        expected[:, 1] += (own % 32).float()
        bad = int((actual.float()[0, 0] != expected).sum())
        assert bad == 0, f"device ({r},{c}) TP rank {t}: {bad}/{actual.numel()} head weights differ"


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_shape", [RING_1X4])
def test_ring_trace_replays_schedule(indexer_mesh, indexer_fused_op, mesh_shape):
    # Production captures one call and replays it for every chunk, changing only the contents of hidden / qr and the
    # position tensors: every replayed chunk must match its own reference (positions read on device, ring state reset
    # on device between replays).
    case = make_case(
        indexer_mesh, inputs_of(640, K31), indexer_fused_op, topology=ttnn.Topology.Ring, num_links=2, seed=5
    )
    args, kwargs = call_args(case)
    indexer_fused_op(*args, **kwargs)  # compile outside the capture
    tid = ttnn.begin_trace_capture(indexer_mesh, cq_id=0)
    output = indexer_fused_op(*args, **kwargs)
    ttnn.end_trace_capture(indexer_mesh, tid, cq_id=0)
    try:
        for chunk in (0, 1, 2, 0):
            case.load_chunk(chunk)
            if chunk == 0:
                new_activations(case, seed=60)
            before = case.read_cache()
            ttnn.execute_trace(indexer_mesh, tid, cq_id=0, blocking=True)
            case.check(output, chunk, before)
    finally:
        ttnn.release_trace(indexer_mesh, tid)
