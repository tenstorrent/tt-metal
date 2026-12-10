# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.indexer_fused against a torch reference.

- test_indexer_fused: every (shape, weight dtype, variant, fp32 DEST, sp_axis, num_links) cell this cluster can run on
  its system mesh, under the TP topology the open fabric gives (the op picks it; the cell's label is checked), each over a three-chunk schedule (chunk starts not chunk-aligned, a partial last chunk):
  q, head weights and the index-cache rows written, every other cache slot and layer untouched.
- test_ring_mock: a TP group of all the box's devices (a Ring) on a box without wrap links, opened as 1xN / Nx1 under
  FABRIC_2D_TORUS_XY (the production TP group of 4 on a QuietBox 2).
- test_production_payload: each model's production cell at its production fabric packet payload (Kimi K3.1's splits
  every k entry into two packets; the other tests run at the arch maximum, one packet per entry).
- test_fabric_config: the models' cells under FABRIC_2D, FABRIC_2D_TORUS_X and FABRIC_2D_TORUS_Y (the rest of the suite
  opens FABRIC_2D_TORUS_XY): Ring only along a TP axis the fabric wraps, Linear elsewhere, also where the box's links
  would close the ring.
- test_rows_per_chip_limit: on a TP group of 4, each model's largest rows-per-SP-chip size that fits L1 in one row block,
  checked for accuracy.
- test_rows_beyond_one_block / test_row_blocks / test_row_blocks_trace_replay: twice that limit in the row blocks the op
  picks; row_blocks > 1 bit-identical to one block (Ring, and Linear under FABRIC_2D where the TP group rings; blocks
  with no rows on some A cells); a call in row
  blocks traced and replayed.
- post_commit marks the fast tier: one production cell per model on the TP ring and the input refusals.
- Exact-encoding regressions: TP partials, head-weight row ownership, query head split, cache slot addressing,
  determinism, and a captured trace replayed over the chunk schedule.
- Positions as host ints (scalar mode): bit-identical to tensors over the schedule, one program for every int
  position, a captured int call replayed, no DRAM left allocated by new positions; a mix of forms is refused.
- Contract: the refusals (support contract, default 32x32 tiles, tensors on every device of the mesh), resources that
  hold no L1 between calls, and the outputs' placement labels (those of the ops the stem replaces).
"""

from __future__ import annotations

import itertools

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.experimental.indexer_fused.indexer_fused_test_utils import (
    CACHE_CHUNKS,
    FABRIC_CONFIG,
    NUM_LAYERS,
    ROPE_CHUNKS,
    NUM_USERS,
    IndexerCase,
    create_index_cache,
    create_ttnn_input_tensor,
    cell_feasible,
    system_mesh_shape,
    tp_axis_of,
    device_torch,
    ring_mock_meshes,
    run_indexer_fused,
    sp_tp_of,
    model_fabric_payload,
)

pytestmark = pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="indexer_fused is Blackhole-only")


@pytest.fixture
def mesh_device(indexer_fused_mesh):
    return indexer_fused_mesh


AXES = {
    "dtype": [ttnn.bfloat16],
    "weight_dtype": [ttnn.bfloat8_b, ttnn.bfloat16],
    "layout": [ttnn.TILE_LAYOUT],
    "variant": ["nope", "rope_hadamard"],
    "fp32_dest_acc_en": [True],
    "sp_axis": [0, 1],
    "topology": [ttnn.Topology.Linear, ttnn.Topology.Ring],
    "num_links": [1, 2],
}

_K31 = (1792, 1536, 4096)  # Kimi K3.1: hidden 7168 / TP 4, q_lora 1536, 32 heads x 128
_GLM = (1536, 2048, 4096)  # GLM-5.3: hidden 6144 / TP 4, q_lora 2048, 32 heads x 128
_H64 = (1792, 1536, 8192)  # Kimi K3.1's dims with 64 heads x 128


def _inputs(S, model):
    hs, q, n = model
    return ((1, 1, S, hs), (q, n))


# Per-device (hidden_shape, wq_b_shape): S rows of this SP chip's chunk, this TP rank's hidden slice.
INPUTS = [
    _inputs(128, _K31),
    _inputs(256, _K31),
    _inputs(640, _K31),
    _inputs(1280, _K31),
    _inputs(2560, _K31),
    _inputs(640, _GLM),
    _inputs(640, _H64),
]


def _shape_id(inputs):
    return "_".join("x".join(str(d) for d in s) for s in inputs)


def _axes_id(axes):
    def name(v):
        return str(v).split(".")[-1] if not isinstance(v, (int, str)) else str(v)

    return "-".join(f"{k}={name(v)}" for k, v in sorted(axes.items()))


def _cells():
    cases = []
    keys = list(AXES)
    for inputs in INPUTS:
        for values in itertools.product(*(AXES[k] for k in keys)):
            axes = dict(zip(keys, values))
            if cell_feasible(inputs, axes) is not None:
                continue
            cases.append(pytest.param(inputs, axes, id=f"{_shape_id(inputs)}-{_axes_id(axes)}"))
    return cases


@pytest.mark.parametrize("inputs,axes", _cells())
def test_indexer_fused(inputs, axes, mesh_device):
    run_indexer_fused(inputs, mesh_device=mesh_device, **axes)


_RING_MOCK_CASES = [
    (_inputs(640, _K31), "nope"),
    (_inputs(640, _GLM), "rope_hadamard"),
]


def _ring_mock_cells():
    cases = []
    for mesh_shape, tp_axis in ring_mock_meshes():
        for inputs, variant in _RING_MOCK_CASES:
            for topology in (ttnn.Topology.Ring, ttnn.Topology.Linear):
                for num_links in (1, 2):
                    axes = {
                        "dtype": ttnn.bfloat16,
                        "weight_dtype": ttnn.bfloat8_b,
                        "layout": ttnn.TILE_LAYOUT,
                        "variant": variant,
                        "fp32_dest_acc_en": True,
                        "sp_axis": 1 - tp_axis,
                        "topology": topology,
                        "num_links": num_links,
                    }
                    if cell_feasible(inputs, axes, mesh_shape) is not None:
                        continue
                    fast = mesh_shape[1] > 1 and topology == ttnn.Topology.Ring and num_links == 2
                    cases.append(
                        pytest.param(
                            mesh_shape,
                            inputs,
                            axes,
                            marks=[pytest.mark.post_commit] if fast else [],
                            id=f"{mesh_shape[0]}x{mesh_shape[1]}-{_shape_id(inputs)}-{_axes_id(axes)}",
                        )
                    )
    return cases


@pytest.mark.parametrize("mesh_shape,inputs,axes", _ring_mock_cells())
def test_ring_mock(mesh_shape, inputs, axes, mesh_device):
    assert tuple(mesh_device.shape) == tuple(mesh_shape)
    run_indexer_fused(inputs, mesh_device=mesh_device, **axes)


def _production_payload_cells():
    """Each model's production cell (bfloat8_b weights, fp32 DEST, 2 links, a TP ring of 4 where the box closes one)
    at its production fabric payload: Kimi K3.1's 7,168 B splits each 8 KB k entry into two packets."""
    meshes = [(None, sp_axis) for sp_axis in (0, 1)] + [(m, 1 - tp_axis) for m, tp_axis in ring_mock_meshes()]
    cases = []
    for model, (inputs, variant) in zip(("kimi_k3_1", "glm_5_3"), _RING_MOCK_CASES):
        for topology in (ttnn.Topology.Ring, ttnn.Topology.Linear):
            found = None
            for mesh_shape, sp_axis in meshes:
                axes = {
                    "dtype": ttnn.bfloat16,
                    "weight_dtype": ttnn.bfloat8_b,
                    "layout": ttnn.TILE_LAYOUT,
                    "variant": variant,
                    "fp32_dest_acc_en": True,
                    "sp_axis": sp_axis,
                    "topology": topology,
                    "num_links": 2,
                }
                if cell_feasible(inputs, axes, mesh_shape) is None:
                    found = (mesh_shape, axes)
                    break
            if found is not None:
                mesh_shape, axes = found
                shape_id = "system" if mesh_shape is None else f"{mesh_shape[0]}x{mesh_shape[1]}"
                cases.append(
                    pytest.param(
                        mesh_shape,
                        model_fabric_payload(model),
                        inputs,
                        axes,
                        id=f"{model}-{shape_id}-{_axes_id(axes)}",
                    )
                )
                break
    return cases


@pytest.mark.parametrize("mesh_shape,fabric_payload,inputs,axes", _production_payload_cells())
def test_production_payload(mesh_shape, fabric_payload, inputs, axes, mesh_device):
    assert ttnn._ttnn.fabric.get_tt_fabric_max_payload_size_bytes() == fabric_payload
    run_indexer_fused(inputs, mesh_device=mesh_device, **axes)


# The other tests open FABRIC_2D_TORUS_XY; the model opens every 2D fabric and picks Ring or Linear per axis from it.
OTHER_FABRICS = [
    ttnn.FabricConfig.FABRIC_2D,
    ttnn.FabricConfig.FABRIC_2D_TORUS_X,
    ttnn.FabricConfig.FABRIC_2D_TORUS_Y,
]


def _fabric_cells():
    """Each model's 640-row cell (2 links) under every other 2D fabric, on the system mesh and the box's TP rings, with
    each topology the fabric allows along the TP axis: Linear everywhere, Ring only on an axis the fabric wraps."""
    meshes = [(None, sp_axis) for sp_axis in (0, 1)] + [(m, 1 - tp_axis) for m, tp_axis in ring_mock_meshes()]
    cases = []
    for fabric in OTHER_FABRICS:
        for mesh_shape, sp_axis in meshes:
            for inputs, variant in _RING_MOCK_CASES:
                for topology in (ttnn.Topology.Linear, ttnn.Topology.Ring):
                    axes = {
                        "dtype": ttnn.bfloat16,
                        "weight_dtype": ttnn.bfloat8_b,
                        "layout": ttnn.TILE_LAYOUT,
                        "variant": variant,
                        "fp32_dest_acc_en": True,
                        "sp_axis": sp_axis,
                        "topology": topology,
                        "num_links": 2,
                    }
                    if cell_feasible(inputs, axes, mesh_shape, fabric) is not None:
                        continue
                    shape_id = "system" if mesh_shape is None else f"{mesh_shape[0]}x{mesh_shape[1]}"
                    cases.append(
                        pytest.param(
                            fabric,
                            mesh_shape,
                            inputs,
                            axes,
                            id=f"{str(fabric).split('.')[-1]}-{shape_id}-{_shape_id(inputs)}-{_axes_id(axes)}",
                        )
                    )
    return cases


@pytest.mark.parametrize("fabric_config,mesh_shape,inputs,axes", _fabric_cells())
def test_fabric_config(fabric_config, mesh_shape, inputs, axes, mesh_device):
    assert ttnn.get_fabric_config(mesh_device) == fabric_config
    run_indexer_fused(inputs, mesh_device=mesh_device, **axes)


# Largest rows per SP chip each model's production cell (bfloat8_b weights, 2 links) plans into L1 in one row block on a
# TP group of 4 (above it the op runs the rows in more blocks). The chunk is these rows times the SP extent; production
# runs 640 (4x4 stage) or fewer.
ROWS_LIMIT = {"kimi_k3_1": 5120, "glm_5_3": 4224}
_ROWS_MODELS = {"kimi_k3_1": (_K31, "nope"), "glm_5_3": (_GLM, "rope_hadamard")}


def _tp4_cell():
    """(mesh_shape, sp_axis, topology) of a TP group of 4 on this box, Ring where it closes one, else None."""
    meshes = [(m, 1 - tp_axis) for m, tp_axis in ring_mock_meshes()] + [(None, sp_axis) for sp_axis in (0, 1)]
    for topology in (ttnn.Topology.Ring, ttnn.Topology.Linear):
        for mesh_shape, sp_axis in meshes:
            shape = mesh_shape or system_mesh_shape()
            axes = {"topology": topology, "sp_axis": sp_axis}
            if shape[tp_axis_of(sp_axis)] == 4 and cell_feasible(_inputs(640, _K31), axes, mesh_shape) is None:
                return mesh_shape, sp_axis, topology
    return None


def _rows_cells():
    tp4 = _tp4_cell()
    if tp4 is None:
        return []
    mesh_shape, sp_axis, topology = tp4
    return [pytest.param(mesh_shape, sp_axis, topology, model, id=model) for model in _ROWS_MODELS]


def _rows_axes(model, sp_axis, topology):
    return {
        "dtype": ttnn.bfloat16,
        "weight_dtype": ttnn.bfloat8_b,
        "layout": ttnn.TILE_LAYOUT,
        "variant": _ROWS_MODELS[model][1],
        "fp32_dest_acc_en": True,
        "sp_axis": sp_axis,
        "topology": topology,
        "num_links": 2,
    }


@pytest.mark.parametrize("mesh_shape,sp_axis,topology,model", _rows_cells())
def test_rows_per_chip_limit(mesh_shape, sp_axis, topology, model, mesh_device):
    """The largest accepted size, where L1 is tightest, over the whole chunk schedule."""
    run_indexer_fused(
        _inputs(ROWS_LIMIT[model], _ROWS_MODELS[model][0]),
        mesh_device=mesh_device,
        **_rows_axes(model, sp_axis, topology),
    )


# Rows per SP chip beyond the one-block limit: twice it (a 4x4 stage chunk of 40,960 tokens for Kimi K3.1).
ROWS_BEYOND = {"kimi_k3_1": 10240, "glm_5_3": 8448}


@pytest.mark.parametrize("mesh_shape,sp_axis,topology,model", _rows_cells())
def test_rows_beyond_one_block(mesh_shape, sp_axis, topology, model, mesh_device):
    """Twice the one-block limit, with the row blocks left to the op (it takes the fewest that fit), over the whole
    chunk schedule."""
    run_indexer_fused(
        _inputs(ROWS_BEYOND[model], _ROWS_MODELS[model][0]),
        mesh_device=mesh_device,
        **_rows_axes(model, sp_axis, topology),
    )


def _row_block_cells():
    tp4 = _tp4_cell()
    if tp4 is None:
        return []
    mesh_shape, sp_axis, ring_or_line = tp4
    # Both topologies on the TP group of 4: its own (under FABRIC_CONFIG) and, where that is a ring, Linear under a
    # fabric that does not wrap the TP axis (the op takes the topology from the fabric).
    fabrics = {ring_or_line: FABRIC_CONFIG}
    if ring_or_line == ttnn.Topology.Ring:
        fabrics[ttnn.Topology.Linear] = ttnn.FabricConfig.FABRIC_2D
    # (model, rows per SP chip, row blocks), each against the blocks the op picks itself (one up to ROWS_LIMIT): Kimi
    # K3.1 at 5120 rows has 4 rows per A cell and 40 per TP rank (2 blocks of 2 rows; 8 blocks of 1 row, the last four
    # with none); GLM-5.3 at 3840 has 3 and 30 (2 blocks of 2 and 1 rows; 6 blocks of 1 row, the last three with
    # none); beyond ROWS_LIMIT, GLM-5.3 at 8448 has 6 and 66, Kimi K3.1 at 10240 has 8 and 80.
    runs = [
        ("kimi_k3_1", 5120, 2),
        ("kimi_k3_1", 5120, 8),
        ("glm_5_3", 3840, 2),
        ("glm_5_3", 3840, 6),
        ("glm_5_3", 8448, 11),
        ("kimi_k3_1", 10240, 16),
    ]
    return [
        pytest.param(
            fabric, mesh_shape, sp_axis, topology, model, rows, blocks, id=f"{model}-{rows}-b{blocks}-{topology.name}"
        )
        for topology, fabric in fabrics.items()  # one fabric at a time: the mesh reopens once
        for model, rows, blocks in runs
    ]


@pytest.mark.parametrize("fabric_config,mesh_shape,sp_axis,topology,model,rows,row_blocks", _row_block_cells())
def test_row_blocks(fabric_config, mesh_shape, sp_axis, topology, model, rows, row_blocks, mesh_device):
    """row_blocks > 1 against the row blocks the op picks (one up to ROWS_LIMIT) on the same inputs, over the chunk
    schedule: q, head weights and the cache are bit-identical (a row's arithmetic does not depend on the blocks), and
    match the reference."""
    case = IndexerCase(
        _inputs(rows, _ROWS_MODELS[model][0]), mesh_device=mesh_device, **_rows_axes(model, sp_axis, topology)
    )
    for chunk in range(len(case.schedule)):
        case.load_chunk(chunk)
        before = case.read_cache()
        snaps = []
        for blocks in (None, row_blocks):
            q, w = case.call(row_blocks=blocks)
            snaps.append((device_torch(q, case.mesh_shape), device_torch(w, case.mesh_shape), case.read_cache()))
            if blocks == row_blocks:
                case.check((q, w), chunk, before)
            for t in (q, w):
                ttnn.deallocate(t)
        for name, a, b in zip(("q", "weights", "cache"), *snaps):
            for dev in a:
                assert torch.equal(
                    a[dev], b[dev]
                ), f"chunk {chunk} device {dev}: {name} differs with {row_blocks} blocks"


@pytest.mark.trace_region
@pytest.mark.parametrize("fabric_config,mesh_shape,sp_axis,topology,model,rows,row_blocks", _row_block_cells()[1:2])
def test_row_blocks_trace_replay(fabric_config, mesh_shape, sp_axis, topology, model, rows, row_blocks, mesh_device):
    """A call in row blocks captured once and replayed over the chunk schedule (as test_trace_replay)."""
    case = IndexerCase(
        _inputs(rows, _ROWS_MODELS[model][0]), mesh_device=mesh_device, **_rows_axes(model, sp_axis, topology)
    )
    output = case.call(row_blocks=row_blocks)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    case.call(row_blocks=row_blocks, output_tensors=list(output))
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    try:
        for chunk in range(len(case.schedule)):
            case.load_chunk(chunk)
            before = case.read_cache()
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            case.check(output, chunk, before)
    finally:
        ttnn.release_trace(mesh_device, tid)


# ---- exact-encoding regressions: NoPE, bfloat8_b weights, fp32 DEST, the fabric's TP topology, on the system mesh ----

REGRESSION_INPUTS = ((1, 1, 256, 1792), (1536, 4096))  # Kimi K3.1 dims, 256 rows per SP chip (row encodings stay < 256)
_REGRESSION_AXES = dict(
    dtype=ttnn.bfloat16,
    weight_dtype=ttnn.bfloat8_b,
    layout=ttnn.TILE_LAYOUT,
    variant="nope",
    fp32_dest_acc_en=True,
    num_links=1,
)
REGRESSION_SP_AXES = [a for a in (0, 1) if cell_feasible(REGRESSION_INPUTS, {**_REGRESSION_AXES, "sp_axis": a}) is None]


def _regression_case(mesh_device, sp_axis, **extras):
    return IndexerCase(REGRESSION_INPUTS, mesh_device=mesh_device, extras=extras, sp_axis=sp_axis, **_REGRESSION_AXES)


def _stacked(case, shape, fill):
    """A stacked (R, C, *shape) tensor with fill(s, t) on device (s, t)."""
    R, C = case.mesh_shape
    out = torch.zeros((R, C, *shape))
    for r in range(R):
        for c in range(C):
            out[r, c] = fill(*sp_tp_of(r, c, case.sp_axis))
    return out


def _weights(case, output):
    return device_torch(output[1], case.mesh_shape)


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES)
def test_tp_partials_exact(sp_axis, mesh_device):
    """hidden on device (s, t) is s + 1 in its first 32 columns (zero elsewhere) and weights_proj on TP rank t is
    t + 1 in its first 32 rows, so every head weight of SP chip s is exactly 32 * (s + 1) * (1 + 2 + .. + G), an
    exact integer in bfloat16. A dropped, doubled or foreign partial shows up as a wrong integer."""
    case = _regression_case(mesh_device, sp_axis)
    S, Hs = case.shapes["hidden_states"][2:]
    H = case.shapes["weights_proj"][1]
    hidden = torch.zeros(S, Hs)
    hidden[:, :32] = 1
    wproj = torch.zeros(Hs, H)
    wproj[:32] = 1
    case.set_data(
        hidden=_stacked(case, (1, 1, S, Hs), lambda s, t: hidden * (s + 1)),
        weights_proj=_stacked(case, (Hs, H), lambda s, t: wproj * (t + 1)),
    )
    out = case.call()
    G = case.G
    for (r, c), actual in _weights(case, out).items():
        s, _ = sp_tp_of(r, c, sp_axis)
        expected = 32 * (s + 1) * G * (G + 1) // 2
        bad = int((actual.float() != expected).sum())
        assert bad == 0, f"device ({r},{c}): {bad}/{actual.numel()} head weights differ from {expected}"


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES)
def test_weights_row_ownership(sp_axis, mesh_device):
    """Only TP rank 0 contributes: its hidden row m is one-hot at column m // 32 and at column 32 + m % 32, and
    weights_proj row j < 8 holds 32 * j, row 32 + i holds i, so the head weights of row m are exactly m. TP rank t
    must hold rows t*S/G .. (t+1)*S/G of its SP chip, in order."""
    case = _regression_case(mesh_device, sp_axis)
    S, Hs = case.shapes["hidden_states"][2:]
    H = case.shapes["weights_proj"][1]
    m = torch.arange(S)
    hidden = torch.zeros(S, Hs)
    hidden[m, m // 32] = 1
    hidden[m, 32 + m % 32] = 1
    wproj = torch.zeros(Hs, H)
    wproj[: S // 32] = 32 * torch.arange(S // 32, dtype=torch.float32)[:, None]
    wproj[32:64] = torch.arange(32, dtype=torch.float32)[:, None]
    case.set_data(
        hidden=_stacked(case, (1, 1, S, Hs), lambda s, t: hidden if t == 0 else torch.zeros_like(hidden)),
        weights_proj=_stacked(case, (Hs, H), lambda s, t: wproj),
    )
    out = case.call()
    rows = S // case.G
    for (r, c), actual in _weights(case, out).items():
        _, t = sp_tp_of(r, c, sp_axis)
        expected = torch.arange(t * rows, (t + 1) * rows, dtype=torch.float32)[:, None].expand(rows, H)
        bad = int((actual.float()[0, 0] != expected).sum())
        assert bad == 0, f"device ({r},{c}) (TP rank {t}): {bad}/{actual.numel()} head weights in the wrong place"


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES)
def test_query_head_split(sp_axis, mesh_device):
    """qr row i is one-hot at column i % 4 and wq_b column block h (head h's D columns) holds 4h + j in row j < 4, so
    q[h, i, :] is exactly 4h + i % 4 (<= 127: exact in bfloat8_b, every 16-value block constant). Heads out of order,
    rows from the wrong TP rank's window or a transposed split mismatch exactly."""
    case = _regression_case(mesh_device, sp_axis)
    _, _, r, Q = case.shapes["qr"]
    H = case.shapes["q"][1]
    D = case.shapes["q"][3]
    i = torch.arange(r)
    qr = torch.zeros(r, Q)
    qr[i, i % 4] = 1
    wq_b = torch.zeros(Q, H * D)
    for h in range(H):
        wq_b[:4, h * D : (h + 1) * D] = (4 * h + torch.arange(4, dtype=torch.float32))[:, None]
    case.set_data(qr=_stacked(case, (1, 1, r, Q), lambda s, t: qr), wq_b=wq_b)
    out = case.call()
    expected = (4 * torch.arange(H, dtype=torch.float32)[:, None] + (i % 4).float()[None, :])[:, :, None].expand(
        H, r, D
    )
    for (rr, c), actual in device_torch(out[0], case.mesh_shape).items():
        bad = int((actual.float()[0] != expected).sum())
        assert bad == 0, f"device ({rr},{c}): {bad}/{actual.numel()} query values differ from the head encoding"


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES)
@pytest.mark.parametrize("slot,layer", [(s, l) for s in range(NUM_USERS) for l in range(NUM_LAYERS)])
def test_cache_slot_addressing(slot, layer, sp_axis, mesh_device):
    """The first chunk written into every (slot, layer) of the cache lands there and nowhere else (check_cache holds
    every other slot and layer bit-identical)."""
    case = _regression_case(mesh_device, sp_axis, slot=slot, layer=layer)
    before = case.read_cache()
    case.check(case.call(), 0, before)


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
@pytest.mark.parametrize("fidelity", [ttnn.MathFidelity.HiFi3, ttnn.MathFidelity.HiFi4], ids=["hifi3", "hifi4"])
def test_math_fidelity(fidelity, sp_axis, mesh_device):
    """The higher fidelities the op accepts (HiFi2 is the default the rest of the suite runs)."""
    run_indexer_fused(
        REGRESSION_INPUTS,
        mesh_device=mesh_device,
        extras={"math_fidelity": fidelity},
        **{**_REGRESSION_AXES, "sp_axis": sp_axis},
    )


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
def test_rotation_orthogonal(sp_axis, mesh_device):
    """A random orthogonal rotation: not symmetric, unlike the Hadamard, so a transposed or ignored rotation fails."""
    axes = {**_REGRESSION_AXES, "variant": "rope_hadamard", "sp_axis": sp_axis}
    run_indexer_fused(REGRESSION_INPUTS, mesh_device=mesh_device, extras={"rotation": "orthogonal"}, **axes)


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
def test_epsilon_reaches_layernorm(sp_axis, mesh_device):
    """Every 4th key row with a variance near a non-default epsilon (1e-4): an epsilon the kernel dropped or replaced
    would normalize those rows differently."""
    run_indexer_fused(
        REGRESSION_INPUTS,
        mesh_device=mesh_device,
        extras={"epsilon": 1e-4, "key_row_scale": 1e-2},
        **{**_REGRESSION_AXES, "sp_axis": sp_axis},
    )


def _unfused_chain(case, chunk, cache):
    """The ops indexer_fused replaces, called as the MLA layer's unfused stem calls them (_chain_stem and write_k in
    models/demos/deepseek_v3_d_p/tt/mla/indexer.py, inlined: ttnn unit tests do not import the models). Writes the
    chunk's keys into `cache`; returns (q, weights)."""
    kv, valid = case.schedule[chunk]
    tp, sp, rope = case.tp_axis, case.sp_axis, case.tt_rope is not None
    ckc = case.compute_kernel_config
    k = ttnn.experimental.matmul_reduce_scatter_prefill(
        case.tt_hidden, case.tt_wk, cluster_axis=tp, scatter_dim=-1, topology=case.topology, num_links=case.num_links
    )
    k = ttnn.all_gather(k, dim=3, cluster_axis=tp)
    k = ttnn.layer_norm(
        k,
        weight=case.tt_k_norm_weight,
        bias=case.tt_k_norm_bias,
        epsilon=case.epsilon,
        compute_kernel_config=ckc,
        dtype=None if rope else ttnn.bfloat8_b,
    )
    if rope:
        cos, sin, trans = (case.tt_rope[name] for name in ("cos_matrix", "sin_matrix", "trans_matrix"))
        k = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(
            k, cos, sin, trans, kv, cluster_axis=sp, rotary_dim=64
        )
        k = ttnn.matmul(k, case.tt_rotation, dtype=ttnn.bfloat8_b, compute_kernel_config=ckc)
    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
        cache,
        k,
        slot_idx=case.slot,
        layer_idx=case.layer,
        num_layers=NUM_LAYERS,
        kv_actual_global=kv,
        cluster_axis=sp,
        valid_global=valid,
        tp_axis=tp,
    )
    q = ttnn.linear(
        case.tt_qr, case.tt_wq_b, compute_kernel_config=ckc, dtype=ttnn.bfloat16 if rope else ttnn.bfloat8_b
    )
    q, _, _ = ttnn.experimental.nlp_create_qkv_heads(
        q, num_heads=case.shapes["q"][1], num_kv_heads=0, transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if rope:
        q = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(
            q, cos, sin, trans, kv, cluster_axis=sp, seq_subshard_axis=tp, rotary_dim=64
        )
        q = ttnn.matmul(q, case.tt_rotation, dtype=ttnn.bfloat8_b, compute_kernel_config=ckc)
    weights = ttnn.experimental.matmul_reduce_scatter_prefill(
        case.tt_hidden,
        case.tt_weights_proj,
        cluster_axis=tp,
        scatter_dim=-2,
        topology=case.topology,
        num_links=case.num_links,
    )
    return q, weights


def _row_cosines(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(0, -2), b.float().flatten(0, -2), dim=-1)


# A misplaced row scores near 0 against the chain's; agreeing rows differ by bfloat8_b rounding and accumulation order.
CHAIN_ROW_COSINE = 0.98


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
@pytest.mark.parametrize(
    "inputs,variant",
    [
        pytest.param(REGRESSION_INPUTS, "nope", id="kimi_k3_1"),
        pytest.param(_inputs(256, _GLM), "rope_hadamard", id="glm_5_3", marks=pytest.mark.post_commit),
    ],
)
def test_matches_unfused_chain(inputs, variant, sp_axis, mesh_device):
    """The op against the ops it replaces, on the same inputs over the chunk schedule: each chunk writes the same cache
    rows (same placement; values to bfloat8_b precision) and gives the same q rows and head weights. Pins the op to the
    chain itself, not to the tests' own reading of its position math."""
    case = IndexerCase(inputs, mesh_device=mesh_device, **{**_REGRESSION_AXES, "variant": variant, "sp_axis": sp_axis})
    chain_cache = create_index_cache(case.cache_init, mesh_device)
    ours_before = device_torch(case.tt_cache, case.mesh_shape)
    chain_before = device_torch(chain_cache, case.mesh_shape)
    for chunk in range(len(case.schedule)):
        case.load_chunk(chunk)
        q, weights = case.call(scalar=True)
        q_chain, weights_chain = _unfused_chain(case, chunk, chain_cache)
        ours, chain = device_torch(case.tt_cache, case.mesh_shape), device_torch(chain_cache, case.mesh_shape)
        for dev in ours:
            written = (ours[dev] != ours_before[dev]).any(-1)
            assert torch.equal(written, (chain[dev] != chain_before[dev]).any(-1)), f"chunk {chunk} {dev}: rows differ"
            assert written.any(), f"chunk {chunk} {dev}: no cache row written"
            worst = _row_cosines(ours[dev][written], chain[dev][written]).min().item()
            assert worst >= CHAIN_ROW_COSINE, f"chunk {chunk} {dev}: cache row cosine {worst:.4f}"
        for name, a, b in (("q", q, q_chain), ("weights", weights, weights_chain)):
            for dev, x in device_torch(a, case.mesh_shape).items():
                worst = _row_cosines(x, device_torch(b, case.mesh_shape)[dev]).min().item()
                assert worst >= CHAIN_ROW_COSINE, f"chunk {chunk} {dev}: {name} row cosine {worst:.4f}"
        for t in (q, weights, q_chain, weights_chain):
            ttnn.deallocate(t)
        ours_before, chain_before = ours, chain


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES)
def test_deterministic(sp_axis, mesh_device):
    """The same call three times is bit-identical on every device: q, head weights and the cache (no race between
    the projections and the transport, no stale landing data from the previous call)."""
    case = _regression_case(mesh_device, sp_axis)

    def snapshot():
        q, w = case.call()
        return device_torch(q, case.mesh_shape), device_torch(w, case.mesh_shape), case.read_cache()

    first = snapshot()
    for _ in range(2):
        again = snapshot()
        for name, a, b in zip(("q", "weights", "cache"), first, again):
            for dev in a:
                assert torch.equal(a[dev], b[dev]), f"device {dev}: {name} differs between identical calls"


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
def test_resources_shared(sp_axis, mesh_device):
    """One resources object serves calls of different shapes in any order (every call returns its counters to zero),
    and a second resources object on the same mesh gets its own program."""
    a = _regression_case(mesh_device, sp_axis)
    b = IndexerCase(((1, 1, 128, 1792), (1536, 4096)), mesh_device=mesh_device, sp_axis=sp_axis, **_REGRESSION_AXES)
    b.resources = a.resources
    for case in (a, b, a, b):
        before = case.read_cache()
        case.check(case.call(), 0, before)
    b.resources = ttnn.experimental.indexer_fused_resources(mesh_device)
    before = b.read_cache()
    b.check(b.call(), 0, before)


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
def test_default_num_links(sp_axis, mesh_device):
    """num_links omitted: the op takes the usable links up to 2 and runs."""
    case = _regression_case(mesh_device, sp_axis)
    case.num_links = None
    before = case.read_cache()
    case.check(case.call(), 0, before)


def _refusals():
    def fp32_dest_off(case):
        case.compute_kernel_config.fp32_dest_acc_en = False
        return {}

    def lofi(case):
        case.compute_kernel_config.math_fidelity = ttnn.MathFidelity.LoFi
        return {}

    def qr_fp32(case):
        case.tt_qr = ttnn.typecast(case.tt_qr, ttnn.float32)
        return {}

    def bias_fp32(case):
        case.tt_k_norm_bias = ttnn.typecast(case.tt_k_norm_bias, ttnn.float32)
        return {}

    def slot_bf16(case):
        case.tt_slot = ttnn.typecast(ttnn.to_layout(case.tt_slot, ttnn.TILE_LAYOUT), ttnn.bfloat16)
        return {}

    def valid_in_l1(case):
        case.tt_valid = ttnn.to_memory_config(case.tt_valid, ttnn.L1_MEMORY_CONFIG)
        return {}

    def one_output(case):
        return {"output_tensors": [None]}

    def hidden_16x32_tiles(case):
        case.tt_hidden = create_ttnn_input_tensor(case.hidden, case.mesh, dtype=ttnn.bfloat16, tile=ttnn.Tile((16, 32)))
        return {}

    def weights_proj_row_major(case):
        case.tt_weights_proj = ttnn.to_layout(case.tt_weights_proj, ttnn.ROW_MAJOR_LAYOUT)
        return {}

    def row_blocks_not_dividing(case):
        return {"row_blocks": 3}  # 2 tile rows per TP rank

    def slot_on_one_device(case):
        case.tt_slot = ttnn.combine_device_tensors(tensors=ttnn.get_device_tensors(case.tt_slot)[:1])
        return {}

    def positions_mixed(case):
        return {"positions": (case.slot, case.tt_kv_actual, case.tt_valid)}

    def kv_int_unaligned(case):
        kv, valid = case.schedule[0]
        return {"positions": (case.slot, kv + 16, valid)}

    def slot_int_out_of_range(case):
        kv, valid = case.schedule[0]
        return {"positions": (NUM_USERS, kv, valid)}

    def kv_int_past_valid(case):
        kv, valid = case.schedule[0]
        return {"positions": (case.slot, kv + 32, kv)}

    def valid_int_past_cache(case):
        # a chunk starting a tile before the cache's end: its rows past the end are refused
        kv = CACHE_CHUNKS * case.chunk_global - 32
        return {"positions": (case.slot, kv, kv + case.chunk_global)}

    def num_links_three(case):
        return {"num_links": 3}

    def output_in_place(case):
        return {"output_tensors": [case.tt_qr, None]}

    def outputs_shared(case):
        out = ttnn.clone(case.tt_qr)
        return {"output_tensors": [out, out]}

    def output_wrong_shape(case):
        return {"output_tensors": [ttnn.clone(case.tt_qr), None]}

    def hidden_on_host(case):
        case.tt_hidden = ttnn.from_device(case.tt_hidden)
        return {}

    def cache_dim1_two(case):
        u_l, _, t, d = case.tt_cache.shape
        case.tt_cache = ttnn.reshape(case.tt_cache, (u_l // 2, 2, t, d))
        return {}

    return [
        pytest.param(fp32_dest_off, NotImplementedError, "fp32_dest_acc_en", id="fp32_dest_off"),
        pytest.param(lofi, NotImplementedError, "math_fidelity", id="lofi"),
        pytest.param(qr_fp32, NotImplementedError, "qr dtype", id="qr_fp32"),
        pytest.param(bias_fp32, NotImplementedError, "k_norm_bias dtype", id="bias_fp32"),
        pytest.param(slot_bf16, ValueError, "slot_idx must be a uint32", id="slot_bf16"),
        pytest.param(valid_in_l1, ValueError, "valid_global must be a uint32", id="valid_in_l1"),
        pytest.param(one_output, ValueError, "output_tensors must hold 2 entries", id="one_output"),
        pytest.param(hidden_16x32_tiles, NotImplementedError, "hidden_states must use the default 32x32", id="tile16"),
        pytest.param(weights_proj_row_major, NotImplementedError, "weights_proj must use the default", id="wp_rm"),
        pytest.param(slot_on_one_device, ValueError, "slot_idx must be stored on every device", id="slot_part"),
        pytest.param(row_blocks_not_dividing, ValueError, "row_blocks=3 must divide", id="row_blocks"),
        pytest.param(positions_mixed, ValueError, "must all be tensors or all ints", id="positions_mixed"),
        pytest.param(kv_int_unaligned, ValueError, "must be a multiple of 32", id="kv_int_unaligned"),
        pytest.param(slot_int_out_of_range, ValueError, "must be below the index cache", id="slot_int_out_of_range"),
        pytest.param(kv_int_past_valid, ValueError, "must not exceed valid_global", id="kv_int_past_valid"),
        pytest.param(valid_int_past_cache, ValueError, "past the index cache's", id="valid_int_past_cache"),
        pytest.param(num_links_three, NotImplementedError, "num_links", id="num_links_three"),
        pytest.param(output_in_place, ValueError, "q\\) must not share a buffer with an input", id="output_in_place"),
        pytest.param(outputs_shared, ValueError, "q and weights must not share a buffer", id="outputs_shared"),
        pytest.param(output_wrong_shape, ValueError, "output_tensor \\(q\\) shape", id="output_wrong_shape"),
        pytest.param(hidden_on_host, ValueError, "hidden_states must be an allocated device", id="hidden_on_host"),
        pytest.param(cache_dim1_two, ValueError, "index_kv_cache must be \\(U\\*L, 1", id="cache_dim1_two"),
    ]


@pytest.mark.post_commit
@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
@pytest.mark.parametrize("modify,error,message", _refusals())
def test_refusal(modify, error, message, sp_axis, mesh_device, expect_error):
    """Inputs outside the support contract are refused before anything runs."""
    case = _regression_case(mesh_device, sp_axis)
    overrides = modify(case)
    with expect_error(error, message):
        case.call(**overrides)


@pytest.mark.post_commit
@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
def test_refusal_nope_wide_heads(sp_axis, mesh_device, expect_error):
    """NoPE with 96 heads needs 6 q tiles per Q core in one fp32 DEST row: refused, not a kernel compile error."""
    inputs = ((1, 1, 256, 1792), (1536, 96 * 128))
    with expect_error(NotImplementedError, "H \\(NoPE\\)"):
        IndexerCase(inputs, mesh_device=mesh_device, sp_axis=sp_axis, **_REGRESSION_AXES).call()


@pytest.mark.post_commit
@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
def test_refusal_rope_table_short(sp_axis, mesh_device, expect_error):
    """Host-int positions past the RoPE tables' end are refused: the reader would read past them."""
    case = IndexerCase(
        REGRESSION_INPUTS, mesh_device=mesh_device, sp_axis=sp_axis, **{**_REGRESSION_AXES, "variant": "rope_hadamard"}
    )
    kv = ROPE_CHUNKS * case.chunk_global
    with expect_error(ValueError, "cos_matrix has .* rows a chip"):
        case.call(positions=(case.slot, kv, kv + case.chunk_global))


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
def test_refusal_rope_wide_head_weights(sp_axis, mesh_device, expect_error):
    """160 heads give a row 5 head-weight tiles, past one fp32 DEST subblock: refused, not a device assert."""
    inputs = ((1, 1, 256, 1536), (2048, 160 * 128))
    axes = {**_REGRESSION_AXES, "variant": "rope_hadamard"}
    with expect_error(NotImplementedError, "H \\(head weights\\)"):
        IndexerCase(inputs, mesh_device=mesh_device, sp_axis=sp_axis, **axes).call()


@pytest.mark.trace_region
@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
def test_trace_replay(sp_axis, mesh_device):
    """Production prefill captures the op once and replays it for every chunk, changing only the contents of the
    hidden / qr buffers and the three position tensors. Capture on the first chunk, then replay the whole schedule:
    every chunk's q, head weights and cache write must match the reference for that chunk's positions. A position
    read on the host (frozen into the capture) writes every chunk at the first chunk's offset. The op allocates
    nothing but its outputs (its exchange buffers are circular buffers of the program), so an L1 tensor allocated
    after the capture survives the replays."""
    mesh = mesh_device
    case = _regression_case(mesh, sp_axis)
    output = case.call()  # compile outside the capture; its outputs are reused
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    case.call(output_tensors=list(output))
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    marker = torch.full((1, 1, 1024, 1024), 7.0, dtype=torch.bfloat16)
    tt_marker = ttnn.from_torch(
        marker,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    try:
        for chunk in range(len(case.schedule)):
            case.load_chunk(chunk)
            before = case.read_cache()
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            case.check(output, chunk, before)
        for dev, t in enumerate(ttnn.get_device_tensors(tt_marker)):
            assert torch.equal(
                ttnn.to_torch(t), marker
            ), f"device {dev}: an L1 tensor allocated after the capture changed"
    finally:
        ttnn.release_trace(mesh, tid)
        ttnn.deallocate(tt_marker)


# ---- positions as host ints (scalar mode) ----
# The layer's eager path passes the positions as ints: they allocate nothing (a tensor per position value would grow DRAM
# with every new prompt length) and are written into the program on every call, out of the program cache key.

_SCALAR_AXES = {**_REGRESSION_AXES, "num_links": 2}


def _scalar_cells():
    """One cell per variant (nope: Kimi K3.1 dims, rope_hadamard: GLM-5.3 dims), on the first SP axis this mesh runs."""
    cells = []
    for inputs, variant in ((_inputs(256, _K31), "nope"), (_inputs(256, _GLM), "rope_hadamard")):
        sp_axes = [
            a for a in (0, 1) if cell_feasible(inputs, {**_SCALAR_AXES, "variant": variant, "sp_axis": a}) is None
        ]
        if sp_axes:
            cells.append(pytest.param(inputs, variant, sp_axes[0], id=f"{variant}-sp{sp_axes[0]}"))
    return cells


SCALAR_CELLS = _scalar_cells()


def _scalar_case(mesh_device, inputs, variant, sp_axis):
    return IndexerCase(inputs, mesh_device=mesh_device, sp_axis=sp_axis, **{**_SCALAR_AXES, "variant": variant})


def _snapshot(case, output):
    q, w = output
    snap = (device_torch(q, case.mesh_shape), device_torch(w, case.mesh_shape), case.read_cache())
    for t in output:
        ttnn.deallocate(t)
    return snap


def _assert_equal(a, b, what):
    for name, x, y in zip(("q", "weights", "cache"), a, b):
        for dev in x:
            assert torch.equal(x[dev], y[dev]), f"{what}: device {dev}: {name} differs"


@pytest.mark.post_commit
@pytest.mark.parametrize("inputs,variant,sp_axis", SCALAR_CELLS)
def test_scalar_positions(inputs, variant, sp_axis, mesh_device):
    """Positions as ints against the same positions as tensors, over the chunk schedule, on two cases with the same
    data: q, head weights and the cache bit-identical (the same rows written), and the int calls match the reference."""
    by_tensor = _scalar_case(mesh_device, inputs, variant, sp_axis)
    by_int = _scalar_case(mesh_device, inputs, variant, sp_axis)
    for chunk in range(len(by_tensor.schedule)):
        by_tensor.load_chunk(chunk)
        by_int.load_chunk(chunk)
        before = by_int.read_cache()
        a = _snapshot(by_tensor, by_tensor.call())
        output = by_int.call(scalar=True)
        by_int.check(output, chunk, before)
        _assert_equal(a, _snapshot(by_int, output), f"chunk {chunk}, ints vs tensors")


@pytest.mark.parametrize("inputs,variant,sp_axis", SCALAR_CELLS[:1])
def test_scalar_positions_program_cache(inputs, variant, sp_axis, mesh_device):
    """Every chunk of the schedule, positions as ints: one program for all of them (the values are out of the key), and
    each call writes its own chunk's rows (a cache hit that kept the previous call's values would write the next chunk
    at the last chunk's positions)."""
    case = _scalar_case(mesh_device, inputs, variant, sp_axis)
    entries = None
    for chunk in range(len(case.schedule)):
        case.load_chunk(chunk)
        before = case.read_cache()
        output = case.call(scalar=True)
        case.check(output, chunk, before)
        for t in output:
            ttnn.deallocate(t)
        if entries is None:
            entries = mesh_device.num_program_cache_entries()
    assert mesh_device.num_program_cache_entries() == entries, "a call with new int positions built another program"


@pytest.mark.trace_region
@pytest.mark.parametrize("inputs,variant,sp_axis", SCALAR_CELLS[:1])
def test_scalar_positions_trace_replay(inputs, variant, sp_axis, mesh_device):
    """A call with int positions captured and replayed: the replay writes the captured positions' rows and matches the
    eager call bit for bit."""
    case = _scalar_case(mesh_device, inputs, variant, sp_axis)
    eager = case.call(scalar=True)  # compiles outside the capture; its outputs are reused
    expected = (device_torch(eager[0], case.mesh_shape), device_torch(eager[1], case.mesh_shape), case.read_cache())
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    case.call(scalar=True, output_tensors=list(eager))
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    try:
        before = case.read_cache()
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        case.check(eager, 0, before)
        replayed = (device_torch(eager[0], case.mesh_shape), device_torch(eager[1], case.mesh_shape), case.read_cache())
        _assert_equal(expected, replayed, "replay vs eager")
    finally:
        ttnn.release_trace(mesh_device, tid)


@pytest.mark.parametrize("inputs,variant,sp_axis", SCALAR_CELLS[:1])
def test_scalar_positions_allocate_no_dram(inputs, variant, sp_axis, mesh_device):
    """Calls with new int positions every time (as an eager runtime sees new prompt lengths) leave DRAM where it was
    once their outputs are freed."""
    case = _scalar_case(mesh_device, inputs, variant, sp_axis)
    for t in case.call(scalar=True):  # compile; the program's own allocations, if any, happen here
        ttnn.deallocate(t)
    dram = _allocated(mesh_device, ttnn.BufferType.DRAM)
    kv, _ = case.schedule[0]
    for i in range(8):
        for t in case.call(positions=(case.slot, kv, kv + 1 + 3 * i)):
            ttnn.deallocate(t)
    assert _allocated(mesh_device, ttnn.BufferType.DRAM) == dram, "calls with int positions left DRAM allocated"


def _allocated(mesh_device, buffer_type):
    return ttnn.get_memory_view(mesh_device, buffer_type).total_bytes_allocated_per_bank


def _resources_keep_no_l1(sp_axis, buffer_type, mesh_device):
    case = _regression_case(mesh_device, sp_axis)
    case.resources = None
    before = mesh_device.lowest_occupied_compute_l1_address()
    l1_before = _allocated(mesh_device, ttnn.BufferType.L1)
    case.resources = ttnn.experimental.indexer_fused_resources(mesh_device, buffer_type=buffer_type)
    with_res = mesh_device.lowest_occupied_compute_l1_address()
    if buffer_type == ttnn.BufferType.L1_SMALL:
        assert _allocated(mesh_device, ttnn.BufferType.L1) == l1_before, "L1_SMALL resources took regular L1"
    elif before is not None and with_res is not None:
        assert before - with_res <= 4096, f"resources took {before - with_res} B of L1 per core"
    cache_before = case.read_cache()
    output = case.call()
    case.check(output, 0, cache_before)
    for t in output:
        ttnn.deallocate(t)
    assert mesh_device.lowest_occupied_compute_l1_address() == with_res, "a call left L1 occupied"


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
def test_resources_keep_no_l1(sp_axis, mesh_device, expect_error):
    """The resources hold only the counters and mailboxes (in L1 by default; DRAM is refused), and a call allocates
    nothing but its DRAM outputs: L1 holds no exchange buffer between calls."""
    with expect_error(ValueError, "buffer_type"):
        ttnn.experimental.indexer_fused_resources(mesh_device, buffer_type=ttnn.BufferType.DRAM)
    _resources_keep_no_l1(sp_axis, ttnn.BufferType.L1, mesh_device)


@pytest.mark.l1_small
@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
def test_resources_l1_small(sp_axis, mesh_device):
    """Resources in L1_SMALL, for a caller that sized that region for them, leave L1 untouched."""
    _resources_keep_no_l1(sp_axis, ttnn.BufferType.L1_SMALL, mesh_device)


def _placements(t):
    return [repr(p) for p in t.tensor_topology().placements()]


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES)
def test_output_topology(sp_axis, mesh_device):
    """The outputs carry the labels of the ops the stem replaces: q that of linear(qr, wq_b), the head weights that of
    matmul_reduce_scatter_prefill(hidden_states, weights_proj) scattering the rows (dim 2) over the TP axis."""
    case = _regression_case(mesh_device, sp_axis)
    q, weights = case.call()
    want_q = ttnn.linear(case.tt_qr, case.tt_wq_b)
    want_w = ttnn.experimental.matmul_reduce_scatter_prefill(
        case.tt_hidden,
        case.tt_weights_proj,
        cluster_axis=case.tp_axis,
        scatter_dim=-2,
        topology=ttnn.Topology.Linear,
        num_links=1,
    )
    assert _placements(q) == _placements(want_q), f"q {_placements(q)}, linear gives {_placements(want_q)}"
    assert _placements(weights) == _placements(
        want_w
    ), f"weights {_placements(weights)}, matmul_reduce_scatter_prefill gives {_placements(want_w)}"
    for t in (q, weights, want_q, want_w):
        ttnn.deallocate(t)
