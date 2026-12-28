# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.indexer_fused against a torch reference.

- test_indexer_fused: every (shape, weight dtype, variant, fp32 DEST, sp_axis, num_links) cell this cluster can run on
  its system mesh, each over a three-chunk schedule (chunk starts not chunk-aligned, a partial last chunk): q, head
  weights and the index-cache rows written, every other cache slot and layer untouched. The TP topology is the open
  fabric's (the op derives it).
- test_ring_mock: a TP group of all the box's devices (a Ring) on a box without wrap links, opened as 1xN / Nx1 under
  FABRIC_2D_TORUS_XY (the production TP group of 4 on a QuietBox 2).
- test_production_payload: each model's production cell at its production fabric packet payload (Kimi K3.1's splits
  every k entry into two packets; the other tests run at the arch maximum, one packet per entry).
- test_fabric_config: the models' cells under FABRIC_2D, FABRIC_2D_TORUS_X and FABRIC_2D_TORUS_Y (the rest of the suite
  opens FABRIC_2D_TORUS_XY): a TP line where the fabric does not wrap the axis, also where the box's links would close
  a ring.
- test_rows_per_chip_limit: on a TP group of 4, each model's largest rows-per-SP-chip size that fits L1 in one row block,
  checked for accuracy.
- test_rows_beyond_one_block / test_row_blocks / test_row_blocks_trace_replay: twice that limit in the row blocks the op
  picks; row_blocks > 1 bit-identical to one block (blocks with no rows on some A cells; where the TP group rings, also
  under FABRIC_2D for a TP line); a call in row blocks traced and replayed.
- post_commit marks the fast tier: one production cell per model on the TP ring and the input refusals.
- Exact-encoding regressions: TP partials, head-weight row ownership, query head split, cache slot addressing, the
  BFP4 keys of key_limit, determinism, and a captured trace replayed over the chunk schedule.
- Positions as host ints (scalar mode): bit-identical to tensors over the schedule, one program for every int
  position, a captured int call replayed, no DRAM left allocated by new positions; a mix of forms is refused.
- Contract: the refusals (support contract, default 32x32 tiles, tensors on every device of the mesh, the
  ready_semaphore), one ready_semaphore serving calls of any shape, calls that leave no L1 behind, and the outputs'
  placement labels (those of the ops the stem replaces).
"""

from __future__ import annotations

import itertools

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.experimental.indexer_fused.indexer_fused_test_utils import (
    CACHE_CHUNKS,
    D,
    FABRIC_CONFIG,
    NUM_LAYERS,
    ROPE_CHUNKS,
    ROPE_DIM,
    NUM_USERS,
    IndexerCase,
    check_cache,
    create_ready_semaphore,
    create_ttnn_input_tensor,
    create_ttnn_replicated,
    cell_feasible,
    system_mesh_shape,
    tp_axis_of,
    device_torch,
    expected_topology,
    quantize_like_device,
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
            for num_links in (1, 2):
                axes = {
                    "dtype": ttnn.bfloat16,
                    "weight_dtype": ttnn.bfloat8_b,
                    "layout": ttnn.TILE_LAYOUT,
                    "variant": variant,
                    "fp32_dest_acc_en": True,
                    "sp_axis": 1 - tp_axis,
                    "num_links": num_links,
                }
                if cell_feasible(inputs, axes, mesh_shape) is not None:
                    continue
                fast = mesh_shape[1] > 1 and num_links == 2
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
    meshes.sort(key=lambda m: expected_topology(tp_axis_of(m[1]), m[0]) != ttnn.Topology.Ring)  # a TP ring first
    cases = []
    for model, (inputs, variant) in zip(("kimi_k3_1", "glm_5_3"), _RING_MOCK_CASES):
        for mesh_shape, sp_axis in meshes:
            axes = {
                "dtype": ttnn.bfloat16,
                "weight_dtype": ttnn.bfloat8_b,
                "layout": ttnn.TILE_LAYOUT,
                "variant": variant,
                "fp32_dest_acc_en": True,
                "sp_axis": sp_axis,
                "num_links": 2,
            }
            if cell_feasible(inputs, axes, mesh_shape) is None:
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
    """Each model's 640-row cell (2 links) under every other 2D fabric, on the system mesh and the box's TP rings."""
    meshes = [(None, sp_axis) for sp_axis in (0, 1)] + [(m, 1 - tp_axis) for m, tp_axis in ring_mock_meshes()]
    cases = []
    for fabric in OTHER_FABRICS:
        for mesh_shape, sp_axis in meshes:
            for inputs, variant in _RING_MOCK_CASES:
                axes = {
                    "dtype": ttnn.bfloat16,
                    "weight_dtype": ttnn.bfloat8_b,
                    "layout": ttnn.TILE_LAYOUT,
                    "variant": variant,
                    "fp32_dest_acc_en": True,
                    "sp_axis": sp_axis,
                    "num_links": 2,
                }
                if cell_feasible(inputs, axes, mesh_shape) is not None:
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
    """(mesh_shape, sp_axis) of a TP group of 4 on this box, a TP ring where it closes one, else None."""
    meshes = [(m, 1 - tp_axis) for m, tp_axis in ring_mock_meshes()] + [(None, sp_axis) for sp_axis in (0, 1)]
    meshes.sort(key=lambda m: expected_topology(tp_axis_of(m[1]), m[0]) != ttnn.Topology.Ring)  # a TP ring first
    for mesh_shape, sp_axis in meshes:
        shape = mesh_shape or system_mesh_shape()
        if (
            shape[tp_axis_of(sp_axis)] == 4
            and cell_feasible(_inputs(640, _K31), {"sp_axis": sp_axis}, mesh_shape) is None
        ):
            return mesh_shape, sp_axis
    return None


def _rows_cells():
    tp4 = _tp4_cell()
    if tp4 is None:
        return []
    mesh_shape, sp_axis = tp4
    return [pytest.param(mesh_shape, sp_axis, model, id=model) for model in _ROWS_MODELS]


def _rows_axes(model, sp_axis):
    return {
        "dtype": ttnn.bfloat16,
        "weight_dtype": ttnn.bfloat8_b,
        "layout": ttnn.TILE_LAYOUT,
        "variant": _ROWS_MODELS[model][1],
        "fp32_dest_acc_en": True,
        "sp_axis": sp_axis,
        "num_links": 2,
    }


@pytest.mark.parametrize("mesh_shape,sp_axis,model", _rows_cells())
def test_rows_per_chip_limit(mesh_shape, sp_axis, model, mesh_device):
    """The largest accepted size, where L1 is tightest, over the whole chunk schedule."""
    run_indexer_fused(
        _inputs(ROWS_LIMIT[model], _ROWS_MODELS[model][0]),
        mesh_device=mesh_device,
        **_rows_axes(model, sp_axis),
    )


# Rows per SP chip beyond the one-block limit: twice it (a 4x4 stage chunk of 40,960 tokens for Kimi K3.1).
ROWS_BEYOND = {"kimi_k3_1": 10240, "glm_5_3": 8448}


@pytest.mark.parametrize("mesh_shape,sp_axis,model", _rows_cells())
def test_rows_beyond_one_block(mesh_shape, sp_axis, model, mesh_device):
    """Twice the one-block limit, with the row blocks left to the op (it takes the fewest that fit), over the whole
    chunk schedule."""
    run_indexer_fused(
        _inputs(ROWS_BEYOND[model], _ROWS_MODELS[model][0]),
        mesh_device=mesh_device,
        **_rows_axes(model, sp_axis),
    )


def _row_block_cells():
    tp4 = _tp4_cell()
    if tp4 is None:
        return []
    mesh_shape, sp_axis = tp4
    # The TP group of 4 under FABRIC_CONFIG and, where that rings it, also as a line under FABRIC_2D: the ports' row-block
    # protocol differs between the two.
    fabrics = [FABRIC_CONFIG]
    if expected_topology(tp_axis_of(sp_axis), mesh_shape) == ttnn.Topology.Ring:
        fabrics.append(ttnn.FabricConfig.FABRIC_2D)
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
            fabric,
            mesh_shape,
            sp_axis,
            model,
            rows,
            blocks,
            id=f"{str(fabric).split('.')[-1]}-{model}-{rows}-b{blocks}",
        )
        for fabric in fabrics  # one fabric at a time: the mesh reopens once
        for model, rows, blocks in runs
    ]


@pytest.mark.parametrize("fabric_config,mesh_shape,sp_axis,model,rows,row_blocks", _row_block_cells())
def test_row_blocks(fabric_config, mesh_shape, sp_axis, model, rows, row_blocks, mesh_device):
    """row_blocks > 1 against the row blocks the op picks (one up to ROWS_LIMIT) on the same inputs, over the chunk
    schedule: q, head weights and the cache are bit-identical (a row's arithmetic does not depend on the blocks), and
    match the reference."""
    case = IndexerCase(_inputs(rows, _ROWS_MODELS[model][0]), mesh_device=mesh_device, **_rows_axes(model, sp_axis))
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
@pytest.mark.parametrize("fabric_config,mesh_shape,sp_axis,model,rows,row_blocks", _row_block_cells()[1:2])
def test_row_blocks_trace_replay(fabric_config, mesh_shape, sp_axis, model, rows, row_blocks, mesh_device):
    """A call in row blocks captured once and replayed over the chunk schedule (as test_trace_replay)."""
    case = IndexerCase(_inputs(rows, _ROWS_MODELS[model][0]), mesh_device=mesh_device, **_rows_axes(model, sp_axis))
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


# ---- exact-encoding regressions: NoPE, bfloat8_b weights, fp32 DEST, on the system mesh ----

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
def test_query_rotation(sp_axis, mesh_device):
    """Keys and queries rotated by different matrices."""
    axes = {**_REGRESSION_AXES, "variant": "rope_hadamard", "sp_axis": sp_axis}
    extras = {"rotation": "orthogonal", "query_rotation": "orthogonal"}
    run_indexer_fused(REGRESSION_INPUTS, mesh_device=mesh_device, extras=extras, **axes)


def _limit_probe_operands(positions):
    """k_norm, rope and rotation that make every key exact, whatever hidden_states holds: the norm's weight is 0, so
    a key is its bias turned by the tables and permuted. The two values a table row turns become c - s and c + s, with
    c a multiple of a quarter and s too small for bfloat16 at their size, both scaled down by the row's position. In
    the last two of the 8 groups they alternate with bias values, whose last is 1."""
    generator = torch.Generator().manual_seed(17)
    scale = torch.exp2(-(torch.arange(positions) % 6).float())[:, None]
    c = torch.randint(-63, 64, (positions, ROPE_DIM // 2), generator=generator) / 4
    c[torch.rand(c.shape, generator=generator) < 1 / 16] *= 32
    s = torch.randint(-1, 2, c.shape, generator=generator) * 2.0**-12
    rope = tuple((t * scale).repeat_interleave(2, dim=-1) for t in (c, s))

    bias = torch.ones(D)
    bias[ROPE_DIM:] = torch.randint(-31, 32, (D - ROPE_DIM,), generator=generator) / 4
    bias[ROPE_DIM + 1] = 20
    bias[-1] = 1
    alternating = 16  # of each kind
    order = torch.cat(
        (
            torch.arange(ROPE_DIM - alternating),
            torch.arange(ROPE_DIM, D - alternating),
            torch.stack(
                (torch.arange(ROPE_DIM - alternating, ROPE_DIM), torch.arange(D - alternating, D)), -1
            ).flatten(),
        )
    )
    return dict(k_norm=(torch.zeros(D), bias), rope=rope, rotation=torch.eye(D)[:, order])


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES)
def test_key_limit_matches_host_encoding(sp_axis, mesh_device):
    """With key_limit the cache holds, value for value, the keys as bfloat16, clamped and encoded to BFP4 by the host
    (nearest, ties to even). The keys (_limit_probe_operands) go past the limit, lie on ties between BFP4 values, and
    lie beside ties that only their rounding to bfloat16 makes ties."""
    limit = 7.0
    axes = {**_REGRESSION_AXES, "variant": "rope_hadamard", "sp_axis": sp_axis}
    extras = {"key_limit": limit, "cache_dtype": ttnn.bfloat4_b}
    case = IndexerCase(REGRESSION_INPUTS, mesh_device=mesh_device, extras=extras, **axes)
    case.set_data(**_limit_probe_operands(ROPE_CHUNKS * case.chunk_global))
    for chunk in range(len(case.schedule)):
        case.load_chunk(chunk)
        before = case.read_cache()
        case.call()
        _, _, writes = case.reference(chunk)
        for device, (rows, keys) in writes.items():
            limited = keys.to(torch.bfloat16).clamp(-limit, limit)
            assert (limited[:, -1] == 1).all()
            writes[device] = (rows, quantize_like_device(limited, ttnn.bfloat4_b) if rows.numel() else limited)
        check_cache(
            case.read_cache(),
            before,
            writes,
            slot=case.slot,
            layer=case.layer,
            fp32_dest_acc_en=case.fp32_dest_acc_en,
            extras=case.extras,
            chunk=chunk,
            exact=True,
        )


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
def test_ready_semaphore_shared(sp_axis, mesh_device):
    """One ready_semaphore serves calls of different shapes in any order (every call returns it to zero, and every
    call sets up its own counters and mailbox), and a second semaphore on the same mesh gets its own program."""
    a = _regression_case(mesh_device, sp_axis)
    b = IndexerCase(((1, 1, 128, 1792), (1536, 4096)), mesh_device=mesh_device, sp_axis=sp_axis, **_REGRESSION_AXES)
    b.ready_semaphore = a.ready_semaphore
    for case in (a, b, a, b):
        before = case.read_cache()
        case.check(case.call(), 0, before)
    b.ready_semaphore = create_ready_semaphore(mesh_device)
    before = b.read_cache()
    b.check(b.call(), 0, before)


@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
def test_default_num_links(sp_axis, mesh_device):
    """num_links omitted: the op takes the usable links up to 2 and runs."""
    case = _regression_case(mesh_device, sp_axis)
    case.num_links = None
    before = case.read_cache()
    case.check(case.call(), 0, before)


_DIRECT_TP4 = [cell for cell in [_tp4_cell()] if cell is not None]


def _direct_query_case(mesh_device, sp_axis, variant):
    # Two BF16 SSMax terms per row. The projected queries already include the rotation on NoPE layers.
    case = IndexerCase(
        _inputs(640, (1536, 2, 4096)),
        mesh_device=mesh_device,
        sp_axis=sp_axis,
        extras={"math_fidelity": ttnn.MathFidelity.HiFi4},
        **{**_REGRESSION_AXES, "variant": variant, "weight_dtype": ttnn.bfloat16},
    )
    projected = torch.randn(
        *case.mesh_shape,
        1,
        1,
        case.S // case.G,
        4096,
        generator=torch.Generator().manual_seed(42),
        dtype=torch.bfloat16,
    )
    return case, projected


@pytest.mark.parametrize("mesh_shape,sp_axis", _DIRECT_TP4)
@pytest.mark.parametrize("fabric_config", [FABRIC_CONFIG, ttnn.FabricConfig.FABRIC_2D])
@pytest.mark.parametrize("variant", ["nope_hadamard", "rope_hadamard"])
def test_projected_q(mesh_shape, sp_axis, fabric_config, variant, mesh_device):
    """Check scaled Q, weights and rotated K across five blocks, including a new Q address on a cache hit."""
    case, projected = _direct_query_case(mesh_device, sp_axis, variant)
    case.load_chunk(2)  # continuation at a non-chunk-aligned offset
    # Keep both allocations live so the cached program must patch the address.
    inputs = [(q, create_ttnn_input_tensor(q, mesh_device, dtype=ttnn.bfloat16)) for q in (projected, -projected)]
    for scalar in (False, True):
        for i, (host_q, device_q) in enumerate(inputs):
            before = case.read_cache()
            output = case.call(projected_q=device_q, row_blocks=5, scalar=scalar)
            case.check(output, case.chunk, before, projected_q=host_q)
            if i == 0:
                entries = mesh_device.num_program_cache_entries()
            else:
                assert mesh_device.num_program_cache_entries() == entries


@pytest.mark.parametrize("mesh_shape,sp_axis", _DIRECT_TP4)
def test_projected_q_alias_view(mesh_shape, sp_axis, mesh_device, expect_error):
    """An output view has a distinct buffer object but would overwrite unread query blocks."""
    case, projected = _direct_query_case(mesh_device, sp_axis, "nope_hadamard")
    q = create_ttnn_input_tensor(projected, mesh_device, dtype=ttnn.bfloat16)
    alias = ttnn.experimental.alias_view(q, ttnn.Shape(list(case.shapes["q"])), ttnn.bfloat8_b, check_slices=False)
    with expect_error(ValueError, "must not share a buffer"):
        case.call(projected_q=q, row_blocks=5, output_tensors=[alias, None])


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

    def projected_without_rotation(case):
        return {"projected_q": case.tt_qr}

    def projected_without_ssmax(case):
        return {"projected_q": case.tt_qr, "rotation": case.tt_qr}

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

    def key_limit_zero(case):
        return {"key_limit": 0.0}

    def key_limit_without_rope(case):
        return {"key_limit": 7.0}

    def query_rotation_without_rope(case):
        rotation = torch.eye(D).reshape(1, 1, D, D)
        return {"query_rotation": create_ttnn_replicated(rotation, case.mesh, dtype=ttnn.bfloat16)}

    def hidden_on_host(case):
        case.tt_hidden = ttnn.from_device(case.tt_hidden)
        return {}

    def cache_dim1_two(case):
        u_l, _, t, d = case.tt_cache.shape
        case.tt_cache = ttnn.reshape(case.tt_cache, (u_l // 2, 2, t, d))
        return {}

    def ready_off_port_row(case):
        # a semaphore on row 1 only: the ports on row 0 would have no word at its address
        grid = case.mesh.compute_with_storage_grid_size()
        row_1 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(grid.x - 1, 1))})
        return {"ready_semaphore": create_ready_semaphore(case.mesh, row_1)}

    return [
        pytest.param(fp32_dest_off, NotImplementedError, "fp32_dest_acc_en", id="fp32_dest_off"),
        pytest.param(lofi, NotImplementedError, "math_fidelity", id="lofi"),
        pytest.param(qr_fp32, NotImplementedError, "qr dtype", id="qr_fp32"),
        pytest.param(bias_fp32, NotImplementedError, "k_norm_bias dtype", id="bias_fp32"),
        pytest.param(slot_bf16, ValueError, "slot_idx must be a uint32", id="slot_bf16"),
        pytest.param(valid_in_l1, ValueError, "valid_global must be a uint32", id="valid_in_l1"),
        pytest.param(projected_without_rotation, ValueError, "requires a key rotation", id="projected_no_rotation"),
        pytest.param(projected_without_ssmax, ValueError, "SSMax factors with Q=2", id="projected_no_ssmax"),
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
        pytest.param(key_limit_zero, ValueError, "key_limit must be positive", id="key_limit_zero"),
        pytest.param(key_limit_without_rope, ValueError, "key_limit requires rope_tensors", id="key_limit_no_rope"),
        pytest.param(
            query_rotation_without_rope, ValueError, "query_rotation requires rope_tensors", id="query_rotation_no_rope"
        ),
        pytest.param(hidden_on_host, ValueError, "hidden_states must be an allocated device", id="hidden_on_host"),
        pytest.param(cache_dim1_two, ValueError, "index_kv_cache must be \\(U\\*L, 1", id="cache_dim1_two"),
        pytest.param(ready_off_port_row, ValueError, "ready_semaphore must be", id="ready_off_port_row"),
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
def test_refusal_key_limit_bfp8_cache(sp_axis, mesh_device, expect_error):
    """key_limit encodes keys to BFP4 only."""
    axes = {**_REGRESSION_AXES, "variant": "rope_hadamard", "sp_axis": sp_axis}
    case = IndexerCase(REGRESSION_INPUTS, mesh_device=mesh_device, extras={"key_limit": 7.0}, **axes)
    with expect_error(ValueError, "a bfloat4_b index_kv_cache"):
        case.call()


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


@pytest.mark.post_commit
@pytest.mark.parametrize("inputs,variant,sp_axis", SCALAR_CELLS)
def test_hidden_states_in_l1(inputs, variant, sp_axis, mesh_device):
    """hidden_states L1 interleaved, as GLM-5.3's chunked attn_norm leaves it: the op reads it in place (no copy to
    DRAM first) and every chunk of the schedule matches the reference. Not compared bit for bit with a DRAM call: the
    L1 input takes L1 from the op's budget, so the blocking (and with it the accumulation order) may differ."""
    case = _scalar_case(mesh_device, inputs, variant, sp_axis)
    case.tt_hidden = ttnn.to_memory_config(case.tt_hidden, ttnn.L1_MEMORY_CONFIG)
    assert case.tt_hidden.memory_config().buffer_type == ttnn.BufferType.L1
    for chunk in range(len(case.schedule)):
        case.load_chunk(chunk)
        before = case.read_cache()
        output = case.call()
        case.check(output, chunk, before)
        for t in output:
            ttnn.deallocate(t)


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


@pytest.mark.l1_small
@pytest.mark.parametrize("sp_axis", REGRESSION_SP_AXES[:1])
def test_calls_keep_no_l1(sp_axis, mesh_device):
    """A call allocates nothing but its DRAM outputs: its counters, mailbox and exchange buffers are the program's
    own, so L1 is where it was once the outputs are freed, call after call. The ready_semaphore sits in L1_SMALL, as a
    model that sized that region puts it (the other tests open no L1_SMALL, so theirs is in L1)."""
    case = _regression_case(mesh_device, sp_axis)
    before = mesh_device.lowest_occupied_compute_l1_address()
    l1 = _allocated(mesh_device, ttnn.BufferType.L1)
    for _ in range(2):
        cache_before = case.read_cache()
        output = case.call()
        case.check(output, 0, cache_before)
        for t in output:
            ttnn.deallocate(t)
        assert mesh_device.lowest_occupied_compute_l1_address() == before, "a call left L1 occupied"
        assert _allocated(mesh_device, ttnn.BufferType.L1) == l1, "a call left L1 allocated"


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
