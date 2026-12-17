# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Expert swaps between chunks on a 4x8 galaxy: moving experts on device matches loading them in place.

Layers 0 (dense), 1 and 3 (MoE) prefill three chunks of the TTFT document with movable experts, three times, each
into its own KV slot, under the same schedule of expert placements: the first chunk sees the checkpoint placement,
and ``SWAPS`` exchanges experts at the two chunk boundaries. The swaps cover partners on one mesh row at 1 and 7
hops, on one column at 1 and 3 hops, two slots of one chip, and experts that move twice.

- Reference, eager: at each boundary ``place_experts`` writes the new placement from the weight cache.
- Swapped, eager: at each boundary ``move_experts`` swaps the weights with ``move_expert_slot``.
- Swapped, traced: one captured chunk is replayed, with ``move_experts`` between replays; it must not build a
  program after capture.

Each placement is the same label map and the same weights in the same slots in all three passes, so the chunk
outputs, every layer's K/V, each chunk's route ledger and the bytes of every moved slot must match bit for bit.
"""

import hashlib
import json
from functools import partial

import pytest
import torch

import ttnn
from models.demos.ergo_d_p.tests.common import (
    CACHE_ROOT,
    CHUNK_SIZE,
    MESH_SHAPE,
    MODEL_DIR,
    TRACE_DEVICE_PARAMS,
    TTFT_DOC,
    Prefill,
    capture_chunk_trace,
    pcc,
)
from models.demos.ergo_d_p.tt.checkpoint import ErgoCheckpoint
from models.demos.ergo_d_p.tt.config import ErgoConfig
from models.demos.ergo_d_p.tt.kv_export import read_layer_kv
from models.demos.ergo_d_p.tt.model import ErgoModel
from models.demos.ergo_d_p.tt.moe import label_slot

LAYER_IDS = [0, 1, 3]
N_TOKENS = 3 * CHUNK_SIZE
REFERENCE_SLOT, SWAPPED_SLOT, TRACED_SLOT = 0, 1, 2
# Per boundary: (layer, home slot a, home slot b); a home slot (row, column, local) names the expert there.
SWAPS = [
    [
        (1, (0, 0, 0), (0, 1, 1)),  # row, 1 hop
        (1, (2, 0, 2), (2, 7, 0)),  # row, 7 hops
        (3, (1, 4, 1), (2, 4, 2)),  # column, 1 hop
        (3, (3, 6, 0), (0, 6, 1)),  # column, 3 hops
        (3, (1, 1, 1), (1, 1, 2)),  # same chip
    ],
    [
        (1, (0, 0, 0), (3, 1, 2)),  # moved expert, column, 3 hops
        (3, (1, 1, 1), (1, 5, 0)),  # moved expert, row, 4 hops
    ],
]


def home_expert(slot, experts_per_chip):
    """The expert the checkpoint placement serves at ``slot`` (row, column, local)."""
    row, col, local = slot
    return (col * MESH_SHAPE[0] + row) * experts_per_chip + local


def swapped(labels, moe_layer_ids, swaps, experts_per_chip):
    """``labels`` after ``swaps`` and the slot moves that make it; each pair must share a mesh row or column."""
    out, moves = labels.clone(), []
    for layer_id, a, b in swaps:
        row = moe_layer_ids.index(layer_id)
        label_a, label_b = int(out[row, 0, a]), int(out[row, 0, b])
        coord_a, _ = label_slot(label_a, MESH_SHAPE, experts_per_chip)
        coord_b, _ = label_slot(label_b, MESH_SHAPE, experts_per_chip)
        assert coord_a[0] == coord_b[0] or coord_a[1] == coord_b[1], f"layer {layer_id}: {a} and {b} are not aligned"
        out[row, :, a], out[row, :, b] = label_b, label_a
        moves.append((layer_id, "swap", label_a, label_b))
    return out, moves


def read_ledger(ledger):
    """Per-label token counts [MoE layers, experts]; each mesh column counts its own experts."""
    shards = ttnn.get_device_tensors(ledger)[: MESH_SHAPE[1]]
    return sum(ttnn.to_torch(shard).long() for shard in shards)


def slot_digests(model, slots):
    """sha256 of the up, down and gamma bytes of each (MoE row, (row, column), local) slot."""
    digests = {}
    for moe_row, (row, col), local in sorted(slots):
        moe = model.moes[moe_row]
        for name, tensors in (("up", moe.up), ("down", moe.down), ("gamma", moe.expert_norm)):
            shard = ttnn.get_device_tensors(tensors[local])[row * MESH_SHAPE[1] + col]
            data = ttnn.to_torch(shard).float().numpy().tobytes()
            digests[(moe_row, row, col, local, name)] = hashlib.sha256(data).hexdigest()
    return digests


def run_chunks(model, prefill, ids, slot, boundaries, traced_output=None):
    """Prefill ``ids`` into KV ``slot``, calling ``boundaries[i - 1]()`` before chunk i > 0; eager unless a trace's
    ``traced_output`` is given. Returns the output rows and each chunk's route ledger."""
    outputs, ledgers = [], []
    for i, (start, end) in enumerate(prefill.chunks(N_TOKENS)):
        if i:
            boundaries[i - 1]()
        prefill.write_metadata(start, end, slot=slot)
        if traced_output is None:
            x = model.embed(prefill.shard_tokens(ids, start))
            out = model.prefill_forward(x, prefill.rope, prefill.kv, prefill.metadata, prefill.slot_start)
        else:
            prefill.shard_tokens(ids, start)
            model.trace_controller.replay()
            out = traced_output
        outputs.append(prefill.gather_rows(out, tp_sharded=True))
        ledgers.append(read_ledger(model.route_ledger))
        if traced_output is None:
            out.deallocate(True)
    return torch.cat(outputs)[:N_TOKENS], ledgers


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACE_DEVICE_PARAMS], indirect=True)
@pytest.mark.timeout(1200)
def test_swaps_match_direct_placement(mesh_device, device_params):
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    ids = torch.tensor(json.loads(TTFT_DOC.read_text())["ids"][:N_TOKENS])
    assert ids.numel() == N_TOKENS, f"document has only {ids.numel()} tokens"
    prefill = Prefill(mesh_device, config, N_TOKENS, cache_layers=len(LAYER_IDS), num_users=3)
    model = ErgoModel(
        mesh_device,
        config,
        ErgoCheckpoint(MODEL_DIR),
        prefill.ccl,
        prefill.chunk_size,
        CACHE_ROOT,
        layer_ids=LAYER_IDS,
        with_head=False,
        movable_experts=True,
    )
    epc = model.moes[0].experts_per_chip
    swaps = [[(layer, home_expert(a, epc), home_expert(b, epc)) for layer, a, b in step] for step in SWAPS]
    placements, moves = [model.label_table.clone()], []
    for step in swaps:
        table, step_moves = swapped(placements[-1], model.moe_layer_ids, step, epc)
        placements.append(table)
        moves.append(partial(model.move_experts, step_moves, table))
    moved = set()
    for step in swaps:
        for layer_id, a, b in step:
            row = model.moe_layer_ids.index(layer_id)
            for expert in (a, b):
                coord, local = label_slot(int(placements[-1][row, 0, expert]), MESH_SHAPE, epc)
                moved.add((row, (coord[0], coord[1]), local))

    placed = [partial(model.place_experts, table) for table in placements[1:]]
    reference, reference_ledgers = run_chunks(model, prefill, ids, REFERENCE_SLOT, placed)
    reference_digests = slot_digests(model, moved)
    model.place_experts(placements[0])

    model.warm_expert_moves()
    swapped_eager = run_chunks(model, prefill, ids, SWAPPED_SLOT, moves)
    assert torch.equal(model.label_table, placements[-1]), "move_experts left a different label table"
    passes = [("swapped", SWAPPED_SLOT, *swapped_eager, slot_digests(model, moved))]
    model.place_experts(placements[0])

    trace_output = capture_chunk_trace(model, prefill)
    programs = mesh_device.num_program_cache_entries()
    try:
        traced = run_chunks(model, prefill, ids, TRACED_SLOT, moves, traced_output=trace_output)
    finally:
        model.trace_controller.release()
    new_programs = mesh_device.num_program_cache_entries() - programs
    passes.append(("traced", TRACED_SLOT, *traced, slot_digests(model, moved)))

    mismatched = []
    for name, slot, output, ledgers, digests in passes:
        pairs = [(f"{name} output", reference, output)]
        pairs += [(f"{name} chunk {i} ledger", e, g) for i, (e, g) in enumerate(zip(reference_ledgers, ledgers))]
        for cache_layer, layer_idx in enumerate(LAYER_IDS):
            expected_kv, got_kv = (
                read_layer_kv(mesh_device, prefill.kv, s, cache_layer, N_TOKENS, prefill.chunk_size)
                for s in (REFERENCE_SLOT, slot)
            )
            pairs += [(f"{name} L{layer_idx} {kv}", e, g) for kv, e, g in zip(("k", "v"), expected_kv, got_kv)]
        for stream, expected, got in pairs:
            pcc(f"swaps vs placement {stream}", expected, got)
            if not torch.equal(expected, got):
                mismatched.append((stream, int((expected != got).sum())))
        mismatched += [(f"{name} slot {key}", 1) for key, digest in reference_digests.items() if digests[key] != digest]
    assert not mismatched, f"swapped experts differ from direct placement (stream, differing elements): {mismatched}"
    assert new_programs == 0, f"swaps between replays built {new_programs} programs after capture"
    for i, ((start, end), ledger) in enumerate(zip(prefill.chunks(N_TOKENS), reference_ledgers)):
        expected = config.num_experts_per_tok * (end - start)
        assert torch.all(ledger.sum(-1) == expected), f"chunk {i} ledger totals {ledger.sum(-1)}, not {expected}"
