# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Planned online expert moves on a 4x8 galaxy: a prefill with moves on matches the same prefill with moves off.

Layers 0 (dense), 1 and 3 (MoE) prefill four chunks of the TTFT document three times, each into its own KV slot:
moves off (eager, the checkpoint placement throughout), then with ``OnlineExpertSwaps`` around every chunk, eagerly
and by replaying one captured chunk trace. With lag 2 the planner moves experts before chunks 2 and 3, from the
routed counts of chunks 0 and 1. With ``expert_replicas`` every chip has a spare slot per MoE layer, the planner
copies hot experts into spare slots instead of swapping, and both passes start by copying each MoE layer's hottest
expert of chunk 0 into the spare slot of the next chip in its column, so chunks 0 and 1 deal that expert's tokens over
two chips.

Moves stay in a mesh column, so an expert's rows still return to its tokens' chips in that column, which sum a
token's local experts in top-k order before the reduce-scatter across columns; the rows themselves depend only on
the expert's weights. So the chunk outputs, every layer's K/V and each chunk's routed counts per expert must equal
moves off bit for bit. Both passes must plan the same moves, every expert and replica must stay in its home column,
a forced replica must serve rows, and the traced pass must not build a program after capture.
"""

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
from models.demos.ergo_d_p.tt.expert_placement import OnlineExpertSwaps, expert_counts, label_rows, level_slices, owners
from models.demos.ergo_d_p.tt.kv_export import read_layer_kv
from models.demos.ergo_d_p.tt.model import LABEL_SLICES, ErgoModel
from models.demos.ergo_d_p.tt.moe import label_slot

LAYER_IDS = [0, 1, 3]
N_TOKENS = 4 * CHUNK_SIZE
OFF_SLOT, EAGER_SLOT, TRACED_SLOT = 0, 1, 2


def run_chunks(model, prefill, ids, slot, swaps=None, traced_output=None):
    """Prefill ``ids`` into KV ``slot`` with ``swaps`` around every chunk; eager unless a trace's ``traced_output``
    is given. Returns the output rows, each chunk's routed rows per expert and per label."""
    outputs, counts, ledgers = [], [], []
    for start, end in prefill.chunks(N_TOKENS):
        if swaps is not None:
            swaps.before_chunk()
        labels = model.label_table.clone()
        prefill.write_metadata(start, end, slot=slot)
        if traced_output is None:
            x = model.embed(prefill.shard_tokens(ids, start))
            out = model.prefill_forward(x, prefill.rope, prefill.kv, prefill.metadata, prefill.slot_start)
        else:
            prefill.shard_tokens(ids, start)
            model.trace_controller.replay()
            out = traced_output
        if swaps is not None:
            swaps.after_chunk()
        outputs.append(prefill.gather_rows(out, tp_sharded=True))
        shards = ttnn.get_device_tensors(model.route_ledger)[: MESH_SHAPE[1]]
        columns = [ttnn.to_torch(shard) for shard in shards]
        counts.append(expert_counts(columns, labels))
        ledgers.append(torch.stack(columns).long().sum(0).reshape(len(labels), -1))
        if traced_output is None:
            out.deallocate(True)
    return torch.cat(outputs)[:N_TOKENS], counts, ledgers


def force_replicas(model, counts) -> list[int]:
    """Copies each MoE layer's hottest expert in ``counts`` to the next chip's spare slot; returns the spare labels."""
    moe = model.moes[0]
    owner = owners(model.label_table, moe.num_labels)
    moves, spares = [], []
    for row, (layer_id, expert) in enumerate(zip(model.moe_layer_ids, counts.argmax(-1).tolist())):
        home = int(model.label_table[row, 0, expert])
        chip = home // moe.experts_per_chip
        target = chip - chip % MESH_SHAPE[0] + (chip + 1) % MESH_SHAPE[0]
        spares.append(target * moe.experts_per_chip + moe.homes_per_chip)
        owner[row, spares[-1]] = expert
        moves.append((layer_id, "copy", home, spares[-1]))
    taken = level_slices(owner, counts, MESH_SHAPE[1], moe.experts_per_chip, LABEL_SLICES)
    model.move_experts(moves, label_rows(owner, taken, counts.shape[-1]))
    return spares


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACE_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("expert_replicas", [0, 1], ids=["swaps", "replicas"])
@pytest.mark.timeout(1500)
def test_online_swaps_match_swaps_off(mesh_device, device_params, expert_replicas):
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
        expert_replicas=expert_replicas,
    )
    home = model.label_table.clone()
    reference, reference_counts, _ = run_chunks(model, prefill, ids, OFF_SLOT)

    model.warm_expert_moves()
    eager_swaps = OnlineExpertSwaps(model)
    spares = force_replicas(model, reference_counts[0]) if expert_replicas else []
    eager = run_chunks(model, prefill, ids, EAGER_SLOT, eager_swaps)
    eager_labels = model.label_table.clone()
    model.place_experts(home)

    traced_swaps = OnlineExpertSwaps(model)
    trace_output = capture_chunk_trace(model, prefill)
    programs = mesh_device.num_program_cache_entries()
    try:
        if expert_replicas:
            force_replicas(model, reference_counts[0])
        traced = run_chunks(model, prefill, ids, TRACED_SLOT, traced_swaps, traced_output=trace_output)
    finally:
        model.trace_controller.release()
    new_programs = mesh_device.num_program_cache_entries() - programs
    traced_labels = model.label_table.clone()

    assert new_programs == 0, f"moves between replays built {new_programs} programs after capture"
    plans = [
        [(record["moves"], record["dropped"]) for record in swaps.boundaries] for swaps in (eager_swaps, traced_swaps)
    ]
    assert any(moves for moves, _ in plans[0]), f"the planner moved no expert: {eager_swaps.totals()}"
    assert plans[0] == plans[1], "eager and traced passes planned different moves"
    column = MESH_SHAPE[0] * model.moes[0].experts_per_chip
    for name, labels in (("eager", eager_labels), ("traced", traced_labels)):
        assert torch.equal(labels // column, home // column), f"{name} moves took an expert out of its column"
    for name, (_, _, ledgers) in (("eager", eager), ("traced", traced)):
        served = [int(ledgers[0][row, spare]) for row, spare in enumerate(spares)]
        assert all(served), f"{name} forced replicas served {served} rows in chunk 0"

    mismatched = []
    for name, slot, (output, counts, _) in (("eager", EAGER_SLOT, eager), ("traced", TRACED_SLOT, traced)):
        pairs = [(f"{name} output", reference, output)]
        pairs += [(f"{name} chunk {i} counts", e, g) for i, (e, g) in enumerate(zip(reference_counts, counts))]
        for cache_layer, layer_idx in enumerate(LAYER_IDS):
            expected_kv, got_kv = (
                read_layer_kv(mesh_device, prefill.kv, s, cache_layer, N_TOKENS, prefill.chunk_size)
                for s in (OFF_SLOT, slot)
            )
            pairs += [(f"{name} L{layer_idx} {kv}", e, g) for kv, e, g in zip(("k", "v"), expected_kv, got_kv)]
        for stream, expected, got in pairs:
            pcc(f"moves on vs off {stream}", expected, got)
            if not torch.equal(expected, got):
                mismatched.append((stream, int((expected != got).sum())))
    assert not mismatched, f"moves on differ from moves off (stream, differing elements): {mismatched}"
    for i, ((start, end), counts) in enumerate(zip(prefill.chunks(N_TOKENS), reference_counts)):
        expected = config.num_experts_per_tok * (end - start)
        assert torch.all(counts.sum(-1) == expected), f"chunk {i} counts total {counts.sum(-1)}, not {expected}"


def sham_moves(model, scratch, sync, moves, labels) -> None:
    """Runs the programs of ``moves`` on the same chips, but writes scratch tensors only."""
    shape = tuple(model.mesh_device.shape)
    epc = model.moes[0].experts_per_chip
    source = model.expert_slot(model.moes[0], 0)
    # Copies may share a scratch slot; it is never read.
    copies = [(source, scratch, a // epc, b // epc) for _, kind, a, b in moves if kind == "copy"]
    if copies:
        model.copy_experts(copies)
    for _, _, label_a, label_b in moves[len(copies) :]:
        coord_a, _ = label_slot(label_a, shape, epc)
        coord_b, _ = label_slot(label_b, shape, epc)
        for x, y in zip(model.move_temps, scratch):
            if coord_a == coord_b:
                model.move(x, y, coord_a, coord_a)
                model.move(y, x, coord_a, coord_a)
                model.move(x, y, coord_a, coord_a)
            else:
                model.move(x, y, coord_a, coord_b)
                model.move(x, y, coord_b, coord_a)
                model.move(y, x, coord_b, coord_b)
                model.move(y, x, coord_a, coord_a)
    if sync:
        ttnn.synchronize_device(model.mesh_device)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACE_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("expert_replicas", [0, 1], ids=["swaps", "replicas"])
@pytest.mark.timeout(1500)
def test_sham_moves_match_swaps_off(mesh_device, device_params, expert_replicas):
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    ids = torch.tensor(json.loads(TTFT_DOC.read_text())["ids"][:N_TOKENS])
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
        expert_replicas=expert_replicas,
    )
    reference, reference_counts, _ = run_chunks(model, prefill, ids, OFF_SLOT)
    model.warm_expert_moves()
    scratch = [ttnn.allocate_tensor_on_device(t.spec, mesh_device) for t in model.expert_slot(model.moes[0], 0)]

    mismatched, planned = {}, {}
    for name, slot, sync in (("sham", EAGER_SLOT, False), ("sham+sync", TRACED_SLOT, True)):
        model.move_experts = partial(sham_moves, model, scratch, sync)
        swaps = OnlineExpertSwaps(model)
        output, counts, _ = run_chunks(model, prefill, ids, slot, swaps)
        planned[name] = swaps.totals()
        pairs = [("output", reference, output)]
        pairs += [(f"chunk {i} counts", e, g) for i, (e, g) in enumerate(zip(reference_counts, counts))]
        for cache_layer, layer_idx in enumerate(LAYER_IDS):
            expected_kv, got_kv = (
                read_layer_kv(mesh_device, prefill.kv, s, cache_layer, N_TOKENS, prefill.chunk_size)
                for s in (OFF_SLOT, slot)
            )
            pairs += [(f"L{layer_idx} {kv}", e, g) for kv, e, g in zip(("k", "v"), expected_kv, got_kv)]
        mismatched[name] = []
        for stream, expected, got in pairs:
            pcc(f"{name} vs off {stream}", expected, got)
            if not torch.equal(expected, got):
                mismatched[name].append((stream, int((expected != got).sum())))
    kind = "copies" if expert_replicas else "swaps"
    assert all(p[kind] for p in planned.values()), f"the sham passes moved nothing: {planned}"
    assert not any(mismatched.values()), f"sham moves differ from moves off: {mismatched}"
