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

With ``moe_chunks`` 2 every pass runs nine chunks as grouped forwards of two (``ErgoModel.prefill_forward_group``)
and a trailing one-chunk forward; with ``moe_chunks`` 4 as two pairs, one quad and the one-chunk forward
(``group_chunks``). Each is traced through its size's captured trace, with one move boundary per forward
(``OnlineExpertSwaps.after_chunk(chunks)``), so moves land before forwards 2 on.
The grouped MoEs read the same label table and write the same slot tensors as the one-chunk MoEs
(``ErgoMoE.with_rows`` shares them), so the same bit-for-bit argument holds per forward, counts included.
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
    capture_group_traces,
    pcc,
)
from models.demos.ergo_d_p.tt.checkpoint import ErgoCheckpoint
from models.demos.ergo_d_p.tt.config import ErgoConfig
from models.demos.ergo_d_p.tt.expert_placement import OnlineExpertSwaps, expert_counts, label_rows, level_slices, owners
from models.demos.ergo_d_p.tt.kv_export import read_layer_kv
from models.demos.ergo_d_p.tt.model import LABEL_SLICES, ErgoModel, group_chunks
from models.demos.ergo_d_p.tt.moe import label_slot

LAYER_IDS = [0, 1, 3]
# Chunks per pass by moe_chunks; lag 2 moves before forward 2 on.
N_CHUNKS = {1: 4, 2: 9, 4: 9}
OFF_SLOT, EAGER_SLOT, TRACED_SLOT = 0, 1, 2


def run_chunks(model, prefill, ids, slot, swaps=None, traced_outputs=None):
    """Prefill all of ``ids`` into KV ``slot`` in forwards of ``model.moe_chunks`` chunks, with ``swaps`` around every
    forward; eager unless each trace's ``traced_outputs`` by group size are given. Returns the output rows, each
    forward's routed rows per expert and per label."""
    outputs, counts, ledgers = [], [], []
    for group in group_chunks(prefill.chunks(ids.numel()), model.moe_chunks, prefill.chunk_size):
        size = len(group)
        if swaps is not None:
            swaps.before_chunk()
        labels = model.label_table.clone()
        if size > 1:
            model.write_group_padding(prefill.write_group(ids, group, slot=slot))
            if traced_outputs is None:
                xs = [model.embed(tokens) for tokens in prefill.group_tokens[:size]]
                outs = model.prefill_forward_group(
                    xs, prefill.rope, prefill.kv, prefill.group_metadata[:size], prefill.group_slot_starts[:size]
                )
            else:
                model.group_trace_controllers[size].replay()
                outs = traced_outputs[size]
        else:
            ((start, end),) = group
            prefill.write_metadata(start, end, slot=slot)
            tokens = prefill.shard_tokens(ids, start)
            if traced_outputs is None:
                x = model.embed(tokens)
                outs = [model.prefill_forward(x, prefill.rope, prefill.kv, prefill.metadata, prefill.slot_start)]
            else:
                model.trace_controller.replay()
                outs = traced_outputs[1]
        if swaps is not None:
            swaps.after_chunk(size)
        outputs += [prefill.gather_rows(out, tp_sharded=True) for out in outs]
        ledger = model.route_ledger if size == 1 else model.group_route_ledgers[size]
        columns = [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(ledger)[: MESH_SHAPE[1]]]
        counts.append(expert_counts(columns, labels))
        ledgers.append(torch.stack(columns).long().sum(0).reshape(len(labels), -1))
        if traced_outputs is None:
            for out in outs:
                out.deallocate(True)
    return torch.cat(outputs)[: ids.numel()], counts, ledgers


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
@pytest.mark.parametrize("expert_replicas", [False, True], ids=["swaps", "replicas"])
@pytest.mark.parametrize("moe_chunks", [1, 2, 4], ids=["moe-1", "moe-2", "moe-4"])
@pytest.mark.timeout(1500)
def test_online_swaps_match_swaps_off(mesh_device, device_params, expert_replicas, moe_chunks):
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    n_tokens = N_CHUNKS[moe_chunks] * CHUNK_SIZE
    ids = torch.tensor(json.loads(TTFT_DOC.read_text())["ids"][:n_tokens])
    assert ids.numel() == n_tokens, f"document has only {ids.numel()} tokens"
    prefill = Prefill(mesh_device, config, n_tokens, cache_layers=len(LAYER_IDS), num_users=3, moe_chunks=moe_chunks)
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
        moe_chunks=moe_chunks,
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
    trace_outputs = {1: [capture_chunk_trace(model, prefill)], **capture_group_traces(model, prefill)}
    programs = mesh_device.num_program_cache_entries()
    try:
        if expert_replicas:
            force_replicas(model, reference_counts[0])
        traced = run_chunks(model, prefill, ids, TRACED_SLOT, traced_swaps, traced_outputs=trace_outputs)
    finally:
        model.trace_controller.release()
        for controller in model.group_trace_controllers.values():
            controller.release()
    new_programs = mesh_device.num_program_cache_entries() - programs
    traced_labels = model.label_table.clone()

    assert new_programs == 0, f"moves between replays built {new_programs} programs after capture"
    plans = [
        [(record["moves"], record["dropped"]) for record in swaps.boundaries] for swaps in (eager_swaps, traced_swaps)
    ]
    assert any(moves for moves, _ in plans[0]), f"the planner moved no expert: {eager_swaps.totals()}"
    if moe_chunks > 1:
        moved = sum(bool(moves) for moves, _ in plans[0])
        assert moved >= 2, f"moves at {moved} boundaries of the grouped pass: {eager_swaps.totals()}"
    assert plans[0] == plans[1], "eager and traced passes planned different moves"
    column = MESH_SHAPE[0] * model.moes[0].experts_per_chip
    for name, labels in (("eager", eager_labels), ("traced", traced_labels)):
        assert torch.equal(labels // column, home // column), f"{name} moves took an expert out of its column"
    for name, (_, _, ledgers) in (("eager", eager), ("traced", traced)):
        served = [int(ledgers[0][row, spare]) for row, spare in enumerate(spares)]
        assert all(served), f"{name} forced replicas served {served} rows in forward 0"

    mismatched = []
    for name, slot, (output, counts, _) in (("eager", EAGER_SLOT, eager), ("traced", TRACED_SLOT, traced)):
        pairs = [(f"{name} output", reference, output)]
        pairs += [(f"{name} forward {i} counts", e, g) for i, (e, g) in enumerate(zip(reference_counts, counts))]
        for cache_layer, layer_idx in enumerate(LAYER_IDS):
            expected_kv, got_kv = (
                read_layer_kv(mesh_device, prefill.kv, s, cache_layer, n_tokens, prefill.chunk_size)
                for s in (OFF_SLOT, slot)
            )
            pairs += [(f"{name} L{layer_idx} {kv}", e, g) for kv, e, g in zip(("k", "v"), expected_kv, got_kv)]
        for stream, expected, got in pairs:
            pcc(f"moves on vs off {stream}", expected, got)
            if not torch.equal(expected, got):
                mismatched.append((stream, int((expected != got).sum())))
    assert not mismatched, f"moves on differ from moves off (stream, differing elements): {mismatched}"
    groups = group_chunks(prefill.chunks(n_tokens), moe_chunks, prefill.chunk_size)
    for i, (group, counts) in enumerate(zip(groups, reference_counts)):
        expected = config.num_experts_per_tok * sum(end - start for start, end in group)
        assert torch.all(counts.sum(-1) == expected), f"forward {i} counts total {counts.sum(-1)}, not {expected}"


def sham_moves(model, scratch, sync, moves, labels) -> None:
    """Runs the programs of ``moves`` on the same chips, but writes scratch tensors only."""
    shape = tuple(model.mesh_device.shape)
    epc = model.moes[0].experts_per_chip
    source = model._slot(model.moes[0], 0)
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
@pytest.mark.parametrize("expert_replicas", [False, True], ids=["swaps", "replicas"])
@pytest.mark.parametrize("moe_chunks", [1, 2, 4], ids=["moe-1", "moe-2", "moe-4"])
@pytest.mark.timeout(1500)
def test_sham_moves_match_swaps_off(mesh_device, device_params, expert_replicas, moe_chunks):
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    n_tokens = N_CHUNKS[moe_chunks] * CHUNK_SIZE
    ids = torch.tensor(json.loads(TTFT_DOC.read_text())["ids"][:n_tokens])
    assert ids.numel() == n_tokens, f"document has only {ids.numel()} tokens"
    prefill = Prefill(mesh_device, config, n_tokens, cache_layers=len(LAYER_IDS), num_users=3, moe_chunks=moe_chunks)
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
        moe_chunks=moe_chunks,
    )
    reference, reference_counts, _ = run_chunks(model, prefill, ids, OFF_SLOT)
    model.warm_expert_moves()
    scratch = [ttnn.allocate_tensor_on_device(t.spec, mesh_device) for t in model._slot(model.moes[0], 0)]

    mismatched, planned = {}, {}
    for name, slot, sync in (("sham", EAGER_SLOT, False), ("sham+sync", TRACED_SLOT, True)):
        model.move_experts = partial(sham_moves, model, scratch, sync)
        swaps = OnlineExpertSwaps(model)
        output, counts, _ = run_chunks(model, prefill, ids, slot, swaps)
        planned[name] = swaps.totals()
        pairs = [("output", reference, output)]
        pairs += [(f"forward {i} counts", e, g) for i, (e, g) in enumerate(zip(reference_counts, counts))]
        for cache_layer, layer_idx in enumerate(LAYER_IDS):
            expected_kv, got_kv = (
                read_layer_kv(mesh_device, prefill.kv, s, cache_layer, n_tokens, prefill.chunk_size)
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
