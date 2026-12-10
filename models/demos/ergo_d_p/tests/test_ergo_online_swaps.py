# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Planned online expert swaps on a 4x8 galaxy: a prefill with swaps on matches the same prefill with swaps off.

Layers 0 (dense), 1 and 3 (MoE) prefill four chunks of the TTFT document three times, each into its own KV slot:
swaps off (eager, the checkpoint placement throughout), then with ``OnlineExpertSwaps`` around every chunk, eagerly
and by replaying one captured chunk trace. With lag 2 the planner moves experts before chunks 2 and 3, from the
routed counts of chunks 0 and 1.

Swap partners share a mesh column, so an expert's rows still return to its tokens' chips in that column, which sum a
token's local experts in top-k order before the reduce-scatter across columns; the rows themselves depend only on
the expert's weights and its own token count. So the chunk outputs, every layer's K/V and each chunk's routed counts
per expert must equal swaps off bit for bit. Both swap passes must plan the same swaps, every expert must stay in its
home column, and the traced pass must not build a program after capture.
"""

import json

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
from models.demos.ergo_d_p.tt.expert_placement import OnlineExpertSwaps, expert_counts
from models.demos.ergo_d_p.tt.kv_export import read_layer_kv
from models.demos.ergo_d_p.tt.model import ErgoModel

LAYER_IDS = [0, 1, 3]
N_TOKENS = 4 * CHUNK_SIZE
OFF_SLOT, EAGER_SLOT, TRACED_SLOT = 0, 1, 2


def run_chunks(model, prefill, ids, slot, swaps=None, traced_output=None):
    """Prefill ``ids`` into KV ``slot`` with ``swaps`` around every chunk; eager unless a trace's ``traced_output``
    is given. Returns the output rows and each chunk's routed rows per expert."""
    outputs, counts = [], []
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
        counts.append(expert_counts([ttnn.to_torch(shard) for shard in shards], labels))
        if traced_output is None:
            out.deallocate(True)
    return torch.cat(outputs)[:N_TOKENS], counts


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACE_DEVICE_PARAMS], indirect=True)
@pytest.mark.timeout(1500)
def test_online_swaps_match_swaps_off(mesh_device, device_params):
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
    home = model.label_table.clone()
    reference, reference_counts = run_chunks(model, prefill, ids, OFF_SLOT)

    model.warm_expert_moves()
    eager_swaps = OnlineExpertSwaps(model)
    eager = run_chunks(model, prefill, ids, EAGER_SLOT, eager_swaps)
    eager_labels = model.label_table.clone()
    model.place_experts(home)

    traced_swaps = OnlineExpertSwaps(model)
    trace_output = capture_chunk_trace(model, prefill)
    programs = mesh_device.num_program_cache_entries()
    try:
        traced = run_chunks(model, prefill, ids, TRACED_SLOT, traced_swaps, traced_output=trace_output)
    finally:
        model.trace_controller.release()
    new_programs = mesh_device.num_program_cache_entries() - programs
    traced_labels = model.label_table.clone()

    assert new_programs == 0, f"swaps between replays built {new_programs} programs after capture"
    plans = [[record["swaps"] for record in swaps.boundaries] for swaps in (eager_swaps, traced_swaps)]
    assert any(plans[0]), f"the planner moved no expert: {eager_swaps.totals()}"
    assert plans[0] == plans[1], "eager and traced passes planned different swaps"
    column = MESH_SHAPE[0] * model.moes[0].experts_per_chip
    for name, labels in (("eager", eager_labels), ("traced", traced_labels)):
        assert torch.equal(labels // column, home // column), f"{name} swaps moved an expert out of its column"

    mismatched = []
    for name, slot, (output, counts) in (("eager", EAGER_SLOT, eager), ("traced", TRACED_SLOT, traced)):
        pairs = [(f"{name} output", reference, output)]
        pairs += [(f"{name} chunk {i} counts", e, g) for i, (e, g) in enumerate(zip(reference_counts, counts))]
        for cache_layer, layer_idx in enumerate(LAYER_IDS):
            expected_kv, got_kv = (
                read_layer_kv(mesh_device, prefill.kv, s, cache_layer, N_TOKENS, prefill.chunk_size)
                for s in (OFF_SLOT, slot)
            )
            pairs += [(f"{name} L{layer_idx} {kv}", e, g) for kv, e, g in zip(("k", "v"), expected_kv, got_kv)]
        for stream, expected, got in pairs:
            pcc(f"swaps on vs off {stream}", expected, got)
            if not torch.equal(expected, got):
                mismatched.append((stream, int((expected != got).sum())))
    assert not mismatched, f"swaps on differ from swaps off (stream, differing elements): {mismatched}"
    for i, ((start, end), counts) in enumerate(zip(prefill.chunks(N_TOKENS), reference_counts)):
        expected = config.num_experts_per_tok * (end - start)
        assert torch.all(counts.sum(-1) == expected), f"chunk {i} counts total {counts.sum(-1)}, not {expected}"
