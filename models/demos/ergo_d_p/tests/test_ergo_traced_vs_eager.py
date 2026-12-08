# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Traced vs eager Ergo prefill on a 4x8 galaxy: one captured chunk, replayed over a real document, matches eager.

Layers 0 (dense MLP, sliding), 1 (MoE, sliding) and 3 (MoE, global) prefill the first ``N_TOKENS`` tokens of the
TTFT document, three full chunks and a partial one, twice: eagerly into KV slot 0, which also compiles every
program, then by replaying one captured trace of embed + forward into slot 1, with each chunk's token ids and
metadata (slot, start, end) copied into the buffers the trace reads. Both passes run the same programs on the same
inputs, so every layer's K/V and every chunk's output must match bit for bit at every real position. A replay that
kept the captured slot or position would leave slot 1 empty or write it at the wrong rows.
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
from models.demos.ergo_d_p.tt.kv_export import read_layer_kv
from models.demos.ergo_d_p.tt.model import ErgoModel

LAYER_IDS = [0, 1, 3]
# Three full chunks, then a partial, unaligned one.
N_TOKENS = 3 * CHUNK_SIZE + CHUNK_SIZE // 3
EAGER_SLOT, TRACED_SLOT = 0, 1


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACE_DEVICE_PARAMS], indirect=True)
@pytest.mark.timeout(1800)
def test_traced_matches_eager(mesh_device, device_params):
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    ids = torch.tensor(json.loads(TTFT_DOC.read_text())["ids"][:N_TOKENS])
    assert ids.numel() == N_TOKENS, f"document has only {ids.numel()} tokens"
    prefill = Prefill(mesh_device, config, N_TOKENS, cache_layers=len(LAYER_IDS), num_users=2)
    model = ErgoModel(
        mesh_device,
        config,
        ErgoCheckpoint(MODEL_DIR),
        prefill.ccl,
        prefill.chunk_size,
        CACHE_ROOT,
        layer_ids=LAYER_IDS,
        with_head=False,
    )
    chunks = prefill.chunks(N_TOKENS)

    eager = []
    for start, end in chunks:
        prefill.write_metadata(start, end, slot=EAGER_SLOT)
        x = model.embed(prefill.shard_tokens(ids, start))
        out = model.prefill_forward(x, prefill.rope, prefill.kv, prefill.metadata, prefill.slot_start)
        eager.append(prefill.gather_rows(out, tp_sharded=True))
        out.deallocate(True)

    trace_id, trace_output = capture_chunk_trace(model, prefill)
    traced = []
    try:
        for start, end in chunks:
            prefill.write_metadata(start, end, slot=TRACED_SLOT)
            prefill.shard_tokens(ids, start)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            traced.append(prefill.gather_rows(trace_output, tp_sharded=True))
    finally:
        ttnn.release_trace(mesh_device, trace_id)

    pairs = [("output", torch.cat(eager)[:N_TOKENS], torch.cat(traced)[:N_TOKENS])]
    for cache_layer, layer_idx in enumerate(LAYER_IDS):
        eager_kv, traced_kv = (
            read_layer_kv(mesh_device, prefill.kv, slot, cache_layer, N_TOKENS, prefill.chunk_size)
            for slot in (EAGER_SLOT, TRACED_SLOT)
        )
        pairs += [(f"L{layer_idx} {name}", e, t) for name, e, t in zip(("k", "v"), eager_kv, traced_kv)]
    mismatched = []
    for name, expected, got in pairs:
        pcc(f"traced vs eager {name}", expected, got)
        if not torch.equal(expected, got):
            mismatched.append((name, int((expected != got).sum())))
    assert not mismatched, f"traced replay differs from eager (stream, differing elements): {mismatched}"
