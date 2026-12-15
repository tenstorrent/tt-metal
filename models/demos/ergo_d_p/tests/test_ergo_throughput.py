# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo prefill throughput on a 4x8 galaxy over one real long document, measured (not gated).

The prompt is a prefix of one real document (``ERGO_TTFT_DOC``, chat-encoded ids), prefilled in the production
chunk size with no LM head: the time runs from token ids on host to the last chunk's K/V written (device
synchronized). The model is built once and one chunk's embed + forward is captured as a trace after an eager
warm-up chunk compiles every program; every chunk of every length, the partial last one included, replays that
trace after its token ids and its chunk metadata (slot, start, end) are copied into the buffers the trace reads.
Each length gets one warm-up prefill, ``REPS`` timed prefills (median reported) and one prefill synchronized after
every chunk, which gives the per-chunk wall time and the host time to stage and enqueue each chunk.

Experts are placed as the serving runtime places them: ``OnlineExpertSwaps`` runs around every replay, with
``spare_slots`` spare slots per chip and MoE layer for hot-expert replicas, and every move program is built before
the capture. The placement carries over from one prefill to the next, as it does across requests. The synchronized
prefill also reads each chunk's routed rows per expert, which ``ERGO_RESULTS_DIR`` keeps for replaying the planner
on the host.
"""

import json
import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.ergo_d_p.tests.common import (
    CACHE_ROOT,
    MESH_SHAPE,
    MODEL_DIR,
    TRACE_DEVICE_PARAMS,
    TTFT_DOC,
    Prefill,
    capture_chunk_trace,
    trace_region_mb,
)
from models.demos.ergo_d_p.tt.checkpoint import ErgoCheckpoint
from models.demos.ergo_d_p.tt.config import ErgoConfig
from models.demos.ergo_d_p.tt.expert_placement import OnlineExpertSwaps, expert_counts
from models.demos.ergo_d_p.tt.model import ErgoModel

ISLS = [8192, 32768, 100000]
REPS = 2


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACE_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("spare_slots", [1, 2], ids=["replicas-1", "replicas-2"])
@pytest.mark.timeout(5400)
def test_prefill_throughput(mesh_device, device_params, spare_slots):
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    doc = json.loads(TTFT_DOC.read_text())
    ids = torch.tensor(doc["ids"])
    prefill = Prefill(mesh_device, config, max(ISLS), cache_layers=config.num_hidden_layers)
    model = ErgoModel(
        mesh_device,
        config,
        ErgoCheckpoint(MODEL_DIR),
        prefill.ccl,
        prefill.chunk_size,
        CACHE_ROOT,
        expert_replicas=spare_slots,
    )
    swaps = OnlineExpertSwaps(model)

    prefill.write_metadata(0, prefill.chunk_size)
    x = model.embed(prefill.shard_tokens(ids, 0))
    model.prefill_forward(x, prefill.rope, prefill.kv, prefill.metadata, prefill.slot_start).deallocate(True)
    model.warm_expert_moves()
    # Kept alive: every replay writes it.
    trace_output = capture_chunk_trace(model, prefill)
    trace_mb = trace_region_mb(mesh_device)

    def run(isl, sync_each_chunk):
        chunk_ms, enqueue_ms, counts = [], [], []
        start_time = time.perf_counter()
        for start, end in prefill.chunks(isl):
            chunk_start = time.perf_counter()
            swaps.before_chunk()
            labels = model.label_table.clone()
            prefill.shard_tokens(ids, start)
            prefill.write_metadata(start, end)
            model.trace_controller.replay(sync=False)
            swaps.after_chunk()
            enqueue_ms.append((time.perf_counter() - chunk_start) * 1000)
            if sync_each_chunk:
                ttnn.synchronize_device(mesh_device)
                chunk_ms.append((time.perf_counter() - chunk_start) * 1000)
                shards = ttnn.get_device_tensors(model.route_ledger)[: MESH_SHAPE[1]]
                counts.append(expert_counts([ttnn.to_torch(shard) for shard in shards], labels))
        ttnn.synchronize_device(mesh_device)
        return (time.perf_counter() - start_time) * 1000, chunk_ms, enqueue_ms, counts

    try:
        for isl in ISLS:
            assert ids.numel() >= isl, f"document has only {ids.numel()} tokens"
            run(isl, sync_each_chunk=True)
            first = len(swaps.boundaries)
            reps = [run(isl, sync_each_chunk=False)[0] for _ in range(REPS)]
            moves = swaps.totals(first)
            _, chunk_ms, enqueue_ms, counts = run(isl, sync_each_chunk=True)
            median = statistics.median(reps)
            row = {
                "isl": isl,
                "chunk": prefill.chunk_size,
                "spare_slots": spare_slots,
                "e2e_ms": round(median, 1),
                "tok_s": round(isl / median * 1000, 1),
                "reps_ms": [round(t, 1) for t in reps],
                "chunk_ms": [round(t, 1) for t in chunk_ms],
                "enqueue_ms": [round(t, 1) for t in enqueue_ms],
                "expert_moves": moves,
                "trace_mb": round(trace_mb, 1),
                "document": doc.get("name"),
            }
            logger.info(f"[ergo-pf] throughput {json.dumps(row)}")
            if "ERGO_RESULTS_DIR" in os.environ:
                results = os.environ["ERGO_RESULTS_DIR"]
                with open(os.path.join(results, "throughput.jsonl"), "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                torch.save(torch.stack(counts), os.path.join(results, f"expert-counts-{spare_slots}-{isl}.pt"))
    finally:
        model.trace_controller.release()
