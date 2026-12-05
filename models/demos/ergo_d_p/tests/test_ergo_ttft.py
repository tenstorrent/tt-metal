# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo prefill time to first token on a 4x8 galaxy, measured (not optimized, not gated).

The prompt is a prefix of one long real document (War and Peace, tokenized as one chat turn). TTFT is host wall
time from token ids to the first sampled token (argmax of the last position's logits on host), after one warm-up
prefill, as the median of ``REPS`` runs, in the runner's production chunk size.
"""

import json
import statistics
import time

import pytest
import torch
from loguru import logger

from models.demos.ergo_d_p.tests.common import CACHE_ROOT, DEVICE_PARAMS, MESH_SHAPE, MODEL_DIR, TTFT_DOC, Prefill
from models.demos.ergo_d_p.tt.checkpoint import ErgoCheckpoint
from models.demos.ergo_d_p.tt.config import ErgoConfig
from models.demos.ergo_d_p.tt.model import ErgoModel

REPS = 3


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("isl", [1024, 8192, 32768, 100000], ids=["1k", "8k", "32k", "100k"])
@pytest.mark.timeout(3000)
def test_ttft(mesh_device, device_params, isl):
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    ids = torch.tensor(json.loads(TTFT_DOC.read_text())["ids"][:isl])
    assert ids.numel() == isl, f"document has only {ids.numel()} tokens"
    prefill = Prefill(mesh_device, config, isl, cache_layers=config.num_hidden_layers)
    model = ErgoModel(mesh_device, config, ErgoCheckpoint(MODEL_DIR), prefill.ccl, prefill.chunk_size, CACHE_ROOT)

    def first_token():
        start_time = time.perf_counter()
        chunks = prefill.chunks(isl)
        for i, (start, end) in enumerate(chunks):
            prefill.write_metadata(start, end)
            x = model.embed(prefill.shard_tokens(ids, start))
            last_chunk = i == len(chunks) - 1
            out = model.prefill_forward(
                x, prefill.rope, prefill.kv, prefill.metadata, prefill.slot_start, skip_lm_head=not last_chunk
            )
            if not last_chunk:
                out.deallocate(True)
        logits = out
        last = isl - 1 - chunks[-1][0]
        token = int(prefill.gather_rows(logits, tp_sharded=True)[last, : config.vocab_size].argmax())
        logits.deallocate(True)
        return time.perf_counter() - start_time, token

    first_token()
    runs = [first_token() for _ in range(REPS)]
    times = [t * 1000 for t, _ in runs]
    logger.info(
        f"[ergo-pf] ttft isl={isl} chunk={prefill.chunk_size} median_ms={statistics.median(times):.1f} "
        f"reps_ms={[round(t, 1) for t in times]} first_token={runs[0][1]}"
    )
