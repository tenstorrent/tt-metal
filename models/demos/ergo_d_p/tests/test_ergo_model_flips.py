# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Diagnostic: which teacher-forced positions miss HF's argmax, and how close HF's top two were there.

Runs the full-model teacher-forced prefill of the trace prompt and, for every position whose device argmax is not
HF's, logs HF's top-1 minus top-2 logit and probability gaps and the rank of the device's token in HF's logits.
Measures only; the gate stays in test_ergo_model.
"""

import json
import os

import pytest
import torch
from loguru import logger

from models.demos.ergo_d_p.tests.common import (
    CACHE_ROOT,
    DEVICE_PARAMS,
    MESH_SHAPE,
    MODEL_DIR,
    TRACE_DIR,
    Prefill,
    num_tokens,
    trace_streams,
)
from models.demos.ergo_d_p.tt.checkpoint import ErgoCheckpoint
from models.demos.ergo_d_p.tt.config import ErgoConfig
from models.demos.ergo_d_p.tt.model import ErgoModel


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.timeout(2400)
def test_teacher_forced_flips(mesh_device, device_params):
    config = ErgoConfig.from_model_dir(MODEL_DIR)
    n = num_tokens(TRACE_DIR)
    ref = trace_streams(TRACE_DIR, ["input_ids", "logits"])
    prefill = Prefill(mesh_device, config, n, cache_layers=config.num_hidden_layers)
    model = ErgoModel(mesh_device, config, ErgoCheckpoint(MODEL_DIR), prefill.ccl, prefill.chunk_size, CACHE_ROOT)
    logits = []
    for start, end in prefill.chunks(n):
        prefill.write_metadata(start, end)
        x = model.embed(prefill.shard_tokens(ref["input_ids"], start))
        y = model.prefill_forward(x, prefill.rope, prefill.kv, prefill.metadata, prefill.slot_start, skip_lm_head=False)
        logits.append(prefill.gather_rows(y, tp_sharded=True))
        y.deallocate(True)
    dev = torch.cat(logits)[:n, : config.vocab_size].float()
    hf = ref["logits"].float()[:n, : config.vocab_size]
    token = dev.argmax(-1)
    top2 = hf.topk(2, dim=-1)
    prob = hf.softmax(-1)
    rows = []
    for pos in (token != top2.indices[:, 0]).nonzero().flatten().tolist():
        t = int(token[pos])
        rows.append(
            {
                "pos": pos,
                "hf_logit_gap": round(float(top2.values[pos, 0] - top2.values[pos, 1]), 4),
                "hf_prob_gap": round(float(prob[pos, top2.indices[pos, 0]] - prob[pos, top2.indices[pos, 1]]), 4),
                "device_token_hf_rank": int((hf[pos] > hf[pos, t]).sum()),
                "hf_prob_of_device_token": round(float(prob[pos, t]), 4),
            }
        )
    summary = {"positions": n, "misses": len(rows), "flips": rows}
    logger.info(f"[ergo-pf] flips {json.dumps(summary)}")
    if "ERGO_RESULTS_DIR" in os.environ:
        with open(os.path.join(os.environ["ERGO_RESULTS_DIR"], "flips.json"), "w") as fh:
            json.dump(summary, fh, indent=1)
