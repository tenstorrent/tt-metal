# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 pipeline-parallel traced decode demo (after deepseek_v41_flash's ``test_full_model_decode_demo``).

Builds ``GLM53_DECODE_LAYERS`` decoder layers (default 12) at ``GLM53_LAYERS_PER_STAGE`` per stage, with the embedding
on the first stage and the final norm / LM head on the last. ``GLM53_TP`` picks the stages: 4 (default) -- ``1 x 4``
rows of the 8 x 4 Galaxy, 6 layers per stage by default (two stages); 8 -- ``8 x 1`` columns, 12 layers per stage by
default (one stage). Then:

* compiles and captures each stage's traces (``GLM53TracedDecoder``: eager warm-up at scratch cache rows);
* "prefills" a chat prompt by replaying the decode step once per prompt token (as the V4.1 demo does);
* generates ``GLM53_MAX_NEW_TOKENS`` (default 128) tokens with the token loop closed on device: the last stage's
  argmax goes back to stage 0 over a D2D socket and to the host over D2H, and the host keeps ``GLM53_AHEAD``
  (default 32) steps of traces posted ahead, reading tokens off the D2H socket;
* repeats the generation with one step posted at a time (``ahead = 1``) for comparison.

With fewer than all 78 layers the text is not meaningful; the test measures the pipeline. Weights convert into
``GLM_PP_CACHE`` on the first run (the MoE layers' experts take minutes each), and load from there afterwards.

Run::

    pytest -s models/experimental/glm53/tests/decode/test_full_model_decode_demo.py
"""

from __future__ import annotations

import os
import time

import pytest

import ttnn
from loguru import logger

from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, PP_CACHE, SNAPSHOT
from models.experimental.glm53.tt.common import TPContext
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode.model import GLM53DecodeStage, GLM53TracedDecoder

pytestmark = CHECKPOINT_SKIP

TP = int(os.environ.get("GLM53_TP", 4))
assert TP in (4, 8), "GLM53_TP: 4 (1 x 4 row stages) or 8 (8 x 1 column stages)"
N_LAYERS = int(os.environ.get("GLM53_DECODE_LAYERS", 12))
PER_STAGE = int(os.environ.get("GLM53_LAYERS_PER_STAGE", 6 if TP == 4 else 12))
MAX_NEW = int(os.environ.get("GLM53_MAX_NEW_TOKENS", 128))
MAX_SEQ = int(os.environ.get("GLM53_MAX_SEQ", 4096))
AHEAD = int(os.environ.get("GLM53_AHEAD", 32))
PROMPT = "Write a short paragraph explaining why the sky is blue, for a curious ten year old."


@pytest.mark.timeout(int(os.environ.get("GLM53_DEMO_TIMEOUT", 3 * 3600)))  # first runs convert weights for minutes
def test_full_model_decode_demo(request) -> None:
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.tokenizer_chat import load_tokenizer
    from models.experimental.glm53.tt.weights import LayerSource, ModelSource

    stages = request.getfixturevalue("stages" if TP == 4 else "column_stages")
    cfg = Glm53Config.from_json(SNAPSHOT)
    n_stages = -(-N_LAYERS // PER_STAGE)
    assert n_stages <= len(stages), f"{N_LAYERS} layers at {PER_STAGE} per stage need {n_stages} stages"
    headers = shard_headers(SNAPSHOT)
    model_src = ModelSource(SNAPSHOT)
    tok = load_tokenizer(SNAPSHOT)
    ids = tok.encode_chat([{"role": "user", "content": PROMPT}])

    t0 = time.perf_counter()
    pipe = []
    for s in range(n_stages):
        layer_ids = list(range(s * PER_STAGE, min(N_LAYERS, (s + 1) * PER_STAGE)))
        ts = time.perf_counter()
        pipe.append(
            GLM53DecodeStage(
                TPContext(stages[s]),
                cfg,
                layer_ids,
                lambda i: LayerSource(i, SNAPSHOT, headers),
                model_src,
                PP_CACHE,
                max_seq=MAX_SEQ,
                first=s == 0,
                last=s == n_stages - 1,
            )
        )
        used = ttnn.get_memory_view(stages[s], ttnn.BufferType.DRAM).total_bytes_allocated_per_bank * 12 / 1e9
        logger.info(
            f"stage {s}: layers {layer_ids} built in {time.perf_counter() - ts:.0f} s, DRAM {used:.2f} GB / chip"
        )
    logger.info(f"model built in {time.perf_counter() - t0:.0f} s")

    t0 = time.perf_counter()
    dec = GLM53TracedDecoder(pipe, MAX_SEQ)
    logger.info(f"warm-up + trace capture: {time.perf_counter() - t0:.1f} s")
    try:
        t0 = time.perf_counter()
        first = dec.prefill(ids)
        dt = time.perf_counter() - t0
        logger.info(f"prompt: {len(ids)} tokens replayed in {dt:.2f} s ({len(ids) / dt:.1f} tok/s, host-fed)")

        results = {}
        for ahead in (AHEAD, 1):
            t0 = time.perf_counter()
            gen = dec.generate(MAX_NEW, ahead=ahead)
            dt = time.perf_counter() - t0
            results[ahead] = (MAX_NEW / dt, dt / MAX_NEW * 1e3)
            logger.info(
                f"generate {MAX_NEW} tokens, {ahead} step(s) ahead: {MAX_NEW / dt:.2f} tok/s "
                f"({dt / MAX_NEW * 1e3:.2f} ms / token)"
            )
            assert len(gen) == MAX_NEW
            if ahead == AHEAD:
                logger.info(f"GENERATED ({N_LAYERS} of {cfg.num_hidden_layers} layers): {tok.decode([first] + gen)!r}")
        logger.info(
            f"SUMMARY: TP{TP}, {N_LAYERS} layers, {n_stages} stages x {PER_STAGE}: {results[AHEAD][0]:.2f} tok/s "
            f"({results[AHEAD][1]:.2f} ms/token) with {AHEAD} ahead vs {results[1][0]:.2f} tok/s one at a time"
        )
    finally:
        dec.release()
