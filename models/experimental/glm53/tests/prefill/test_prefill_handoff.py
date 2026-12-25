# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The hand-off from prefill to decode, on one Galaxy: a decoder of the first ``GLM53_DECODE_LAYERS`` layers continues
a prompt from the caches a prefill run saved, against the same decoder replaying the prompt token by token.

    D=~/.cache/glm53_prefill_ref/handoff
    GLM53_PREFILL_LAYERS=12 GLM53_PREFILL_DUMP=$D pytest models/experimental/glm53/tests/prefill/test_prefill_layers.py
    GLM53_DECODE_LAYERS=12 GLM53_PREFILL_DUMP=$D pytest -s models/experimental/glm53/tests/prefill/test_prefill_handoff.py

The files may also come from ``tools/make_prefill_reference.py`` (the host's caches). The settings of
``tests/decode/test_full_model_decode_demo.py`` apply; one-token steps only.
"""

import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

from models.common.utility_functions import comp_pcc
from models.experimental.glm53.tests.decode import test_full_model_decode_demo as demo
from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP
from models.experimental.glm53.tt.prefill_handoff import commit_prefill, layer_file

REF = Path(os.environ.get("GLM53_PREFILL_REF", Path.home() / ".cache/glm53_prefill_ref/t5120"))
ROWS = Path(os.environ.get("GLM53_PREFILL_DUMP", REF))
NEW = 64
MAX_SEQ = 8192

pytestmark = [
    CHECKPOINT_SKIP,
    pytest.mark.skipif(not layer_file(ROWS, demo.N_LAYERS - 1).exists(), reason="no saved prefill caches"),
]


def load(layer: int) -> dict:
    return torch.load(layer_file(ROWS, layer), mmap=True)


@pytest.mark.timeout(0)
def test_prefill_handoff(request) -> None:
    assert not demo.VERIFY and not demo.BLOCK, "one-token steps"
    ids = torch.load(REF / "tokens.pt").flatten().tolist()
    n = len(ids) - 1
    stages = request.getfixturevalue("stages" if demo.TP == 4 else "column_stages")
    dec = demo.build_decoder(stages, MAX_SEQ).dec
    try:
        t0 = time.perf_counter()
        replayed = [dec.prefill(ids)]
        logger.info(f"replayed {len(ids)} tokens in {time.perf_counter() - t0:.1f} s")
        replayed += dec.generate(NEW - 1)
        dec.drain()  # the last stage is parked on the token loop until its packet is taken
        pccs = []
        for trace in dec.stages.values():
            stage = trace.stage
            for i, layer in zip(stage.layer_ids, stage.layers):
                want = load(i)
                got = stage.ctx.download(layer.attn.kv_cache)[0, 0, :n].float()
                row = [comp_pcc(got, want["kv"][:n].float())[1]]
                if stage.cfg.owns_indexer(i):
                    keys = stage.ctx.download(layer.attn.idx_state.key_cache).float()
                    row.append(comp_pcc(keys.reshape(-1, keys.shape[-1])[:n], want["index_keys"][:n].float())[1])
                logger.info(
                    f"layer {i}: replay against saved, kv {row[0]:.5f}" + "".join(f", keys {p:.5f}" for p in row[1:])
                )
                pccs += row

        t0 = time.perf_counter()
        commit_prefill(dec, load, n)
        t1 = time.perf_counter()
        handed = [dec.prefill(ids[n:])]
        logger.info(f"committed {n} rows in {t1 - t0:.2f} s, last token {(time.perf_counter() - t1) * 1000:.0f} ms")
        handed += dec.generate(NEW - 1)
    finally:
        dec.release()
    same = next((i for i, (a, b) in enumerate(zip(replayed, handed)) if a != b), NEW)
    logger.info(f"replayed:   {replayed}")
    logger.info(f"handed off: {handed}")
    logger.info(f"the first {same} of {NEW} greedy tokens agree")
    # Rounding flips near-ties, all the more in a truncated model, so only the first token has to agree.
    assert min(pccs) > 0.9 and same > 0
