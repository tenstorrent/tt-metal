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

Multi-host: run under ``tt-run`` (``demo/run_multihost_decode.sh`` launches it on two Galaxies), one rank a host. Each
rank opens its own mesh and fills its stage slots (``GLM53_TP=8``: its mesh's columns) in pipeline order: rank 0 takes
the first stages, the next rank the stages after, and so on (``GLM53_STAGES_PER_RANK``, e.g. ``4,1``, sets the counts).
So the full 78 layers at 16 a stage are rank 0's four columns (layers 0-63) and one column of rank 1 (64-77, with the
LM head). Only the rank driving the last stage reads and logs tokens and timings.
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
STAGES_PER_RANK = os.environ.get("GLM53_STAGES_PER_RANK")
STAGE_STARTS = os.environ.get("GLM53_STAGE_STARTS")
# GLM53_MTP: "1" -- speculative decode with the MTP head (layer 78) on the last stage: every step verifies the
# previous step's draft, committing one or two tokens (two-token steps throughout, the prompt two tokens a step);
# "score" -- the one-token step with the MTP head drafting alongside, its drafts only scored.
MTP_MODE = os.environ.get("GLM53_MTP", "0")
assert MTP_MODE in ("0", "1", "score"), MTP_MODE
MTP, VERIFY = MTP_MODE != "0", MTP_MODE == "1"
PROMPT = "Write a short paragraph explaining why the sky is blue, for a curious ten year old."


@pytest.mark.timeout(int(os.environ.get("GLM53_DEMO_TIMEOUT", 3 * 3600)))  # first runs convert weights for minutes
def test_full_model_decode_demo(request) -> None:
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.tokenizer_chat import load_tokenizer
    from models.experimental.glm53.tt.weights import LayerSource, ModelSource

    stages = request.getfixturevalue("stages" if TP == 4 else "column_stages")
    cfg = Glm53Config.from_json(SNAPSHOT)
    split = stage_layers(cfg, N_LAYERS, PER_STAGE, VERIFY)
    n_stages = len(split)
    stage_ranks, rank = assign_stages(n_stages, len(stages))
    mine = [s for s, r in enumerate(stage_ranks) if r == rank]
    is_last = n_stages - 1 in mine
    headers = shard_headers(SNAPSHOT)
    model_src = ModelSource(SNAPSHOT)
    tok = load_tokenizer(SNAPSHOT)
    ids = tok.encode_chat([{"role": "user", "content": PROMPT}])

    t0 = time.perf_counter()
    pipe = []
    for k, s in enumerate(mine):
        layer_ids = split[s]
        ts = time.perf_counter()
        pipe.append(
            GLM53DecodeStage(
                TPContext(stages[k]),
                cfg,
                layer_ids,
                lambda i: LayerSource(i, SNAPSHOT, headers),
                model_src,
                PP_CACHE,
                max_seq=MAX_SEQ,
                first=s == 0,
                last=s == n_stages - 1,
                mtp_src=LayerSource(cfg.mtp_layer_idx, SNAPSHOT, headers) if MTP and s == n_stages - 1 else None,
                verify=VERIFY,
            )
        )
        used = ttnn.get_memory_view(stages[k], ttnn.BufferType.DRAM).total_bytes_allocated_per_bank * 12 / 1e9
        logger.info(
            f"rank {rank} stage {s}: layers {layer_ids} built in {time.perf_counter() - ts:.0f} s, DRAM {used:.2f} GB / chip"
        )
    logger.info(f"model built in {time.perf_counter() - t0:.0f} s")

    t0 = time.perf_counter()
    dec = GLM53TracedDecoder(pipe, MAX_SEQ, stage_ranks if len(set(stage_ranks)) > 1 else None)
    logger.info(f"warm-up + trace capture: {time.perf_counter() - t0:.1f} s")
    try:
        t0 = time.perf_counter()
        first = dec.prefill(ids)
        dt = time.perf_counter() - t0
        if is_last:
            logger.info(f"prompt: {len(ids)} tokens replayed in {dt:.2f} s ({len(ids) / dt:.1f} tok/s, host-fed)")

        results = {}
        for ahead in (AHEAD, 1):
            t0 = time.perf_counter()
            gen = dec.generate(MAX_NEW, ahead=ahead)
            dt = time.perf_counter() - t0
            if VERIFY and getattr(dec, "seconds_to_n", None):
                dt = dec.seconds_to_n  # several ranks post a fixed step count: the time to the MAX_NEW-th token
            if not is_last:  # this rank only posted its stages' steps
                continue
            results[ahead] = (MAX_NEW / dt, dt / MAX_NEW * 1e3)
            logger.info(
                f"generate {MAX_NEW} tokens, {ahead} step(s) ahead: {MAX_NEW / dt:.2f} tok/s "
                f"({dt / MAX_NEW * 1e3:.2f} ms / token)"
            )
            assert len(gen) == MAX_NEW
            if ahead == AHEAD:
                logger.info(f"GENERATED ({N_LAYERS} of {cfg.num_hidden_layers} layers): {tok.decode([first] + gen)!r}")
                logger.info(f"GENERATED IDS: {[first] + gen}")
        if is_last and VERIFY:
            steps, acc = dec.verify_steps, dec.verify_accepted
            logger.info(
                f"MTP speculative: {acc}/{steps} drafts accepted ({acc / max(steps, 1):.1%}), "
                f"{(steps + acc) / max(steps, 1):.2f} tokens / step"
            )
        elif is_last and MTP:
            n_ids = len(ids)
            pa, pn = dec.mtp_acceptance(0, n_ids)  # drafts from the true next prompt token (teacher forced)
            ga, gn = dec.mtp_acceptance(n_ids + 1)  # drafts during generation (from the model's own token)
            logger.info(
                f"MTP drafts: prompt {pa}/{pn} ({pa / max(pn, 1):.1%}) match the next token, "
                f"generation {ga}/{gn} ({ga / max(gn, 1):.1%})"
            )
        if is_last:
            mtp = ", MTP speculative" if VERIFY else (", MTP head on" if MTP else "")
            hosts = f", {len(set(stage_ranks))} ranks (stage ranks {stage_ranks})" if len(set(stage_ranks)) > 1 else ""
            logger.info(
                f"SUMMARY: TP{TP}, {N_LAYERS} layers, {n_stages} stages x {PER_STAGE}{hosts}{mtp}: {results[AHEAD][0]:.2f} "
                f"tok/s ({results[AHEAD][1]:.2f} ms/token) with {AHEAD} ahead vs {results[1][0]:.2f} tok/s one at a time"
            )
    finally:
        dec.release()
        if len(set(stage_ranks)) > 1:
            ttnn.distributed_context_barrier()  # no rank closes its mesh while a peer's last socket send is in flight


def stage_layers(cfg, n_layers: int, per_stage: int, full_starts: bool) -> list[list[int]]:
    """The layers of each stage: ``per_stage`` a stage; with ``full_starts`` (the verify step) each boundary moves up
    to the next layer with its own indexer, so no stage starts on a ``shared`` layer and none needs an indexer mirror.
    """
    starts = list(range(0, n_layers, per_stage))
    if STAGE_STARTS:  # GLM53_STAGE_STARTS: the first layer of each stage, e.g. "0,14,30,46"
        starts = [int(b) for b in STAGE_STARTS.split(",")]
        assert starts[0] == 0 and starts == sorted(starts) and starts[-1] < n_layers, STAGE_STARTS
        assert not full_starts or all(cfg.owns_indexer(b) for b in starts), f"{STAGE_STARTS}: a shared-layer start"
    elif full_starts:
        moved = []
        for b in starts:
            while b < n_layers and not cfg.owns_indexer(b):
                b += 1
            if b < n_layers and (not moved or b > moved[-1]):
                moved.append(b)
        starts = moved
    return [list(range(a, b)) for a, b in zip(starts, starts[1:] + [n_layers])]


def assign_stages(n_stages: int, slots: int) -> tuple[list[int], int]:
    """``(rank of every pipeline stage, this rank)``: each rank of the job takes ``slots`` stages (its mesh's row or
    column submeshes), in pipeline order, or ``GLM53_STAGES_PER_RANK`` of them."""
    world = int(ttnn.distributed_context_get_size()) if ttnn.distributed_context_is_initialized() else 1
    rank = int(ttnn.distributed_context_get_rank()) if world > 1 else 0
    if STAGES_PER_RANK:
        counts = [int(c) for c in STAGES_PER_RANK.split(",")]
        assert len(counts) == world, f"GLM53_STAGES_PER_RANK={STAGES_PER_RANK}: one count per rank ({world})"
    else:
        counts, left = [], n_stages
        for _ in range(world):
            counts.append(min(slots, left))
            left -= counts[-1]
    assert sum(counts) == n_stages, f"{n_stages} stages ({N_LAYERS} layers at {PER_STAGE}) on ranks taking {counts}"
    assert max(counts) <= slots, f"stages per rank {counts}: a rank has {slots} stage slots"
    assert all(counts), f"stages per rank {counts}: every rank of the job needs a stage"
    return [r for r, c in enumerate(counts) for _ in range(c)], rank
