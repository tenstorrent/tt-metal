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

``demo/run_multihost_decode.sh``'s default is 8 TP8 stages over the two Galaxies, the last one the MTP head's alone
(``GLM53_MTP_STAGE=1``, ``GLM53_MODEL_STAGES=7``): the 78 layers balanced over stages 0-6, and the pipeline wrapped
around rank 0 (stage ranks ``0,1,1,1,1,0,0,0``), so stage 0, the model's last stage (LM head) and the MTP stage share
the first host -- the token loop never crosses hosts; the hidden stream crosses twice (stage 0 -> 1, 4 -> 5).
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pytest

import ttnn
from loguru import logger

from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, PP_CACHE, SNAPSHOT
from models.experimental.glm53.tt.common import TPContext
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode.model import GLM53DecodeStage, GLM53MTPStage, GLM53TracedDecoder

pytestmark = CHECKPOINT_SKIP

TP = int(os.environ.get("GLM53_TP", 4))
assert TP in (4, 8), "GLM53_TP: 4 (1 x 4 row stages) or 8 (8 x 1 column stages)"
N_LAYERS = int(os.environ.get("GLM53_DECODE_LAYERS", 12))
PER_STAGE = int(os.environ.get("GLM53_LAYERS_PER_STAGE", 6 if TP == 4 else 12))
MAX_NEW = int(os.environ.get("GLM53_MAX_NEW_TOKENS", 128))
MAX_SEQ = int(os.environ.get("GLM53_MAX_SEQ", 4096))
AHEAD = int(os.environ.get("GLM53_AHEAD", 30))  # at most model.MAX_AHEAD
STAGES_PER_RANK = os.environ.get("GLM53_STAGES_PER_RANK")
STAGE_STARTS = os.environ.get("GLM53_STAGE_STARTS")
# GLM53_MTP: "1" -- speculative decode with the MTP head (layer 78) on the last stage: every step verifies the
# previous step's draft, committing one or two tokens (two-token steps throughout, the prompt two tokens a step);
# "score" -- the one-token step with the MTP head drafting alongside, its drafts only scored.
MTP_MODE = os.environ.get("GLM53_MTP", "0")
assert MTP_MODE in ("0", "1", "score"), MTP_MODE
MTP, VERIFY = MTP_MODE != "0", MTP_MODE == "1"
# GLM53_MTP_STAGE=1: the MTP head on a stage of its own after the model's last stage (with GLM53_MTP), instead of on
# the model's last stage. GLM53_MODEL_STAGES: the model's layers over this many stages, balanced (in place of
# GLM53_LAYERS_PER_STAGE); the MTP stage comes on top. GLM53_STAGE_RANKS: every stage's rank (see assign_stages).
MTP_STAGE = os.environ.get("GLM53_MTP_STAGE", "0") == "1"
# GLM53_BLOCK: the block verify step with that many tokens a step (2 .. 8; 8 for DFlash 2's bonus + 7 drafts) instead
# of the MTP's; the prompt goes in that many tokens a step. Without a drafter its drafts are 0 (verified as any draft).
BLOCK = int(os.environ.get("GLM53_BLOCK", "0"))
assert not BLOCK or not MTP, "GLM53_BLOCK replaces the MTP head (GLM53_MTP=0)"
# GLM53_DRAFTER=dflash2: the block step's drafts from DFlash 2 (incoai/GLM-5.3-DFlash2) on a stage of its own after
# the model's (as the MTP stage; GLM53_BLOCK=8). Every model stage adds its target layers' taps to the drafter's input.
DRAFTER = os.environ.get("GLM53_DRAFTER", "")
# With GLM53_DRAFTER_STAGE=0 (the default beside a MoE server, which leaves no column for it) the drafter runs on the
# model's last stage instead. GLM53_BLOCK under 8: a step verifies only the first GLM53_BLOCK - 1 of its 7 drafts.
assert DRAFTER in ("", "dflash2") and (not DRAFTER or BLOCK), "GLM53_DRAFTER=dflash2 needs GLM53_BLOCK (2 .. 8)"
DRAFTER_STAGE = bool(DRAFTER) and (
    os.environ.get("GLM53_DRAFTER_STAGE", "0" if os.environ.get("GLM53_PMOE_LAYERS") else "1") == "1"
)
assert not MTP_STAGE or MTP, "GLM53_MTP_STAGE=1 needs the MTP head (GLM53_MTP=1 or score)"
MODEL_STAGES = int(os.environ.get("GLM53_MODEL_STAGES", 0))
STAGE_RANKS = os.environ.get("GLM53_STAGE_RANKS")
# GLM53_PMOE_LAYERS (e.g. "3-35", with GLM53_TP=8): those MoE layers on the persistent TP16 MoE server
# (tt/decode/persistent_moe.MoEService) on the 8x2 block of mesh columns 1-2 of each rank of GLM53_PMOE_RANKS
# (default "0"; e.g. "0,1"), whose stages are then the TP8 attention columns 0 and 3 beside it (two stage slots, not
# four). A server rank's MoE layers not in GLM53_PMOE_LAYERS stay in their stage. The served layers' routed experts
# come from the server cache (tools/fill_pmoe_cache.py). Plain one-row decode, or verify steps, whose rows are then the
# server's request blocks: the MTP's two (GLM53_MTP=1) or GLM53_BLOCK=2, 4 or 8. Include layer 78 to serve the MTP
# head's MoE too. With the server the MTP head goes on the model's last stage (GLM53_MTP_STAGE=0), which needs no column
# of its own: one sequence passes the stages one after another, so a stage of its own would not make it faster.
PMOE_LAYERS = os.environ.get("GLM53_PMOE_LAYERS", "")
PMOE_RANKS = [int(r) for r in os.environ.get("GLM53_PMOE_RANKS", "0").split(",")]
PROMPT = "Write a short paragraph explaining why the sky is blue, for a curious ten year old."


@pytest.mark.timeout(int(os.environ.get("GLM53_DEMO_TIMEOUT", 3 * 3600)))  # first runs convert weights for minutes
def test_full_model_decode_demo(request) -> None:
    from models.experimental.glm53.tt.tokenizer_chat import load_tokenizer

    stages = request.getfixturevalue("stages" if TP == 4 else "column_stages")
    moe_service = None
    if PMOE_LAYERS and _rank() in PMOE_RANKS:
        moe_service, stages = make_moe_service(request.getfixturevalue("galaxy"), stages)
    tok = load_tokenizer(SNAPSHOT)
    ids = tok.encode_chat([{"role": "user", "content": PROMPT}])
    built = build_decoder(stages, MAX_SEQ, moe_service)
    dec, cfg, split, n_stages, stage_ranks, is_last = (
        built.dec,
        built.cfg,
        built.split,
        built.n_stages,
        built.stage_ranks,
        built.is_last,
    )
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
            if (VERIFY or BLOCK) and getattr(dec, "seconds_to_n", None):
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
        if is_last and BLOCK:
            steps, acc = dec.verify_steps, dec.verify_accepted
            logger.info(
                f"block verify ({BLOCK} tokens a step): {acc} drafts accepted over {steps} steps, "
                f"{(steps + acc) / max(steps, 1):.2f} tokens / step"
            )
            h = dec.accept_hist[:BLOCK]
            logger.info(f"block steps by drafts accepted (0..{BLOCK - 1}): {h}")
            for k in range(1, BLOCK):  # had the step verified only the first k drafts
                tps = sum(c * (min(n, k) + 1) for n, c in enumerate(h)) / max(sum(h), 1)
                logger.info(f"  verifying {k} draft(s) (T={k + 1}) would commit {tps:.2f} tokens / step")
        elif is_last and VERIFY:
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
            mtp = f", block verify T={BLOCK}{' + ' + DRAFTER if DRAFTER else ''}" if BLOCK else mtp
            hosts = f", {len(set(stage_ranks))} ranks (stage ranks {stage_ranks})" if len(set(stage_ranks)) > 1 else ""
            logger.info(
                f"SUMMARY: TP{TP}, {N_LAYERS} layers, {n_stages} stages ({'/'.join(str(len(l)) for l in split)} layers"
                f"{' + MTP' if MTP_STAGE else ''}{' + ' + DRAFTER if DRAFTER_STAGE else ''}){hosts}{mtp}: {results[AHEAD][0]:.2f} "
                f"tok/s ({results[AHEAD][1]:.2f} ms/token) with {AHEAD} ahead vs {results[1][0]:.2f} tok/s one at a time"
            )
    finally:
        dec.release()
        if moe_service is not None:
            moe_service.stop()
        if len(set(stage_ranks)) > 1:
            ttnn.distributed_context_barrier()  # no rank closes its mesh while a peer's last socket send is in flight


@pytest.mark.timeout(int(os.environ.get("GLM53_DEMO_TIMEOUT", 3 * 3600)))
def test_step_api(request) -> None:
    """The server's host-closed loop (``submit`` / ``poll``) on the same pipeline, one rank: greedy, it gives the tokens
    ``generate`` gives, in the first cache slot and in the last, with another conversation run in between; sampled, a
    seed fixes the reply, whichever slot it runs in. Logs the rate of each."""
    from models.experimental.glm53.tt.sampling import SamplingParams
    from models.experimental.glm53.tt.tokenizer_chat import load_tokenizer

    if DRAFTER:
        pytest.skip("the DFlash 2 drafter's cache holds one conversation")
    stages = request.getfixturevalue("stages" if TP == 4 else "column_stages")
    moe_service = None
    if PMOE_LAYERS and _rank() in PMOE_RANKS:
        moe_service, stages = make_moe_service(request.getfixturevalue("galaxy"), stages)
    tok = load_tokenizer(SNAPSHOT)
    ids = tok.encode_chat([{"role": "user", "content": PROMPT}])
    other = tok.encode_chat([{"role": "user", "content": "Name three rivers in France, and a town on each."}])
    slots = 3
    built = build_decoder(stages, MAX_SEQ, moe_service, slots=slots, sampling=True)
    dec = built.dec
    try:
        if len(set(built.stage_ranks)) > 1:
            pytest.skip("one rank: the others would have to post as many steps")

        def reply(prompt, slot, sampling=None) -> list[int]:
            for at in range(0, len(prompt), dec.per_step):
                chunk = prompt[at : at + dec.per_step]
                end = at + len(chunk)
                last = end == len(prompt)
                following = None if last else prompt[end]
                draw = sampling if last else None
                dec.submit(chunk, at, forced=len(chunk) - 1, following=following, slot=slot, sampling=draw)
                got = dec.poll()
            out, pos = list(got.tokens), len(prompt) + len(got.tokens) - 1
            t0, n0 = time.perf_counter(), len(out)
            while len(out) < MAX_NEW + 1:
                dec.submit([out[-1], *got.drafts], pos, slot=slot, sampling=sampling)
                got = dec.poll()
                out += got.tokens
                pos += len(got.tokens)
            rate = (len(out) - n0) / (time.perf_counter() - t0)
            logger.info(f"slot {slot}, {'sampled' if sampling else 'greedy'}, host loop: {rate:.2f} tok/s")
            return out[: MAX_NEW + 1]

        first = dec.prefill(ids)
        t0 = time.perf_counter()
        want = [first] + dec.generate(MAX_NEW, ahead=AHEAD)
        logger.info(f"device loop, {AHEAD} steps ahead: {MAX_NEW / (time.perf_counter() - t0):.2f} tok/s")
        dec.drain()
        assert reply(ids, 0) == want
        elsewhere = reply(other, 1)
        assert reply(ids, slots - 1) == want
        assert reply(other, 1) == elsewhere

        warm = lambda seed: SamplingParams(temperature=1.0, top_p=0.95, seed=seed)
        drawn = reply(ids, 0, warm(1))
        logger.info(f"SAMPLED: {tok.decode(drawn)!r}")
        assert reply(ids, 2, warm(1)) == drawn
        assert reply(ids, 0, warm(2)) != drawn
        assert reply(ids, 0) == want
    finally:
        dec.release()
        if moe_service is not None:
            moe_service.stop()
        if len(set(built.stage_ranks)) > 1:
            ttnn.distributed_context_barrier()


def _rank() -> int:
    return int(ttnn.distributed_context_get_rank()) if ttnn.distributed_context_is_initialized() else 0


def _layer_set(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def make_moe_service(galaxy, column_stages):
    """The MoE server of ``GLM53_PMOE_LAYERS`` on columns 1-2 of ``galaxy``; returns it and this rank's stage slots
    (the attention columns 0 and 3, its requesters)."""
    from models.experimental.glm53.tt.decode import persistent_moe as pm

    assert TP == 8, "the MoE server runs with TP8 stages"
    moe_mesh = galaxy.create_submesh(ttnn.MeshShape(*pm.COLS_MOE_SHAPE), ttnn.MeshCoordinate(*pm.COLS_MOE_OFFSET))
    slots = [column_stages[c] for c in pm.COLS_REQUESTER_COLUMNS]
    return pm.MoEService(moe_mesh, slots, _layer_set(PMOE_LAYERS), rows=BLOCK or (2 if VERIFY else 1)), slots


def build_decoder(
    stages, max_seq: int = MAX_SEQ, moe_service=None, slots: int = 1, sampling: bool = False
) -> SimpleNamespace:
    """Builds this rank's pipeline stages on ``stages`` (its mesh's TP stage submeshes) and the traced decoder over
    them, as the ``GLM53_*`` settings above say (the demo's model; ``demo/server.py`` serves the same one, with
    ``slots`` conversations of ``max_seq`` rows in its caches and ``sampling`` on the stage with the LM head). Returns
    ``dec`` (:class:`GLM53TracedDecoder`), ``cfg``, ``split`` (the model stages' layers), ``n_stages``,
    ``stage_ranks`` and ``is_last`` (whether this rank drives the last stage)."""
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.weights import LayerSource, ModelSource

    cfg = Glm53Config.from_json(SNAPSHOT)
    split = stage_layers(cfg, N_LAYERS, PER_STAGE, VERIFY or bool(BLOCK))
    n_model = len(split)  # the model's stages; the MTP stage, if any, after them
    n_stages = n_model + MTP_STAGE + DRAFTER_STAGE
    stage_ranks, rank = assign_stages(n_stages, len(stages))
    mine = [s for s, r in enumerate(stage_ranks) if r == rank]
    is_last = n_stages - 1 in mine
    headers = shard_headers(SNAPSHOT)
    model_src = ModelSource(SNAPSHOT)

    t0 = time.perf_counter()
    pipe = []
    mtp_src = lambda: LayerSource(cfg.mtp_layer_idx, SNAPSHOT, headers)
    if DRAFTER:
        from models.experimental.glm53.tt.decode.dflash2 import DFlash2Drafter, DFlash2Taps
        from models.experimental.glm53.tt.decode.model import GLM53DFlashStage

        dcfg, dw = DFlash2Drafter.load_weights()
    for k, s in enumerate(mine):
        ts = time.perf_counter()
        if s == n_model and DRAFTER_STAGE:  # the drafter stage
            layer_ids = []
            pipe.append(GLM53DFlashStage(TPContext(stages[k]), cfg, model_src, PP_CACHE, max_seq=max_seq, block=BLOCK))
        elif s == n_model:  # the MTP stage
            layer_ids = [cfg.mtp_layer_idx]
            pipe.append(
                GLM53MTPStage(
                    TPContext(stages[k]),
                    cfg,
                    mtp_src(),
                    model_src,
                    PP_CACHE,
                    max_seq=max_seq,
                    verify=VERIFY,
                    moe_service=moe_service,
                    slots=slots,
                )
            )
        else:
            layer_ids = split[s]
            last = s == n_model - 1
            pipe.append(
                GLM53DecodeStage(
                    TPContext(stages[k]),
                    cfg,
                    layer_ids,
                    lambda i: LayerSource(i, SNAPSHOT, headers),
                    model_src,
                    PP_CACHE,
                    max_seq=max_seq,
                    first=s == 0,
                    last=last,
                    mtp_src=mtp_src() if MTP and last and not MTP_STAGE else None,
                    verify=VERIFY,
                    mtp_next=last and MTP_STAGE,
                    block=BLOCK,
                    taps=DFlash2Taps(TPContext(stages[k]), dcfg, dw, layer_ids, PP_CACHE) if DRAFTER else None,
                    drafter=last and bool(DRAFTER) and not DRAFTER_STAGE,
                    drafter_next=last and DRAFTER_STAGE,
                    moe_service=moe_service,
                    slots=slots,
                    sampling=sampling,
                )
            )
        used = ttnn.get_memory_view(stages[k], ttnn.BufferType.DRAM).total_bytes_allocated_per_bank * 12 / 1e9
        logger.info(
            f"rank {rank} stage {s}: layers {layer_ids} built in {time.perf_counter() - ts:.0f} s, DRAM {used:.2f} GB / chip"
        )
    logger.info(f"model built in {time.perf_counter() - t0:.0f} s")
    if moe_service is not None:  # launched after the stages are built, before their warm-up requests it
        layers = [i for s in mine if s < n_model for i in split[s]]
        if MTP and is_last:
            layers.append(cfg.mtp_layer_idx)
        served = [i for i in layers if cfg.is_moe(i) and moe_service.serves(i)]
        moe_service.layer_ids = served
        moe_service.launch(cfg, lambda i: LayerSource(i, SNAPSHOT, headers), PP_CACHE)

    t0 = time.perf_counter()
    ranks = stage_ranks if len(set(stage_ranks)) > 1 else None
    dec = GLM53TracedDecoder(pipe, max_seq, ranks, slots=slots, sampling=sampling)
    logger.info(f"warm-up + trace capture: {time.perf_counter() - t0:.1f} s")
    return SimpleNamespace(dec=dec, cfg=cfg, split=split, n_stages=n_stages, stage_ranks=stage_ranks, is_last=is_last)


def stage_layers(cfg, n_layers: int, per_stage: int, full_starts: bool) -> list[list[int]]:
    """The layers of each model stage: ``per_stage`` a stage, or ``GLM53_MODEL_STAGES`` stages balanced
    (:func:`balanced_starts`); with ``full_starts`` (the verify step) no stage starts on a ``shared`` layer, so none
    needs an indexer mirror. An MTP stage (``GLM53_MTP_STAGE``) comes on top of these."""
    starts = list(range(0, n_layers, per_stage))
    if MODEL_STAGES and not STAGE_STARTS:
        starts = balanced_starts(cfg, n_layers, MODEL_STAGES, full_starts)
    if STAGE_STARTS:  # GLM53_STAGE_STARTS: the first layer of each stage, e.g. "0,14,30,46"
        starts = [int(b) for b in STAGE_STARTS.split(",")]
        assert starts[0] == 0 and starts == sorted(starts) and starts[-1] < n_layers, STAGE_STARTS
        assert not full_starts or all(cfg.owns_indexer(b) for b in starts), f"{STAGE_STARTS}: a shared-layer start"
    elif full_starts and not MODEL_STAGES:
        moved = []
        for b in starts:
            while b < n_layers and not cfg.owns_indexer(b):
                b += 1
            if b < n_layers and (not moved or b > moved[-1]):
                moved.append(b)
        starts = moved
    return [list(range(a, b)) for a, b in zip(starts, starts[1:] + [n_layers])]


def balanced_starts(cfg, n_layers: int, k: int, full_starts: bool) -> list[int]:
    """The first layer of each of ``k`` stages over ``n_layers``, keeping the largest stage as small as it can be (then
    the stages as even as they can be); with ``full_starts`` only layers with their own indexer start a stage. E.g.
    78 layers over 7 stages, verify: starts 0, 10, 18, 30, 42, 54, 66 -- 10, 8, 12, 12, 12, 12, 12 layers."""
    ok = [b for b in range(1, n_layers) if not full_starts or cfg.owns_indexer(b)]
    assert len(ok) >= k - 1, f"{n_layers} layers have {len(ok) + 1} possible stage starts, fewer than {k} stages"
    # best[j][b]: (max stage, sum of squares) of j stages over layers [0, b), b a start or n_layers; dynamic program
    ends = ok + [n_layers]
    inf = (n_layers + 1, n_layers**2 + 1)
    best = [{0: (0, 0)}] + [{} for _ in range(k)]
    back = [{} for _ in range(k + 1)]
    for j in range(1, k + 1):
        for b in ends:
            for a, (m, s) in best[j - 1].items():
                if a < b:
                    cand = (max(m, b - a), s + (b - a) ** 2)
                    if cand < best[j].get(b, inf):
                        best[j][b], back[j][b] = cand, a
    assert n_layers in best[k], f"no split of {n_layers} layers into {k} stages"
    starts, b = [], n_layers
    for j in range(k, 0, -1):
        b = back[j][b]
        starts.append(b)
    return starts[::-1]


def assign_stages(n_stages: int, slots: int) -> tuple[list[int], int]:
    """``(rank of every pipeline stage, this rank)``: each rank of the job takes ``slots`` stages (its mesh's row or
    column submeshes), in pipeline order, or ``GLM53_STAGES_PER_RANK`` of them. ``GLM53_STAGE_RANKS`` names every
    stage's rank instead (e.g. ``0,1,1,1,1,0,0,0``: a rank's stages need not be consecutive). With an MTP stage on
    several ranks the default wraps the pipeline around rank 0: rank 0 takes stage 0 and the last stages (the model's
    last stage and the MTP stage), the other ranks the middle in order -- so the prompt packets, the tokens read back
    and the token loop (last stage -> stage 0) all stay on rank 0's host."""
    world = int(ttnn.distributed_context_get_size()) if ttnn.distributed_context_is_initialized() else 1
    rank = int(ttnn.distributed_context_get_rank()) if world > 1 else 0
    if STAGE_RANKS:
        ranks = [int(r) for r in STAGE_RANKS.split(",")]
        assert len(ranks) == n_stages, f"GLM53_STAGE_RANKS={STAGE_RANKS}: one rank per stage ({n_stages})"
        assert set(ranks) == set(range(world)), f"GLM53_STAGE_RANKS={STAGE_RANKS}: every rank of {world} needs a stage"
        assert ranks.count(rank) <= slots, f"GLM53_STAGE_RANKS={STAGE_RANKS}: rank {rank} has {slots} slots"
        return ranks, rank
    if MTP_STAGE and world > 1 and not STAGES_PER_RANK:
        home = min(slots, n_stages - (world - 1))  # rank 0: stage 0 and the last home - 1 stages
        middle = list(range(1, n_stages - (home - 1)))
        ranks = [0] * n_stages
        for j, s in enumerate(middle):
            ranks[s] = 1 + j // slots
        assert max(ranks) < world and set(ranks) == set(range(world)), (
            f"{n_stages} stages do not wrap around rank 0 on {world} ranks of {slots} slots: {ranks}; "
            "set GLM53_STAGE_RANKS"
        )
        return ranks, rank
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
