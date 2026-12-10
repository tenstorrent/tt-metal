# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MTP speculative decode, eager, on one TP8 stage holding layers 0 .. 3, the final norm / LM head and the MTP head
(a truncated model: its tokens are not meaningful text, but greedy decoding of it is well defined).

Each verify step runs the model on ``[t, draft]`` at ``pos, pos + 1``, accepts the draft on device when the model's
token at ``pos + 1`` equals it, and commits one or two tokens. The prompt goes two tokens per step (the draft is the
next prompt token, forced). Greedy speculative decoding must give exactly the one-token greedy decode's tokens:
``test_speculative_matches_greedy`` runs both on the same stage (the one-token path first; each verify run then
rewrites every cache row it reads) and compares, with three draft sources:

* ``mtp`` -- the MTP head's (on this truncated model it is rarely right, so mostly the reject path);
* ``oracle`` -- the host replaces each draft with greedy's next token: every draft accepted, two tokens a step;
* ``mixed`` -- the oracle's draft on every other step, a wrong one in between.

The two paths' logits agree to PCC ~0.9999, which flips an argmax only on a near tie (a truncated model has several:
three tokens within 0.07 of each other, in bf16); the comparison stops at greedy's first step whose top two logits are
within ``TIE`` of each other.

    pytest models/experimental/glm53/tests/decode/test_mtp_verify.py -s
"""

from __future__ import annotations

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, PP_CACHE, SNAPSHOT
from models.experimental.glm53.tt.common import RM, TPContext
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode.attention import DecodeStep, VerifyStep
from models.experimental.glm53.tt.decode.model import (
    PACKET,
    V_ACC,
    V_Y0,
    V_Y1,
    GLM53DecodeStage,
    _l1_zeros,
    packet,
    verify_packet,
)

pytestmark = CHECKPOINT_SKIP

LAYERS = [0, 1, 2, 3]
MAX_SEQ = 2048
GEN = 24
TIE = 0.1  # a greedy step whose top two logits are closer than this may flip under the verify path's rounding
PROMPT = "Write a short poem about the sea, then explain its meter."


def _stage(ctx, cfg):
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.weights import LayerSource, ModelSource

    headers = shard_headers(SNAPSHOT)
    return GLM53DecodeStage(
        ctx,
        cfg,
        LAYERS,
        lambda i: LayerSource(i, SNAPSHOT, headers),
        ModelSource(SNAPSHOT),
        PP_CACHE,
        max_seq=MAX_SEQ,
        first=True,
        last=True,
        mtp_src=LayerSource(cfg.mtp_layer_idx, SNAPSHOT, headers),
        verify=True,
    )


def _greedy(stage, ctx, cfg, ids: list[int], n: int) -> list[int]:
    """The one-token decode: one step per prompt token, then ``n`` generated tokens. Also records each generated
    token's top-two logit gap in ``_greedy.gaps``."""
    import models.experimental.glm53.tt.decode.model as model

    gaps: list[float] = []
    argmax = model.vocab_sharded_argmax

    def recording(ctx_, lg, offset, _u=None):
        top = torch.topk(ctx_.download_sharded(lg, dim=-1).float().reshape(-1), 2).values
        gaps.append(float(top[0] - top[1]))
        return argmax(ctx_, lg, offset, _u)

    model.vocab_sharded_argmax = recording
    try:
        out = _greedy_run(stage, ctx, cfg, ids, n)
    finally:
        model.vocab_sharded_argmax = argmax
    _greedy.gaps = gaps[0::2][len(ids) - 1 :]  # the main head's (the MTP head's calls interleave)
    return out


def _greedy_run(stage, ctx, cfg, ids: list[int], n: int) -> list[int]:
    zeros = _l1_zeros(ctx, (1, 1, 1, PACKET - 3), ttnn.int32)
    up = lambda p: ctx.upload(p, ttnn.int32, RM)
    out: list[int] = []
    p = packet(ids[0], 0, ids[1])
    for pos in range(len(ids) + n - 1):
        pkt = up(p)
        step = DecodeStep.from_packet(cfg, pkt, stage.tables)
        x, pending = stage.run_layers(stage.embed_token(pkt), step)
        prompt = pos + 1 < len(ids)
        nxt = ctx.download(stage.next_packet(x, pending, pkt, zeros, step, mtp_from_packet=prompt)).reshape(-1)
        if prompt:
            p = packet(ids[pos + 1], pos + 1, ids[pos + 2] if pos + 2 < len(ids) else 0)
        else:
            out.append(int(nxt[0]))
            p = nxt.reshape(1, 1, 1, PACKET)
    return out


def _speculative(stage, ctx, cfg, ids: list[int], n: int, drafts=None) -> tuple[list[int], int, int]:
    """The verify step: the prompt two tokens a step (forced drafts), then drafts from the MTP head -- or, with
    ``drafts(step, pos)``, the token it returns for ``pos`` (the host overrides the packet's draft). Returns the first
    ``n`` generated tokens, the generation steps run and the drafts accepted."""
    zeros = _l1_zeros(ctx, (1, 1, 1, PACKET - 6), ttnn.int32)
    up = lambda p: ctx.upload(p, ttnn.int32, RM)
    big = len(ids)

    def run(p: torch.Tensor) -> torch.Tensor:
        pkt = up(p)
        step = VerifyStep.from_packet(cfg, pkt, stage.tables)
        x, pending = stage.run_layers_verify(stage.embed_tokens_verify(pkt), step)
        return ctx.download(stage.next_packet_verify(x, pending, pkt, zeros, step)).reshape(-1)

    tokens: dict[int, int] = {}  # generated: position -> token
    pos = 0
    out = None
    while pos + 1 < big:  # prompt pairs (pos, pos + 1), the second forced
        out = run(verify_packet(ids[pos], pos, ids[pos + 1], force=True, e=ids[pos + 2] if pos + 2 < big else None))
        if pos + 2 >= big:  # y1 is the token at pos + 2 = len(ids): the first generated one
            tokens[pos + 2] = int(out[V_Y1])
        pos += 2
    if pos == big - 1:  # an odd prompt: its last token alone (any draft: verification is exact)
        out = run(verify_packet(ids[pos], pos, 0))
        tokens[pos + 1] = int(out[V_Y0])
        if int(out[V_ACC]):
            tokens[pos + 2] = int(out[V_Y1])
    steps = accepted = 0
    _speculative.log = []  # (the draft's position, accepted) per generation step
    nxt = out[:PACKET].clone()
    while len(tokens) < n:
        p = nxt.reshape(1, 1, 1, PACKET).clone()
        p[..., 6:] = 0  # slots 0 .. 5 are the next in-packet
        q = int(p[0, 0, 0, 1])
        if drafts is not None:
            p[0, 0, 0, 2] = drafts(steps, q + 1)
        out = run(p)
        _speculative.log.append((q + 1, bool(int(out[V_ACC]))))
        steps += 1
        tokens[q + 1] = int(out[V_Y0])
        if int(out[V_ACC]):
            tokens[q + 2] = int(out[V_Y1])
            accepted += 1
        nxt = out
    gen = [tokens[big + i] for i in range(n)]
    return gen, steps, accepted


@pytest.fixture(scope="module")
def setup(column):
    from models.experimental.glm53.tt.tokenizer_chat import load_tokenizer

    ctx = TPContext(column)
    cfg = Glm53Config.from_json(SNAPSHOT)
    ids = load_tokenizer(SNAPSHOT).encode_chat([{"role": "user", "content": PROMPT}])
    stage = _stage(ctx, cfg)
    want = _greedy(stage, ctx, cfg, ids, GEN)
    ok = next((i for i, g in enumerate(_greedy.gaps) if g < TIE), GEN)  # tokens compared: before the first near tie
    logger.info(f"prompt {len(ids)} tokens; greedy {want}; top-2 gaps {[round(g, 3) for g in _greedy.gaps]}")
    return dict(ctx=ctx, cfg=cfg, ids=ids, stage=stage, want=want, ok=ok)


@pytest.mark.parametrize("source", ["mtp", "oracle", "mixed"])
def test_speculative_matches_greedy(setup, source) -> None:
    ctx, cfg, ids, stage, want, ok = (setup[k] for k in ("ctx", "cfg", "ids", "stage", "want", "ok"))
    assert ok >= 8, f"greedy has a near tie at generated token {ok}: too few tokens to compare"
    big = len(ids)
    truth = lambda pos: want[pos - big] if 0 <= pos - big < len(want) else 0
    drafts = {
        "mtp": None,
        "oracle": lambda step, pos: truth(pos),
        "mixed": lambda step, pos: truth(pos) if step % 2 == 0 else truth(pos) + 1,
    }[source]
    got, steps, accepted = _speculative(stage, ctx, cfg, ids, GEN, drafts)
    logger.info(
        f"{source}: {got}: {steps} steps, {accepted} drafts accepted ({accepted / max(steps, 1):.0%}); compared {ok}"
    )
    same = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), len(want))
    assert same >= ok, f"{source}: diverges from greedy at generated token {same} (no near tie before {ok})"
    # before the runs part (a near tie), a draft is accepted exactly when it is greedy's token
    log = [(i, pos, a) for i, (pos, a) in enumerate(_speculative.log) if pos < big + same]
    if drafts is not None:
        wrong = [(i, pos, a) for i, pos, a in log if a != (drafts(i, pos) == truth(pos))]
        assert not wrong, f"{source}: steps whose accept flag disagrees with the draft (step, pos, accepted): {wrong}"
        assert sum(a for _, _, a in log) >= 3, f"{source}: too few accepted steps to exercise the accept path: {log}"
