# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Teacher-forced TT CoT decode against the official model's capture on one Blackhole P100."""

import pytest
import torch
from loguru import logger

from models.experimental.alpamayo2_edge.common.sampling import MAX_NEW_TOKENS
from models.experimental.alpamayo2_edge.tests._util import pcc
from models.experimental.alpamayo2_edge.validation.cases import PCC
from models.experimental.alpamayo2_edge.validation.forced_cot import driving_text_cot
from models.experimental.alpamayo2_edge.tt.generate import generate_cot
from models.experimental.alpamayo2_edge.tt.text import AlpamayoCache, TtLanguageModel
from models.tt_dit.utils import tensor
from models.tt_dit.utils.check import assert_quality


@pytest.mark.timeout(1500)
def test_decode_teacher_forced(device, cfg, sample_inputs, official):
    inputs = sample_inputs
    forced = driving_text_cot(cfg)[None]
    golden = {
        "vision": official["vision"],
        "tokens": official["tokens"][:1],
        "offsets": official["offsets"][:1],
        "logits": official["logits"][None],
        # [1, kv_heads, seq + steps, head_dim] per layer: the prompt and the forced CoT, anchor included.
        "k": official["k"],
        "v": official["v"],
    }
    seq = inputs.input_ids.shape[1]
    steps = forced.shape[1]
    assert torch.equal(golden["tokens"], forced)
    logger.info(f"S={seq}, {steps} forced CoT tokens, {cfg.text.layers} layers")

    model = TtLanguageModel.from_checkpoint(cfg, device=device)
    size = AlpamayoCache.size_for(seq, max_new_tokens=MAX_NEW_TOKENS, action_rows=cfg.action.n_waypoints)
    cache = AlpamayoCache(device=device, size=size, batch_size=1)

    cot = generate_cot(
        model,
        inputs,
        tensor.from_torch(golden["vision"], device=device),
        tokens=cfg.tokens,
        cache=cache,
        forced=forced,
        return_logits=True,
    )

    assert torch.equal(cot.tokens, forced)
    assert cot.logits.shape == golden["logits"].shape == (1, steps, cfg.text.vocab)
    pccs = torch.tensor([pcc(golden["logits"][:, t], cot.logits[:, t]) for t in range(steps)])
    argmax_equal = (golden["logits"].argmax(-1) == cot.logits.argmax(-1)).float().mean().item()
    logger.info(
        f"per-step logits PCC min {pccs.min() * 100:.4f} % (step {int(pccs.argmin())}), "
        f"mean {pccs.mean() * 100:.4f} %, step 0 {pccs[0] * 100:.4f} %, last {pccs[-1] * 100:.4f} %; "
        f"argmax agreement {argmax_equal * 100:.1f} %"
    )

    assert cot.offsets.tolist() == golden["offsets"].tolist() == [seq + steps]
    assert cot.cache is cache
    assert int(tensor.to_torch(cache.position)[0]) == seq + steps
    # The decode's K/V rows, each on its own: one wrong row barely moves the PCC over all of them, and the last one, the
    # anchor's, feeds the expert and no logits.
    kv = {}
    for layer in (0, cfg.text.layers - 1):
        for name, actual in zip("KV", cache.layer_kv(layer)):
            expected = golden[name.lower()][layer]
            assert expected.shape[2] == seq + steps
            kv[f"{name}{layer}"] = (expected[:, :, seq:], tensor.to_torch(actual)[:, :, seq : seq + steps])
    row_pccs = {
        key: torch.tensor([pcc(expected[:, :, row], actual[:, :, row]) for row in range(steps)])
        for key, (expected, actual) in kv.items()
    }
    logger.info(
        "decode K/V rows PCC min / anchor row: "
        + ", ".join(f"{key} {p.min() * 100:.4f} / {p[-1] * 100:.4f} %" for key, p in row_pccs.items())
    )
    # Written so that a NaN PCC fails too.
    failing = (~(pccs >= PCC)).nonzero().flatten().tolist()
    assert not failing, f"steps {failing} have logits PCC below {PCC}: {pccs[failing].tolist()}"
    for key, (expected, actual) in kv.items():
        assert_quality(expected, actual, pcc=PCC)
        failing = (~(row_pccs[key] >= PCC)).nonzero().flatten().tolist()
        assert not failing, f"{key}: decode rows {failing} have PCC below {PCC}: {row_pccs[key][failing].tolist()}"
