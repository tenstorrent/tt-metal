# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""TT language model, prefill then teacher-forced CoT decode, against the official model's capture on one Blackhole
P100."""

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from models.experimental.alpamayo2_edge.tests._util import LOGITS_PCC, PRECISION, TEXT_PRECISION, gate, pcc
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.rope import from_pair_order
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_MEMORY_CONFIG,
    MAX_CACHE_LEN,
    PREFILL_INPUT_MEMORY_CONFIG,
    prefill_rows,
)
from models.experimental.alpamayo2_edge.tt.text.prefill import prefill_chunks
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope, host_prefill_tables
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler
from models.experimental.alpamayo2_edge.tt.trace import logits_to_torch
from models.experimental.alpamayo2_edge.validation.cases import PCC
from models.experimental.alpamayo2_edge.validation.forced_cot import driving_text_cot
from models.tt_dit.utils.check import assert_quality

# Lowered on purpose below the standard cases.PCC when the text blocks run below FULL_PRECISION: at the default
# precision late decoded K/V rows drop to about 0.954 on random weights. The prompt's K/V keep the standard gate.
DECODE_KV_PCC = gate(PCC, 0.93, TEXT_PRECISION)


def _prompt_embeddings(model: TtLanguageModel, inputs, vision: torch.Tensor, rows: int, device) -> ttnn.Tensor:
    """The prompt's token embeddings with the official image tokens in its image rows, `rows` rows."""
    ids = F.pad(inputs.input_ids[0], (0, rows - inputs.input_ids.shape[1]))
    x = ttnn.to_torch(
        model.embed(ttnn.from_torch(ids[None].int(), dtype=ttnn.uint32, device=device), ttnn.DRAM_MEMORY_CONFIG)
    )[0, 0]
    x[: inputs.input_ids.shape[1]][inputs.mm_token_type_ids[0] == 1] = vision.to(x.dtype)
    return ttnn.from_torch(
        x[None, None],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=PREFILL_INPUT_MEMORY_CONFIG,
    )


@pytest.mark.timeout(1500)
def test_language_model(device, cfg, sample_inputs, official):
    """The prefill's last logits, then each step's logits with the official CoT forced, and the K/V rows both write:
    the prompt's, and each decoded token's on its own, since one wrong row barely moves the PCC over all of them."""
    inputs = sample_inputs
    forced = driving_text_cot(cfg).tolist()
    seq, steps = inputs.input_ids.shape[1], len(forced)
    rows = prefill_rows(seq)
    rope_delta = int(inputs.rope_deltas.reshape(-1)[0])
    golden_logits = official["logits"]
    assert official["tokens"][0].tolist() == forced
    logger.info(f"S={seq}, {steps} forced CoT tokens, {cfg.text.layers} layers")

    model = TtLanguageModel.from_checkpoint(device, cfg, PRECISION, MAX_CACHE_LEN)
    sampler = TtTokenSampler(device, cfg.tokens, model.vocab)
    cos, sin = host_prefill_tables(cfg.text, inputs.position_ids[:, 0], rows, model.chunk_rows, device)
    chunks = prefill_chunks(
        rows, model.chunk_rows, [ttnn.to_device(c, device) for c in cos], [ttnn.to_device(s, device) for s in sin]
    )
    selector = ttnn.to_device(model.host_logit_row_selector(seq, rows), device)
    logits = [
        logits_to_torch(
            model.prefill(_prompt_embeddings(model, inputs, official["vision"], rows, device), chunks, selector)
        )
    ]

    rope = TtDecodeRope(device, cfg.text, MAX_CACHE_LEN)
    # The anchor is decoded too, for its K/V row; nothing reads the logits after it.
    for i, token in enumerate(forced):
        index = seq + i
        sampler.set_token(token)
        step_logits = model.decode(
            model.embed(sampler.token, DECODE_MEMORY_CONFIG),
            *rope.decode_tables(ttnn.to_device(TtDecodeRope.host_position(index + rope_delta), device)),
            ttnn.to_device(TtLayerKVCache.host_index(index), device),
        )
        logits.append(logits_to_torch(step_logits))
    logits = torch.stack(logits[:-1])

    pccs = torch.tensor([pcc(golden_logits[t], logits[t]) for t in range(steps)])
    argmax_equal = (golden_logits.argmax(-1) == logits.argmax(-1)).float().mean().item()
    logger.info(
        f"per-step logits PCC min {pccs.min() * 100:.4f} % (step {int(pccs.argmin())}), "
        f"mean {pccs.mean() * 100:.4f} %, prefill {pccs[0] * 100:.4f} %; argmax agreement {argmax_equal * 100:.1f} %"
    )
    kv = {}
    for layer in (0, cfg.text.layers - 1):
        cache = model.caches[layer]
        for name, tensor in (("K", cache.keys), ("V", cache.values)):
            expected = official[name.lower()][layer][:, :, : seq + steps].float()
            actual = ttnn.to_torch(tensor)[:, :, : seq + steps].float()
            if name == "K":
                actual = from_pair_order(actual, cfg.text.head_dim)
            kv[f"{name}{layer}"] = (expected, actual)
    row_pccs = {
        key: torch.tensor([pcc(expected[:, :, row], actual[:, :, row]) for row in range(seq, seq + steps)])
        for key, (expected, actual) in kv.items()
    }
    logger.info(
        "prompt K/V PCC: "
        + ", ".join(f"{key} {pcc(e[:, :, :seq], a[:, :, :seq]) * 100:.4f} %" for key, (e, a) in kv.items())
        + "; decode rows min: "
        + ", ".join(f"{key} {p.min() * 100:.4f} %" for key, p in row_pccs.items())
    )

    # Written so that a NaN PCC fails too.
    failing = (~(pccs >= LOGITS_PCC)).nonzero().flatten().tolist()
    assert not failing, f"steps {failing} have logits PCC below {LOGITS_PCC}: {pccs[failing].tolist()}"
    for key, (expected, actual) in kv.items():
        assert_quality(expected[:, :, :seq], actual[:, :, :seq], pcc=PCC)
        failing = (~(row_pccs[key] >= DECODE_KV_PCC)).nonzero().flatten().tolist()
        assert (
            not failing
        ), f"{key}: decode rows {failing} have PCC below {DECODE_KV_PCC}: {row_pccs[key][failing].tolist()}"
