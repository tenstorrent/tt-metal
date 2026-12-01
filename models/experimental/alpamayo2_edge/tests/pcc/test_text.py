# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""TT language-model prefill against the official model's capture on one Blackhole P100."""

from dataclasses import replace

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.alpamayo2_edge.common.sampling import MAX_NEW_TOKENS
from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tests._util import PCC, pcc, weights_agnostic
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.tt.model_config import LM_FFN_DTYPE, LM_HEAD_DTYPE
from models.experimental.alpamayo2_edge.tt.text import AlpamayoCache, ReluSquaredFeedForward, TtLanguageModel
from models.experimental.alpamayo2_edge.validation import cases
from models.tt_dit.utils import tensor
from models.tt_dit.utils.check import assert_quality


@pytest.fixture(scope="module")
def lm_weights(model_dir):
    return load_weights(model_dir, "vlm.model.language_model.")


@pytest.fixture(scope="module")
def head_weights(model_dir):
    return load_weights(model_dir, "vlm.lm_head.")


@pytest.fixture(scope="module")
def blocks(weights) -> dict:
    return load(cases.BLOCKS, weights)


@weights_agnostic
def test_lm_head_dtype(device, cfg):
    config = TtLanguageModel.config_from(replace(cfg.text, layers=1))
    default = TtLanguageModel(config, device=device)
    bf16 = TtLanguageModel(config, device=device, lm_head_dtype=ttnn.bfloat16)
    assert default.final_linear.weight.dtype == LM_HEAD_DTYPE
    assert bf16.final_linear.weight.dtype == ttnn.bfloat16
    assert bf16.final_linear.weight.total_shape == default.final_linear.weight.total_shape


def test_relu2_ffn(device, cfg, lm_weights, blocks):
    x, golden = blocks["lm_ffn"]["x"], blocks["lm_ffn"]["out"]

    ffn = ReluSquaredFeedForward(cfg.text.hidden, cfg.text.mlp, device=device, dtype=LM_FFN_DTYPE)
    ffn.load_torch_state_dict(
        {
            "linear_in.weight": lm_weights["layers.0.mlp.fc1.weight"],
            "linear_out.weight": lm_weights["layers.0.mlp.fc2.weight"],
        }
    )
    out = tensor.to_torch(ffn.forward(tensor.from_torch(x, device=device)))
    assert out.shape == golden.shape
    assert_quality(golden, out, pcc=PCC)


@pytest.mark.timeout(1500)
def test_text_layer(device, cfg, lm_weights, sample_inputs, blocks):
    """Layer 0 on random hidden states, fed through `forward` as all-vision rows so the real prefill path runs; the
    official golden is its LM forward cut to layer 0, with the same causal mask and M-RoPE."""
    tcfg = replace(cfg.text, layers=1)
    hidden, golden = blocks["lm_layer0"]["x"], blocks["lm_layer0"]["out"]
    position_ids = sample_inputs.position_ids
    seq = position_ids.shape[-1]

    config = replace(TtLanguageModel.config_from(tcfg), final_norm=False, final_linear=False)
    model = TtLanguageModel(config, device=device)
    # The model is built without the final norm and head, so their tensors are not loaded.
    state = TtLanguageModel.convert_state(lm_weights, head={})
    model.load_torch_state_dict({key: value for key, value in state.items() if not key.startswith("final_norm.")})
    out = model.forward(
        tensor.from_torch(sample_inputs.input_ids, device=device, dtype=ttnn.uint32),
        positions=tensor.from_torch(position_ids.float(), device=device, dtype=ttnn.float32),
        vision_embeds=tensor.from_torch(hidden[0], device=device),
        vision_mask=tensor.from_torch(torch.ones(1, seq), device=device),
        skip_final_linear=True,
    )
    out = tensor.to_torch(out)
    assert out.shape == golden.shape
    logger.info(f"layer 0 PCC {pcc(golden, out) * 100:.4f} %")
    assert_quality(golden, out, pcc=PCC)


@pytest.mark.timeout(1500)
def test_prefill(device, cfg, lm_weights, head_weights, sample_inputs, official):
    inputs = sample_inputs
    seq = inputs.input_ids.shape[1]
    last = cfg.text.layers - 1
    golden = {
        "vision": official["vision"],
        "logits": official["logits"][:1],
        "k": {layer: official["k"][layer][:, :, :seq] for layer in (0, last)},
        "v": {layer: official["v"][layer][:, :, :seq] for layer in (0, last)},
    }
    image_rows = inputs.input_ids == cfg.tokens.image
    logger.info(f"S={seq}, {golden['vision'].shape[0]} vision rows, {cfg.text.layers} layers")

    model = TtLanguageModel(TtLanguageModel.config_from(cfg.text), device=device)
    model.load_torch_state_dict(TtLanguageModel.convert_state(lm_weights, head_weights))
    cache = AlpamayoCache(
        device=device,
        size=AlpamayoCache.size_for(seq, max_new_tokens=MAX_NEW_TOKENS, action_rows=64),
        batch_size=1,
    )

    logits = model.prefill(
        tensor.from_torch(inputs.input_ids, device=device, dtype=ttnn.uint32),
        positions=tensor.from_torch(inputs.position_ids.float(), device=device, dtype=ttnn.float32),
        vision_embeds=tensor.from_torch(golden["vision"], device=device),
        vision_mask=tensor.from_torch(image_rows, device=device),
        cache=cache,
    )
    logits = tensor.to_torch(logits).float()
    assert logits.shape == (1, cfg.text.vocab)
    logger.info(
        f"last-token logits PCC {pcc(golden['logits'], logits) * 100:.4f} %, "
        f"argmax tt {int(logits.argmax())} official {int(golden['logits'].argmax())}"
    )

    assert int(tensor.to_torch(cache.position)[0]) == seq
    results = {}
    for layer in golden["k"]:
        k, v = (tensor.to_torch(t) for t in cache.layer_kv(layer))
        assert k.shape == v.shape == (1, cfg.text.kv_heads, cache.size, cfg.text.head_dim)
        for name, actual, expected in (("K", k, golden["k"][layer]), ("V", v, golden["v"][layer])):
            results[f"{name}{layer}"] = (expected, actual[:, :, :seq])
            logger.info(f"layer {layer} {name} PCC {pcc(expected, actual[:, :, :seq]) * 100:.4f} %")

    # `AlpamayoCache.from_kv` lays a host cache out the same way (test_cache_from_kv).
    for layer in golden["k"]:
        for kv in cache.layer_kv(layer):
            assert kv.dtype == ttnn.bfloat16 and kv.layout == ttnn.TILE_LAYOUT

    assert_quality(golden["logits"], logits, pcc=PCC)
    for expected, actual in results.values():
        assert_quality(expected, actual, pcc=PCC)


@weights_agnostic
def test_cache_from_kv(device, cfg):
    tcfg = cfg.text
    rows = 100
    generator = torch.Generator().manual_seed(0)
    k = [torch.randn(1, tcfg.kv_heads, rows, tcfg.head_dim, generator=generator) for _ in range(2)]
    v = [torch.randn(1, tcfg.kv_heads, rows, tcfg.head_dim, generator=generator) for _ in range(2)]
    size = AlpamayoCache.size_for(rows, max_new_tokens=MAX_NEW_TOKENS, action_rows=64)
    cache = AlpamayoCache.from_kv(k, v, size=size, device=device)
    assert cache.size == size and cache.batch_size == 1
    assert int(tensor.to_torch(cache.position)[0]) == rows

    for layer in range(2):
        for actual, expected in zip(cache.layer_kv(layer), (k[layer], v[layer])):
            assert actual.dtype == ttnn.bfloat16 and actual.layout == ttnn.TILE_LAYOUT
            actual = tensor.to_torch(actual)
            assert actual.shape == (1, tcfg.kv_heads, size, tcfg.head_dim)
            assert torch.equal(actual[:, :, :rows], expected.bfloat16())
            assert not actual[:, :, rows:].any()

    repeated = cache.repeat_to(3)
    assert repeated.batch_size == 3 and repeated.size == size
    assert tensor.to_torch(repeated.position).tolist() == [rows] * 3
    for layer in range(2):
        for actual, source in zip(repeated.layer_kv(layer), cache.layer_kv(layer)):
            assert torch.equal(tensor.to_torch(actual), tensor.to_torch(source).expand(3, -1, -1, -1))


@weights_agnostic
def test_cache_rejects_bad_sizes(device, cfg, expect_error):
    shape = (1, cfg.text.kv_heads, 200, cfg.text.head_dim)
    with expect_error(ValueError, "multiple of 64"):
        AlpamayoCache(device=device, size=100, batch_size=1)
    with expect_error(ValueError, "cannot hold"):
        AlpamayoCache.from_kv([torch.zeros(shape)], [torch.zeros(shape)], size=192, device=device)
