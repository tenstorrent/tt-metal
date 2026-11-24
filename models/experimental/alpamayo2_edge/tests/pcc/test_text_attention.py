# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.host.mrope import mrope_cos_sin
from models.experimental.alpamayo2_edge.reference.text import KVCache
from models.experimental.alpamayo2_edge.tests.common import MODULE_PCC, assert_pcc, text_config
from models.experimental.alpamayo2_edge.tests.text_common import (
    cache_index,
    cache_len,
    mode_rows,
    prompt_and_next_token,
    reference_layer_inputs,
    reference_lm,
    rope_position,
    rows_to_device,
    rows_to_host,
    text_state_dict,
)
from models.experimental.alpamayo2_edge.tt.text.attention import TtTextAttention
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtKVCache
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_MEMORY_CONFIG,
    PREFILL_MEMORY_CONFIG,
    prefill_rows,
)
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope, prefill_cos_sin


def cached_rows(cache: TtKVCache, start: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Keys and values ``[kv_heads, end - start, head_dim]`` of cache rows ``[start, end)``."""
    return tuple(ttnn.to_torch(t)[0, :, start:end].float() for t in (cache.keys, cache.values))


@torch.no_grad()
def test_text_attention_prefill(device):
    config = text_config()
    x = mode_rows(reference_layer_inputs()["self_attn"], "prefill")
    prompt_len = x.shape[0]
    positions = prompt_and_next_token().positions[:, :prompt_len]
    reference_cache = KVCache(1)
    expected = reference_lm().model.layers[0].self_attn(x, *mrope_cos_sin(config, positions), reference_cache)

    rows = prefill_rows(prompt_len)
    cache = TtKVCache(device, config, rows)
    tt_model = TtTextAttention(device, config, text_state_dict(), "layers.0.self_attn.")
    out = tt_model.forward_prefill(
        rows_to_device(x, device, PREFILL_MEMORY_CONFIG), *prefill_cos_sin(device, config, positions, rows), cache
    )

    assert_pcc(expected, rows_to_host(out, prompt_len), MODULE_PCC)
    for cached, reference in zip(
        cached_rows(cache, 0, prompt_len), (reference_cache.keys[0], reference_cache.values[0])
    ):
        assert_pcc(reference, cached, MODULE_PCC)


def upload_cache(cache: TtKVCache, reference: KVCache, device):
    """The reference's cached keys and values, zero-padded to ``cache``'s length."""

    def upload(t, like):
        padded = torch.nn.functional.pad(t, (0, 0, 0, like.shape[2] - t.shape[1]))[None]
        return ttnn.from_torch(padded, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    cache.keys = upload(reference.keys[0], cache.keys)
    cache.values = upload(reference.values[0], cache.values)


@torch.no_grad()
def test_text_attention_decode(device):
    """The decoded token attends to the reference's prompt cache and writes its own row."""
    config = text_config()
    inputs = prompt_and_next_token()
    prompt_len = inputs.prompt_len
    layer_inputs = reference_layer_inputs()["self_attn"]
    reference = reference_lm().model.layers[0].self_attn
    reference_cache = KVCache(1)
    reference(
        mode_rows(layer_inputs, "prefill"), *mrope_cos_sin(config, inputs.positions[:, :prompt_len]), reference_cache
    )
    x = mode_rows(layer_inputs, "decode")
    expected = reference(x, *mrope_cos_sin(config, inputs.positions[:, prompt_len:]), reference_cache)
    expected_row = (reference_cache.keys[0][:, prompt_len:], reference_cache.values[0][:, prompt_len:])

    # The TTNN cache starts from the prompt only; the decode writes the token's row itself.
    cache = TtKVCache(device, config, cache_len(prompt_len))
    reference_cache.keys[0] = reference_cache.keys[0][:, :prompt_len]
    reference_cache.values[0] = reference_cache.values[0][:, :prompt_len]
    upload_cache(cache, reference_cache, device)
    rotary_position = int(inputs.positions[0, prompt_len])
    rope = TtDecodeRope(device, config, rotary_position + 1)
    tt_model = TtTextAttention(device, config, text_state_dict(), "layers.0.self_attn.")
    out = tt_model.forward_decode(
        rows_to_device(x, device, DECODE_MEMORY_CONFIG),
        *rope.cos_sin(rope_position(rotary_position, device)),
        cache_index(prompt_len, device),
        cache,
    )

    assert_pcc(expected, rows_to_host(out, 1), MODULE_PCC)
    for cached, reference_row in zip(cached_rows(cache, prompt_len, prompt_len + 1), expected_row):
        assert_pcc(reference_row, cached, MODULE_PCC)
