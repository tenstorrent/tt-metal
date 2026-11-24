# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.reference.text import KVCache, mrope_cos_sin
from models.experimental.alpamayo2_edge.tests.common import MODULE_PCC, assert_pcc
from models.experimental.alpamayo2_edge.tests.text_common import (
    mode_rows,
    prompt,
    reference_layer_inputs,
    reference_lm,
    rope_position,
    text_config,
    text_state_dict,
    to_device,
    to_host,
)
from models.experimental.alpamayo2_edge.tt.text.attention import TtKVCache, TtTextAttention
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_MEMORY_CONFIG,
    PREFILL_MEMORY_CONFIG,
    SDPA_PREFILL_CHUNK,
    prefill_rows,
)
from models.experimental.alpamayo2_edge.tt.text.rope import DecodeRope, prefill_cos_sin


@torch.no_grad()
def test_text_attention_prefill(device):
    config = text_config()
    x = mode_rows(reference_layer_inputs()["self_attn"], "prefill")
    prompt_len = x.shape[0]
    positions = prompt()[1][:, :prompt_len]
    reference_cache = KVCache(1)
    expected = reference_lm().model.layers[0].self_attn(x, *mrope_cos_sin(config, positions), reference_cache)

    rows = prefill_rows(prompt_len)
    cache = TtKVCache(device, config, rows)
    tt_model = TtTextAttention(device, config, text_state_dict(), "layers.0.self_attn.")
    out = tt_model.forward_prefill(
        to_device(x, device, PREFILL_MEMORY_CONFIG), *prefill_cos_sin(config, positions, rows, device), cache
    )

    assert_pcc(expected, to_host(out, prompt_len), MODULE_PCC)
    for tt_cache, ref in ((cache.keys, reference_cache.keys[0]), (cache.values, reference_cache.values[0])):
        cached = ttnn.to_torch(tt_cache)[0, :, :prompt_len].float()
        assert_pcc(ref, cached, MODULE_PCC)


def upload_cache(cache: TtKVCache, reference: KVCache, device):
    """The reference's cached keys and values, zero-padded to ``cache``'s length."""

    def upload(t, like):
        padded = torch.nn.functional.pad(t, (0, 0, 0, like.shape[2] - t.shape[1]))[None]
        return ttnn.from_torch(padded, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    cache.keys = upload(reference.keys[0], cache.keys)
    cache.values = upload(reference.values[0], cache.values)


@torch.no_grad()
def test_text_attention_decode(device):
    config = text_config()
    inputs = reference_layer_inputs()["self_attn"]
    _, positions, prompt_len = prompt()
    reference = reference_lm().model.layers[0].self_attn
    reference_cache = KVCache(1)
    reference(mode_rows(inputs, "prefill"), *mrope_cos_sin(config, positions[:, :prompt_len]), reference_cache)
    x = mode_rows(inputs, "decode")
    rotary_position = int(positions[0, prompt_len])
    expected = reference(x, *mrope_cos_sin(config, positions[:, prompt_len:]), reference_cache)

    cache = TtKVCache(device, config, prefill_rows(prompt_len) + SDPA_PREFILL_CHUNK)
    reference_cache.keys[0] = reference_cache.keys[0][:, :prompt_len]
    reference_cache.values[0] = reference_cache.values[0][:, :prompt_len]
    upload_cache(cache, reference_cache, device)
    rope = DecodeRope(config, rotary_position + 1, device)
    cache_index = ttnn.from_torch(torch.tensor([prompt_len], dtype=torch.int32), dtype=ttnn.int32, device=device)
    tt_model = TtTextAttention(device, config, text_state_dict(), "layers.0.self_attn.")
    out = tt_model.forward_decode(
        to_device(x, device, DECODE_MEMORY_CONFIG),
        *rope.cos_sin(rope_position(rotary_position, device)),
        cache_index,
        cache,
    )

    assert_pcc(expected, to_host(out, 1), MODULE_PCC)
