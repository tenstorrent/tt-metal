# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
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
    decode_cos_sin,
    rows_to_device,
    rows_to_host,
    run_prefill,
    text_state_dict,
)
from models.experimental.alpamayo2_edge.tt.text.attention import TtTextAttention
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache


def cached_rows(cache: TtLayerKVCache, start: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Keys and values ``[kv_heads, end - start, head_dim]`` of cache rows ``[start, end)``."""
    return tuple(ttnn.to_torch(t)[0, :, start:end].float() for t in (cache.keys, cache.values))


# Prompt prefixes by how their prefill rows split into chunks: one partial chunk; a 128-row last chunk
# that is not a whole SDPA query or key chunk; one full chunk ending on the prompt's last token; the whole prompt.
PREFIX_LENGTHS = {"one-chunk": 1000, "short-last-chunk": 2100, "full-chunk": 2048, "prompt": None}


@torch.no_grad()
@pytest.mark.parametrize("length", PREFIX_LENGTHS.values(), ids=PREFIX_LENGTHS.keys())
def test_text_attention_prefill(device, length):
    """Causal attention is a prefix's own, so each prefix of the prompt is a prompt to compare."""
    config = text_config()
    x = mode_rows(reference_layer_inputs()["self_attn"], "prefill")[:length]
    prompt_len = x.shape[0]
    positions = prompt_and_next_token().positions[:, :prompt_len]
    reference_cache = KVCache(1)
    expected = reference_lm().model.layers[0].self_attn(x, *mrope_cos_sin(config, positions), reference_cache)

    cache = TtLayerKVCache(device, config, cache_len(prompt_len))
    tt_model = TtTextAttention(device, config, text_state_dict(), "layers.0.self_attn.")
    out = run_prefill(x, device, lambda rows, chunk: tt_model.forward_prefill(rows, chunk, cache))

    assert_pcc(expected, out, MODULE_PCC)
    for cached, reference in zip(
        cached_rows(cache, 0, prompt_len), (reference_cache.keys[0], reference_cache.values[0])
    ):
        assert_pcc(reference, cached, MODULE_PCC)


def fill_cache(cache: TtLayerKVCache, keys: torch.Tensor, values: torch.Tensor):
    """Writes ``[kv_heads, rows, head_dim]`` keys and values into ``cache``'s first rows, zeros after."""
    for host, device_tensor in ((keys, cache.keys), (values, cache.values)):
        padded = torch.nn.functional.pad(host, (0, 0, 0, device_tensor.shape[2] - host.shape[1]))[None]
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(padded, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), device_tensor
        )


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
    # The TTNN cache starts from the reference's prompt rows; the decode writes the token's row itself.
    cache = TtLayerKVCache(device, config, cache_len(prompt_len))
    fill_cache(cache, reference_cache.keys[0], reference_cache.values[0])
    x = mode_rows(layer_inputs, "decode")
    expected = reference(x, *mrope_cos_sin(config, inputs.positions[:, prompt_len:]), reference_cache)
    expected_row = (reference_cache.keys[0][:, prompt_len:], reference_cache.values[0][:, prompt_len:])
    tt_model = TtTextAttention(device, config, text_state_dict(), "layers.0.self_attn.")
    out = tt_model.forward_decode(
        rows_to_device(x, device, "decode"),
        *decode_cos_sin(device),
        cache_index(prompt_len, device),
        cache,
    )

    assert_pcc(expected, rows_to_host(out, 1), MODULE_PCC)
    for cached, reference_row in zip(cached_rows(cache, prompt_len, prompt_len + 1), expected_row):
        assert_pcc(reference_row, cached, MODULE_PCC)
