# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

from models.experimental.alpamayo2_edge.host.mrope import mrope_cos_sin
from models.experimental.alpamayo2_edge.tests.common import MODULE_PCC, assert_pcc, text_config
from models.experimental.alpamayo2_edge.tests.text_common import (
    cache_index,
    cache_len,
    mode_rows,
    prompt_and_next_token,
    reference_input_embeddings,
    reference_lm,
    rope_position,
    rows_to_device,
    rows_to_host,
    text_state_dict,
)
from models.experimental.alpamayo2_edge.tt.text.decoder import TtTextDecoderLayer
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtKVCache
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_MEMORY_CONFIG,
    PREFILL_MEMORY_CONFIG,
    prefill_rows,
)
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope, prefill_cos_sin


@torch.no_grad()
def test_text_decoder(device):
    """Layer 0 prefills the prompt, then decodes the next token from the cache it wrote."""
    config = text_config()
    inputs = prompt_and_next_token()
    prompt_len = inputs.prompt_len
    x = reference_input_embeddings()
    expected = reference_lm().model.layers[0](x, *mrope_cos_sin(config, inputs.positions))

    tt_model = TtTextDecoderLayer(device, config, text_state_dict(), "layers.0.")
    cache = TtKVCache(device, config, cache_len(prompt_len))
    rows = prefill_rows(prompt_len)
    prefill_out = tt_model.forward_prefill(
        rows_to_device(mode_rows(x, "prefill"), device, PREFILL_MEMORY_CONFIG),
        *prefill_cos_sin(device, config, inputs.positions[:, :prompt_len], rows),
        cache,
    )
    assert_pcc(mode_rows(expected, "prefill"), rows_to_host(prefill_out, prompt_len), MODULE_PCC)

    rotary_position = int(inputs.positions[0, prompt_len])
    rope = TtDecodeRope(device, config, rotary_position + 1)
    decode_out = tt_model.forward_decode(
        rows_to_device(mode_rows(x, "decode"), device, DECODE_MEMORY_CONFIG),
        *rope.cos_sin(rope_position(rotary_position, device)),
        cache_index(prompt_len, device),
        cache,
    )
    assert_pcc(mode_rows(expected, "decode"), rows_to_host(decode_out, 1), MODULE_PCC)
