# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

from models.experimental.alpamayo2_edge.reference.text import mrope_cos_sin
from models.experimental.alpamayo2_edge.tests.common import MODULE_PCC, assert_pcc
from models.experimental.alpamayo2_edge.tests.text_common import (
    cache_index,
    cache_len,
    mode_rows,
    prompt,
    reference_embeddings,
    reference_lm,
    rope_position,
    text_config,
    text_state_dict,
    to_device,
    to_host,
)
from models.experimental.alpamayo2_edge.tt.text.attention import TtKVCache
from models.experimental.alpamayo2_edge.tt.text.decoder import TtTextDecoderLayer
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_MEMORY_CONFIG,
    PREFILL_MEMORY_CONFIG,
    prefill_rows,
)
from models.experimental.alpamayo2_edge.tt.text.rope import DecodeRope, prefill_cos_sin


@torch.no_grad()
def test_text_decoder(device):
    """Layer 0 prefills the prompt, then decodes the next token from the cache it wrote."""
    config = text_config()
    _, positions, prompt_len = prompt()
    x = reference_embeddings()
    expected = reference_lm().model.layers[0](x, *mrope_cos_sin(config, positions))

    tt_model = TtTextDecoderLayer(device, config, text_state_dict(), "layers.0.")
    cache = TtKVCache(device, config, cache_len(prompt_len))
    rows = prefill_rows(prompt_len)
    prefill_out = tt_model.forward_prefill(
        to_device(mode_rows(x, "prefill"), device, PREFILL_MEMORY_CONFIG),
        *prefill_cos_sin(config, positions[:, :prompt_len], rows, device),
        cache,
    )
    assert_pcc(mode_rows(expected, "prefill"), to_host(prefill_out, prompt_len), MODULE_PCC)

    rotary_position = int(positions[0, prompt_len])
    rope = DecodeRope(config, rotary_position + 1, device)
    decode_out = tt_model.forward_decode(
        to_device(mode_rows(x, "decode"), device, DECODE_MEMORY_CONFIG),
        *rope.cos_sin(rope_position(rotary_position, device)),
        cache_index(prompt_len, device),
        cache,
    )
    assert_pcc(mode_rows(expected, "decode"), to_host(decode_out, 1), MODULE_PCC)
