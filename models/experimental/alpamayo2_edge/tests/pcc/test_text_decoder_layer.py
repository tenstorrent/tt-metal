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
    decode_cos_sin,
    rows_to_device,
    rows_to_host,
    run_prefill,
    text_state_dict,
)
from models.experimental.alpamayo2_edge.tt.text.decoder_layer import TtTextDecoderLayer
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache


@torch.no_grad()
def test_text_decoder_layer(device):
    """Layer 0 prefills the prompt, then decodes the next token from the cache it wrote."""
    config = text_config()
    inputs = prompt_and_next_token()
    prompt_len = inputs.prompt_len
    x = reference_input_embeddings()
    expected = reference_lm().model.layers[0](x, *mrope_cos_sin(config, inputs.positions))

    tt_model = TtTextDecoderLayer(device, config, text_state_dict(), "layers.0.")
    cache = TtLayerKVCache(device, config, cache_len(prompt_len))
    prefill_out = run_prefill(
        mode_rows(x, "prefill"), device, lambda rows, chunk: tt_model.forward_prefill(rows, chunk, cache)
    )
    assert_pcc(mode_rows(expected, "prefill"), prefill_out, MODULE_PCC)

    decode_out = tt_model.forward_decode(
        rows_to_device(mode_rows(x, "decode"), device, "decode"),
        *decode_cos_sin(device),
        cache_index(prompt_len, device),
        cache,
    )
    assert_pcc(mode_rows(expected, "decode"), rows_to_host(decode_out, 1), MODULE_PCC)
