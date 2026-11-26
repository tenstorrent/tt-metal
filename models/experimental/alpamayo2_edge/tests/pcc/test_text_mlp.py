# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from models.experimental.alpamayo2_edge.tests.common import MODULE_PCC, assert_pcc, text_config
from models.experimental.alpamayo2_edge.tests.text_common import (
    MODES,
    mode_rows,
    reference_layer_inputs,
    reference_lm,
    rows_to_host,
    run_rows,
    text_state_dict,
)
from models.experimental.alpamayo2_edge.tt.text.mlp import TtTextMLP
from models.experimental.alpamayo2_edge.tt.text.model_config import PREFILL_MEMORY_CONFIG


@torch.no_grad()
@pytest.mark.parametrize("mode", MODES)
def test_text_mlp(device, mode):
    x = mode_rows(reference_layer_inputs()["mlp"], mode)
    expected = reference_lm().model.layers[0].mlp(x)

    tt_model = TtTextMLP(device, text_config(), text_state_dict(), "layers.0.mlp.")
    out = run_rows(x, device, mode, getattr(tt_model, f"forward_{mode}"))

    assert_pcc(expected, out, MODULE_PCC)


# Chunk rows the driving prompt's chunks do not reach, by how fc1 splits them: a 128-row last chunk, one
# pass of 1024 rows, and two passes other than 1024 rows, whose cores hold 3 tile rows each.
@torch.no_grad()
@pytest.mark.parametrize("rows", [128, 1024, 1408, 1536])
def test_text_mlp_prefill_chunk(device, rows):
    """The MLP is row-wise, so the prompt's first ``rows`` rows run as one chunk of that size."""
    x = mode_rows(reference_layer_inputs()["mlp"], "prefill")[:rows]
    expected = reference_lm().model.layers[0].mlp(x)

    tt_model = TtTextMLP(device, text_config(), text_state_dict(), "layers.0.mlp.")
    out = tt_model.forward_prefill(
        ttnn.from_torch(
            x[None, None],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=PREFILL_MEMORY_CONFIG,
        )
    )

    assert_pcc(expected, rows_to_host(out, rows), MODULE_PCC)
