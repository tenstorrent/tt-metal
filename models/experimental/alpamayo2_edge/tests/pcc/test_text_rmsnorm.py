# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from models.experimental.alpamayo2_edge.tests.common import MODULE_PCC, assert_pcc, text_config
from models.experimental.alpamayo2_edge.tests.text_common import (
    MODES,
    mode_memory_config,
    mode_rows,
    reference_layer_inputs,
    reference_lm,
    rows_to_device,
    rows_to_host,
    text_state_dict,
)
from models.experimental.alpamayo2_edge.tt.text.rmsnorm import TtTextRMSNorm


@torch.no_grad()
@pytest.mark.parametrize("mode", MODES)
def test_text_rmsnorm(device, mode):
    x = mode_rows(reference_layer_inputs()["input_layernorm"], mode)
    expected = reference_lm().model.layers[0].input_layernorm(x)

    tt_model = TtTextRMSNorm(device, text_config(), text_state_dict(), "layers.0.input_layernorm.")
    out = tt_model(rows_to_device(x, device, mode), mode_memory_config(mode))

    assert_pcc(expected, rows_to_host(out, x.shape[0]), MODULE_PCC)
