# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest

from loguru import logger
from transformers import VisionEncoderDecoderModel

from models.experimental.trocr.tt.trocr_decoder_layer import TtTrOCRDecoderLayer
from models.common.utility_functions import (
    torch_to_tt_tensor_rm,
    tt_to_torch_tensor,
    comp_pcc,
    comp_allclose,
)


@pytest.mark.parametrize(
    "pcc",
    ((0.99),),
)
def test_trocr_decoder_layer_inference(device, pcc, reset_seeds):
    with torch.no_grad():
        model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

        config = model.decoder.config

        base_address = f"decoder.model.decoder.layers.0"

        torch_model = model.decoder.model.decoder.layers[0]

        tt_model = TtTrOCRDecoderLayer(
            config=config,
            base_address=base_address,
            state_dict=model.state_dict(),
            device=device,
        )

        # run torch model
        input = torch.rand(1, 3, 1024)

        model_output = torch_model(input)[0]

        # run tt model
        tt_input = torch_to_tt_tensor_rm(input, device)
        tt_output = tt_model(tt_input)
        tt_output_torch = tt_to_torch_tensor(tt_output[0])
        tt_output_torch = tt_output_torch.squeeze(0)

        # compare output
        passing, pcc_message = comp_pcc(model_output, tt_output_torch, pcc)

        logger.info(comp_allclose(model_output, tt_output_torch))
        logger.info(pcc_message)

        if passing:
            logger.info("TrOCRDecoderLayer Passed!")
        else:
            logger.warning("TrOCRDecoderLayer Failed!")

        assert passing, f"TrOCRDecoderLayer output does not meet PCC requirement {pcc}."


def test_decoder_layer_loads_cross_attention_affine(monkeypatch):
    from types import SimpleNamespace

    from models.experimental.trocr.tt import trocr_decoder_layer

    monkeypatch.setattr(trocr_decoder_layer, "TtTrOCRAttention", lambda *args, **kwargs: None)
    monkeypatch.setattr(trocr_decoder_layer, "Linear", lambda *args: None)
    monkeypatch.setattr(trocr_decoder_layer, "torch_to_tt_tensor_rm", lambda tensor, *args, **kwargs: tensor)
    config = SimpleNamespace(
        hidden_size=2, decoder_attention_heads=1, is_decoder=True, cross_attention_hidden_size=2, decoder_ffn_dim=2
    )
    names = ["self_attn_layer_norm", "encoder_attn_layer_norm", "fc1", "fc2", "final_layer_norm"]
    state_dict = {
        f"layer.{name}.{param}": torch.full((2,), 2 * index + offset)
        for index, name in enumerate(names)
        for offset, param in enumerate(("weight", "bias"))
    }
    layer = trocr_decoder_layer.TtTrOCRDecoderLayer(config, base_address="layer", state_dict=state_dict)
    torch.testing.assert_close(layer.encoder_attn_layer_norm_weight, state_dict["layer.encoder_attn_layer_norm.weight"])
    torch.testing.assert_close(layer.encoder_attn_layer_norm_bias, state_dict["layer.encoder_attn_layer_norm.bias"])
