# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from models.tt_dit.pipelines.flux2 import prompt_encoder


@pytest.mark.parametrize("use_torch_encoder", [False, True], ids=["tt", "torch"])
@pytest.mark.parametrize("input_length", [160, 2048])
def test_upsample_generation_budget(use_torch_encoder: bool, input_length: int) -> None:
    tokens = torch.zeros((2, input_length), dtype=torch.long)
    mask = torch.ones_like(tokens)
    mask[0, :32] = 0
    completion = torch.ones((2, 512), dtype=torch.long)
    output = torch.cat((tokens, completion), dim=1)
    tokenizer = Mock(eos_token_id=2)
    tokenizer.apply_chat_template.return_value = SimpleNamespace(input_ids=tokens, attention_mask=mask)
    tokenizer.batch_decode.return_value = ["first caption", "second caption"]

    encoder = Mock() if use_torch_encoder else Mock(spec=prompt_encoder.Module)
    if use_torch_encoder:
        encoder.device = torch.device("cpu")
        encoder.generate.return_value = output
    else:
        encoder.generate = Mock(return_value=SimpleNamespace(tokens=output))
    model = prompt_encoder.PromptEncoder.__new__(prompt_encoder.PromptEncoder)
    model._is_qwen3 = False
    model._device = object()
    model._encoder = encoder
    model._tokenizer = tokenizer

    captions = model.upsample(["first prompt", "second prompt"], max_length=2048, max_new_tokens=512, temperature=0.15)
    assert captions == ["first caption", "second caption"]
    template_kwargs = tokenizer.apply_chat_template.call_args.kwargs
    assert template_kwargs["max_length"] == 2048
    assert template_kwargs["truncation"] is True
    generate_kwargs = encoder.generate.call_args.kwargs
    if use_torch_encoder:
        assert generate_kwargs["max_new_tokens"] == 512
    else:
        assert generate_kwargs["max_length"] == input_length + 512
    torch.testing.assert_close(tokenizer.batch_decode.call_args.args[0], completion)
