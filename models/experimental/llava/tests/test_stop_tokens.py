# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the decode stop ids in LlavaModel._run_llm (no device, no weights)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from models.experimental.llava.tt import llava_model, llm_wrapper

VOCAB = 8
FIRST = 3


def _logits(token):
    logits = torch.zeros(1, 1, 200000)
    logits[..., token] = 1.0
    return logits


def _generate(monkeypatch, script, eos_token_id, checkpoint_eos=None, backbone="qwen-moe"):
    """Run the real _run_llm with a fake LLM that emits FIRST and then `script`; return the generated ids."""
    tt_model = MagicMock()
    tt_model.rope_setup.cos_matrix_prefill = torch.zeros(1, 1, 128, 1)
    tt_model.rope_setup.sin_matrix_prefill = torch.zeros(1, 1, 128, 1)
    tt_model.process_output_prefill.return_value = _logits(FIRST)[0]
    tt_model.prepare_inputs_decode.return_value = (None, None, None, None)
    tt_model.ttnn_decode_forward.return_value = (None, None)
    tt_model.process_output_decode.side_effect = [_logits(token) for token in script]
    args = SimpleNamespace(n_layers=1, dim=VOCAB, n_kv_heads=1, cluster_shape=(1, 1))

    def create_llm(*_, **__):
        return tt_model, args, MagicMock(), torch.zeros(1, 4, dtype=torch.int32)

    monkeypatch.setattr(llm_wrapper, "create_qwen_moe_llm", create_llm)
    monkeypatch.setattr(llm_wrapper, "create_llava_llm", create_llm)
    monkeypatch.setattr(llava_model, "ttnn", MagicMock())

    decoded = []

    def decode(ids, **_):
        decoded.append(ids.tolist())
        return ""

    model = llava_model.LlavaModel.__new__(llava_model.LlavaModel)
    model.llm_backbone = backbone
    model.llm_model_config = "fake"
    model.llm_max_seq_len = 1024
    model.llm_dtype = None
    model.mesh_device = None
    model.llava_state_dict = {}
    model.tokenizer = SimpleNamespace(eos_token_id=eos_token_id, decode=decode)
    model._cpu_embed_model = (
        None
        if checkpoint_eos is None
        else SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=checkpoint_eos))
    )
    model._run_llm(torch.zeros(1, 128, VOCAB), total_len=4, seq_len=128, max_new_tokens=len(script) + 1)
    return decoded[-1]


def test_token_2_is_ordinary_text_when_eos_is_not_2(monkeypatch):
    assert _generate(monkeypatch, [5, 2, 6, 151643, 7], 151643) == [FIRST, 5, 2, 6, 151643]


def test_stops_on_token_2_when_it_is_the_eos(monkeypatch):
    assert _generate(monkeypatch, [5, 2, 6], 2) == [FIRST, 5, 2]


@pytest.mark.parametrize("stop_id", [128001, 128008, 128009])
def test_stops_on_every_eos_id_of_the_generation_config(monkeypatch, stop_id):
    out = _generate(monkeypatch, [2, stop_id, 7], 128009, [128001, 128008, 128009], backbone="llama3.1")
    assert out == [FIRST, 2, stop_id]
