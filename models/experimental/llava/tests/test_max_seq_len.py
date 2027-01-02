# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the llm_max_seq_len boundary in LlavaModel._run_llm (no device, no weights)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from models.experimental.llava.tt import llava_model, llm_wrapper

MAX_SEQ = 256
EOS = 7
TOKEN = 3


def _generate(monkeypatch, total_len, max_new_tokens):
    """Run the real _run_llm on a fake LLM; return the generated ids, the decode positions and the create mock."""
    logits = torch.zeros(1, 1, 8)
    logits[..., TOKEN] = 1.0
    positions = []

    def prepare_inputs_decode(token, current_pos, page_table):
        positions.append(int(current_pos.item()))
        return None, None, None, None

    tt_model = MagicMock()
    tt_model.rope_setup.cos_matrix_prefill = torch.zeros(1, 1, MAX_SEQ, 1)
    tt_model.rope_setup.sin_matrix_prefill = torch.zeros(1, 1, MAX_SEQ, 1)
    tt_model.process_output_prefill.return_value = logits[0]
    tt_model.process_output_decode.return_value = logits
    tt_model.prepare_inputs_decode.side_effect = prepare_inputs_decode
    tt_model.ttnn_decode_forward.return_value = (None, None)
    args = SimpleNamespace(n_layers=1, dim=8, n_kv_heads=1, cluster_shape=(1, 1))
    create = MagicMock(return_value=(tt_model, args, MagicMock(), torch.zeros(1, 8, dtype=torch.int32)))
    monkeypatch.setattr(llm_wrapper, "create_qwen_moe_llm", create)
    monkeypatch.setattr(llava_model, "ttnn", MagicMock())

    generated = []

    def decode(ids, **_):
        generated.append(ids.tolist())
        return ""

    model = llava_model.LlavaModel.__new__(llava_model.LlavaModel)
    model.llm_backbone = "qwen-moe"
    model.llm_model_config = "fake"
    model.llm_max_seq_len = MAX_SEQ
    model.llm_dtype = None
    model.mesh_device = None
    model.llava_state_dict = {}
    model.tokenizer = SimpleNamespace(eos_token_id=EOS, decode=decode)
    model._cpu_embed_model = None
    seq_len = -(-total_len // llava_model.PREFILL_CHUNK_SIZE) * llava_model.PREFILL_CHUNK_SIZE
    model._run_llm(torch.zeros(1, seq_len, 8), total_len=total_len, seq_len=seq_len, max_new_tokens=max_new_tokens)
    return generated[-1], positions, create


@pytest.mark.parametrize("total_len", [MAX_SEQ - 20, MAX_SEQ - 1, MAX_SEQ])
def test_generation_stops_at_the_last_position(monkeypatch, total_len):
    ids, positions, _ = _generate(monkeypatch, total_len, max_new_tokens=48)
    assert positions == list(range(total_len, MAX_SEQ))
    assert len(ids) == MAX_SEQ - total_len + 1


def test_generation_that_fits_is_not_cut(monkeypatch):
    ids, positions, _ = _generate(monkeypatch, MAX_SEQ - 20, max_new_tokens=8)
    assert len(ids) == 8
    assert positions[-1] == MAX_SEQ - 14


def test_prompt_longer_than_max_seq_len_raises_before_loading_the_llm(monkeypatch, expect_error):
    with expect_error(ValueError, "llm_max_seq_len=256"):
        _generate(monkeypatch, MAX_SEQ + 1, max_new_tokens=8)
    llm_wrapper.create_qwen_moe_llm.assert_not_called()
