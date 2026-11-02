# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen38FlashNextForCausalLM (the vLLM wrapper) on the host, with a recording stand-in model."""

import pytest
import torch

from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tt import qwen38_vllm
from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK
from models.demos.qwen38_flash_next.tt.qwen38_vllm import (
    MESH_SHAPE,
    Qwen38FlashNextForCausalLM,
    check_serving_config,
    model_seq_len,
    served_max_position,
)

ROWS = MESH_SHAPE[0]
VOCAB = 16
PAD = 15
ONE_M = 1 << 20


class RecordingModel:
    """Records prefill / decode inputs and tracks the position like Qwen38FlashNextModel; row r's logits peak at r."""

    def __init__(self):
        self.rows = ROWS
        self.position = 0
        self.prefills, self.decodes, self.valid_lens = [], [], []

    def _logits(self):
        out = torch.zeros(self.rows, VOCAB)
        out[torch.arange(self.rows), torch.arange(self.rows)] = 1.0
        return out

    def prefill(self, tokens, valid_len=None):
        self.prefills.append(tokens.clone())
        self.valid_lens.append(valid_len)
        self.position = tokens.shape[1] if valid_len is None else valid_len
        return self._logits()

    def decode(self, tokens):
        self.decodes.append(tokens.clone())
        self.position += 1
        return self._logits()

    def reset_state(self):
        self.position = 0


@pytest.fixture
def wrapper():
    return Qwen38FlashNextForCausalLM(RecordingModel(), pad_token_id=PAD)


def _prefill(wrapper, prompt, batch_len=None):
    tokens = torch.zeros(1, batch_len or len(prompt), dtype=torch.int32)
    tokens[0, : len(prompt)] = torch.tensor(prompt)
    return wrapper.prefill_forward(
        tokens, page_table=None, kv_cache=[], prompt_lens=[len(prompt)], start_pos=torch.tensor([0])
    )


def test_prefill_right_pads_the_prompt_masked_and_copies_it_to_every_row(wrapper):
    # vLLM right-pads the batch; only prompt_lens tokens are the prompt.
    logits = _prefill(wrapper, [3, 4, 5], batch_len=8)

    [rows] = wrapper.model.prefills
    assert rows.shape == (ROWS, PREFILL_CHUNK)
    expected = [3, 4, 5] + [PAD] * (PREFILL_CHUNK - 3)
    assert all(row == expected for row in rows.tolist())
    # The model is told where the prompt ends, so it keeps the padding out of the prompt and the decode state.
    assert wrapper.model.valid_lens == [3]
    # Row 0's logits only (the model owns its RoPE: no M-RoPE deltas), shaped [batch, seq, vocab] for the plugin's
    # host sampler.
    assert torch.is_tensor(logits) and logits.shape == (1, 1, VOCAB) and int(logits[0, -1].argmax()) == 0


def test_prefill_of_a_full_chunk_needs_no_padding(wrapper):
    _prefill(wrapper, list(range(PREFILL_CHUNK)))

    assert wrapper.model.prefills[0].tolist() == [list(range(PREFILL_CHUNK))] * ROWS
    assert wrapper.model.position == PREFILL_CHUNK


def test_decode_feeds_the_token_to_every_row(wrapper):
    _prefill(wrapper, [3, 4, 5])

    logits = wrapper.decode_forward(torch.tensor([[7]]), start_pos=torch.tensor([3]))

    assert wrapper.model.decodes[0].tolist() == [7] * ROWS
    assert logits.shape == (1, 1, VOCAB) and int(logits[0, -1].argmax()) == 0


def test_decode_rejects_a_position_the_model_is_not_at(wrapper, expect_error):
    _prefill(wrapper, [3, 4, 5])

    with expect_error(RuntimeError, "does not match"):
        wrapper.decode_forward(torch.tensor([[7]]), start_pos=torch.tensor([4]))


def test_decode_before_prefill_is_rejected(wrapper, expect_error):
    with expect_error(RuntimeError, "prefill first"):
        wrapper.decode_forward(torch.tensor([[7]]), start_pos=torch.tensor([0]))


def test_prefill_rejects_more_than_one_request(wrapper, expect_error):
    with expect_error(ValueError, "one request at a time"):
        wrapper.prefill_forward(torch.zeros(2, 4, dtype=torch.int32), page_table=None, kv_cache=[], prompt_lens=[4, 4])


def test_prefill_rejects_a_resumed_prompt(wrapper, expect_error):
    with expect_error(ValueError, "position 0"):
        wrapper.prefill_forward(
            torch.zeros(1, 4, dtype=torch.int32),
            page_table=None,
            kv_cache=[],
            prompt_lens=[4],
            start_pos=torch.tensor([128]),
        )


def test_warmup_leaves_no_sequence_running(wrapper):
    wrapper.warmup_model_prefill(kv_cache=[], enable_trace=False)
    wrapper.warmup_model_prefill(kv_cache=[], enable_trace=False)

    assert len(wrapper.model.prefills) == 1 and len(wrapper.model.decodes) == 1
    # The warmup compiles the padded prefill path that most prompts take.
    assert wrapper.model.valid_lens == [PREFILL_CHUNK - 1]
    assert wrapper.model.position == 0


def test_max_tokens_cover_one_request():
    assert Qwen38FlashNextForCausalLM.get_max_tokens_all_users(max_model_len=1024, max_num_seqs=1) == 1024


def test_capabilities_declare_what_is_implemented():
    """Model-owned RoPE (text only, no M-RoPE deltas) and nothing else: one request, prompts chunked by the model."""
    caps = dict(Qwen38FlashNextForCausalLM.model_capabilities)
    assert caps.pop("supports_model_owned_rope_deltas") is True
    assert caps and not any(caps.values()), caps


def test_served_max_position_follows_the_rope_parameters():
    """1M positions with the serving spec's YaRN --hf-overrides, the checkpoint's 262,144 without them."""
    assert served_max_position(ref.text_config(rope_parameters=ref.YARN_ROPE_PARAMETERS)) == ONE_M
    plain = ref.text_config(rope_parameters={**ref.YARN_ROPE_PARAMETERS, "rope_type": "default"})
    assert served_max_position(plain) == 262144


@pytest.mark.parametrize(
    ("max_model_len", "expected"),
    [(1920, 1920), (2000, 2048), (ONE_M - 1, ONE_M), (ONE_M, ONE_M)],
)
def test_model_seq_len_fits_the_padded_prefill(max_model_len, expected):
    assert model_seq_len(max_model_len) == expected


def test_serving_config_accepts_one_request_on_the_galaxy():
    check_serving_config(MESH_SHAPE, max_batch_size=1, max_seq_len=ONE_M, tt_data_parallel=1, max_position=ONE_M)


@pytest.mark.parametrize(
    ("mesh_shape", "max_batch_size", "max_seq_len", "tt_data_parallel", "match"),
    [
        ((4, 8), 1, 1024, 1, "mesh"),
        (MESH_SHAPE, 2, 1024, 1, "one request at a time"),
        (MESH_SHAPE, 1, 1024, 8, "one request at a time"),
        (MESH_SHAPE, 1, ONE_M + 1, 1, "max-model-len"),
    ],
)
def test_serving_config_rejects_what_it_cannot_serve(
    mesh_shape, max_batch_size, max_seq_len, tt_data_parallel, match, expect_error
):
    with expect_error(ValueError, match):
        check_serving_config(mesh_shape, max_batch_size, max_seq_len, tt_data_parallel, max_position=ONE_M)


class _Mesh:
    shape = MESH_SHAPE


def test_initialize_passes_the_served_config_to_the_model_args(monkeypatch):
    """vLLM's hf_config (with --hf-overrides) reaches Qwen38FlashNextModelArgs, which takes its RoPE from it instead
    of re-reading config.json; the model's length covers max_model_len."""
    seen = {}

    class Args:
        CKPT_DIR = "ckpt"

        def __init__(self, mesh, **kwargs):
            seen.update(kwargs)

        def checkpoint(self):
            return None

        def weight_cache_path(self):
            return None

    class Tokenizer:
        pad_token_id = PAD

    monkeypatch.setenv("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    monkeypatch.setattr(qwen38_vllm, "Qwen38FlashNextModelArgs", Args)
    monkeypatch.setattr(qwen38_vllm, "Qwen38FlashNextModel", lambda *a, **kw: RecordingModel())
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: Tokenizer())
    hf_config = ref.text_config(rope_parameters=ref.YARN_ROPE_PARAMETERS)

    wrapper = Qwen38FlashNextForCausalLM.initialize_vllm_model(hf_config, _Mesh(), 1, ONE_M)

    assert seen["hf_config"] is hf_config
    assert seen["max_seq_len"] == ONE_M and seen["max_batch_size"] == 1
    assert wrapper.pad_token_id == PAD
