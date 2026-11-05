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
from models.demos.qwen38_flash_next.tt.slots import SlotTable

ROWS, COLS = MESH_SHAPE
VOCAB = 64
ONE_M = 1 << 20


class RecordingModel:
    """Records prefill_slots / decode_slots and keeps the slot table like Qwen38FlashNextModel; the logits of chip
    slot s peak at s."""

    def __init__(self):
        self.rows, self.cols = ROWS, COLS
        self.slots = SlotTable(ROWS, COLS)
        self.prefills, self.decodes = [], []

    def prefill_slots(self, prompts):
        self.prefills.append({s: p.clone() for s, p in prompts.items()})
        self.slots.start(prompts)
        for s, p in prompts.items():
            self.slots.position[self.slots.chip(s)] = p.numel()
        return {s: torch.nn.functional.one_hot(torch.tensor(s), VOCAB).float() for s in prompts}

    def decode_slots(self, tokens, active):
        self.decodes.append((tokens.clone(), active.clone()))
        self.slots.position[active] += 1
        return torch.nn.functional.one_hot(torch.arange(ROWS * COLS), VOCAB).float().reshape(ROWS, COLS, VOCAB)


@pytest.fixture
def wrapper():
    return Qwen38FlashNextForCausalLM(RecordingModel(), per_lane=COLS)


def _prefill(wrapper, prompts, slots):
    """prompts: lists of token ids; vLLM right-pads the batch to its longest prompt."""
    tokens = torch.zeros(len(prompts), max(map(len, prompts)), dtype=torch.int32)
    for i, p in enumerate(prompts):
        tokens[i, : len(p)] = torch.tensor(p)
    return wrapper.prefill_forward(
        tokens,
        page_table=None,
        kv_cache=[],
        prompt_lens=[len(p) for p in prompts],
        start_pos=torch.zeros(len(prompts), dtype=torch.int32),
        empty_slots=slots,
    )


def test_prefill_puts_each_request_in_its_slot_without_padding(wrapper):
    logits = _prefill(wrapper, [[3, 4, 5], list(range(1, 201))], slots=[6, 29])
    [prompts] = wrapper.model.prefills
    # vLLM slot lane * 4 + i is chip (lane, i): 6 -> (1, 2) = chip slot 6, 29 -> (7, 1) = chip slot 29.
    assert sorted(prompts) == [6, 29]
    assert prompts[6].tolist() == [3, 4, 5] and prompts[29].tolist() == list(range(1, 201))
    # [k, 1, vocab] in call order.
    assert logits.shape == (2, 1, VOCAB) and logits[:, 0].argmax(-1).tolist() == [6, 29]


def test_slots_map_lanes_to_mesh_rows_with_fewer_slots_per_lane():
    """--max_num_seqs 2: vLLM slot lane * 2 + i is chip (lane, i)."""
    w = Qwen38FlashNextForCausalLM(RecordingModel(), per_lane=2)
    assert [w._chip_slot(s) for s in (0, 1, 2, 3, 15)] == [0, 1, 4, 5, 29]


def test_decode_steps_every_active_slot_at_its_position(wrapper):
    _prefill(wrapper, [[1] * 5, [2] * 9], slots=[0, 13])
    tokens = torch.zeros(32, 1, dtype=torch.int32)
    start = torch.full((32,), -1)
    tokens[0], tokens[13] = 7, 8
    start[0], start[13] = 5, 9

    logits = wrapper.decode_forward(tokens, start_pos=start)

    grid_tokens, active = wrapper.model.decodes[0]
    assert active.nonzero().tolist() == [[0, 0], [3, 1]]
    assert grid_tokens[0, 0] == 7 and grid_tokens[3, 1] == 8
    assert logits.shape == (32, 1, VOCAB) and logits[13, 0].argmax() == 13
    assert wrapper.model.slots.position[3, 1] == 10


def test_decode_rejects_a_position_the_model_is_not_at(wrapper, expect_error):
    _prefill(wrapper, [[1] * 5], slots=[2])
    start = torch.full((32,), -1)
    start[2] = 6
    with expect_error(RuntimeError, "at position 6, the model at 5"):
        wrapper.decode_forward(torch.zeros(32, 1, dtype=torch.int32), start_pos=start)


def test_prefill_rejects_a_resumed_prompt(wrapper, expect_error):
    with expect_error(ValueError, "position 0"):
        wrapper.prefill_forward(
            torch.zeros(1, 4, dtype=torch.int32),
            page_table=None,
            kv_cache=[],
            prompt_lens=[4],
            start_pos=torch.tensor([128]),
            empty_slots=[0],
        )


def test_warmup_leaves_no_user(wrapper):
    wrapper.warmup_model_prefill(kv_cache=[], enable_trace=False)
    wrapper.warmup_model_prefill(kv_cache=[], enable_trace=False)
    assert len(wrapper.model.prefills) == 1 and len(wrapper.model.decodes) == 1
    assert list(wrapper.model.prefills[0]) == [0] and wrapper.model.prefills[0][0].numel() == PREFILL_CHUNK
    assert not wrapper.model.slots.live.any()


def test_max_tokens_cover_the_lanes_requests():
    assert Qwen38FlashNextForCausalLM.get_max_tokens_all_users(max_model_len=1024, max_num_seqs=4) == 4096


def test_capabilities_declare_what_is_implemented():
    """Lane DP and model-owned RoPE (text only, no M-RoPE deltas); nothing else."""
    caps = dict(Qwen38FlashNextForCausalLM.model_capabilities)
    assert caps.pop("supports_tt_lane_dp") is True
    assert caps.pop("supports_model_owned_rope_deltas") is True
    assert caps and not any(caps.values()), caps


def test_served_max_position_follows_the_rope_parameters():
    """1M positions with the serving spec's YaRN --hf-overrides, the checkpoint's 262,144 without them."""
    assert served_max_position(ref.text_config(rope_parameters=ref.YARN_ROPE_PARAMETERS)) == ONE_M
    plain = ref.text_config(rope_parameters={**ref.YARN_ROPE_PARAMETERS, "rope_type": "default"})
    assert served_max_position(plain) == 262144


@pytest.mark.parametrize(("max_model_len", "expected"), [(1920, 1920), (2000, 2048), (ONE_M, ONE_M)])
def test_model_seq_len_is_whole_tiles_within_the_rope(max_model_len, expected):
    assert model_seq_len(max_model_len, ONE_M) == expected


@pytest.mark.parametrize("per_lane", [1, 4])
def test_serving_config_accepts_lane_dp_on_the_galaxy(per_lane):
    check_serving_config(MESH_SHAPE, 8 * per_lane, ONE_M, tt_data_parallel=8, max_position=ONE_M)


@pytest.mark.parametrize(
    ("mesh_shape", "max_batch_size", "max_seq_len", "tt_data_parallel", "match"),
    [
        ((4, 8), 8, 1024, 8, "mesh"),
        (MESH_SHAPE, 1, 1024, 1, "one lane per mesh row"),
        (MESH_SHAPE, 40, 1024, 8, "one lane per mesh row"),
        (MESH_SHAPE, 8, ONE_M + 1, 8, "max-model-len"),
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
    """vLLM's hf_config (with --hf-overrides) reaches Qwen38FlashNextModelArgs, the model runs one user per chip, and
    the per-lane slot count comes from the global batch."""
    seen = {}

    class Args:
        def __init__(self, mesh, **kwargs):
            seen.update(kwargs)

        def checkpoint(self):
            return None

        def weight_cache_path(self):
            return None

    def model(*args, **kwargs):
        seen["slot_users"] = kwargs.get("slot_users")
        return RecordingModel()

    monkeypatch.setenv("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    monkeypatch.setattr(qwen38_vllm, "Qwen38FlashNextModelArgs", Args)
    monkeypatch.setattr(qwen38_vllm, "Qwen38FlashNextModel", model)
    hf_config = ref.text_config(rope_parameters=ref.YARN_ROPE_PARAMETERS)

    wrapper = Qwen38FlashNextForCausalLM.initialize_vllm_model(hf_config, _Mesh(), 32, ONE_M, tt_data_parallel=8)

    assert seen["hf_config"] is hf_config and seen["slot_users"] is True
    assert seen["max_seq_len"] == ONE_M and seen["max_batch_size"] == 1
    assert wrapper.per_lane == 4
