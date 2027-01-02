# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import torch

from models.autoports.aleph_alpha_kolibri_1_bf16.tt import generator_vllm


def test_prefill_continuation_uses_new_sampling_seed(monkeypatch):
    random_seed = Mock(return_value=333)
    monkeypatch.setattr(generator_vllm.secrets, "randbelow", random_seed)
    generator = SimpleNamespace(
        batch_size=2,
        traces={},
        counters={},
        set_sampling=Mock(),
        prefill_forward=Mock(return_value=torch.zeros(2, dtype=torch.int32)),
    )
    adapter = generator_vllm.KolibriForCausalLM()
    adapter.generator = generator
    adapter._prepare = Mock(return_value=generator)
    adapter._tables = Mock()
    adapter.event = Mock()
    tokens = torch.zeros((2, 12), dtype=torch.int32)

    adapter.prefill_forward(
        tokens,
        empty_slots=[1, 0],
        start_pos=torch.tensor([0, 0]),
        prompt_lens=torch.tensor([4, 4]),
        sampling_params=SimpleNamespace(top_k=4, top_p=0.9, temperature=0.8, seed=[111, None]),
    )
    assert generator.set_sampling.call_args.kwargs["seed"] == [333, 111]
    assert generator.set_sampling.call_args.kwargs["seed_offset"] == [3, 3]

    adapter.prefill_forward(
        tokens,
        empty_slots=[1, 0],
        start_pos=torch.tensor([4, 4]),
        prompt_lens=torch.tensor([12, 8]),
        sampling_params=SimpleNamespace(top_k=4, top_p=0.9, temperature=0.8, seed=[0, None]),
    )
    assert generator.set_sampling.call_args.kwargs["seed"] == [333, 0]
    assert generator.set_sampling.call_args.kwargs["seed_offset"] == [7, 11]
    random_seed.assert_called_once_with(1000000)
