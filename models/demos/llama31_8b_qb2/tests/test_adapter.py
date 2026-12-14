# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host checks for scheduler placement without constructing a device model."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from models.demos.llama31_8b_qb2.tt.generator_vllm import LlamaForCausalLM


def test_prefill_maps_scheduler_slots_to_int32_device_inputs():
    generator = SimpleNamespace(
        mesh_device=None,
        max_batch_size=32,
        refresh_decode_inputs=Mock(),
        prefill_forward=Mock(),
    )
    adapter = LlamaForCausalLM(generator)
    adapter.prefill_forward(
        torch.tensor([[2, 3, 4], [5, 6, 0]]),
        torch.tensor([[7], [8]], dtype=torch.int32),
        kv_cache=(),
        prompt_lens=[3, 2],
        empty_slots=[5, 9],
    )
    _, positions = generator.refresh_decode_inputs.call_args.args
    table = generator.refresh_decode_inputs.call_args.kwargs["page_table"]
    assert positions.dtype == torch.int32
    assert positions[5].item() == 3 and positions[9].item() == 2
    assert (positions >= 0).sum().item() == 2
    assert table[5, 0].item() == 7 and table[9, 0].item() == 8
    assert generator.prefill_forward.call_args.kwargs["slots"] == [5, 9]


@pytest.mark.parametrize("reset_batch", [False, True])
def test_decode_rejects_legacy_input_contract_before_changing_state(reset_batch, expect_error):
    generator = Mock(mesh_device=None, max_batch_size=32)
    adapter = LlamaForCausalLM(generator)
    with expect_error(TypeError, "requires reload_inputs"):
        adapter.decode_forward(None, None, None, None, reset_batch=reset_batch)
    assert not generator.mock_calls


def test_device_sampling_keeps_wide_k_and_absolute_draw_positions(monkeypatch):
    from models.common.sampling import vocab_sampler
    from models.demos.llama31_8b_qb2.tt import generator_vllm
    from models.demos.llama31_8b_qb2.tt.generator import LlamaGenerator, QB2Sampling

    generator = LlamaGenerator.__new__(LlamaGenerator)
    generator.max_batch_size = 32
    generator.mesh_device = SimpleNamespace(get_num_devices=lambda: 4)
    generator.model = SimpleNamespace(vocab_size=128256, padded_vocab_size=131072, supported_context=131072)
    generator.sampler = QB2Sampling.__new__(QB2Sampling)
    generator.sampler.max_top_k = 32
    generator.sampler.ttnn_sampler = None
    generator.sampler.log_probs_calculator = Mock(enable_log_probs=False)
    generator.sampling_mode = "split"
    generator._copy = Mock()
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setattr(generator_vllm, "LlamaGenerator", lambda *a, **kw: generator)
    config = SimpleNamespace(additional_config={"tt": {"sample_on_device_mode": "all"}})
    monkeypatch.setattr(vocab_sampler, "_current_vllm_config", lambda: config)

    class State:
        def __init__(self, device, *, short, **kwargs):
            self.short = short
            self.update = Mock()
            self.read_rng_state = Mock()

        def for_warmup(self):
            return Mock()

        @staticmethod
        def short_eligible(*, top_k, temperature):
            return all(1 <= k <= 64 for k in top_k)

    monkeypatch.setattr(generator_vllm.ttnn, "SamplingState", State)
    hf = SimpleNamespace(vocab_size=128256, hidden_size=4096)
    adapter = LlamaForCausalLM.initialize_vllm_model(hf, generator.mesh_device, 32)
    params = SimpleNamespace(top_k=[65, 0] + [32] * 30, temperature=1.0, top_p=0.9, seed=42)
    wide = generator.sampler.ttnn_sampler
    assert wide is not None
    adapter._sampling(params, torch.arange(32))
    assert not wide.state.short
    controls = wide.state.update.call_args.kwargs
    assert controls["top_k"] == params.top_k
    assert len(set(controls["seeds"])) == 1 and 1_000_000 < controls["seeds"][0] < 0xFFFFFFFF
    assert controls["counters"] == list(range(32))
    mode = generator.sampling_mode
    params.top_k = 32
    params.seed = [42, (1 << 32) + 42] + [42] * 30
    adapter._sampling(params, torch.arange(32) + 1)
    assert wide.state.short and mode != generator.sampling_mode
    assert wide.state.update.call_args.kwargs["counters"] == list(range(1, 33))
    seeds = wide.state.update.call_args.kwargs["seeds"]
    assert seeds[0] == controls["seeds"][0] and seeds[0] != seeds[1]
    generator._copy.assert_not_called()

    # A parameter-only reload can switch traces while host positions are stale.
    previous = wide.state
    previous.read_rng_state.return_value = (seeds, [108] * 32)
    params.top_k = 65
    adapter._sampling(params, torch.zeros(32), reset_state=False)
    assert wide.state is not previous and not wide.state.short
    assert wide.state.update.call_args.kwargs["seeds"] == seeds
    assert wide.state.update.call_args.kwargs["counters"] == [108] * 32
