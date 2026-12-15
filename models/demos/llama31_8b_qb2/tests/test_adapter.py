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


def test_warmup_records_both_sampling_programs_before_serving(monkeypatch):
    from collections import Counter

    from models.demos.llama31_8b_qb2.tt import generator as qb

    generator = qb.LlamaGenerator.__new__(qb.LlamaGenerator)
    states = {short: Mock() for short in (False, True)}
    warmup = {short: Mock() for short in (False, True)}
    wide = SimpleNamespace(states=states, warmup=warmup, state=states[True])
    generator.sampler = SimpleNamespace(ttnn_sampler=wide)
    generator.sampling_mode = "short"
    generator.decode_execution_batch = 32
    generator.decode_family_states = {32: (Mock(), Mock(), Mock())}
    generator.model_traces = {}
    generator.sampling_traces = {}
    generator.compiled_decode_graphs = set()
    generator.trace_cache_signature = None
    generator.stats = Counter()
    generator.mesh_device = Mock()
    generator.logits = Mock()
    generator.tokens = Mock()
    generator.history_index = Mock()
    generator.release_traces = Mock()
    generator._model_step = Mock()
    generator._read_replicated = Mock()
    generator._copy = Mock()
    called = []
    generator._sample_step = lambda: called.append(wide.state)

    def capture(operation):
        operation()
        return len(called)

    generator._capture_trace = capture
    monkeypatch.setattr(qb.ttnn, "clone", Mock())
    monkeypatch.setattr(qb.ttnn, "synchronize_device", Mock())
    monkeypatch.setattr(qb.ttnn, "copy", Mock())
    generator._prepare_decode_traces((), ())
    assert called == [warmup[False], warmup[True], states[False], states[True]]
    assert wide.state is states[True]
    ids = generator.sampling_traces.copy()
    assert ids.keys() == {"short", "general"}
    generator.sampling_mode = "general"
    wide.state = states[False]
    generator._prepare_decode_traces((), ())
    assert generator.sampling_traces == ids
    generator.release_traces.assert_called_once()
    execute = Mock()
    monkeypatch.setattr(qb.ttnn, "execute_trace", execute)
    monkeypatch.setattr(qb.ttnn, "CONFIG", SimpleNamespace(enable_comparison_mode=True))
    generator.replay_sampling()
    execute.assert_called_once_with(generator.mesh_device, ids["general"], cq_id=0, blocking=False)
    states[False].check_errors.assert_called_once_with()
    states[True].check_errors.assert_not_called()
