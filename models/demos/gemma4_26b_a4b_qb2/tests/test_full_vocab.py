# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise common sampling controls through the dedicated Gemma 4 A4B adapter."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import ttnn
from models.common.sampling import vocab_sampler
from models.common.sampling.generator import SamplingParams
from models.common.sampling.tt_sampling import TTSampling
from models.demos.gemma4_26b_a4b_qb2.tt import generator_vllm
from models.demos.gemma4_26b_a4b_qb2.tt.generator import Gemma4Generator, _Gemma4SamplingGenerator


def make_adapter(monkeypatch, mode, supported=True):
    gen = object.__new__(Gemma4Generator)
    gen.mesh = SimpleNamespace(shape=(1, 4), get_num_devices=lambda: 4)
    gen.model = Mock(layer_indices=[0])
    gen.host_sampling = gen.prefill_trace_enabled = False
    gen.prefill_prepared = gen.trace_id = None
    gen._release_trace = Mock()
    gen.decode_forward = Mock()
    gen.prefill_forward = Mock()
    gen.sample_prefill = Mock(return_value=torch.zeros(1, 32))
    gen._read_logits = Mock(return_value=torch.zeros(1, 32))
    gen.sampler = sampler = object.__new__(_Gemma4SamplingGenerator)
    sampler.mesh_device = gen.mesh
    sampler._trace_states = {}
    sampler._penalties_active = False
    sampler.tt_penalties = Mock()
    sampler.tt_sampling = tt = object.__new__(TTSampling)
    tt._sampling_dp = 1
    tt.sub_core_grids = tt.ttnn_sampler = None
    tt.vocab_size = tt.padded_vocab_size = 262144
    tt.max_top_k = tt.max_batch_size = 32
    tt.log_probs_calculator = Mock(enable_log_probs=False, _use_topk_logprobs=False)

    class State(ttnn.SamplingState):
        def __init__(self, device, *, short, **kwargs):
            self._short = short
            self.update = Mock()

        def for_warmup(self):
            return Mock(short=self.short)

        @staticmethod
        def supports_layout(*a, **kw):
            return supported

    monkeypatch.setattr(ttnn, "SamplingState", State)
    monkeypatch.setattr(ttnn, "get_device_tensors", lambda value: [value])
    monkeypatch.setattr(ttnn, "to_torch", lambda value: value)
    monkeypatch.setattr(generator_vllm, "Gemma4Generator", lambda *a, **kw: gen)
    monkeypatch.setenv("GEMMA4_26B_ALLOW_HOST_SAMPLING", "1")
    config = SimpleNamespace(additional_config={"tt": {"sample_on_device_mode": mode}})
    monkeypatch.setattr(vocab_sampler, "_current_vllm_config", lambda: None if mode == "standalone" else config)
    hf = SimpleNamespace(hidden_size=2816, num_hidden_layers=30)
    return generator_vllm.Gemma4ForCausalLM.initialize_vllm_model(hf, gen.mesh, 4, 2048)


@pytest.mark.parametrize("mode,supported", [("standalone", True), (None, True), ("all", False)])
def test_original_bound_without_device_mode_or_supported_layout(monkeypatch, mode, supported):
    adapter = make_adapter(monkeypatch, mode, supported)
    assert adapter.model_capabilities["max_device_top_k"] == 32
    assert adapter.generator.sampler.tt_sampling.ttnn_sampler is None
    assert adapter.generator._validate_sampling(SamplingParams(1.0, 65, 0.9)).top_k[0] == 32


@pytest.mark.parametrize("mode", ["all", "decode_only"])
def test_wide_k_row_movement_and_counter_reset(monkeypatch, mode):
    adapter = make_adapter(monkeypatch, mode)
    assert "max_device_top_k" not in adapter.model_capabilities
    assert type(adapter).model_capabilities["max_device_top_k"] == 32
    gen = adapter.generator
    wide = gen.sampler.tt_sampling.ttnn_sampler
    tables = [torch.zeros(4, 64, dtype=torch.int32)]
    params = SamplingParams([0.75], [65], [0.9], seed=[42])
    adapter.prefill_forward(
        torch.ones(1, 8, dtype=torch.int64),
        None,
        object(),
        [8],
        page_tables_per_layer=tables,
        sampling_params=params if mode == "all" else None,
    )
    if mode == "all":
        assert wide.state.update.call_args.kwargs["counters"][0] == 7
        gen.sample_prefill.assert_called_once()
    else:
        wide.state.update.assert_not_called()
        gen.sample_prefill.assert_not_called()

    def decode(positions, params, reset=True):
        adapter.decode_forward(
            torch.ones(4, 1, dtype=torch.int64),
            torch.tensor(positions),
            None,
            object(),
            page_tables_per_layer=tables,
            sampling_params=params,
            reset_batch=reset,
            read_from_device=False,
        )

    params = SamplingParams([0.75, 0, 0.75, 0.75], [65, 1, 0, -1], [0.9] * 4, seed=[42, None, 42, (1 << 32) + 42])
    decode([8, -1, 8, 24], params)
    update = wide.state.update
    initial = update.call_args.kwargs
    assert not wide.state.short
    assert initial["top_k"][:4] == [65, 1, 0, 0]
    assert initial["counters"][:4] == [8, 0, 8, 24]
    assert initial["active"] == [True, False, True, True] + [False] * 28
    seeds = initial["seeds"]
    assert seeds[0] == seeds[2] and seeds[0] != seeds[3]
    update.reset_mock()
    decode([8, -1, 8, 24], params, reset=False)
    update.assert_not_called()
    decode([9, -1, 9, 25], params)
    assert update.call_args.kwargs["counters"][:4] == [9, 0, 9, 25]
    decode([26, 10, -1, -1], SamplingParams([0.75] * 2, [64, 32], [0.9] * 2, seed=[(1 << 32) + 42, 42]))
    assert wide.state.short
    moved = wide.state.update.call_args.kwargs
    assert moved["seeds"][:2] == [seeds[3], seeds[0]]
    assert moved["counters"][:2] == [26, 10]


def test_decode_precompile_capture_and_replay_keep_public_tokens(monkeypatch):
    from contextlib import nullcontext

    from models.common.sampling import generator as common

    gen = make_adapter(monkeypatch, "all").generator
    gen.counters = {}
    gen.tokens, gen.positions, gen.cache_positions = object(), object(), object()
    gen._forward = Mock(side_effect=[object(), object()])
    gen._format_tokens = Mock()
    sampler = gen.sampler
    sampler.bind_public_tokens(gen.tokens, object())
    sampler.format_public_tokens = Mock()
    sampler._active_trace_bucket = None
    sampler.cq_id = 0
    gen.configure_sampling(SamplingParams(1.0, 64, 0.9, seed=42), seed_offsets=[8])
    wide = sampler.tt_sampling.ttnn_sampler
    observed = []

    def sample(logits, *, tt_out_tok, **kwargs):
        assert tt_out_tok is gen.tokens
        observed.append(wide.state)
        return tt_out_tok, None

    monkeypatch.setattr(common.trace_allocation_tracker, "corruptible_allocation_scope", nullcontext)
    monkeypatch.setattr(TTSampling, "__call__", lambda self, *args, **kw: sample(*args, **kw))
    monkeypatch.setattr(ttnn, "begin_trace_capture", Mock(side_effect=[10, 11, 12]))
    for name in ("clone", "copy", "synchronize_device", "end_trace_capture", "execute_trace", "release_trace"):
        monkeypatch.setattr(ttnn, name, Mock())
    gen._capture()
    assert observed == [wide.warmup[False], wide.warmup[True], wide.states[False], wide.states[True]]
    assert sampler.format_public_tokens.call_count == 4
    assert wide.state.short
    gen._replay()
    gen.configure_sampling(SamplingParams(1.0, 65, 0.9, seed=42), seed_offsets=[9], _reuse_trace=True)
    gen._replay()
    assert [c.args[1] for c in ttnn.execute_trace.call_args_list] == [10, 12, 10, 11]
    sampler.reset_trace()
    assert [c.args[1] for c in ttnn.release_trace.call_args_list] == [11, 12]
