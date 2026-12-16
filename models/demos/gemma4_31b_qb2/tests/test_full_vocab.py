# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Gemma4 QB2 adapter sampling and trace ownership without a device."""

from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

import ttnn
from models.common.sampling import vocab_sampler
from models.common.sampling.tt_sampling import TTSampling
from models.demos.gemma4_31b_qb2.tt import generator, generator_vllm
from models.demos.gemma4_31b_qb2.tt.generator import CacheState, Gemma4Generator
from models.demos.gemma4_31b_qb2.tt.generator_vllm import Gemma4ForCausalLM


def make_adapter(monkeypatch, mode="all", supported=True):
    gen = Gemma4Generator.__new__(Gemma4Generator)
    gen.mesh = SimpleNamespace(get_num_devices=lambda: 4)
    gen.model = SimpleNamespace(config=SimpleNamespace(vocab_size=262144), tensor=Mock())
    gen.max_seq_len = 262144
    gen.traces = {}
    gen.counters = Counter()
    gen.sampler = TTSampling.__new__(TTSampling)
    gen.sampler.max_top_k = 32
    gen.sampler.ttnn_sampler = None
    gen.sampler.log_probs_calculator = Mock(enable_log_probs=False)
    gen._refresh = Mock()
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setattr(generator_vllm, "build_generator", lambda *a, **kw: gen)
    config = SimpleNamespace(additional_config={"tt": {"sample_on_device_mode": mode}})
    monkeypatch.setattr(vocab_sampler, "_current_vllm_config", lambda: None if mode == "standalone" else config)

    class State(vocab_sampler.SamplingState):
        def __init__(self, device, *, short, shard_width, vocab_size):
            assert shard_width == 65536 and vocab_size == 262144
            self._short = short
            self.update = Mock()
            self.check_errors = Mock()
            self.read_rng_state = Mock()

        @staticmethod
        def supports_layout(*a, **kw):
            return supported

        def for_warmup(self):
            return Mock(short=self.short)

    monkeypatch.setattr(vocab_sampler, "SamplingState", State)
    hf = SimpleNamespace(text_config=SimpleNamespace(hidden_size=5376, num_hidden_layers=60))
    return Gemma4ForCausalLM.initialize_vllm_model(hf, gen.mesh, 4)


@pytest.mark.parametrize("mode,supported", [("standalone", True), (None, True), ("all", False)])
def test_bounded_sampling_without_device_mode_or_supported_layout(monkeypatch, mode, supported, expect_error):
    log = Mock()
    monkeypatch.setattr(generator_vllm, "log_sampler_selection", log)
    adapter = make_adapter(monkeypatch, mode, supported)
    log.assert_called_once()
    assert log.call_args.args[1:3] == (None if mode == "standalone" else mode, "bounded")
    assert log.call_args.args[3]
    assert adapter.model_capabilities["max_device_top_k"] == 32
    assert adapter.generator.sampler.ttnn_sampler is None
    with expect_error(ValueError, "top_k"):
        adapter.generator.configure_sampling(top_k=65)


@pytest.mark.parametrize("mode", ["all", "decode_only"])
def test_wide_k_seeds_and_trace_switch_without_reset(monkeypatch, mode):
    adapter = make_adapter(monkeypatch, mode)
    assert "max_device_top_k" not in adapter.model_capabilities
    assert Gemma4ForCausalLM.model_capabilities["max_device_top_k"] == 32
    gen = adapter.generator
    params = SimpleNamespace(
        top_k=[65, 0, -1, 1],
        top_p=0.9,
        temperature=0.75,
        seed=[42, 42, (1 << 32) + 42, None],
        presence_penalty=0,
        frequency_penalty=0,
        repetition_penalty=1,
        enable_log_probs=False,
    )
    gen.configure_sampling(batch=4, **adapter._sampling(params, 4, torch.tensor([13, 13, 22, -1])))
    wide = gen.sampler.ttnn_sampler
    assert not wide.state.short
    controls = wide.state.update.call_args.kwargs
    assert controls["top_k"] == params.top_k + [1] * 28
    assert controls["temperature"] == [0.75] * 3 + [0.0] * 29
    assert controls["counters"] == [13, 13, 22] + [0] * 29
    assert controls["active"] == [True] * 3 + [False] * 29
    seeds = controls["seeds"]
    assert seeds[0] == seeds[1] and seeds[0] != seeds[2]
    counters = [108, 108, 117] + [0] * 29
    wide.state.read_rng_state.return_value = (seeds, counters)
    params.top_k = [32, 64, 1, 1]
    gen.configure_sampling(batch=4, **adapter._sampling(params, 4, None, reset_seed=False))
    assert wide.state.short
    updated = wide.state.update.call_args.kwargs
    assert updated["seeds"] == seeds and updated["counters"] == counters
    assert updated["active"] == controls["active"]
    gen._refresh.assert_not_called()


def test_min_p_pads_unused_rows_and_clears_on_omission(monkeypatch):
    adapter = make_adapter(monkeypatch, "decode_only")
    gen = adapter.generator
    params = SimpleNamespace(
        top_k=[32, 100],
        top_p=1.0,
        temperature=0.75,
        seed=42,
        presence_penalty=0,
        frequency_penalty=0,
        repetition_penalty=1,
        enable_log_probs=False,
        min_p=torch.tensor([0.125, 0.5, 0.75]),
    )
    gen.configure_sampling(batch=2, **adapter._sampling(params, 2, [13, 22]))
    wide = gen.sampler.ttnn_sampler
    assert wide.state.update.call_args.kwargs["min_p"] == [0.125, 0.5] + [0.0] * 30

    del params.min_p
    gen.configure_sampling(batch=2, **adapter._sampling(params, 2, [14, 23]))
    assert wide.state.update.call_args.kwargs["min_p"] == [0.0] * 32


def test_sampling_trace_lifecycle(monkeypatch):
    gen = make_adapter(monkeypatch).generator
    gen._upload = Mock()
    gen._model_step = Mock()
    gen._read_tokens = Mock(return_value=torch.tensor([42]))
    monkeypatch.setattr(generator, "corruptible_allocation_scope", nullcontext)
    sample = Mock()
    monkeypatch.setattr("ttnn._full_vocab_sampling.sample_full_vocab", sample)
    for name in (
        "synchronize_device",
        "end_trace_capture",
        "execute_trace",
        "release_trace",
        "copy",
        "reshape",
        "plus_one",
    ):
        monkeypatch.setattr(ttnn, name, Mock())
    monkeypatch.setattr(ttnn, "begin_trace_capture", Mock(side_effect=[10, 11, 12]))
    monkeypatch.setattr(ttnn, "CONFIG", SimpleNamespace(enable_comparison_mode=True))
    state = CacheState([], {}, 4, 128)
    result = gen.sample_prefill_outputs([Mock()], state, dict(top_k=65, top_p=0.9, seed=10, seed_positions=9))
    assert result.item() == 42
    wide = gen.sampler.ttnn_sampler
    entry = gen._entry(state)
    assert [c.args[1] for c in sample.call_args_list] == [
        wide.warmup[False],
        wide.warmup[True],
        wide.states[False],
        wide.states[True],
    ]
    assert all(c.kwargs["output_tensor"] is entry["tokens"] for c in sample.call_args_list)
    entry["remaining_steps"] = 2
    gen.configure_sampling(batch=4, top_k=32, top_p=0.9)
    wide.states[False].check_errors.assert_called_once_with()
    ttnn.CONFIG.enable_comparison_mode = False
    gen.replay(entry)
    wide.states[True].check_errors.assert_not_called()
    gen.replay(entry, sample=False)
    assert ttnn.execute_trace.call_args_list == [call(gen.mesh, i, cq_id=0, blocking=False) for i in (11, 10, 12, 10)]
    assert gen.counters["sampling_replays"] == 2
    ttnn.plus_one.assert_not_called()
    gen.close()
    assert ttnn.release_trace.call_args_list == [call(gen.mesh, i) for i in (10, 11, 12)]
    assert not gen.traces
