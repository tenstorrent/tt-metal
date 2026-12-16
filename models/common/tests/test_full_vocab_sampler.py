# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check model sampling controls and trace lifetime without hardware."""

import math
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from models.common.sampling import SamplingGenerator, SamplingParams, format_sampling_params, vocab_sampler


@pytest.fixture
def sampler(monkeypatch):
    state = Mock()
    state.side_effect = lambda *a, short, **k: Mock(short=short)
    state.short_eligible.side_effect = lambda top_k, temperature: all(
        t == 0 or 0 < k <= 64 for k, t in zip(top_k, temperature, strict=True)
    )
    monkeypatch.setattr(vocab_sampler, "ttnn", Mock())
    monkeypatch.setattr(vocab_sampler, "SamplingState", state)
    monkeypatch.setattr(vocab_sampler, "sample_full_vocab", Mock())
    return vocab_sampler.FullVocabSampler(Mock(get_num_devices=lambda: 2), 128256, 128256)


@pytest.mark.parametrize("k", [0, 32, 65, 128256])
def test_positive_top_p_underflow_keeps_only_first_maximum(sampler, k):
    p = torch.tensor([1e-46, 0.75], dtype=torch.float32).tolist()
    assert p[0] == 0
    params = SamplingParams(temperature=[1.0, 1.0], top_p=p, top_k=[k, 32])
    fmt = format_sampling_params(params, 32, clamp_top_k=False)
    sampler.set_params(fmt.top_k, fmt.top_p, fmt.temperature)
    sampler.prepare(None, [0, 1])
    controls = sampler.state.update.call_args.kwargs
    assert sampler.state.short
    assert controls["top_k"][:2] == [1, 32]
    assert controls["top_p"][:2] == [1.0, 0.75]
    assert controls["temperature"][:2] == [0.0, 1.0]


def test_batched_prefill_without_min_p_clears_previous_thresholds(sampler):
    """A plugin prefill without a min_p field acquires a scalar default during scatter."""
    from models.common.sampling import scatter_sampling_params_to_slots

    @dataclass
    class PrefillParams:
        temperature: list[float]
        top_k: list[int]
        top_p: list[float]

    params = PrefillParams([1.0] * 32, [32, 100] + [1] * 30, [1.0] * 32)
    batch = scatter_sampling_params_to_slots(params, [3, 5])
    for threshold, expected in [(0.05, 0.05), (batch.min_p, 0.0)]:
        sampler.set_params(batch.top_k, batch.top_p, batch.temperature, min_p=threshold)
        sampler.prepare(None, [3, 5], prefill=True)
        controls = sampler.state.update.call_args.kwargs
        assert controls["min_p"] == [expected] * 32
        assert controls["top_k"][3] == 32
        assert controls["top_k"][5] == 100


def test_bounded_generator_rejects_nonzero_min_p_before_legacy_reset(expect_error):
    sg = SamplingGenerator.__new__(SamplingGenerator)
    sg.tt_sampling = Mock(ttnn_sampler=None, full_vocab_enabled=False, force_argmax_sampling=True)
    sg._penalties_active = False
    with expect_error(ValueError, "Nonzero min_p requires FullVocabSampler"):
        sg.reset_sampling_params(SamplingParams(temperature=1.0, top_k=32, top_p=1.0, min_p=0.05))
    sg.tt_sampling.reset_params.assert_not_called()

    for threshold in (None, 0.0):
        sg.reset_sampling_params(SamplingParams(temperature=1.0, top_k=1, top_p=1.0, min_p=threshold))
        sg.tt_sampling.reset_params.assert_called_once()
        assert "min_p" not in sg.tt_sampling.reset_params.call_args.kwargs
        sg.tt_sampling.reset_params.reset_mock()


def test_bounded_sampler_rejects_nonzero_min_p_in_any_row(expect_error):
    from models.common.sampling import TTSampling

    sampler = TTSampling.__new__(TTSampling)
    sampler.ttnn_sampler = None
    sampler.max_top_k = 32
    sampler._allow_force_argmax_sampling = True
    sampler.log_probs_calculator = Mock(enable_log_probs=False)
    with expect_error(ValueError, "Nonzero min_p requires FullVocabSampler"):
        sampler.reset_params(k=[32, 32], p=[1.0, 1.0], temp=[1.0, 1.0], min_p=[0.0, 0.05])

    for threshold in (None, 0.0, [0.0, 0.0]):
        sampler.reset_params(k=[1, 1], p=[1.0, 1.0], temp=[1.0, 1.0], min_p=threshold)
        assert sampler.force_argmax_sampling


def test_min_p_reuses_controls_and_clears_on_reload(sampler):
    params = SamplingParams(temperature=[0.5, 1.0], top_k=32, top_p=1.0, min_p=[0.5, 0.125])
    fmt = format_sampling_params(params, 32, clamp_top_k=False)
    sampler.set_params(fmt.top_k, fmt.top_p, fmt.temperature, min_p=fmt.min_p)
    sampler.prepare(None, [0, 1])
    state = sampler.state
    assert state.short
    assert state.update.call_args.kwargs["min_p"] == [0.5, 0.125] + [0.0] * 30
    sampler.prepare(None, [0, 1])
    state.update.assert_called_once()
    sampler.set_params(fmt.top_k, fmt.top_p, fmt.temperature)
    sampler.prepare(None, [0, 1])
    assert sampler.state is state
    assert state.update.call_args.kwargs["min_p"] == [0.0] * 32


def test_python_top_p_underflow_at_fp32_boundary(sampler):
    # A Python float can reach the sampler before any FP32 conversion.
    half = 2.0**-150
    above = math.nextafter(half, math.inf)
    sampler.set_params([65] * 32, [1e-46, half, above] + [1.0] * 29, [1.0] * 32)
    sampler.prepare(None, [0, 1, 2])

    controls = sampler.state.update.call_args.kwargs
    assert controls["top_k"][:3] == [1, 1, 65]
    assert controls["top_p"][:3] == [1.0, 1.0, above]
    assert controls["temperature"][:3] == [0.0, 0.0, 1.0]


def test_unset_mode_leaves_device_sampler_unallocated(monkeypatch):
    monkeypatch.setattr(vocab_sampler, "_current_vllm_config", lambda: SimpleNamespace(additional_config={"tt": {}}))
    model = Mock(_supports_on_device_sampling=True)
    adapter = SimpleNamespace(model_capabilities={"max_device_top_k": 32})
    log = Mock()
    monkeypatch.setattr(vocab_sampler, "log_sampler_selection", log)
    vocab_sampler.configure_vllm_sampling(adapter, [model], 32)
    model.sampling.enable_full_vocab_sampling.assert_not_called()
    assert adapter.model_capabilities == {"max_device_top_k": 32}
    assert log.call_args.args[1:3] == (None, "host")


@pytest.mark.parametrize("k", [-1, 0, 33, 64, 65, 128256])
def test_decode_controls_preserve_k_and_skip_steady_uploads(sampler, k):
    params = SamplingParams(temperature=[0.0, 0.5], top_p=[1.0, 0.9], top_k=[0, k])
    assert format_sampling_params(params, 32).top_k[:2] == [1, 32]
    fmt = format_sampling_params(params, 32, clamp_top_k=False)
    sampler.set_params(fmt.top_k, fmt.top_p, fmt.temperature)
    sampler.prepare(list(range(32)), [0, 1])
    assert sampler.state.short == (1 <= k <= 64)
    cmd = sampler.state.update.call_args.kwargs
    assert cmd["temperature"][:2] == [0, 0.5]
    assert cmd["top_k"][:2] == [1, max(k, 0)]
    assert cmd["top_p"][:2] == [1, 0.9]
    assert cmd["active"] == [True, True] + [False] * 30
    assert cmd["seeds"] == list(range(32))
    assert cmd["counters"] == [0] * 32
    sampler.prepare([0xFFFFFFFF] * 32, [0, 1])
    sampler.prepare(None, [0, 1])
    sampler.state.update.assert_called_once()
    sampler.prepare(None, [1])
    assert sampler.state.update.call_args.kwargs["active"] == [False, True] + [False] * 30
    sampler.prepare([421] * 32, [1])
    assert sampler.state.update.call_args.kwargs["active"] == [False, True] + [False] * 30
    assert sampler.state.update.call_args.kwargs["seeds"] == [421] * 32


@pytest.mark.parametrize("traced", [False, True])
def test_direct_sample_uploads_pending_controls_before_trace_selection(sampler, traced):
    sg = SamplingGenerator.__new__(SamplingGenerator)
    sg.tt_sampling = SimpleNamespace(ttnn_sampler=sampler, force_argmax_sampling=False)
    sg._penalties_active = False
    sg._active_trace_bucket, sg._trace_states = None, {}
    sg._run_sampling = Mock(return_value=(None, None))
    sg.capture_trace, sg._execute_trace = Mock(), Mock(return_value=(None, None))
    sampler.set_params([64] * 32, [0.8] * 32, [2.0] * 32)
    sg.sample(Mock(), enable_trace=traced)
    assert sampler.state.short
    assert sampler.state.update.call_args.kwargs["temperature"] == [0.5] * 32
    if traced:
        assert sg._execute_trace.call_args.args[0].full_vocab_short


def test_prefill_uses_one_program_and_decode_can_switch(sampler):
    for k in (64, 65, 64):
        sampler.set_params([k] * 32, [1] * 32, [1] * 32)
        sampler.prepare(None, None, prefill=True)
        assert not sampler.state.short
        assert all(sampler.state.update.call_args.kwargs["active"])
        sampler.set_params([k] * 32, [1] * 32, [1] * 32)
        sampler.prepare(None, [3])
        assert sampler.state.short == (k == 64)
        assert sampler.state.update.call_args.kwargs["active"] == [i == 3 for i in range(32)]


def test_warmup_does_not_consume_request_draws(sampler, expect_error):
    sg = SamplingGenerator.__new__(SamplingGenerator)
    sg.tt_sampling = SimpleNamespace(ttnn_sampler=sampler)
    sg._penalties_active = False
    sg._run_sampling = Mock(side_effect=RuntimeError("compile error"))
    original = sampler.state
    with expect_error(RuntimeError, "compile error"):
        sg.precompile(Mock())
    assert sampler.state is original
    sg._run_sampling = lambda *a, **k: sampler.sample(Mock(), None)
    sg.precompile(Mock())
    assert vocab_sampler.sample_full_vocab.call_args.args[1] is sampler.warmup[False]
    assert sampler.state is original


def test_shared_trace_keys_replay_and_reject_stale_buffers(sampler, monkeypatch, expect_error):
    from models.common.sampling import generator

    runtime = Mock()
    monkeypatch.setattr(generator, "ttnn", runtime)
    sg = SamplingGenerator.__new__(SamplingGenerator)
    sg.tt_sampling = SimpleNamespace(ttnn_sampler=sampler, force_argmax_sampling=False)
    sg._penalties_active = False
    sg.mesh_device, sg.cq_id = Mock(), 0
    sg._active_trace_bucket, sg._trace_states = None, {}
    logits, feedback = Mock(), Mock()
    for short in (True, False, True):
        runtime.CONFIG.enable_comparison_mode = short
        sampler.state = sampler.states[short]
        _, slot = sg._trace_slot(False, False, False)
        slot.update(id=int(short) + 1, input=logits, output=(feedback, None))
        assert sg.sample(logits, tt_out_tok=feedback, enable_trace=True)[0] is feedback
    assert len(sg._trace_states) == 2
    assert sampler.states[True].check_errors.call_count == 2
    sampler.states[False].check_errors.assert_not_called()
    assert [c.args[1] for c in runtime.execute_trace.call_args_list] == [2, 1, 2]
    with expect_error(ValueError, "logits tensor"):
        sg.sample(Mock(), tt_out_tok=feedback, enable_trace=True)
    sg.reset_trace()
    sg.reset_trace()
    assert runtime.release_trace.call_count == 2


def test_remap_requires_authoritative_reload(sampler, expect_error):
    sg = SamplingGenerator.__new__(SamplingGenerator)
    sg.seed_manager = Mock(max_batch_size=32)
    sg.tt_sampling = SimpleNamespace(ttnn_sampler=sampler)
    remap = [1, 0] + list(range(2, 32))
    sg.apply_slot_remap(remap)
    sg.seed_manager.apply_slot_remap.assert_called_once_with(remap)
    with expect_error(ValueError, "remap"):
        sg.validate_decode_state_commands(reload_sampling_params=False, reset_sampling_state=True)
    sg.commit_decode_state_commands(reload_sampling_params=True, reset_sampling_state=True, sampling_state_slots=None)
    sg.validate_decode_state_commands(reload_sampling_params=False, reset_sampling_state=False)


@pytest.mark.parametrize("unsupported", ["_sampling_dp", "sub_core_grids", "max_batch_size", "topk", "gumbel"])
def test_full_vocab_requires_compatible_sampler(unsupported):
    sg = SamplingGenerator.__new__(SamplingGenerator)
    sg.tt_sampling = SimpleNamespace(
        full_vocab_enabled=unsupported == "gumbel",
        max_batch_size=16 if unsupported == "max_batch_size" else 32,
        _sampling_dp=2 if unsupported == "_sampling_dp" else 1,
        sub_core_grids=object() if unsupported == "sub_core_grids" else None,
        log_probs_calculator=SimpleNamespace(_use_topk_logprobs=unsupported == "topk"),
    )
    assert not sg.can_sample_full_vocab()


@pytest.mark.parametrize("mode", [None, "all", "decode_only"])
@pytest.mark.parametrize("feedback,batch", [(True, 32), (True, 8), (False, 8)])
def test_decode_only_sampling_uses_loaded_mode_and_feedback_width(monkeypatch, mode, feedback, batch, expect_error):
    from models.common.sampling.generator import SeedManager

    seed_manager = SeedManager(tt_sampling=SimpleNamespace(_sampling_dp=1))
    seed_manager.write_device_seed_values = Mock()
    sampler = Mock(seed_manager=seed_manager)
    sampler.can_sample_full_vocab.return_value = True
    model = SimpleNamespace(
        sampling=sampler, _supports_on_device_sampling=True, _tt_supports_decode_token_feedback=feedback
    )
    capabilities = {"supports_sample_on_device": True, "max_device_top_k": 32}
    adapter = SimpleNamespace(model_capabilities=capabilities)
    config = SimpleNamespace(additional_config={"tt": {"sample_on_device_mode": mode}})
    monkeypatch.setattr(vocab_sampler, "_current_vllm_config", lambda: config)
    if mode == "all":
        with expect_error(ValueError, "decode_only"):
            vocab_sampler.configure_vllm_sampling(adapter, [model], batch, decode_only=True)
        sampler.enable_full_vocab_sampling.assert_not_called()
        return
    vocab_sampler.configure_vllm_sampling(adapter, [model], batch, decode_only=True)
    if mode == "decode_only" and (batch == 32 or not feedback):
        sampler.enable_full_vocab_sampling.assert_called_once_with()
        assert "max_device_top_k" not in adapter.model_capabilities
    else:
        sampler.enable_full_vocab_sampling.assert_not_called()
        assert adapter.model_capabilities == capabilities
    if mode == "decode_only":
        seed_manager.reset_seed_from_slots([42, 42], [0, 1])
        values = seed_manager.get_new_values([0, 1])
        assert values[0] == values[1] and values[0] != 0xFFFFFFFF
    assert capabilities["max_device_top_k"] == 32


@pytest.mark.parametrize("wide", [False, True])
def test_seed_range_and_target_buffer(monkeypatch, sampler, wide):
    from models.common.sampling.generator import DEVICE_SEED_MAX, MAX_UINT32, SeedManager

    manager = SeedManager(tt_sampling=SimpleNamespace(_sampling_dp=1, ttnn_sampler=sampler if wide else None))
    manager.write_device_seed_values = Mock()
    monkeypatch.setattr("secrets.randbelow", lambda n: n - 1)
    manager.reset_seed_from_slots([None], [0])
    limit = MAX_UINT32 - 1 if wide else DEVICE_SEED_MAX
    assert manager.get_new_values([0])[0] == limit
    assert manager.get_new_values([0])[0] == MAX_UINT32
    assert manager.get_new_values([0]) is None
    manager.reset_seed_from_slots([42, None], [0, 1])
    manager.rngs[1] = Mock(randint=lambda a, b: b)
    seeds = manager.get_new_values([0, 1])
    assert (seeds[0] > DEVICE_SEED_MAX) == wide
    assert 0 < seeds[0] <= limit and seeds[1] == limit and seeds[2] == MAX_UINT32
    # The full-vocabulary sampler uploads seeds and parameters together.
    assert manager.write_device_seed_values.call_count == (0 if wide else 3)
