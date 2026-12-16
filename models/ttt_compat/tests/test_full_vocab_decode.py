# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise text model sampling admission and slot mapping without hardware."""

from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import ttnn
from models.common.sampling import SamplingParams, vocab_sampler
from models.common.sampling.generator import SamplingGenerator
from models.common.tests.vllm_stubs import stub_vllm_if_missing
from models.ttt_compat.tt.generator import Generator


@pytest.mark.parametrize(
    "name,batch,dp,has_sampler,supported,enabled",
    [
        ("Llama-3.1-8B", 32, 1, True, True, True),
        ("Llama-3.1-8B", 32, 1, True, False, False),
        ("Llama-3.1-8B", 32, 1, True, None, False),
        ("Llama-3.1-8B", 32, 1, False, True, False),
        ("Llama-3.1-8B", 16, 1, True, True, False),
        ("Llama-3.1-8B", 32, 2, True, True, False),
        ("Llama-3.1-70B", 32, 1, True, True, True),
        ("Qwen3-32B", 32, 1, True, True, True),
        ("Qwen3-32B", 32, 1, True, False, False),
        ("Qwen3-32B", 32, 2, True, True, False),
        ("Qwen3-8B", 32, 1, True, True, True),
        ("Mistral-7B", 32, 1, True, True, True),
        ("Cohere", 32, 1, True, True, True),
        ("Cohere", 32, 1, False, True, False),
    ],
)
def test_only_loaded_supported_sampler_drops_limit(monkeypatch, name, batch, dp, has_sampler, supported, enabled):
    stub_vllm_if_missing(monkeypatch)
    monkeypatch.setattr("models.common.sampling.vocab_sampler._current_vllm_config", lambda: None)
    from models.ttt_compat.tt import generator_vllm

    cls = next(
        cls
        for prefix, cls in (
            ("Qwen", generator_vllm.QwenForCausalLM),
            ("Llama", generator_vllm.LlamaForCausalLM),
            ("Mistral", generator_vllm.MistralForCausalLM),
            ("Cohere", generator_vllm.CohereForCausalLM),
        )
        if name.startswith(prefix)
    )
    assert getattr(cls, "decode_input_update_contract", None) == (None if name == "Cohere" else 1)
    assert cls.model_capabilities.get("supports_device_grammar", False) == (name != "Cohere")
    mesh = Mock()
    mesh.get_num_devices.return_value = 4 if name.startswith("Qwen") else 2
    sampler = Mock(mesh_device=mesh)
    sampler.tt_sampling = SimpleNamespace(
        max_batch_size=batch,
        _sampling_dp=1,
        sub_core_grids=None,
        log_probs_calculator=SimpleNamespace(_use_topk_logprobs=False),
        vocab_size=128256,
        padded_vocab_size=128256,
    )
    sampler.can_sample_full_vocab.side_effect = partial(SamplingGenerator.can_sample_full_vocab, sampler)
    backend = SimpleNamespace(
        sampling=sampler if has_sampler else None, mesh_device=mesh, _supports_on_device_sampling=has_sampler
    )
    args = SimpleNamespace(base_model_name=name)
    monkeypatch.setattr(
        generator_vllm, "initialize_vllm_text_transformer", lambda *a, **k: ([backend] * dp, [args] * dp)
    )
    state = None if supported is None else SimpleNamespace(supports_layout=lambda device, **kwargs: supported)
    monkeypatch.setattr(vocab_sampler, "SamplingState", state)
    loaded = cls.initialize_vllm_model(
        SimpleNamespace(_name_or_path=name), mesh, max_batch_size=batch, max_seq_len=4096, tt_data_parallel=dp
    )
    assert cls.model_capabilities["max_device_top_k"] == 32
    expected = cls.model_capabilities.copy()
    if enabled:
        sampler.enable_full_vocab_sampling.assert_called_once_with()
        del expected["max_device_top_k"]
    else:
        sampler.enable_full_vocab_sampling.assert_not_called()
    if not has_sampler:
        expected["supports_sample_on_device"] = False
        expected.pop("supports_device_grammar", None)
    assert loaded.model_capabilities == expected
    assert cls.model_capabilities["supports_sample_on_device"] is True


@pytest.mark.parametrize("adapter", ["Gemma3ForConditionalGeneration", "Exaone4_5_ForConditionalGeneration"])
@pytest.mark.parametrize("enabled", [False, True])
def test_hybrid_adapter_preserves_sampling_contract(monkeypatch, adapter, enabled):
    stub_vllm_if_missing(monkeypatch)
    monkeypatch.setattr("models.common.sampling.vocab_sampler._current_vllm_config", lambda: None)
    from models.ttt_compat.tt import generator_vllm

    cls = getattr(generator_vllm, adapter)
    sampler = Mock()
    sampler.can_sample_full_vocab.return_value = enabled
    backend = SimpleNamespace(sampling=sampler, _supports_on_device_sampling=True)
    instance = cls([backend], [SimpleNamespace()], Mock())
    original = cls.model_capabilities.copy()
    generator_vllm.configure_vllm_sampling(instance, instance.model, 32)
    assert cls.model_capabilities == original
    if enabled:
        sampler.enable_full_vocab_sampling.assert_called_once_with()
        del original["max_device_top_k"]
    else:
        sampler.enable_full_vocab_sampling.assert_not_called()
    assert instance.model_capabilities == original


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("full_vocab", [False, True])
def test_prefill_preserves_requested_k_before_slot_mapping(monkeypatch, batched, full_vocab):
    monkeypatch.setattr(ttnn, "reshape", torch.reshape)
    sampler = Mock()
    sampler.tt_sampling.max_batch_size = 32
    sampler.tt_sampling.full_vocab_enabled = False
    sampler.tt_sampling.ttnn_sampler = Mock() if full_vocab else None
    backend = SimpleNamespace(
        sampling=sampler,
        _supports_on_device_sampling=True,
        extract_last_tokens_batched_prefill=Mock(),
        _apply_norm_and_lm_head=Mock(),
    )
    args = SimpleNamespace(
        max_batch_size=32,
        max_prefill_chunk_size=4096,
        vocab_size=128256,
        get_padded_prefill_len=lambda n: 128,
        can_enable_trace=lambda *a: False,
    )
    model = Generator([backend], [args], object())
    model.prefill_forward_single_user_text = Mock(return_value=torch.zeros(8, 128, 1))
    model._will_row_shard_prefill = Mock(return_value=False)
    slots = [7, 2] if batched else [7]
    n = len(slots)
    params = SamplingParams(temperature=[1.0] * n, top_k=[65, 128256][:n], top_p=[0.8, 0.9][:n], seed=[42, 17][:n])

    # Stop after the real SamplingGenerator stages controls, before model execution.
    class Prepared(Exception):
        pass

    def prepare(**kwargs):
        SamplingGenerator.apply_prefill_state(sampler, **kwargs)
        raise Prepared

    sampler.apply_prefill_state.side_effect = prepare
    with pytest.raises(Prepared):  # allow-pytest.raises: sentinel stops before device execution
        model._prefill_forward_text_impl(
            torch.zeros(n, 128, dtype=torch.long),
            empty_slots=slots,
            warmup_prefill=False,
            enable_trace=False,
            sampling_params=params,
        )
    state = sampler.apply_prefill_state.call_args.kwargs
    assert state["empty_slots"] == slots
    if full_vocab:
        sampler.tt_sampling.ttnn_sampler.prepare.assert_called_once_with(
            sampler.seed_manager.get_new_values.return_value, slots if batched else None, prefill=True
        )
    formatted = state["sampling_params"]
    if batched:
        assert [formatted.top_k[i] for i in slots] == (params.top_k if full_vocab else [32, 32])
        assert [formatted.top_p[i] for i in slots] == params.top_p
        assert formatted.seed[:n] == params.seed
    else:
        assert formatted.top_k == [65 if full_vocab else 32] * 32
        assert formatted.top_p == [0.8] * 32
        assert formatted.seed == [42] * 32


def test_full_vocab_decode_prepares_live_slots_after_remap_and_before_masked_sampling():
    sampler = Mock()
    sampler.seed_manager.max_batch_size = sampler.tt_sampling.max_batch_size = 32
    sampler.apply_decode_state.side_effect = partial(SamplingGenerator.apply_decode_state, sampler)
    sampler.seed_manager.get_new_values.return_value = seeds = tuple(range(32))
    backend = SimpleNamespace(sampling=sampler)
    model = Generator([backend], [SimpleNamespace(max_batch_size=32)], object())
    logits = object()
    mask = torch.zeros(32, 1, dtype=torch.int32)
    params = SamplingParams(
        temperature=[0.7, 0, 1.0],
        top_k=[128256, 1, 65],
        top_p=[0.9, 1.0, 0.8],
        min_p=[0.05, 0.0, 0.25],
        presence_penalty=[1.0, 0.0, 1.2],
        seed=[0, None, 1],
    )
    kwargs = dict(
        start_pos=[torch.tensor([7, -1, 8])],
        prompt_tokens=None,
        output_tokens=None,
        slot_remap=[2, 1, 0],
        enable_trace=True,
        skip_precompile=False,
        reload_inputs=True,
        reload_sampling_params=True,
        reset_sampling_state=True,
    )
    result = model._sample_decode([(logits, None)], params, grammar_bitmask=mask, **kwargs)
    assert result == [sampler.sample.return_value]
    assert sampler.apply_slot_remap.call_args.args[0].tolist() == [2, 1, 0, *range(3, 32)]
    formatted = sampler.reset_sampling_params.call_args.args[0]
    assert formatted.top_k[:3] == params.top_k
    assert formatted.top_p[:3] == [0.9, 0.0, 0.8]
    assert formatted.min_p == params.min_p + [0.0] * 29
    assert formatted.presence_penalty[:3] == params.presence_penalty
    sampler.seed_manager.get_new_values.assert_called_once_with([0, 2])
    sampler.tt_sampling.ttnn_sampler.prepare.assert_called_once_with(seeds, [0, 2])
    assert sampler.sample.call_args.kwargs["grammar_bitmask"] is mask
    assert sampler.sample.call_args.kwargs["logits"] is logits
    assert [call[0] for call in sampler.mock_calls[-3:]] == [
        "seed_manager.get_new_values",
        "tt_sampling.ttnn_sampler.prepare",
        "sample",
    ]


def test_shared_sampler_uses_the_captured_logits_and_feedback(monkeypatch):
    from models.ttt_compat.tt import generator

    sampler = Mock(_trace_states={})
    backend = Mock(sampling=sampler, _tt_supports_decode_token_feedback=True)
    mesh = object()
    model = Generator([backend], [SimpleNamespace(mesh_device=mesh)], mesh)
    feedback, compiled, captured = object(), object(), object()
    backend.ttnn_decode_forward.return_value = captured
    model._decode_forward_no_trace_text = Mock(return_value=[(compiled, None)])
    monkeypatch.setattr(generator, "copy_host_to_device", lambda *a, **k: (feedback, None, None, None))
    monkeypatch.setattr(generator, "ttnn", Mock())
    tracker = Mock()
    tracker.corruptible_allocation_scope.return_value = nullcontext()
    monkeypatch.setattr(generator, "trace_allocation_tracker", tracker)

    prepared = model._prepare_decode_trace_text([None], [None], on_device_sampling=True)
    assert sampler.precompile.call_args.kwargs["logits"] is compiled
    assert sampler.precompile.call_args.kwargs["tt_out_tok"] is feedback
    generator.ttnn.begin_trace_capture.assert_not_called()

    model._record_decode_trace_text(prepared)
    sampler.capture_trace.assert_called_once_with(logits=captured, tt_out_tok=feedback, skip_precompile=True)


@pytest.mark.parametrize("device_first", [False, True])
def test_cold_decode_stages_both_routes_before_recording(monkeypatch, device_first):
    mesh = object()
    sampler = Mock(tt_sampling=SimpleNamespace(ttnn_sampler=object()))
    generator = Generator([Mock(sampling=sampler)], [SimpleNamespace(mesh_device=mesh)], mesh)
    calls = []

    def prepare(*args, on_device_sampling, **kwargs):
        calls.append(("prepare", on_device_sampling))
        return on_device_sampling

    def record(device):
        calls.append(("record", device))
        return {0: int(device)}, f"output-{device}", f"input-{device}"

    generator._prepare_decode_trace_text = prepare
    generator._record_decode_trace_text = record
    replay = Mock()
    monkeypatch.setattr(ttnn, "execute_trace", replay)
    for device in (device_first, not device_first, device_first):
        result = generator._decode_forward_trace_text(
            [None], [None], page_table=[None], on_device_sampling=device, reload_inputs=False, reload_page_table=False
        )
        assert result == f"output-{device}"
        assert generator.trace_inputs_decode[device] == [f"input-{device}"]
    assert calls == [("prepare", True), ("prepare", False), ("record", True), ("record", False)]
    assert [call.args[1] for call in replay.call_args_list] == [
        int(device_first),
        int(not device_first),
        int(device_first),
    ]


@pytest.mark.parametrize("full_vocab", [False, True])
@pytest.mark.parametrize("lean", [False, True])
def test_decode_warmup_covers_both_sampling_programs(monkeypatch, full_vocab, lean):
    if lean:
        monkeypatch.setenv("TT_LEAN_DECODE_WARMUP", "1")
    else:
        monkeypatch.delenv("TT_LEAN_DECODE_WARMUP", raising=False)
    from models.common.sampling.generator import format_sampling_params
    from models.common.sampling.vocab_sampler import FullVocabSampler

    sampler = SamplingGenerator.__new__(SamplingGenerator)
    sampler._active_trace_bucket = 32
    sampler._trace_states = {}
    wide = FullVocabSampler.__new__(FullVocabSampler)
    wide.states = {short: Mock(short=short) for short in (False, True)}
    sampler.tt_sampling = SimpleNamespace(ttnn_sampler=wide if full_vocab else None)
    generator = Generator.__new__(Generator)
    generator.data_parallel = 1
    generator.model = [SimpleNamespace(sampling=sampler)]
    generator.model_args = [SimpleNamespace(vocab_size=128)]

    def select_trace(**kwargs):
        params = kwargs["sampling_params"]
        if params is None or not any(params.temperature):
            return
        formatted = format_sampling_params(params, 32, clamp_top_k=not full_vocab)
        if full_vocab:
            wide.set_params(formatted.top_k, formatted.top_p, formatted.temperature)
            wide.prepare([1] * 32, active_slots=None)
        sampler._trace_slot(
            bool(params.presence_penalty), any(params.enable_log_probs), False, grammar_on="grammar_bitmask" in kwargs
        )

    generator.decode_forward = select_trace
    generator.precapture_decode_trace_variants = Mock(return_value=False)
    generator.warmup_model_decode(None, True, 32, 1, True, can_sample_device_grammar=True)
    programs = {(k.full_vocab_short, k.penalties_on, k.log_probs_on, k.grammar_on) for k in sampler._trace_states}
    assert programs == {
        (short, penalty, logprobs, grammar)
        for short in ([False, True] if full_vocab else [None])
        for penalty in ([False] if lean else [False, True])
        for logprobs in ([False] if lean else [False, True])
        for grammar in ([False] if logprobs else [False, True])
    }
    assert generator._create_decode_sampling_params(False, 32) == [None]
    greedy, host = generator._create_decode_sampling_params(True, 32, greedy_only=True)
    assert greedy.top_k == [1] * 32 and host is None
