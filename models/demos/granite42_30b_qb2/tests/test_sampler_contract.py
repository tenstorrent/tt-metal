# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks for Granite's common-sampler integration boundaries."""

import ast
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def generator_method(name, **namespace):
    source = Path(__file__).parents[1] / "tt/generator.py"
    cls = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "GraniteGenerator"
    )
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    scope = {"torch": torch, "DecodeState": SimpleNamespace, **namespace}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), scope)
    return scope[name]


def test_parameter_refresh_preserves_inverse_temperature_and_seed_contract():
    sampler = Mock()
    state = SimpleNamespace(seeds=object())
    gen = SimpleNamespace(
        samplers={False: sampler, True: Mock()}, states={1: state}, refresh=Mock(), counters=Counter()
    )
    method = generator_method("set_sampling_params")
    method(gen, top_k=[1, 32] * 16, top_p=0.9, temperature=2.0, seed=42)
    k, p, inverse_temp = sampler.reset_params.call_args.args
    assert k.tolist() == [1, 32] * 16
    assert p.shape == (32,)
    torch.testing.assert_close(inverse_temp, torch.full((32,), 0.5, dtype=torch.bfloat16))
    assert gen.refresh.call_args.args[0] is state.seeds
    assert gen.refresh.call_args.args[1].tolist() == [43] * 32
    gen.samplers[True].reset_params.assert_not_called()


@pytest.mark.parametrize("batch", [1, 8, 16])
@pytest.mark.parametrize("argmax, grammar", [(False, False), (True, False), (False, True)])
def test_sample_step_uses_device_seeds_and_copies_only_live_rows(batch: int, argmax: bool, grammar: bool) -> None:
    """All sampling variants update the same live rows, seeds and token history."""
    tt = Mock()
    tt.uint32 = object()
    state = SimpleNamespace(
        batch=batch,
        seeds=object(),
        logits=SimpleNamespace(shape=[1, 1, batch, 49152]),
        tokens=object(),
        history=object(),
        history_cursor=object(),
    )
    gen = SimpleNamespace(samplers={False: Mock(), True: Mock()}, sampling_output=object())
    append = Mock()
    options = {"apply_grammar": True} if grammar else {}
    generator_method("_sample_step", ttnn=tt, append_tokens=append)(gen, state, argmax, **options)
    tt.typecast.assert_called_once_with(state.seeds, tt.uint32)
    assert gen.samplers[argmax].seeds_tt_tensor is tt.typecast.return_value
    gen.samplers[argmax].assert_called_once()
    args, kwargs = gen.samplers[argmax].call_args
    assert args == (tt.pad.return_value,)
    assert kwargs["tt_out_tok"] is gen.sampling_output
    assert kwargs.get("apply_grammar", False) is grammar
    gen.samplers[not argmax].assert_not_called()
    tt.pad.assert_called_once_with(state.logits, [(0, 0), (0, 0), (0, 32 - batch), (0, 0)], value=0)
    tt.slice.assert_called_once_with(gen.sampling_output, [0, 0, 0, 0], [1, 1, 1, batch])
    tt.copy.assert_called_once_with(tt.slice.return_value, state.tokens)
    tt.plus_one.assert_called_once_with(state.seeds, skip_negative_entries=True)
    append.assert_called_once_with(state.tokens, state.history, state.history_cursor)
    tt.from_torch.assert_not_called()
    tt.to_torch.assert_not_called()


@pytest.mark.parametrize("reload_inputs", [False, True])
def test_deferred_decode_replays_only_the_model_and_preserves_seeds(reload_inputs):
    tt = Mock()
    state = SimpleNamespace(batch=8, model_trace=42, tokens=object(), position=object(), rope=object())
    gen = Mock(states={8: state}, counters=Counter())
    gen._bucket.return_value = 8
    gen._setup_decode = generator_method("_setup_decode").__get__(gen)
    gen.replay = generator_method("replay", ttnn=tt).__get__(gen)
    result = generator_method("decode_forward")(
        gen,
        torch.tensor([[601], [602]]),
        torch.tensor([63, -1]),
        page_table=object(),
        kv_cache=object(),
        sampling_mode="deferred",
        reload_inputs=reload_inputs,
        reload_page_table=False,
        read_from_device=False,
    )

    assert result is state
    tt.execute_trace.assert_called_once_with(gen.mesh, state.model_trace, cq_id=0, blocking=False)
    gen.prepare_sampling_rows.assert_not_called()
    gen._active_sampling_rows.assert_not_called()
    gen.read_logits.assert_not_called()
    gen.read_tokens.assert_not_called()


@pytest.mark.parametrize("grammar", [False, True])
def test_deferred_sample_replays_only_the_selected_trace_and_returns_feedback(grammar):
    tt = Mock()
    state = SimpleNamespace(tokens=object(), sample_trace=12, grammar_sample_trace=13)
    gen = Mock(counters=Counter())
    tokens = generator_method("sample_decode", ttnn=tt)(gen, state, grammar=grammar)
    tt.execute_trace.assert_called_once_with(gen.mesh, 13 if grammar else 12, cq_id=0, blocking=False)
    assert tokens is state.tokens
    gen.read_tokens.assert_not_called()


@pytest.mark.parametrize(
    "positions, reset, expected",
    [
        (None, False, [-6, 3]),
        ([63, -1], False, [5, -4]),
        ([63, -1], True, [3, -6]),
    ],
)
def test_sampling_rows_remap_existing_counters_only(positions, reset, expected):
    tt = Mock()
    tt.get_device_tensors.return_value = [object()]
    seeds = torch.arange(32, dtype=torch.int32)
    seeds[:2] = torch.tensor([3, -6])
    tt.to_torch.return_value = seeds
    gen = Mock(counters=Counter())
    gen._active_sampling_rows = generator_method("_active_sampling_rows", ttnn=tt).__get__(gen)
    state = SimpleNamespace(seeds=object())
    generator_method("prepare_sampling_rows")(gen, state, positions, torch.tensor([1, 0]), reset=reset)
    gen.refresh.assert_called_once()
    updated = gen.refresh.call_args.args[1]
    assert updated[:2].tolist() == expected
    torch.testing.assert_close(updated[2:], seeds[2:] if positions is None else -seeds[2:] - 1)


@pytest.mark.parametrize("enabled", [False, True])
def test_prepare_warms_and_releases_each_sampling_trace(enabled: bool) -> None:
    """Each bucket compiles before capture and releases its optional grammar trace once."""
    tt = Mock()
    tt.begin_trace_capture.side_effect = lambda *args, **kwargs: tt.begin_trace_capture.call_count
    states = {b: Mock(batch=b, grammar_sample_trace=None) for b in (1, 8, 16)}
    gen = Mock(
        prepared=False,
        owns_cache=True,
        entries={},
        trace_prefill=False,
        prefill_traces={},
        states=states,
        samplers={False: Mock(grammar_bitmask_tensor=object() if enabled else None)},
        counters=Counter(),
    )
    warmed = []
    captured = {}

    def sample(state: Mock, argmax: bool = False, *, apply_grammar: bool = False) -> None:
        variant = (state.batch, argmax, apply_grammar)
        if tt.begin_trace_capture.called:
            captured[tt.begin_trace_capture.call_count] = variant
        else:
            warmed.append(variant)

    gen._sample_step.side_effect = sample
    prepare = generator_method("prepare", ttnn=tt)
    prepare(gen)
    prepare(gen)
    for batch, state in states.items():
        assert captured[state.sample_trace] == (batch, False, False)
        assert captured[state.argmax_trace] == (batch, True, False)
        if enabled:
            assert captured[state.grammar_sample_trace] == (batch, False, True)
        else:
            assert state.grammar_sample_trace is None
    assert len(captured) == 3 * (3 if enabled else 2)
    assert Counter(warmed) == Counter(captured.values())

    close = generator_method("close", ttnn=tt)
    close(gen)
    close(gen)
    released = [call.args[1] for call in tt.release_trace.call_args_list]
    assert sorted(released) == list(range(1, tt.begin_trace_capture.call_count + 1))
    assert all(state.grammar_sample_trace is None for state in states.values())
