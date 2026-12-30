# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the Muse QB2 device-grammar contract without opening a device."""

from contextlib import AbstractContextManager
from types import SimpleNamespace
from typing import Callable
from unittest.mock import Mock

import pytest
import torch

import ttnn
from models.common.sampling import SamplingParams
from models.demos.muse_glimmer_30b_qb2.tt.generator import MuseGlimmerGenerator
from models.demos.muse_glimmer_30b_qb2.tt.generator_vllm import MuseGlimmerForConditionalGeneration

PARAMS = SamplingParams(temperature=0.0, top_k=1, top_p=1.0, seed=3)
MASK = torch.tensor([[2, 0, 0], [0, 0, 1]], dtype=torch.int32)
ExpectError = Callable[[type[Exception], str], AbstractContextManager]


@pytest.fixture
def adapter() -> MuseGlimmerForConditionalGeneration:
    """Use the real adapter and trace routing with fake device operations."""
    model = SimpleNamespace(
        mesh=SimpleNamespace(shape=(1, 4)),
        padded_vocab_size=128,
        vocab_size=65,
        config=SimpleNamespace(max_position_embeddings=32),
    )
    instance = MuseGlimmerForConditionalGeneration(model, batch_size=2)
    instance.enable_device_grammar()
    generator = object.__new__(MuseGlimmerGenerator)
    generator.model = model
    generator.batch_size = 2
    generator.kv_cache = []
    generator.prepared = True
    generator.tokens = object()
    generator.logits = object()
    generator.positions = object()
    generator.rope_indices = object()
    generator.sampler = SimpleNamespace(_seeds=object())
    generator._host_positions = [4, 8]
    generator._event = Mock()
    generator._execute = Mock()
    generator._write = Mock()
    generator._refresh_table = Mock()
    generator.set_sampling_params = Mock()
    generator._upload_grammar_mask = Mock()
    instance.generator = generator
    instance._tables = Mock(return_value=[None])
    return instance


def test_deferred_decode_replays_masked_sampling_and_returns_feedback(
    adapter: MuseGlimmerForConditionalGeneration, expect_error: ExpectError
) -> None:
    """Deferred sampling keeps resident positions and consumes the payload once."""
    generator = adapter.generator
    payload = adapter.decode_forward(
        None, None, None, generator.kv_cache, reload_inputs=False, read_from_device=False, defer_device_sampling=True
    )
    assert generator._host_positions == [5, 9]
    assert generator._execute.call_args_list == [(("decode",), {})]
    generator._write.assert_not_called()
    with expect_error(RuntimeError, "pending"):
        adapter.decode_forward(None, None, None, generator.kv_cache, reload_inputs=False, sampling_params=PARAMS)

    assert adapter.sample_deferred_decode(payload, PARAMS, grammar_bitmask=MASK) == (generator.tokens, True)
    uploaded = generator._upload_grammar_mask.call_args.args[0]
    assert torch.equal(uploaded, torch.nn.functional.pad(MASK, (0, 1)))
    assert [call.args[0] for call in generator._execute.call_args_list] == ["decode", "sample_grammar"]
    assert adapter._sampling["seeds"] == [1, 2]
    with expect_error(RuntimeError, "stale"):
        adapter.sample_deferred_decode(payload, PARAMS, grammar_bitmask=MASK)

    assert adapter.decode_forward(
        None, None, None, generator.kv_cache, reload_inputs=False, read_from_device=False, sampling_params=PARAMS
    ) == (generator.tokens, True)
    assert [call.args[0] for call in generator._execute.call_args_list][-2:] == ["decode", "sample"]
    generator._write.assert_not_called()


def test_bad_mask_stops_decode_before_sampler_state_changes(
    adapter: MuseGlimmerForConditionalGeneration, expect_error: ExpectError
) -> None:
    """Reject an empty grammar row before writing remapped seeds or parameters."""
    generator = adapter.generator
    payload = adapter.decode_forward(
        torch.tensor([2, 3]),
        torch.tensor([4, 8]),
        None,
        generator.kv_cache,
        slot_remap=torch.tensor([1, 0]),
        reload_sampling_params=True,
        read_from_device=False,
        defer_device_sampling=True,
    )
    generator._write.reset_mock()
    with expect_error(ValueError, "no allowed token"):
        adapter.sample_deferred_decode(payload, PARAMS, grammar_bitmask=torch.zeros_like(MASK))
    generator._write.assert_not_called()
    generator.set_sampling_params.assert_not_called()
    generator._upload_grammar_mask.assert_not_called()
    assert adapter._sampling["seeds"] == [0, 1]
    with expect_error(RuntimeError, "failed"):
        adapter.decode_forward(None, None, None, generator.kv_cache, reload_inputs=False, sampling_params=PARAMS)


def test_missing_mask_uses_the_plain_trace_and_applies_captured_commands(
    adapter: MuseGlimmerForConditionalGeneration,
) -> None:
    """Use plain sampling when structured requests finish during async decode."""
    generator = adapter.generator
    remap = torch.tensor([1, 0])
    positions = torch.tensor([4, 8])
    payload = adapter.decode_forward(
        torch.tensor([2, 3]),
        positions,
        None,
        generator.kv_cache,
        slot_remap=remap,
        reload_sampling_params=True,
        reset_sampling_state=True,
        read_from_device=False,
        defer_device_sampling=True,
    )
    generator.set_sampling_params.assert_not_called()
    remap.copy_(torch.tensor([0, 1]))
    positions.zero_()

    assert adapter.sample_deferred_decode(payload, PARAMS, grammar_bitmask=None) == (generator.tokens, True)
    assert torch.equal(generator._write.call_args.args[0], torch.tensor([1, 0], dtype=torch.int32))
    assert adapter._sampling["seeds"] == [8, 12]
    assert [call.args[0] for call in generator._execute.call_args_list] == ["decode", "sample"]
    generator._upload_grammar_mask.assert_not_called()


def test_sampling_graph_writes_masked_tokens_to_resident_feedback(
    adapter: MuseGlimmerForConditionalGeneration,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass masked logits to Sampling1D and advance the same device seed ledger."""
    generator = adapter.generator
    generator._masked_decode_logits = Mock(return_value=object())
    generator.sampler.decode_forward = Mock()
    generator.k, generator.p, generator.temperature = object(), object(), object()
    increment = Mock()
    monkeypatch.setattr(ttnn, "plus_one", increment)

    generator._sample_graph(grammar=True)
    generator.sampler.decode_forward.assert_called_once_with(
        generator._masked_decode_logits.return_value,
        tt_out_tok=generator.tokens,
        k=generator.k,
        p=generator.p,
        temp=generator.temperature,
    )
    increment.assert_called_once_with(generator.sampler._seeds)


def test_unsupported_layout_disables_instance_device_grammar(adapter: MuseGlimmerForConditionalGeneration) -> None:
    """Keep the class capability while narrowing support for an incompatible mesh."""
    model = SimpleNamespace(mesh=SimpleNamespace(shape=(4, 1)), padded_vocab_size=128)
    unsupported = MuseGlimmerForConditionalGeneration(model)
    unsupported.enable_device_grammar()
    assert adapter.device_grammar_enabled
    assert not unsupported.device_grammar_enabled
    assert not unsupported.model_capabilities["supports_device_grammar"]
    assert MuseGlimmerForConditionalGeneration.model_capabilities["supports_device_grammar"]
