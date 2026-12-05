# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gemma4 decode under the shared device-grammar contract, host-only.

``decode_forward(defer_device_sampling=True)`` returns the shared one-shot payload, and
``sample_deferred_decode`` samples it through Gemma4's eager token-feedback wrapper with the grammar mask.

    pytest models/demos/gemma4/tests/unit/test_device_grammar_host.py
"""

from types import SimpleNamespace

import pytest
import torch

from models.common.sampling import SamplingParams
from models.demos.gemma4.tt.generator import Gemma4Generator
from models.tt_transformers.tt.common import Mode
from models.tt_transformers.tt.generator import DeferredDecodeSampling

ROWS = 2
PACKED_VOCAB = 4
FEEDBACK = "gemma4-feedback-buffer"


@pytest.fixture
def generator():
    """A device-free Gemma4Generator whose forward returns ``tt-logits`` and whose sampler records its calls."""
    sampler = SimpleNamespace(
        calls=[],
        validate_grammar_bitmask=lambda mask: None,
        seed_manager=SimpleNamespace(get_new_values=lambda slots: None),
    )

    def sample(logits, **kwargs):
        sampler.calls.append({"logits": logits, **kwargs})
        return "tt-tokens"

    sampler.sample = sample
    gen = object.__new__(Gemma4Generator)
    gen.__dict__.update(
        data_parallel=1,
        mode=Mode.DECODE,
        model=[SimpleNamespace(sampling=sampler, switch_mode=lambda mode: None)],
        forwards=[],
        sampler=sampler,
        _pending_deferred_decode_sampling=None,
        _deferred_decode_sampling_failed=False,
        _clear_sequential_batch_page_tables=lambda: None,
        _decode_forward_no_trace_text=lambda **kwargs: gen.forwards.append(kwargs) or ["tt-logits"],
        _prepare_decode_sampling_state=lambda *args, **kwargs: [None],
        _g4_sampling_trace_on=lambda model_id=0: False,
        _g4_note_sampling_key=lambda module: None,
        _gemma4_eager_token_feedback_buffer=lambda model_id: FEEDBACK,
    )
    return gen


def _decode(generator, **kwargs):
    """One eager decode step of ROWS users."""
    return generator.decode_forward(
        torch.tensor([[17], [18]]),
        torch.tensor([9, 4]),
        enable_trace=False,
        read_from_device=False,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=True,
        reset_sampling_state=False,
        **kwargs,
    )


def _mask():
    return torch.full((ROWS, PACKED_VOCAB), -1, dtype=torch.int32)


def test_a_deferred_decode_is_sampled_once_through_the_feedback_buffer_with_its_mask(generator, expect_error):
    """The deferred payload holds the device logits, blocks a second decode, and samples once with the mask."""
    payload = _decode(generator, defer_device_sampling=True)
    assert isinstance(payload, DeferredDecodeSampling)
    assert payload.tt_logits == ["tt-logits"] and generator._pending_deferred_decode_sampling is payload
    assert generator.forwards[0]["on_device_sampling"] is True
    with expect_error(RuntimeError, "previous deferred device-sampling payload"):
        _decode(generator, defer_device_sampling=True)

    mask = _mask()
    params = SamplingParams(temperature=[0.0] * ROWS, top_k=[1] * ROWS, top_p=[1.0] * ROWS)
    assert generator.sample_deferred_decode(payload, params, grammar_bitmask=mask) == ["tt-tokens"]
    (call,) = generator.sampler.calls
    assert call["logits"] == "tt-logits" and call["grammar_bitmask"] is mask
    assert call["tt_out_tok"] == FEEDBACK
    assert generator._pending_deferred_decode_sampling is None
    with expect_error(RuntimeError, "stale or was already consumed"):
        generator.sample_deferred_decode(payload, params, grammar_bitmask=mask)


def test_an_immediate_decode_samples_with_its_grammar_mask(generator):
    """Decode warmup compiles the grammar variant by passing the mask straight to ``decode_forward``."""
    mask = _mask()
    params = SamplingParams(temperature=[0.0] * ROWS, top_k=[1] * ROWS, top_p=[1.0] * ROWS)
    assert _decode(generator, sampling_params=params, grammar_bitmask=mask) == ["tt-tokens"]
    (call,) = generator.sampler.calls
    assert call["grammar_bitmask"] is mask and call["tt_out_tok"] == FEEDBACK
