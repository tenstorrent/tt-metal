# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8 QB2 deferred decode sampling, host-only with fake TTNN replays.

    pytest models/demos/qwen38_27b_qb2/tests/unit/test_device_grammar.py
"""

from collections import Counter
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from models.demos.qwen38_27b_qb2.tt import generator as generator_module
from models.demos.qwen38_27b_qb2.tt.generator import Qwen38Generator

ROWS = 2


@pytest.fixture
def generator():
    """A device-free generator with captured traces whose replays are recorded."""
    replays = []
    cache = SimpleNamespace(batch_size=ROWS)
    gen = SimpleNamespace(
        mesh=object(),
        cache=cache,
        model=SimpleNamespace(),
        host_sampling=False,
        reset_active_slots=False,
        active_slots=None,
        remaining_steps=5,
        trace="model",
        sample_trace="sample",
        grammar_sample_trace="grammar-sample",
        trace_records_history=False,
        tokens="token-buffer",
        counters=Counter(),
        replays=replays,
        _refresh_table=lambda table: None,
        _read_tokens=lambda: torch.arange(32),
    )
    ops = SimpleNamespace(execute_trace=lambda mesh, trace, **kwargs: replays.append(trace))
    for name in ("decode_forward", "sample_decode"):
        setattr(gen, name, MethodType(getattr(Qwen38Generator, name), gen))
    with patch.object(generator_module, "ttnn", ops):
        yield gen


def _decode(generator, **kwargs):
    return generator.decode_forward(page_table=None, kv_cache=generator.cache, **kwargs)


def test_a_deferred_decode_replays_only_the_model(generator):
    assert _decode(generator, defer_sampling=True) is None
    assert generator.replays == ["model"]
    assert generator.remaining_steps == 4
    assert generator.counters == Counter(model_replays=1)


@pytest.mark.parametrize("grammar, trace", [(False, "sample"), (True, "grammar-sample")])
def test_sampling_replays_the_selected_sampler_into_the_token_buffer(generator, grammar, trace):
    _decode(generator, defer_sampling=True)
    assert generator.sample_decode(grammar=grammar) == "token-buffer"
    assert generator.replays == ["model", trace]
    assert generator.sample_decode(grammar=grammar, read_from_device=True).tolist() == [0, 1]


def test_an_immediate_decode_replays_the_model_and_the_plain_sampler(generator):
    assert _decode(generator, read_from_device=False) == "token-buffer"
    assert generator.replays == ["model", "sample"]
    assert generator.counters == Counter(model_replays=1, sampling_replays=1)


@pytest.mark.parametrize("kwargs", [dict(host_sampling=True), dict(record_history=True)])
def test_deferred_sampling_rejects_host_sampling_and_history_before_any_replay(generator, expect_error, kwargs):
    with expect_error(ValueError, "Deferred sampling requires device sampling"):
        _decode(generator, defer_sampling=True, **kwargs)
    assert generator.replays == []


def test_grammar_sampling_without_a_captured_masked_sampler_raises(generator, expect_error):
    generator.grammar_sample_trace = None
    with expect_error(ValueError, "No captured decode sampler for grammar=True"):
        generator.sample_decode(grammar=True)
    assert generator.replays == []
