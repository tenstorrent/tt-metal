# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for the Whisper temperature-fallback decision.

The decision must match openai/whisper (transcribe.py decode_with_fallback) and HF
WhisperGenerationMixin._need_fallback: retry at a higher temperature when the compression ratio is
above its threshold or the average log-probability is below its threshold, except that a segment with
no_speech_prob above its threshold and avg_logprob below the log-probability threshold is accepted as
silence (no retry) and produces no text.
"""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper
from models.demos.audio.whisper.tt.whisper_generator import GenerationParams, WhisperGenerator

check = WhisperGenerator._check_generation_quality


@pytest.mark.parametrize(
    "avg_logprob, no_speech_prob, compression_ratio, expected",
    [
        (-0.3, 0.1, 1.5, (True, "quality_good")),
        (-1.5, 0.1, 1.5, (False, "low_avg_logprob")),  # low log-prob alone triggers the fallback
        (-0.3, 0.1, 3.0, (False, "high_compression_ratio")),
        (-1.5, 0.1, 3.0, (False, "high_compression_ratio")),
        (-1.5, 0.9, 1.5, (True, "silence_detected")),  # silence is accepted, not retried
        (-1.5, 0.9, 3.0, (True, "silence_detected")),  # silence overrides a high compression ratio
        (-0.3, 0.9, 1.5, (True, "quality_good")),  # confident text is kept even with a high no-speech prob
        (-1.5, 0.5, 1.5, (False, "low_avg_logprob")),  # no-speech prob below its threshold: normal fallback
    ],
)
def test_fallback_decision_matches_openai(avg_logprob, no_speech_prob, compression_ratio, expected):
    assert check("text", avg_logprob, no_speech_prob, compression_ratio, -1.0, 2.4, 0.6) == expected


def test_disabled_thresholds_never_fall_back():
    assert check("text", -9.0, 0.99, 9.0, None, None, None) == (True, "quality_good")
    # logprob_threshold unset: neither the log-probability rule nor the silence rule applies
    assert check("text", -9.0, 0.99, 1.0, None, 2.4, 0.6) == (True, "quality_good")
    # no_speech_threshold unset: the log-probability rule still applies
    assert check("text", -9.0, 0.99, 1.0, -1.0, 2.4, None) == (False, "low_avg_logprob")


def test_blank_silent_items_returns_no_text():
    data = ["a", "b", [{"text": "c", "start": 0.0, "end": 1.0}]]
    WhisperGenerator._blank_silent_items(data, [0, 2], [False, False, True])
    assert data == ["", "b", []]


@pytest.mark.parametrize("peer_passes_retry", [True, False])
def test_generate_preserves_accepted_silence(monkeypatch, peer_passes_retry):
    generator = WhisperGenerator.__new__(WhisperGenerator)
    generator.mesh_device = SimpleNamespace(get_num_devices=lambda: 1)
    generator.parameters = SimpleNamespace(encoder=None)
    generator.config = None
    generator.weights_mesh_mapper = None
    generator.input_mesh_mapper = None
    generator.feature_extractor = lambda *args, **kwargs: SimpleNamespace(input_features=torch.zeros(1, 1))
    generator.encoder_hidden_states_per_size = {2: None}
    generator.encoder_trace_state = SimpleNamespace(trace_id_encoder={})
    generator.enable_encoder_trace = False
    generator._invalidate_cross_attn_cache = lambda: None
    generator._release_captured_traces_before_new_generation = lambda: None
    generator._get_batch_size_per_device = lambda batch_size: batch_size
    generator._run_encoder_traced_or_eager = lambda trace_key, embeddings: None
    monkeypatch.setattr(ttnn_optimized_functional_whisper, "preprocess_encoder_inputs", lambda **kwargs: None)
    monkeypatch.setattr(ttnn, "copy", lambda *args: None)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda device: None)
    generator._calculate_compression_ratio = {
        "silent first try": 1.0,
        "confident text on retry": 10.0,
        "original peer": 2.0,
        "retried peer": 1.0,
    }.__getitem__

    def decode(temperature, **kwargs):
        if temperature == 0.0:
            yield ["silent first try", "original peer"], torch.tensor([-2.0, -2.0]), torch.tensor([0.9, 0.1])
        else:
            yield (
                ["confident text on retry", "retried peer"],
                torch.tensor([-0.1, -0.1 if peer_passes_retry else -2.0]),
                torch.tensor([0.8, 0.1]),
            )

    generator._generate_with_temperature = decode
    params = GenerationParams(temperatures=(0.0, 0.2), logprob_threshold=-1.0, no_speech_threshold=0.6)
    result, avg_logprobs, no_speech_probs = generator.generate([(16000, [0.0])] * 2, params)

    assert result == ["", "retried peer"]
    torch.testing.assert_close(avg_logprobs, torch.tensor([-2.0, -0.1 if peer_passes_retry else -2.0]))
    torch.testing.assert_close(no_speech_probs, torch.tensor([0.9, 0.1]))
