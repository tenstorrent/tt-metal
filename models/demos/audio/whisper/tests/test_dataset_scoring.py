# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from models.demos.audio.whisper.demo import demo
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer


def test_dataset_scoring_normalizes_and_counts_only_complete_batches(monkeypatch, tmp_path):
    audio = {"sampling_rate": 16000, "array": [0.0]}
    dataset = [{"audio": audio, "text": text} for text in ("Hello!", "bright red fox", "skipped")]
    messages = []
    batches = []

    def infer(batch, **kwargs):
        batches.append(batch)
        return ["hello", "bright red fix"], None, None

    processor = SimpleNamespace(tokenizer=SimpleNamespace(normalize=EnglishTextNormalizer({})))
    monkeypatch.setattr(demo.AutoProcessor, "from_pretrained", lambda *args: processor)
    monkeypatch.setattr(demo, "load_dataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(
        demo, "create_functional_whisper_for_conditional_generation_inference_pipeline", lambda *args, **kwargs: infer
    )
    monkeypatch.setattr(demo.logger, "info", messages.append)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    mesh = SimpleNamespace(get_num_devices=lambda: 1)

    demo.run_demo_whisper_for_conditional_generation_dataset(mesh, "unused", batch_size_per_device=2)

    assert [len(batch) for batch in batches] == [2]
    assert "Scored 2 of 3 utterances" in messages
    assert "Word Error Rate: 0.2500" in messages
    assert "Character Error Rate: 0.0526" in messages
