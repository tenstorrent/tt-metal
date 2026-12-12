# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import transformers

from models.ttt_compat.tt.tokenizer_utils import load_processor


def _record_processor_loads(monkeypatch, processor=None):
    loaded_paths = []

    def fake_from_pretrained(path, **kwargs):
        loaded_paths.append(path)
        return processor if processor is not None else object()

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", fake_from_pretrained)
    return loaded_paths


def test_text_only_checkpoint_reuses_the_tokenizer(tmp_path, monkeypatch):
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "LlamaTokenizerFast"}), encoding="utf-8"
    )
    tokenizer = object()
    loaded_paths = _record_processor_loads(monkeypatch)

    assert load_processor(str(tmp_path), tokenizer) is tokenizer
    assert loaded_paths == []


def test_checkpoint_with_processor_config_gets_a_processor(tmp_path, monkeypatch):
    (tmp_path / "processor_config.json").write_text(
        json.dumps({"processor_class": "Qwen2VLProcessor"}), encoding="utf-8"
    )
    tokenizer = object()
    processor = object()
    loaded_paths = _record_processor_loads(monkeypatch, processor)

    assert load_processor(str(tmp_path), tokenizer) is processor
    assert loaded_paths == [str(tmp_path)]


def test_processor_class_in_tokenizer_config_gets_a_processor(tmp_path, monkeypatch):
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"processor_class": "Llama3VisionProcessor"}), encoding="utf-8"
    )
    tokenizer = object()
    processor = object()
    loaded_paths = _record_processor_loads(monkeypatch, processor)

    assert load_processor(str(tmp_path), tokenizer) is processor
    assert loaded_paths == [str(tmp_path)]


@pytest.mark.parametrize("config", [None, [], {"auto_map": 1}])
def test_malformed_tokenizer_metadata_uses_processor_fallback(tmp_path, monkeypatch, config):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    calls = []

    def fail(path, **kwargs):
        calls.append(path)
        raise ValueError("Malformed processor metadata")

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", fail)

    assert load_processor(str(tmp_path), object()) is None
    assert calls == [str(tmp_path)]
