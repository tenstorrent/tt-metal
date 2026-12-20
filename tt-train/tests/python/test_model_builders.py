# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest


@pytest.mark.parametrize(("model_type", "constructor"), [("llama", "Llama"), ("deepseek", "DeepSeek")])
@pytest.mark.parametrize("vocab_size", [50, 64])
def test_model_builder_preserves_vocab_size(monkeypatch, model_type, constructor, vocab_size):
    train_dir = Path(__file__).resolve().parents[2] / "sources" / "examples" / "train"
    monkeypatch.syspath_prepend(str(train_dir))
    import model_builders

    monkeypatch.setattr(model_builders, constructor, lambda config: config)
    transformer_config = {"model_type": model_type, "vocab_size": vocab_size}
    cfg = model_builders.parse_model_config({"transformer_config": transformer_config})

    assert model_builders.create_model(cfg).vocab_size == vocab_size
