# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock


def test_bert_example_uses_separate_model_cache(monkeypatch):
    from ttnn.examples.bert import bert

    config = SimpleNamespace(num_hidden_layers=12)
    load_config = Mock(return_value=config)
    model = Mock()
    model.eval.return_value = model
    load_model = Mock(return_value=model)
    monkeypatch.setattr(
        bert,
        "transformers",
        SimpleNamespace(
            BertConfig=SimpleNamespace(from_pretrained=load_config),
            BertModel=SimpleNamespace(from_pretrained=load_model),
        ),
    )
    monkeypatch.setattr(bert.ttnn, "open_device", Mock())
    monkeypatch.setattr(bert.ttnn, "close_device", Mock())
    monkeypatch.setattr(bert.ttnn, "from_torch", Mock())
    monkeypatch.setattr(bert.ttnn, "to_torch", Mock())
    monkeypatch.setattr(bert.ttnn, "tracer", SimpleNamespace(trace=nullcontext, visualize=Mock()))
    monkeypatch.setattr(bert, "bert_model", Mock())
    preprocess_model = Mock()
    monkeypatch.setattr(bert, "preprocess_model", preprocess_model)

    bert.main()

    checkpoint_name = "bert-base-uncased"
    load_config.assert_called_once_with(checkpoint_name)
    load_model.assert_called_once_with(checkpoint_name, config=config)
    assert config.num_hidden_layers == 1
    preprocess_model.assert_called_once()
    assert preprocess_model.call_args.kwargs["model_name"] == f"{checkpoint_name}-ttnn-example-1-layer"
