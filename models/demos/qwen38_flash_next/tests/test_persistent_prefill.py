# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel


class FakeInputs:
    def __init__(self, model):
        self.model = model
        self.chunk_size = 2048
        self.token_ids = object()
        self.calls = []

    def update(self, tokens, start, valid_len=None):
        self.calls.append((tokens.clone(), start, valid_len))

    def update_runtime_indexer_positions(self, start):
        self.runtime_indexer_key_positions = start
        self.runtime_indexer_block_positions = start // 4

    def update_runtime_kv_positions(self, start):
        self.runtime_kv_positions = start


def test_persistent_prefill_forwards_inputs(monkeypatch):
    model = object.__new__(Qwen38FlashNextModel)
    model.rows = 8
    inputs = FakeInputs(model)
    tokens = torch.arange(2048).repeat(8, 1)

    captured = {}

    def fake_chunk(
        tokens,
        start,
        valid_len=None,
        token_ids=None,
        runtime_kv_positions=None,
        runtime_indexer_key_positions=None,
        runtime_indexer_block_positions=None,
    ):
        captured["tokens"] = tokens
        captured["start"] = start
        captured["valid_len"] = valid_len
        captured["token_ids"] = token_ids
        captured["kv_positions"] = runtime_kv_positions
        captured["key_positions"] = runtime_indexer_key_positions
        captured["block_positions"] = runtime_indexer_block_positions
        return "residual"

    monkeypatch.setattr(model, "_prefill_chunk", fake_chunk)

    result = model.prefill_chunk_persistent(tokens, start=2048, inputs=inputs)

    assert result == "residual"
    assert len(inputs.calls) == 1
    assert captured["start"] == 2048
    assert captured["token_ids"] is inputs.token_ids
    assert captured["kv_positions"] == 2048
    assert captured["key_positions"] == 2048
    assert captured["block_positions"] == 512
    assert torch.equal(captured["tokens"], tokens)


def test_persistent_prefill_rejects_wrong_shape(expect_error):
    model = object.__new__(Qwen38FlashNextModel)
    model.rows = 8
    inputs = FakeInputs(model)

    with expect_error(ValueError, r"expected \[8, 2048\], got \(8, 1024\)"):
        model.prefill_chunk_persistent(
            torch.zeros(8, 1024, dtype=torch.long),
            start=0,
            inputs=inputs,
        )
