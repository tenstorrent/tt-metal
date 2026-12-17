# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Synthetic indexed Engram checkpoint for host tests."""

import json

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel


@pytest.fixture
def checkpoint(tmp_path):
    Tokenizer(WordLevel({"a": 0, "B": 1, "pad": 2, "c": 3, " Á ": 4})).save(str(tmp_path / "tokenizer.json"))
    config = dict(
        engram_layer_ids=[1, 14],
        engram_num_embeddings=[23, 49],
        engram_max_ngram_size=4,
        engram_vocab_size=5,
        engram_n_heads=1,
        engram_head_dim=64,
        engram_pad_token_id=2,
        engram_compressed_vocab_size=4,
    )
    (tmp_path / "config.json").write_text(json.dumps({"text_config": config}))
    index = {}
    for layer, count in zip(config["engram_layer_ids"], config["engram_num_embeddings"]):
        # Encode the row number as two exactly representable base-eight digits.
        ids = torch.arange(count)
        values = torch.stack([ids // 8 + 1, -(ids % 8 + 1)], 1).repeat_interleave(32, 1)
        scales = torch.tensor([[0.5, 4.0]]).repeat(count, 1)
        tensors = {
            f"layers.{layer}.engram.embed.weight": values.float().to(torch.float8_e4m3fn),
            f"layers.{layer}.engram.embed.scale": scales.to(torch.float8_e8m0fnu),
        }
        shard = f"{layer}.safetensors"
        save_file(tensors, tmp_path / shard)
        index.update(dict.fromkeys(tensors, shard))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    return tmp_path
