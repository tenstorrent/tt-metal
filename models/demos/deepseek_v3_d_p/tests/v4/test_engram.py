# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only Engram contracts with a tiny indexed FP8 checkpoint."""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from models.demos.deepseek_v3_d_p.tt.v4.engram import EngramInputs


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


def test_causal_rows(checkpoint):
    prepare = EngramInputs(checkpoint)
    rows, history = prepare(torch.tensor([1, 3, 4, 1]), valid=4)
    assert history.tolist() == [3, 0, 1]
    # Fixed 2-, 3-, 4-gram addresses for compressed [1,3,0,1], left pad 2.
    expected = {
        1: [[1, 6, 14], [0, 5, 15], [0, 8, 18], [4, 7, 14]],
        14: [[10, 17, 48], [4, 18, 42], [4, 14, 40], [11, 14, 36]],
    }
    assert rows.keys() == expected.keys()
    for layer, addresses in expected.items():
        ids = torch.tensor(addresses)
        values = torch.stack([(ids // 8 + 1) * 0.5, -(ids % 8 + 1) * 4], -1)
        want = values.flatten(1).repeat_interleave(32, 1).bfloat16()
        torch.testing.assert_close(rows[layer], want, rtol=0, atol=0)


def test_interleaved_requests_and_partial_chunks(checkpoint):
    prepare = EngramInputs(checkpoint)
    tokens = torch.tensor([1, 2, 4, 3] * 20, dtype=torch.int32)
    whole, end = prepare(tokens, valid=80)
    history = None
    start = 0
    for stop in (1, 1, 3, 32, 79, 80):
        chunk = torch.cat([tokens[start:stop].long(), torch.tensor([0xFFFFFFFF, 1])])
        rows, history = prepare(chunk.to(torch.uint32), valid=stop - start, history=history)
        for layer in whole:
            assert torch.equal(rows[layer][:-2], whole[layer][start:stop])
            assert not rows[layer][-2:].any()
        _, other = prepare(torch.tensor([3]), valid=1)
        assert other.tolist() == [-1, -1, 3]
        start = stop
    assert torch.equal(history, end)


@pytest.mark.parametrize("valid", [-1, 2, 3])
def test_invalid_prefix(checkpoint, valid, expect_error):
    with expect_error(ValueError, "count|vocabulary"):
        EngramInputs(checkpoint)(torch.tensor([0, -1]), valid=valid)


def test_compression_mismatch(checkpoint, expect_error):
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    config["text_config"]["engram_compressed_vocab_size"] += 1
    path.write_text(json.dumps(config))
    with expect_error(ValueError, "compressed vocabulary"):
        EngramInputs(checkpoint)


def test_checkpoint_rows():
    """Resume at row 32 using only the three preceding tokens of this chunk."""
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK to a native chunk directory and DSV41_HF to the checkpoint")
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    prepare = EngramInputs(Path(os.environ["DSV41_HF"]))
    with safe_open(chunk / "model.safetensors", framework="pt") as f:
        tokens = f.get_slice("tokens")[29:192]
    _, history = prepare(tokens[:3], valid=3)
    rows, _ = prepare(tokens[3:], valid=160, history=history)
    for layer in (1, 14):
        with safe_open(chunk / f"layer_{layer:02}.safetensors", framework="pt") as f:
            expected = f.get_slice("engram_rows")[32:192]
        torch.testing.assert_close(rows[layer].float(), expected, rtol=0, atol=0)
