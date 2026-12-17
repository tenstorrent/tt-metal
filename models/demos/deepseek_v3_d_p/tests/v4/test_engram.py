# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only Engram contracts with synthetic and real FP8 checkpoints."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from models.demos.common.prefill.checkpoints import resolve_checkpoint
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.engram import EngramLayout, NgramHashState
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


def _reference_rows(root, layer, hashes):
    """Decode only the rows selected by the HF hashes, directly from the indexed shards."""
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    def gather(part):
        name = f"layers.{layer}.engram.embed.{part}"
        with safe_open(root / index[name], framework="pt") as shard:
            table = shard.get_slice(name)
            return torch.stack([table[i].float() for i in hashes.flatten().tolist()])

    return (gather("weight") * gather("scale").repeat_interleave(32, dim=-1)).bfloat16().view(len(hashes), -1)


def _checkpoint_root(root):
    tensors = tuple(f"layers.{layer}.engram.embed.{part}" for layer in (1, 14) for part in ("weight", "scale"))
    return resolve_checkpoint("deepseek-v4.1-flash", "1017", tensors=tensors, root=root)


def test_checkpoint_identity(tmp_path, expect_error):
    with expect_error(ValueError, "Unknown checkpoint"):
        resolve_checkpoint("deepseek-v4.1-flash", "latest", tensors=("embed.weight",), root=tmp_path)
    with expect_error(FileNotFoundError, "config.json"):
        _checkpoint_root(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    with expect_error(ValueError, "metadata"):
        _checkpoint_root(tmp_path)


def test_partial_mirror(tmp_path, expect_error):
    root = _checkpoint_root(os.getenv("DSV41_HF")).resolve()
    # A partial mirror needs only the two Engram shards. A stale manifest must not bless a different file.
    for name in ("config.json", "tokenizer.json", "model.safetensors.index.json", "SHA256SUMS"):
        (tmp_path / name).symlink_to(root / name)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    for layer in (1, 14):
        name = index[f"layers.{layer}.engram.embed.weight"]
        (tmp_path / name).symlink_to(root / name)
    assert _checkpoint_root(tmp_path) == tmp_path
    manifest = tmp_path / "SHA256SUMS"
    manifest.unlink()
    manifest.write_text("")
    with expect_error(ValueError, "Unverified .* shard"):
        _checkpoint_root(tmp_path)
    manifest.unlink()
    manifest.symlink_to(root / "SHA256SUMS")
    name = index["layers.14.engram.embed.weight"]
    (tmp_path / name).unlink()
    with expect_error(FileNotFoundError, "safetensors"):
        _checkpoint_root(tmp_path)
    (tmp_path / name).write_bytes(b"wrong shard")
    with expect_error(ValueError, "Wrong .* shard"):
        _checkpoint_root(tmp_path)


def test_checkpoint_rows():
    """Compare text-only, request-local history with the upstream full-sequence cache."""
    root = _checkpoint_root(os.getenv("DSV41_HF"))
    config = json.loads((root / "config.json").read_text())["text_config"]
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokens = torch.tensor(tokenizer.encode("The café opened early. THE CAFE served tea.", add_special_tokens=False).ids)
    args = SimpleNamespace(**config)
    args.engram_pad_id = config["engram_pad_token_id"]
    args.max_batch_size, args.max_seq_len = 1, len(tokens)

    class ReferenceTokenizer:
        backend_tokenizer = tokenizer

        def __len__(self):
            return tokenizer.get_vocab_size()

    layout = EngramLayout.from_args(args)
    assert layout.layer_ids == (1, 14)
    reference = NgramHashState(args, layout, ReferenceTokenizer())
    hashes = reference(tokens[None], start_pos=0)[0]
    assert hashes.shape == (len(tokens), 2, 24)  # 2-, 3-, 4-grams with eight heads each
    prepare = EngramInputs(root)
    assert torch.equal(prepare._token_map, reference.token_map)
    sequence = torch.cat((torch.full((3,), -1), reference.token_map[tokens]))
    assert torch.equal(prepare._hashes(sequence), hashes)

    whole, end = prepare(tokens, valid=len(tokens))
    split = 3
    first, history = prepare(tokens[:split], valid=split)
    rest, resumed_end = prepare(tokens[split:], valid=len(tokens) - split, history=history)
    assert torch.equal(resumed_end, end)
    for i, layer in enumerate(layout.layer_ids):
        expected = _reference_rows(root, layer, hashes[:, i])
        torch.testing.assert_close(whole[layer], expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.cat((first[layer], rest[layer])), expected, rtol=0, atol=0)
