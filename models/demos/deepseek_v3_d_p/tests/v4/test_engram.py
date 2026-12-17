# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only Engram contracts with synthetic and real FP8 checkpoints."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from models.demos.common.prefill.checkpoints import resolve_checkpoint
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.engram import EngramLayout, NgramHashState
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tests.v4.engram_fixtures import checkpoint  # noqa: F401 (pytest fixture)
from models.demos.deepseek_v3_d_p.tt.v4.engram import EngramInputs


def test_causal_rows(checkpoint):
    prepare = EngramInputs(checkpoint)
    rows, history = prepare(torch.tensor([1, 3, 4, 1]), valid=4)
    assert_equal(torch.tensor([3, 0, 1]), history, name="compressed history")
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
        assert_equal(want, rows[layer], name=f"L{layer} causal rows")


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
            assert_equal(whole[layer][start:stop], rows[layer][:-2], name=f"L{layer} rows [{start}, {stop})")
            assert_equal(torch.zeros_like(rows[layer][-2:]), rows[layer][-2:], name=f"L{layer} padding")
        _, other = prepare(torch.tensor([3]), valid=1)
        assert_equal(torch.tensor([-1, -1, 3]), other, name="other request history")
        start = stop
    assert_equal(end, history, name="chunked history")


# Exercise each existing CPU Block precondition by changing one field of a valid request.
_TOKEN_VECTOR = "Expected a CPU vector of integer token ids"
_HISTORY = "Expected three compressed ids or -1 for missing history"
_VOCAB = "Token outside Engram vocabulary"


@pytest.mark.parametrize(
    "change, message",
    [
        pytest.param(dict(tokens=torch.tensor([[0], [1]])), _TOKEN_VECTOR, id="token-rank"),
        pytest.param(dict(tokens=torch.tensor([0.0, 1.0])), _TOKEN_VECTOR, id="token-dtype"),
        pytest.param(dict(tokens=torch.empty(2, device="meta", dtype=torch.long)), _TOKEN_VECTOR, id="token-device"),
        pytest.param(dict(valid=-1), "Invalid token count", id="negative-count"),
        pytest.param(dict(valid=3), "Invalid token count", id="count-past-end"),
        pytest.param(dict(tokens=torch.tensor([0, -1])), _VOCAB, id="negative-token"),
        pytest.param(dict(tokens=torch.tensor([0, 5])), _VOCAB, id="token-at-vocab-size"),
        pytest.param(
            dict(tokens=torch.tensor([0, 0xFFFFFFFF], dtype=torch.uint32)), _VOCAB, id="unsigned-padding-in-prefix"
        ),
        pytest.param(dict(history=torch.tensor([0, 1])), _HISTORY, id="history-length"),
        pytest.param(dict(history=torch.tensor([-1, 0, 1], dtype=torch.int32)), _HISTORY, id="history-dtype"),
        pytest.param(dict(history=torch.empty(3, device="meta", dtype=torch.long)), _HISTORY, id="history-device"),
        pytest.param(dict(history=torch.tensor([-2, 0, 1])), _HISTORY, id="history-below-sentinel"),
        pytest.param(dict(history=torch.tensor([-1, 0, 4])), _HISTORY, id="history-at-compressed-vocab-size"),
    ],
)
def test_engram_inputs_rejects_request(checkpoint, change, message, expect_error):
    prepare = EngramInputs(checkpoint)
    request = dict(tokens=torch.tensor([0, 1]), valid=2, history=torch.tensor([-1, 0, 1]))
    with expect_error(ValueError, message):
        prepare(**(request | change))


_LAYOUT = "Expected four-gram Engram with 32-element scale groups"


@pytest.mark.parametrize(
    "field, value, message",
    [
        pytest.param("compressed_vocab_size", 5, "Engram compressed vocabulary mismatch", id="compression-mismatch"),
        pytest.param("pad_token_id", -1, "Invalid Engram pad token", id="negative-pad"),
        pytest.param("pad_token_id", 5, "Invalid Engram pad token", id="pad-at-vocab-size"),
        pytest.param("max_ngram_size", 3, _LAYOUT, id="ngram-order"),
        pytest.param("n_heads", 0, _LAYOUT, id="zero-heads"),
        pytest.param("head_dim", 0, _LAYOUT, id="zero-width"),
        pytest.param("head_dim", 63, _LAYOUT, id="partial-scale-group"),
        pytest.param("num_embeddings", [23, 50], "Engram bucket sizes disagree with checkpoint", id="bucket-count"),
    ],
)
def test_engram_inputs_rejects_config(checkpoint, field, value, message, expect_error):
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    config["text_config"][f"engram_{field}"] = value
    path.write_text(json.dumps(config))
    with expect_error(ValueError, message):
        EngramInputs(checkpoint)


@pytest.mark.parametrize("part", ["weight", "scale"])
@pytest.mark.parametrize("defect", ["shape", "dtype"])
def test_engram_inputs_rejects_table(checkpoint, part, defect, expect_error):
    path = checkpoint / "1.safetensors"
    tensors = load_file(path)
    name = f"layers.1.engram.embed.{part}"
    tensors[name] = tensors[name][:-1] if defect == "shape" else tensors[name].float()
    # Avoid overwriting the mapped storage while saving the modified table.
    path.unlink()
    save_file(tensors, path)
    with expect_error(ValueError, "one E8M0 scale per 32 columns"):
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


def test_unknown_checkpoint_version(expect_error):
    with expect_error(KeyError, "latest"):
        resolve_checkpoint("deepseek-v4.1-flash", "latest")


@pytest.fixture(scope="module")
def real_input():
    root = resolve_checkpoint("deepseek-v4.1-flash", "1017")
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
    return root, tokens, reference


def test_checkpoint_rows(real_input):
    """Compare text-only, request-local history with the upstream full-sequence cache."""
    root, tokens, reference = real_input
    hashes = reference(tokens[None], start_pos=0)[0]
    assert hashes.shape == (len(tokens), 2, 24)  # 2-, 3-, 4-grams with eight heads each
    prepare = EngramInputs(root)
    assert_equal(reference.token_map, prepare._token_map, name="compressed token map")
    sequence = torch.cat((torch.full((3,), -1), reference.token_map[tokens]))
    assert_equal(hashes, prepare._hashes(sequence), name="N-gram hashes")

    whole, end = prepare(tokens, valid=len(tokens))
    split = 3
    first, history = prepare(tokens[:split], valid=split)
    assert_equal(reference.token_map[tokens[:split]], history, name="prefix history")
    rest, resumed_end = prepare(tokens[split:], valid=len(tokens) - split, history=history)
    expected_end = reference.token_map[tokens[-3:]]
    assert_equal(expected_end, end, name="full history")
    assert_equal(expected_end, resumed_end, name="resumed history")
    for i, layer in enumerate(reference.layout.layer_ids):
        expected = _reference_rows(root, layer, hashes[:, i])
        assert_equal(expected, whole[layer], name=f"L{layer} full rows")
        assert_equal(expected, torch.cat((first[layer], rest[layer])), name=f"L{layer} resumed rows")


def test_engram_inputs_is_deterministic(real_input):
    root, tokens, reference = real_input
    prepare = EngramInputs(root)
    for start in (0, 3):
        chunk = tokens[start:]
        saved = reference.token_map[tokens[:start]] if start else None
        for run in range(10):
            history = saved.clone() if start else None
            rows, end = prepare(chunk, valid=len(chunk), history=history)
            if start:
                assert_equal(saved, history, name="input history", bitwise=True)
            if run == 0:
                baseline = {layer: rows[layer].clone() for layer in reference.layout.layer_ids}
                baseline_end = end.clone()
                continue
            for layer, expected in baseline.items():
                assert_equal(expected, rows[layer], name=f"L{layer} rows start={start} run={run}", bitwise=True)
            assert_equal(baseline_end, end, name=f"output history start={start} run={run}", bitwise=True)
