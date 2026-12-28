# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The folds of the BFP4 index keys, held to the decode side's weights and to the host's BFP4 encoder.

The digests are of decode's (tt-blaze) ``fold_indexer_keys`` and ``spreading_matrix`` on the same inputs, whose
arithmetic is exact in float32, so they do not depend on the BLAS.
"""

import dataclasses
import hashlib
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

import ttnn
from models.demos.deepseek_v3_d_p.tests.sparse_mla.synthetic_folds import DROPPED_KEY_DIM, save_synthetic_folds
from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer
from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.tt_mtp import TtFusedMTP, TtMTPModule
from models.demos.deepseek_v3_d_p.tt.runners.weight_categories import MLA, missing_trunk_categories
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker, report_and_clear
from models.demos.deepseek_v3_d_p.utils.kv_folds import (
    BFP4_GROUP,
    FOLDED_KEY_LIMIT,
    INDEX_KEY_DIM,
    INDEX_ROPE_DIM,
    IndexerKeyFold,
    encoded_keys,
    spreading_matrix,
)

KEY_FOLD_SHA256 = {
    "indexer.wk": "297c7483f58e3125088bf417b4d7f06c183dd98a504b6814dadb5d81167b253c",
    "indexer.k_norm": "55535cf8872c6c671243ac97c48facb37a50982260b1a34773613b469827b53a",
    "indexer.k_norm_bias": "d755d9257200e4c71cd3288a38119f21165e1c48c537742362d1c2dfb7592633",
    "indexer.wq_b": "b89b3799d9c7a1c718bb07ca81278c6d5a14f63f00b1e5f32603656ac6e9b75f",
}
SPREADING_SHA256 = "74566318ad157ea8cbb6e25d0c2980cc28c35bde9b5cb15990c7f1137e231fbc"

HIDDEN, Q_LORA, INDEX_HEADS = 96, 32, 4


def _sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _pattern(*shape: int, multiplier: int, bound: int) -> torch.Tensor:
    """Integers in [-bound, bound], the same on every torch release."""
    index = torch.arange(torch.Size(shape).numel(), dtype=torch.int64)
    return ((index * index % 8191 * multiplier + index) % (2 * bound + 1) - bound).reshape(shape).float()


def _key_fold(offset_step: float = 1 / 8) -> IndexerKeyFold:
    """A valid fold whose query map is exact: powers of two on RoPE's pairs, and a triangle of ones on the rest, whose
    inverse is one of integers. The offset is in multiples of ``offset_step``."""
    order = torch.cat((torch.arange(100), torch.arange(101, INDEX_KEY_DIM), torch.tensor([100])))
    offset = _pattern(INDEX_KEY_DIM, multiplier=5, bound=16) * offset_step
    offset[:INDEX_ROPE_DIM] = 0
    free = INDEX_KEY_DIM - INDEX_ROPE_DIM - 1
    pairs = torch.exp2(torch.arange(INDEX_ROPE_DIM // 2) % 3 - 1.0).repeat_interleave(2)
    ones = torch.ones(free, free)
    stored = torch.block_diag(pairs.diag(), ones.triu(), torch.ones(1, 1)).double()
    # The triangle's inverse is the identity less its superdiagonal.
    undone = torch.block_diag((1 / pairs).diag(), torch.eye(free) - ones.triu(1).tril(1), torch.ones(1, 1))
    query_map = torch.empty(INDEX_KEY_DIM, INDEX_KEY_DIM)
    query_map[:, order] = undone.T
    query_map[-1] = offset
    return IndexerKeyFold(order, offset, (spreading_matrix() @ stored).float(), query_map)


def _indexer_weights() -> dict:
    return {
        "indexer.wk": _pattern(INDEX_KEY_DIM, HIDDEN, multiplier=37, bound=64) / 64,
        "indexer.k_norm": _pattern(INDEX_KEY_DIM, multiplier=41, bound=16) / 16,
        "indexer.k_norm_bias": _pattern(INDEX_KEY_DIM, multiplier=43, bound=16) / 16,
        "indexer.wq_b": _pattern(INDEX_HEADS * INDEX_KEY_DIM, Q_LORA, multiplier=47, bound=16) / 16,
    }


def _save_fold(path, fold: IndexerKeyFold, layer: int) -> None:
    save_file({f"layers.{layer}.key_{name}": value.contiguous() for name, value in vars(fold).items()}, path)


def test_folded_weights_are_decodes():
    folded = _key_fold().fold_weights(_indexer_weights())
    assert {name: _sha256(folded[name]) for name in KEY_FOLD_SHA256} == KEY_FOLD_SHA256
    assert _sha256((spreading_matrix() * 2**20).round().to(torch.int64)) == SPREADING_SHA256


def _with(values: torch.Tensor, index, value) -> torch.Tensor:
    changed = values.clone()
    changed[index] = value
    return changed


@pytest.mark.parametrize(
    "field, change, message",
    [
        ("offset", lambda offset: offset[:-1], "offset must be finite"),
        ("key_matrix", lambda matrix: _with(matrix, (3, 5), float("nan")), "key_matrix must be finite"),
        ("order", lambda order: _with(order, 70, 71), "order must be a permutation"),
        ("order", lambda order: _with(order, [0, 1], torch.tensor([1, 0])), "rotated dimensions stay in place"),
        ("offset", lambda offset: _with(offset, 0, 1), "keep their mean"),
        ("key_matrix", lambda matrix: _with(matrix, (-1, 0), 0.5), "leave the last value alone"),
        ("key_matrix", lambda matrix: _with(matrix, (0, -1), 0.5), "leave the last value alone"),
        ("offset", lambda offset: offset * 2, "last row is the keys' offset"),
        ("query_map", lambda queries: _with(queries, (0, 0), 3), "only scale a rotated pair"),
        ("query_map", lambda queries: _with(queries, (0, 1), 1), "only scale a rotated pair"),
        ("query_map", lambda queries: _with(queries, (0, 70), 1), "only scale a rotated pair"),
        ("query_map", lambda queries: _with(queries, (70, 0), 1), "only scale a rotated pair"),
        ("query_map", lambda queries: _with(queries, (0, DROPPED_KEY_DIM), 1), "only scale a rotated pair"),
        ("query_map", lambda queries: _with(queries, (80, 80), 3), "must undo the key matrix"),
    ],
)
def test_a_broken_fold_is_refused(expect_error, field, change, message):
    fold = _key_fold()
    with expect_error(ValueError, message):
        dataclasses.replace(fold, **{field: change(getattr(fold, field))})


def test_a_key_only_layer_folds_without_queries():
    weights = _indexer_weights()
    del weights["indexer.wq_b"]
    folded = _key_fold().fold_weights(weights)
    assert "indexer.wq_b" not in folded
    assert _sha256(folded["indexer.wk"]) == KEY_FOLD_SHA256["indexer.wk"]


@pytest.mark.parametrize(
    "largest, value, stored",
    [
        (7.0, 0.5, 0.0),
        (7.0, 1.5, 2.0),
        (7.0, 2.5, 2.0),
        (7.0, -6.5, -6.0),
        (3.5, 1.25, 1.0),
        (3.5, 1.75, 2.0),
        (3.9375, 3.9375, 3.5),
        (100.0, -9.0, -7.0),
        # bfloat16 rounds it onto the tie first.
        (7.0, 2.5 + 2**-10, 2.0),
        (7.0, 3.5 - 2**-10, 4.0),
    ],
)
def test_encoded_values(largest, value, stored):
    """A value in a group of the given largest value, beside the constant 1 the clamp must keep."""
    keys = torch.zeros(1, INDEX_KEY_DIM)
    keys[0, -BFP4_GROUP], keys[0, -2], keys[0, -1] = largest, value, 1
    encoded = encoded_keys(keys)
    assert encoded[0, -2] == stored
    assert encoded[0, -1] == 1


def test_encoded_keys_are_the_hosts_bfp4():
    """Random keys over many exponents, a third past the limit, as ttnn's own encoder stores them."""
    generator = torch.Generator().manual_seed(11)
    keys = torch.randn(1024, INDEX_KEY_DIM, generator=generator) * torch.exp2(torch.arange(1024) % 12 - 6.0)[:, None]
    keys = keys.to(torch.bfloat16)
    limited = keys.float().clamp(-FOLDED_KEY_LIMIT, FOLDED_KEY_LIMIT)
    host = ttnn.to_torch(ttnn.from_torch(limited, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT))
    assert torch.equal(encoded_keys(keys), host.float())


def test_synthetic_folds_keep_the_scores(tmp_path):
    """The layer test's folds: folded queries and keys score as the checkpoint's do, and the 1 is stored exactly."""
    generator = torch.Generator().manual_seed(5)
    bias = torch.randn(INDEX_KEY_DIM, generator=generator)
    path = tmp_path / "folds.safetensors"
    save_synthetic_folds(path, bias, layer=2)
    fold = IndexerKeyFold.load(path, 2)
    keys = torch.randn(256, INDEX_KEY_DIM, generator=generator)
    keys[:, INDEX_ROPE_DIM:] += bias[INDEX_ROPE_DIM:]
    keys[:, DROPPED_KEY_DIM] = bias[DROPPED_KEY_DIM]
    queries = torch.randn(16, INDEX_KEY_DIM, generator=generator)
    folded_queries = queries @ fold.query_map.T @ spreading_matrix().float().T
    stored = fold.stored_keys(keys)
    assert (stored[:, -1] == 1).all()
    reordered = (keys - fold.offset)[:, fold.order]
    reordered[:, -1] = 1
    unrounded = reordered @ fold.key_matrix.T
    torch.testing.assert_close(folded_queries @ unrounded.T, queries @ keys.T, rtol=1e-4, atol=1e-3)
    assert torch.equal(stored, encoded_keys(unrounded))


def test_folded_weights_have_their_own_cache_files(tmp_path):
    """A folded layer never takes an unfolded weight file, nor another fold's."""
    path = tmp_path / "folds.safetensors"
    _save_fold(path, _key_fold(), layer=0)
    fold = IndexerKeyFold.of_layer(SimpleNamespace(index_key_folds=path), 0)
    assert IndexerKeyFold.of_layer(SimpleNamespace(), 0) is None and IndexerKeyFold.of_layer(None, 0) is None
    cache = tmp_path / "cache"
    cache.mkdir()

    def write(fold):
        for pattern in TtIndexer.cache_globs("layer_0.mla", fold=fold):
            (cache / pattern.replace("*", "layout_TILE")).touch()

    def complete(fold):
        return TtIndexer.check_cache_complete(cache, "layer_0.mla", fold=fold)

    write(None)
    assert complete(None) and not complete(fold)
    write(fold)
    assert complete(fold)
    assert not complete(_key_fold(offset_step=1 / 4))


def test_a_kv_only_last_layer_needs_its_folded_files(tmp_path):
    """A stage that ends on a layer with its own indexer builds its folded weights when the cache has only unfolded."""
    path, layer = tmp_path / "folds.safetensors", 6
    _save_fold(path, _key_fold(), layer=layer)
    cache = tmp_path / "cache"
    cache.mkdir()
    for name, suffix in ttMLA.kv_weight_suffixes(ttnn.bfloat8_b).items():
        (cache / f"layer_{layer}.mla.{name}{suffix}").touch()

    def missing_mla(folds):
        return missing_trunk_categories(
            cache,
            num_layers=1,
            first_layer_idx=layer,
            experts_per_chip=1,
            model_cfg=SimpleNamespace(NUM_DENSE_LAYERS=0),
            routed_expert_weights_dtype=ttnn.bfloat8_b,
            is_first_rank=False,
            is_last_rank=True,
            mtp_levels=0,
            kv_only_last_layer=True,
            hf_config=SimpleNamespace(has_indexer=True, index_key_folds=folds),
        ).get(MLA)

    def write(fold):
        for pattern in TtIndexer.cache_globs(f"layer_{layer}.mla", fold=fold):
            (cache / pattern.replace("*", "layout_TILE")).touch()

    write(None)
    assert missing_mla(None) is None and missing_mla(path) == [layer]
    write(_key_fold())
    assert missing_mla(path) is None


@pytest.mark.parametrize("kv_only", [False, True], ids=["full", "kv_only"])
def test_the_mtp_module_needs_its_folded_files(tmp_path, monkeypatch, kv_only):
    """A cache that holds the MTP layer's indexer under its unfolded names only is incomplete with folds."""
    path, layer = tmp_path / "folds.safetensors", 78
    _save_fold(path, _key_fold(), layer=layer)
    for module in (TtFusedMTP, TtPrefillBlock, TtDistributedRmsNorm):
        monkeypatch.setattr(module, "check_cache_complete", lambda *_, **__: True)

    def complete(folds):
        init_checker(tmp_path)
        try:
            return TtMTPModule.check_cache_complete(
                tmp_path, layer, kv_only=kv_only, hf_config=SimpleNamespace(index_key_folds=folds)
            )
        finally:
            report_and_clear()

    def write(fold):
        for pattern in TtIndexer.cache_globs(f"layer_{layer}.mla", key_only=kv_only, fold=fold):
            (tmp_path / pattern.replace("*", "layout_TILE")).touch()

    write(None)
    assert complete(None) and not complete(path)
    write(_key_fold())
    assert complete(path)


def test_spreading_matrix_keeps_the_last_value():
    matrix, identity = spreading_matrix(), torch.eye(INDEX_KEY_DIM, dtype=torch.float64)
    torch.testing.assert_close(matrix @ matrix.T, identity)
    torch.testing.assert_close(matrix[-1], identity[-1])
    torch.testing.assert_close(matrix[:, -1], identity[-1])


def test_folds_load_by_layer(tmp_path):
    first, second = _key_fold(), _key_fold(offset_step=1 / 4)
    path = tmp_path / "folds.safetensors"
    entries = {f"layers.0.key_{name}": value for name, value in vars(first).items()}
    entries |= {f"layers.3.key_{name}": value for name, value in vars(second).items()}
    save_file({name: value.contiguous() for name, value in entries.items()}, path)
    assert IndexerKeyFold.load(path, 0).cache_stem("wk") == first.cache_stem("wk")
    assert IndexerKeyFold.load(path, 3).cache_stem("wk") == second.cache_stem("wk")
    assert first.cache_stem("wk") != second.cache_stem("wk")
    assert first.cache_stem("weights_proj") == "weights_proj"
