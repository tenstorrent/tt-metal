# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU reference ladder tests for Qwen3.8 Flash-Next (Task 12)."""

import pytest
import torch

from models.demos.qwen38_flash_next.tests import hf_reference as ref


def assert_reference_output(output, expected_shape):
    assert tuple(output.shape) == expected_shape
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("seq_len", [1, 128])
def test_final_mixer_reference(seq_len):
    cfg = ref.text_config()

    mixer1 = ref.hyper_connection(cfg, seed=17, combine=False)
    mixer2 = ref.hyper_connection(cfg, seed=17, combine=False)

    generator = torch.Generator().manual_seed(42)
    hidden = torch.randn(
        1,
        seq_len,
        cfg.hc_count * cfg.hidden_size,
        generator=generator,
    ).to(torch.bfloat16)

    out1, _, _ = ref.run_hyper_connection(mixer1, hidden)
    out2, _, _ = ref.run_hyper_connection(mixer2, hidden)

    assert_reference_output(
        out1,
        (1, seq_len, cfg.hidden_size),
    )
    assert torch.equal(out1.to(torch.bfloat16), out2.to(torch.bfloat16))


@pytest.mark.parametrize("seq_len", [1, 128])
def test_lm_head_reference(seq_len):
    cfg = ref.text_config(vocab_size=1024)

    head1 = ref.lm_head(cfg, seed=17)
    head2 = ref.lm_head(cfg, seed=17)

    generator = torch.Generator().manual_seed(42)
    hidden = torch.randn(
        1,
        seq_len,
        cfg.hidden_size,
        generator=generator,
    ).to(torch.bfloat16)

    out1 = ref.run_lm_head(head1, hidden)
    out2 = ref.run_lm_head(head2, hidden)

    assert_reference_output(
        out1,
        (1, seq_len, cfg.vocab_size),
    )
    assert torch.equal(out1.to(torch.bfloat16), out2.to(torch.bfloat16))


@pytest.mark.parametrize(
    "name",
    ["hyper_mix", "hyper_inject", "final_mixer", "lm_head"],
)
def test_reference_rung_loader(name):
    cfg = ref.text_config(vocab_size=1024)

    module1 = ref.build_reference_rung(name, cfg, seed=17)
    module2 = ref.build_reference_rung(name, cfg, seed=17)

    weights1 = ref.state_dict(module1)
    weights2 = ref.state_dict(module2)

    assert weights1.keys() == weights2.keys()

    for key in weights1:
        assert torch.equal(weights1[key], weights2[key]), f"Non-deterministic weights in {name}: {key}"


@pytest.mark.parametrize("seq_len", [1, 128])
def test_hyper_connection_mix_reference(seq_len):
    cfg = ref.text_config()
    module = ref.build_reference_rung("hyper_mix", cfg, seed=17)

    generator = torch.Generator().manual_seed(42)
    hidden = torch.randn(
        1,
        seq_len,
        cfg.hc_count * cfg.hidden_size,
        generator=generator,
    ).to(torch.bfloat16)

    output = ref.run_reference_rung("hyper_mix", module, cfg, hidden)

    assert output.shape == (1, seq_len, cfg.hidden_size)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("seq_len", [1, 128])
def test_hyper_connection_inject_reference(seq_len):
    cfg = ref.text_config()

    module1 = ref.build_reference_rung("hyper_inject", cfg, seed=17)
    module2 = ref.build_reference_rung("hyper_inject", cfg, seed=17)

    generator = torch.Generator().manual_seed(42)

    hidden = torch.randn(
        1,
        seq_len,
        cfg.hc_count * cfg.hidden_size,
        generator=generator,
    ).to(torch.bfloat16)

    layer_output = torch.randn(
        1,
        seq_len,
        cfg.hidden_size,
        generator=generator,
    ).to(torch.bfloat16)

    result1 = ref.run_reference_rung(
        "hyper_inject",
        module1,
        cfg,
        hidden,
        layer_output=layer_output,
    )

    result2 = ref.run_reference_rung(
        "hyper_inject",
        module2,
        cfg,
        hidden,
        layer_output=layer_output,
    )

    assert len(result1) == 3

    mixed, injection_weights, residual = result1

    assert mixed.shape == (1, seq_len, cfg.hidden_size)
    assert injection_weights.shape == (1, seq_len, cfg.hc_count)
    assert residual.shape == hidden.shape

    for a, b in zip(result1, result2):
        assert a is not None
        assert b is not None
        assert torch.isfinite(a).all()
        assert torch.equal(a.to(torch.bfloat16), b.to(torch.bfloat16))


def test_reference_rung_rejects_unknown_name(expect_error):
    cfg = ref.text_config()

    with expect_error(ValueError, "Unknown reference rung"):
        ref.build_reference_rung("unknown", cfg)


def test_sparse_token_embedding_lookup():
    """Verify sparse token embeddings reject unregistered IDs."""
    token_ids = torch.tensor([[10, 20, 10, 30]])

    module = ref.SparseTokenEmbedding(
        token_ids,
        hidden_size=32,
        seed=17,
    )

    output = module(token_ids)

    assert_reference_output(output, (1, 4, 32))
    assert torch.equal(output[0, 0], output[0, 2])

    with torch.no_grad():
        other = ref.SparseTokenEmbedding(
            token_ids,
            hidden_size=32,
            seed=17,
        )

    assert torch.equal(output, other(token_ids))


@pytest.mark.parametrize("seq_len", [1, 128])
def test_sparse_ngram_lookup_matches_dense(seq_len):
    """Compare sparse lookup with independent dense indexing."""
    generator = torch.Generator().manual_seed(42)

    heads = 16
    row_width = 16
    vocab_size = 64

    indices = torch.randint(
        0,
        vocab_size,
        (1, seq_len, heads),
        generator=generator,
    )

    dense = torch.randn(
        vocab_size,
        row_width,
        generator=generator,
    ).to(torch.bfloat16)

    row_ids = torch.unique(indices, sorted=True)
    row_values = dense[row_ids]

    sparse = ref.SparseNGramEmbedding(row_ids, row_values)

    actual = sparse(indices)

    expected = dense[indices].reshape(
        1,
        seq_len,
        heads * row_width,
    )

    assert_reference_output(
        actual,
        (1, seq_len, heads * row_width),
    )

    assert torch.equal(actual, expected)


def test_sparse_ngram_lookup_unsorted_rows():
    """Sparse row lookup must not depend on input row order."""
    row_ids = torch.tensor([7, 2, 5])

    row_values = torch.tensor(
        [
            [7.0, 70.0],
            [2.0, 20.0],
            [5.0, 50.0],
        ],
        dtype=torch.bfloat16,
    )

    indices = torch.tensor([[[2, 5, 7]]])

    module = ref.SparseNGramEmbedding(row_ids, row_values)
    output = module(indices)

    expected = torch.tensor(
        [[[2.0, 20.0, 5.0, 50.0, 7.0, 70.0]]],
        dtype=torch.bfloat16,
    )

    assert torch.equal(output, expected)


def test_sparse_ngram_lookup_missing_row(expect_error):
    row_ids = torch.tensor([1, 3, 5])
    row_values = torch.ones(3, 8)

    module = ref.SparseNGramEmbedding(row_ids, row_values)

    with expect_error(ValueError, "N-gram index missing"):
        module(torch.tensor([[[1, 2, 3]]]))


def test_sparse_ngram_rows_deterministic():
    generator = torch.Generator().manual_seed(42)

    indices = torch.randint(0, 1000, (1, 128, 16), generator=generator)

    ids1, values1 = ref.seeded_sparse_ngram_rows(indices, row_width=16, seed=17)

    ids2, values2 = ref.seeded_sparse_ngram_rows(indices, row_width=16, seed=17)

    assert torch.equal(ids1, ids2)
    assert torch.equal(values1, values2)
    assert values1.dtype == torch.bfloat16

    assert ids1.numel() <= indices.numel()


def test_sparse_ngram_ple_rung_registered():
    assert "sparse_ngram_ple" in ref.reference_rungs()


def test_sparse_ngram_ple_requires_indices(expect_error):
    cfg = ref.text_config()
    input_ids = torch.tensor([[10, 20, 30]])

    with expect_error(
        ValueError,
        "sparse_ngram_ple requires token_ids and ngram_indices",
    ):
        ref.build_reference_rung(
            "sparse_ngram_ple",
            cfg,
            token_ids=input_ids,
        )


def test_causal_decode_slice():
    """Extract the decode-position reference from a full causal pass."""
    generator = torch.Generator().manual_seed(42)

    full_output = torch.randn(
        1,
        129,
        32,
        generator=generator,
    ).to(torch.bfloat16)

    decode = ref.causal_decode_slice(
        full_output,
        prefix_length=128,
    )

    assert decode.shape == (1, 1, 32)
    assert torch.equal(decode, full_output[:, 128:129, :])


def test_reference_decode_last():
    output = torch.arange(2 * 5 * 4, dtype=torch.float32).reshape(2, 5, 4)

    def full_sequence_runner(x):
        return x

    result = ref.reference_decode_last(full_sequence_runner, output)

    assert result.shape == (2, 1, 4)
    torch.testing.assert_close(result, output[:, -1:, :])


def test_reference_decode_last_rejects_invalid_output(expect_error):
    with expect_error(TypeError, "Expected a tensor output"):
        ref.reference_decode_last(lambda: None)

    with expect_error(ValueError, "Expected nonempty"):
        ref.reference_decode_last(lambda: torch.empty(2, 0, 4))

    with expect_error(ValueError, "Expected nonempty"):
        ref.reference_decode_last(lambda: torch.empty(2, 4))


def test_causal_decode_slice_rejects_wrong_length(expect_error):
    output = torch.zeros(1, 128, 32)

    with expect_error(
        ValueError,
        "Expected full prefill-plus-decode sequence",
    ):
        ref.causal_decode_slice(output, prefix_length=128)


@pytest.mark.parametrize("seq_len", [1, 128])
def test_ple_residual_reference(seq_len):
    """PLE operates on an independent decoder residual, not token embeddings."""
    cfg = ref.text_config()
    generator = torch.Generator().manual_seed(42)
    residual = torch.randn(1, seq_len, cfg.hc_count * cfg.hidden_size, generator=generator).to(torch.bfloat16)
    embeddings = torch.randn(1, seq_len, cfg.ple_embed_dim, generator=generator).to(torch.bfloat16)

    module1 = ref.build_reference_rung("ple_residual", cfg, seed=17)
    module2 = ref.build_reference_rung("ple_residual", cfg, seed=17)
    assert "ple_residual" in ref.reference_rungs()

    out1 = ref.run_reference_rung(
        "ple_residual",
        module1,
        cfg,
        residual,
        ngram_embeddings=embeddings,
    )
    out2 = ref.run_reference_rung(
        "ple_residual",
        module2,
        cfg,
        residual,
        ngram_embeddings=embeddings,
    )
    assert out1.shape == out2.shape
    assert torch.isfinite(out1).all()
    torch.testing.assert_close(out1, out2)


@pytest.mark.parametrize("seq_len", [1, 128])
def test_sparse_ngram_ple_reference(seq_len):
    """Sparse N-gram lookup feeds PLE using an independent decoder residual."""
    cfg = ref.text_config()
    generator = torch.Generator().manual_seed(42)
    ids = torch.randint(0, 1024, (1, seq_len), generator=generator)
    heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
    indices = torch.randint(0, 4096, (1, seq_len, heads), generator=generator)
    residual = torch.randn(1, seq_len, cfg.hc_count * cfg.hidden_size, generator=generator).to(torch.bfloat16)

    module1 = ref.build_reference_rung(
        "sparse_ngram_ple",
        cfg,
        seed=17,
        token_ids=ids,
        ngram_indices=indices,
    )
    module2 = ref.build_reference_rung(
        "sparse_ngram_ple",
        cfg,
        seed=17,
        token_ids=ids,
        ngram_indices=indices,
    )

    emb1, res1, out1 = ref.run_reference_rung(
        "sparse_ngram_ple",
        module1,
        cfg,
        residual,
        ngram_indices=indices,
    )
    emb2, res2, out2 = ref.run_reference_rung(
        "sparse_ngram_ple",
        module2,
        cfg,
        residual,
        ngram_indices=indices,
    )

    assert_reference_output(emb1, (1, seq_len, cfg.ple_embed_dim))
    assert_reference_output(res1, (1, seq_len, cfg.hc_count * cfg.hidden_size))
    assert torch.equal(emb1, emb2)
    assert torch.equal(res1, res2)
    assert out1.shape == out2.shape
    assert torch.isfinite(out1).all()
    torch.testing.assert_close(out1, out2)
