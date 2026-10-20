# SPDX-License-Identifier: Apache-2.0
"""Galaxy (8x4) TTNN integration tests for Qwen3.8 Flash-Next n-gram embedding.

Requires 32 Blackhole devices. Uses a deterministic sparse checkpoint to avoid
allocating the full n-gram table. This tests host lookup -> TTNN mesh upload ->
per-chip output, not a device-side hashing or embedding kernel.
"""

import pytest
import torch

from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, per_device
from models.demos.qwen38_flash_next.tt.ngram_embedding import NGramConfig, Qwen38NGramEmbedding


class _SparseCheckpoint:
    def __init__(self, width):
        self.width = width
        self.requested = []

    def ngram_table(self):
        return self.read_rows

    def read_rows(self, indices):
        indices = torch.as_tensor(indices, dtype=torch.long)
        self.requested.extend(indices.tolist())
        # Small, exactly representable BF16 values, deterministic per row.
        value = (indices % 97).to(torch.float32) / 2
        column = torch.arange(self.width, dtype=torch.float32) % 8
        return (value[:, None] + column[None, :]).to(torch.bfloat16)


def _make_embedding(mesh_device):
    cfg = NGramConfig(
        vocab_size=151936,
        ngram_vocab_size_base=1009,
        seed=17,
        eos_token_id=2,
        ngram_size=3,
        heads_per_ngram=8,
        embed_dim=2560,
        ple_layer_index=0,
    )
    checkpoint = _SparseCheckpoint(cfg.row_width)
    return Qwen38NGramEmbedding(mesh_device, cfg, checkpoint), checkpoint


def _assert_dp_rows_match_host(mesh_device, device_tensor, expected, *, atol=0.0):
    """Check independent DP rows and replicated TP columns."""
    actual = per_device(mesh_device, device_tensor)
    dp, tp = mesh_device.shape

    # Host reference: [DP,T,E]; device output: [DP,TP,T,E].
    assert expected.ndim == 3
    assert expected.shape[0] == dp
    assert actual.shape == (dp, tp, *expected.shape[1:])

    for row in range(dp):
        want = expected[row].float()
        for col in range(tp):
            torch.testing.assert_close(actual[row, col], want, rtol=0, atol=atol)
            torch.testing.assert_close(actual[row, col], actual[row, 0], rtol=0, atol=0)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", [1, 32], ids=["decode", "prefill32"])
def test_ngram_embedding_galaxy_matches_host(mesh_device, tokens):
    embedding, checkpoint = _make_embedding(mesh_device)
    dp, _ = mesh_device.shape

    # Independent token streams for each DP row.
    ids = (torch.arange(dp * tokens, dtype=torch.long).reshape(dp, tokens) * 13 + 7) % embedding.cfg.vocab_size

    if tokens > 2:
        ids[:, tokens // 2] = 2  # EOS boundary in every DP stream.

    host, expected_context = embedding.forward_host(ids)
    result, actual_context = embedding.forward(ids)

    assert torch.equal(actual_context, expected_context)
    _assert_dp_rows_match_host(mesh_device, result, host)
    assert checkpoint.requested, "checkpoint was not queried"


@torch.no_grad()
@parametrize_galaxy()
def test_ngram_embedding_galaxy_incremental_context(mesh_device):
    embedding, _ = _make_embedding(mesh_device)
    dp, tp = mesh_device.shape

    # Each DP row has an independent sequence, including an EOS boundary.
    base = torch.tensor([11, 12, 2, 21, 22, 23, 24, 25], dtype=torch.long)
    ids = base.unsqueeze(0).repeat(dp, 1)
    ids += torch.arange(dp, dtype=torch.long).unsqueeze(1) * 100
    ids[:, 2] = 2

    full, full_context = embedding.forward_host(ids)

    chunks = [ids[:, :3], ids[:, 3:6], ids[:, 6:]]
    context = None
    device_outputs = []

    for chunk in chunks:
        result, context = embedding.forward(chunk, previous_context=context)
        actual = per_device(mesh_device, result)

        assert actual.shape == (dp, tp, chunk.shape[1], embedding.cfg.embed_dim)

        # Each DP row must match its own host reference.
        for row in range(dp):
            for col in range(tp):
                torch.testing.assert_close(actual[row, col], actual[row, 0], rtol=0, atol=0)

        device_outputs.append(actual[:, 0])

    # Concatenate chunks along the token dimension for every DP row.
    reconstructed = torch.cat(device_outputs, dim=1)

    torch.testing.assert_close(reconstructed, full.float(), rtol=0, atol=0)
    assert torch.equal(context, full_context)


@torch.no_grad()
def test_hf_ngram_reference_initialization():
    """Verify that the shared official HF n-gram reference can be constructed."""
    cfg = ref.text_config(
        vocab_size=128,
        ngram_vocab_size_base=101,
        ngram_size=3,
        heads_per_ngram=8,
    )
    hf_ngram = ref.ngram(cfg, seed=42, layer_idx=0)

    assert isinstance(hf_ngram, torch.nn.Module)
    assert not hf_ngram.training


@torch.no_grad()
def test_sparse_rows_indexable_checkpoint_requires_torch_indices():
    """Regression: non-callable checkpoint tables require torch.LongTensor indices."""
    from models.demos.qwen38_flash_next.tt.ngram_embedding import sparse_rows

    class IndexableTable:
        def __init__(self):
            self.rows = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)
            self.received_indices = None

        def __getitem__(self, ids):
            self.received_indices = ids
            ids = ids.reshape(-1).long()
            return self.rows[ids]

    table = IndexableTable()
    indices = torch.tensor([[[7, 2], [7, 0], [15, 2]]], dtype=torch.long)

    result = sparse_rows(table, indices, row_width=8, heads=2)
    expected = table.rows[indices].reshape(1, 3, 16)

    assert isinstance(table.received_indices, torch.Tensor)
    assert table.received_indices.dtype == torch.long
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
