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


class _ResidentCheckpoint:
    """Small indexable BF16 checkpoint for resident-copy testing."""

    def __init__(self, table):
        self.table = table

    def ngram_table(self):
        return self.table


@torch.no_grad()
def test_ngram_resident_copy_matches_lookup():
    """Resident copy preserves exact BF16 values and uses separate storage."""
    cfg = NGramConfig(
        vocab_size=128,
        ngram_vocab_size_base=101,
        seed=42,
        eos_token_id=2,
        ngram_size=3,
        heads_per_ngram=8,
        embed_dim=2560,
    )

    generator = torch.Generator().manual_seed(39)
    table = torch.randn(
        4096,
        cfg.row_width,
        generator=generator,
        dtype=torch.float32,
    ).bfloat16()

    checkpoint = _ResidentCheckpoint(table)

    baseline = Qwen38NGramEmbedding(None, cfg, checkpoint, residency="mmap")
    resident = Qwen38NGramEmbedding(None, cfg, checkpoint, residency="copy")

    resident.initialize(chunk_rows=128)

    assert resident.table.dtype == torch.bfloat16
    assert resident.table.shape == table.shape
    assert resident.table.data_ptr() != table.data_ptr()
    assert resident.resident_table_bytes == table.numel() * table.element_size()
    assert resident.startup_seconds is not None

    # Use bounded row indices so the synthetic table is sufficient.
    indices = torch.tensor(
        [
            [[0] * cfg.heads, [31] * cfg.heads],
            [[127] * cfg.heads, [255] * cfg.heads],
        ],
        dtype=torch.long,
    )

    expected = baseline.lookup(indices)
    actual = resident.lookup(indices)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.no_grad()
def test_ngram_resident_copy_rejects_sparse_callable(expect_error):
    """Full-table residency requires an indexable CPU BF16 tensor."""
    cfg = NGramConfig(
        vocab_size=128,
        ngram_vocab_size_base=101,
        seed=42,
        eos_token_id=2,
        ngram_size=3,
        heads_per_ngram=8,
        embed_dim=2560,
    )

    resident = Qwen38NGramEmbedding(
        None,
        cfg,
        _SparseCheckpoint(cfg.row_width),
        residency="copy",
    )

    with expect_error(TypeError, "Resident-copy mode requires"):
        resident.initialize()


@torch.no_grad()
def test_ngram_pread_matches_index_lookup(tmp_path):
    """Raw BF16 pread must preserve every bit of the indexed lookup."""
    cfg = NGramConfig(
        vocab_size=128,
        ngram_vocab_size_base=101,
        seed=42,
        eos_token_id=2,
        ngram_size=3,
        heads_per_ngram=8,
        embed_dim=2560,
    )

    generator = torch.Generator().manual_seed(39)
    table = (
        torch.randn(
            4096,
            cfg.row_width,
            generator=generator,
        )
        .bfloat16()
        .contiguous()
    )

    checkpoint = _ResidentCheckpoint(table)

    raw_path = tmp_path / "ngram.bf16"
    raw_path.write_bytes(table.view(torch.int16).numpy().tobytes())

    baseline = Qwen38NGramEmbedding(None, cfg, checkpoint, lookup_backend="index")
    pread = Qwen38NGramEmbedding(
        None,
        cfg,
        checkpoint,
        lookup_backend="pread",
        pread_path=raw_path,
    )

    indices = torch.tensor(
        [
            [[0] * cfg.heads, [31] * cfg.heads],
            [[127] * cfg.heads, [255] * cfg.heads],
        ],
        dtype=torch.long,
    )

    try:
        expected = baseline.lookup(indices)
        actual = pread.lookup(indices)
        assert torch.equal(
            actual.view(torch.int16),
            expected.view(torch.int16),
        )
    finally:
        pread.close()


def test_ngram_sharded_resident_copy_exact_bf16():
    """Resident shards preserve BF16 bits and global-row indexing."""
    from types import SimpleNamespace

    import numpy as np
    import torch

    from models.demos.qwen38_flash_next.tt.weight_mapping import ResidentNGramTable

    shard0 = np.arange(32, dtype=np.uint16).reshape(4, 8)
    shard1 = np.arange(32, 64, dtype=np.uint16).reshape(4, 8)

    source = SimpleNamespace(
        _maps=[shard0, shard1],
        rows_per_shard=4,
        dim=8,
        num_rows=8,
    )

    resident = ResidentNGramTable(source, chunk_rows=2)

    ids = torch.tensor([[0, 3, 4, 7], [5, 2, 6, 1]])

    expected_bits = np.concatenate(
        [shard0, shard1],
        axis=0,
    )[ids.numpy()].copy()

    expected = torch.from_numpy(expected_bits).view(torch.bfloat16)

    actual = resident[ids]

    assert torch.equal(
        actual.view(torch.int16),
        expected.view(torch.int16),
    )

    assert resident.resident_table_bytes == 128

    # Mutating the original source must not affect resident storage.
    shard0[:] = 0
    shard1[:] = 0

    actual_after_mutation = resident[ids]

    assert torch.equal(
        actual_after_mutation.view(torch.int16),
        expected.view(torch.int16),
    )


def test_model_ngram_lookup_overlaps_preceding_layer(monkeypatch):
    """TEN-39: lookup starts before layer 0 and reaches PLE layer."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import ttnn
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel

    events = []
    future = Mock()

    def start_lookup(tokens, previous_context):
        events.append("start_lookup")
        assert previous_context == "context"
        return future

    def layer0_forward(h, **kwargs):
        events.append("layer0_forward")
        assert events[0] == "start_lookup"
        return "intermediate"

    def layer1_forward(h, **kwargs):
        events.append("layer1_forward")
        assert h == "intermediate"
        assert kwargs["pending_ngram"] is future
        assert kwargs["ple_input_ids"] == "tokens"
        return "output"

    layer0 = SimpleNamespace(
        ple=None,
        forward=layer0_forward,
    )
    layer1 = SimpleNamespace(
        ple=object(),
        ngram=SimpleNamespace(start_lookup=start_lookup),
        ple_state=SimpleNamespace(token_context="context"),
        forward=layer1_forward,
    )

    model = object.__new__(Qwen38FlashNextModel)
    model.layers = [layer0, layer1]
    model.enable_ngram_overlap = True

    monkeypatch.setattr(ttnn, "deallocate", lambda x: None)

    result = model._run_layers("input", "prefill", "tokens")

    assert result == "output"
    assert events == [
        "start_lookup",
        "layer0_forward",
        "layer1_forward",
    ]
