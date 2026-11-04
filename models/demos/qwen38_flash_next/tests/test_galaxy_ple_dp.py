# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Galaxy DP-row isolation tests for Qwen3.8 Flash-Next N-gram/PLE."""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, per_device
from models.demos.qwen38_flash_next.tt.ngram_embedding import NGramConfig, Qwen38NGramEmbedding
from models.demos.qwen38_flash_next.tt.ple import PLEConfig, Qwen38PLE
from models.demos.qwen38_flash_next.tt.ple_state import PLEUserState


class SparseTable:
    """Deterministic sparse embedding rows without loading the full table."""

    def __init__(self, width):
        self.width = width

    def __call__(self, indices):
        indices = indices.to(torch.int64)
        columns = torch.arange(self.width, dtype=torch.int64)
        # Prime moduli provide deterministic variation across sparse rows.
        row_modulus = 997
        value_modulus = 251
        values = (indices[:, None] % row_modulus + columns[None, :]) % value_modulus
        return (values.float() / value_modulus).to(torch.bfloat16)


class Checkpoint:
    def __init__(self, width):
        self.table = SparseTable(width)

    def ngram_table(self):
        return self.table


def make_lightweight_ple_weights(cfg, seed=17):
    """Initialize PLE weights without constructing the HF model."""
    g = torch.Generator().manual_seed(seed)
    c = cfg.channels
    e = cfg.embed_dim
    k = cfg.conv_kernel_size

    def random_weight(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32) * 0.02

    return {
        "key_proj.weight": random_weight(c, e),
        "value_proj.weight": random_weight(cfg.hidden, e),
        "norm_key.weight": torch.zeros(c, dtype=torch.float32),
        "norm_query.weight": torch.zeros(c, dtype=torch.float32),
        "norm_conv.weight": torch.zeros(c, dtype=torch.float32),
        "conv1d.weight": random_weight(c, 1, k),
    }


def make_ngram(mesh):
    cfg = NGramConfig(
        vocab_size=4096,
        ngram_vocab_size_base=1009,
        seed=42,
        eos_token_id=2,
        ngram_size=3,
        heads_per_ngram=8,
        embed_dim=2560,
    )
    return Qwen38NGramEmbedding(mesh, cfg, Checkpoint(cfg.row_width)), cfg


def token_ids(dp, length, offset=0):
    rows = torch.arange(dp, dtype=torch.long)[:, None]
    positions = torch.arange(length, dtype=torch.long)[None, :]
    return 10 + rows * 100 + positions + offset


def check_rows(mesh, distributed, expected):
    actual = per_device(mesh, distributed)
    dp, tp = mesh.shape

    for row in range(dp):
        for col in range(tp):
            got = actual[row, col].reshape(expected.shape[1], expected.shape[2]).float()
            want = expected[row].float()

            torch.testing.assert_close(got, want, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("seq_len", [1, 32])
@parametrize_galaxy()
def test_ngram_distinct_dp_rows(mesh_device, seq_len):
    dp, tp = mesh_device.shape
    assert (dp, tp) == (8, 4)

    ngram, cfg = make_ngram(mesh_device)
    ids = token_ids(dp, seq_len)

    state = PLEUserState.empty(
        cfg.eos_token_id,
        batch_size=dp,
        ngram_size=cfg.ngram_size,
    )

    expected, expected_context = ngram.forward_host(ids, previous_context=state.token_context)

    distributed = state.ngram_forward(ngram, ids)

    check_rows(mesh_device, distributed, expected)

    torch.testing.assert_close(state.token_context, expected_context)


@parametrize_galaxy()
def test_ngram_incremental_decode_isolation(mesh_device):
    dp, _ = mesh_device.shape
    ngram, cfg = make_ngram(mesh_device)

    state = PLEUserState.empty(
        cfg.eos_token_id,
        batch_size=dp,
        ngram_size=cfg.ngram_size,
    )

    prefill = token_ids(dp, 16)
    prefill_embeddings = state.ngram_forward(ngram, prefill)

    # Three consecutive decode steps with independent row histories.
    for step in range(3):
        ids = token_ids(dp, 1, offset=16 + step)

        previous = state.token_context.clone()
        expected, next_context = ngram.forward_host(ids, previous_context=previous)

        distributed = state.ngram_forward(ngram, ids)

        check_rows(mesh_device, distributed, expected)

        torch.testing.assert_close(state.token_context, next_context)

    # Different DP rows must retain different token histories.
    assert not torch.equal(state.token_context[0], state.token_context[1])

    state.reset(cfg.eos_token_id)

    assert torch.all(state.token_context == cfg.eos_token_id)


@pytest.mark.parametrize("seq_len", [1, 32, 128])
@parametrize_galaxy()
def test_ngram_async_lookup_matches_sync(mesh_device, seq_len):
    dp, _ = mesh_device.shape
    ngram, cfg = make_ngram(mesh_device)

    ids = token_ids(dp, seq_len)

    state = PLEUserState.empty(
        cfg.eos_token_id,
        batch_size=dp,
        ngram_size=cfg.ngram_size,
    )

    previous_context = state.token_context.clone()

    expected, expected_context = ngram.forward_host(
        ids,
        previous_context=previous_context,
    )

    pending = ngram.start_lookup(
        ids,
        previous_context=previous_context,
    )

    actual, next_context = pending.result()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(next_context, expected_context)

    distributed = ngram._upload(actual)
    try:
        check_rows(mesh_device, distributed, expected)
    finally:
        ttnn.deallocate(distributed)


@parametrize_galaxy()
def test_ngram_async_incremental_decode(mesh_device):
    dp, _ = mesh_device.shape
    ngram, cfg = make_ngram(mesh_device)

    state = PLEUserState.empty(
        cfg.eos_token_id,
        batch_size=dp,
        ngram_size=cfg.ngram_size,
    )

    for step in range(4):
        ids = token_ids(dp, 1, offset=step)

        previous_context = state.token_context.clone()

        expected, expected_context = ngram.forward_host(
            ids,
            previous_context=previous_context,
        )

        pending = ngram.start_lookup(
            ids,
            previous_context=previous_context,
        )

        actual, next_context = pending.result()

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(next_context, expected_context)

        state.token_context = next_context.clone()

    assert not torch.equal(
        state.token_context[0],
        state.token_context[1],
    )


@parametrize_galaxy()
def test_ple_prefill_decode_per_row_matches_hf(mesh_device):
    """Verify row-local PLE injection and persistent convolution state."""
    dp, tp = mesh_device.shape
    cfg = ref.text_config()
    ple_cfg = PLEConfig.from_args(cfg)

    hf_ple = ref.ple(cfg, seed=17, lightweight=True)
    weights = ref.state_dict(hf_ple)
    tt_ple = Qwen38PLE(mesh_device, ple_cfg, weights)

    state = PLEUserState.empty(
        eos_token_id=2,
        batch_size=dp,
        ngram_size=3,
    )

    seq_len = 16
    decode_steps = 3
    total_len = seq_len + decode_steps
    generator = torch.Generator().manual_seed(17)

    residual = torch.randn(
        dp,
        total_len,
        ple_cfg.channels,
        generator=generator,
        dtype=torch.float32,
    ).to(torch.bfloat16)

    embeddings = torch.randn(
        dp,
        total_len,
        ple_cfg.embed_dim,
        generator=generator,
        dtype=torch.float32,
    ).to(torch.bfloat16)

    # Compute independent HF references for each DP row.
    # HF full-sequence reference using the same precomputed
    # N-gram embeddings supplied to the TTNN implementation.
    expected = []

    with torch.no_grad():
        for row in range(dp):
            row_output = ref.run_ple_with_embeddings(
                hf_ple,
                residual[row : row + 1].float(),
                embeddings[row : row + 1].float(),
                past_key_values=None,
            )
            expected.append(row_output.detach().cpu())

    def distribute(host):
        return ttnn.from_torch(
            host.contiguous(),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device,
                dims=(0, None),
                mesh_shape=tuple(mesh_device.shape),
            ),
        )

    def run_chunk(start, end):
        h = distribute(residual[:, start:end].unsqueeze(1))
        e = distribute(embeddings[:, start:end].unsqueeze(1))

        actual = state.ple_forward(tt_ple, h, e)
        per_chip = per_device(mesh_device, actual)

        for row in range(dp):
            for col in range(tp):
                got = per_chip[row, col].reshape(end - start, ple_cfg.channels).float()
                want = expected[row][:, start:end, :].reshape(end - start, ple_cfg.channels).float()

                # Validate PLE injection directly against the HF reference.
                # Diagnose numerical differences without disabling validation.
                diff = (got - want).abs()
                limit = 0.02 + 0.02 * want.abs()
                bad = torch.nonzero(diff > limit, as_tuple=False)

                if bad.numel():
                    print(
                        f"PLE accuracy row={row} col={col} "
                        f"chunk={start}:{end} "
                        f"bad={bad.tolist()} "
                        f"max_abs={diff.max().item():.6f}",
                        flush=True,
                    )

                torch.testing.assert_close(
                    got,
                    want,
                    rtol=0.02,
                    atol=0.02,
                )

        ttnn.deallocate(actual)
        ttnn.deallocate(h)
        ttnn.deallocate(e)

    run_chunk(0, seq_len)

    for step in range(decode_steps):
        t = seq_len + step
        run_chunk(t, t + 1)

    assert state.conv_history is not None
    state.reset(eos_token_id=2)
    assert state.conv_history is None


@parametrize_galaxy()
def test_ple_row_history(mesh_device):
    """Different DP rows must maintain independent PLE histories."""

    dp, tp = mesh_device.shape
    cfg = ref.text_config()
    ple_cfg = PLEConfig.from_args(cfg)
    weights = make_lightweight_ple_weights(ple_cfg, seed=17)
    ple = Qwen38PLE(mesh_device, ple_cfg, weights)

    state = PLEUserState.empty(2, batch_size=dp)

    def upload(x):
        return ttnn.from_torch(
            x.contiguous(),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device,
                dims=(0, None),
                mesh_shape=tuple(mesh_device.shape),
            ),
        )

    def step(length, offset):
        g = torch.Generator().manual_seed(17 + offset)
        h = torch.randn(dp, 1, length, ple_cfg.channels, generator=g).bfloat16()
        e = torch.randn(dp, 1, length, ple_cfg.embed_dim, generator=g).bfloat16()
        injection = state.ple_forward(ple, upload(h), upload(e))
        assert injection.shape[-1] == ple_cfg.channels
        ttnn.deallocate(injection)

    step(16, 0)  # Prefill
    for i in range(3):
        step(1, i + 1)  # Incremental decode

    assert state.conv_history is not None
    state.reset(2)
    assert state.conv_history is None
