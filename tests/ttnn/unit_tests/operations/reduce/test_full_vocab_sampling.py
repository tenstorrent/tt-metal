# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check eager dispatch and trace replays against a stable FP64 sort."""

import pytest
import torch

import ttnn
from ttnn._full_vocab_sampling import SamplingState, sample_full_vocab
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch


@pytest.mark.merge_gate
def test_full_vocab_sampling_is_private():
    assert not hasattr(ttnn, "SamplingState")
    assert not hasattr(ttnn, "sample_full_vocab")


def _draw(seed, counter):
    x = (seed + counter * 0x9E3779B9) % 2**32
    x = ((x ^ (x >> 16)) * 0x7FEB352D) % 2**32
    x = ((x ^ (x >> 15)) * 0x846CA68B) % 2**32
    return (x ^ (x >> 16)) / 2**32


def _expected(scores, controls, uniform):
    k, p, temperature, min_p = controls
    p, temperature, min_p = torch.tensor([p, temperature, min_p], dtype=torch.float32).tolist()
    if not temperature or k == 1:
        return int(scores.argmax())
    weights = ((scores.double() - scores.max()) / temperature).exp()
    ids = torch.argsort(scores, descending=True, stable=True)
    ids = ids[torch.isfinite(scores[ids]) & (weights[ids] >= min_p)]
    if 1 < k < len(ids):
        ids = ids[scores[ids] >= scores[ids[k - 1]]]
    cdf = weights[ids].cumsum(0)
    if p < 1:
        cdf = cdf[: int(torch.searchsorted(cdf, cdf[-1] * p)) + 1]
    return int(ids[torch.searchsorted(cdf, cdf[-1] * uniform, right=True)])


_mesh_cases = pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param((1, 1), {"trace_region_size": 32_000_000}, id="tp1"),
        pytest.param((1, 2), {"trace_region_size": 32_000_000, "fabric_config": ttnn.FabricConfig.FABRIC_1D}, id="tp2"),
        pytest.param((1, 4), {"trace_region_size": 32_000_000, "fabric_config": ttnn.FabricConfig.FABRIC_1D}, id="tp4"),
        pytest.param((1, 8), {"trace_region_size": 32_000_000, "fabric_config": ttnn.FabricConfig.FABRIC_1D}, id="tp8"),
    ],
    indirect=True,
)


@pytest.mark.merge_gate
@skip_for_slow_dispatch()
@_mesh_cases
@pytest.mark.parametrize("short", [True, False])
def test_full_vocab_sampling(mesh_device, short, expect_error):
    if not SamplingState.supports_device(mesh_device):
        pytest.skip("Full-vocabulary sampling requires a supported mesh")
    # Include wide shards and padding that must never win.
    # Gemma 3 has 262208 real tokens and a 262400-token padded head.
    width, vocab = (262400, 262208) if mesh_device.get_num_devices() == 8 else (152064, 152061)
    x = torch.randn(32, width, generator=torch.Generator().manual_seed(421)).bfloat16()
    x[:, vocab:] = 200
    x[4, vocab:] = torch.nan
    x[0, [0, vocab - 1]] = 100
    x[1, :vocab] = 0
    x[2, :vocab] = -torch.inf
    x[2, [0, width // 2, vocab - 1]] = 1
    x[3, :vocab] = -torch.inf
    x[3, [9, width // 2 + 2]] = 0
    if not short:
        # The previous Q24 multiplier kept one extra token at p=0.9.
        # With this draw the FP64 reference selects 106998 instead of 106999.
        x[27, :41] = 0
        x[27, 41:125049] = -7
        x[27, 125049:vocab] = -torch.inf
    # The FP32 values immediately below and above 1/65536 must not
    # collapse to the same cutoff. Ties at k=64 retain all 65536 scores.
    x[24:27, :65536] = 0
    x[24:27, 65536:vocab] = -torch.inf
    x[28, 0] = torch.inf
    x[29, vocab - 1] = torch.nan
    x[30, :vocab] = -torch.inf
    logits = ttnn.from_torch(
        x.view(1, 1, 32, -1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=3),
    )
    state = SamplingState(
        mesh_device, vocab_size=vocab, shard_width=width // mesh_device.get_num_devices(), short=short
    )
    params = [
        (0, 1, 0, 0),
        (32, 0.5, 1, 0),
        (2, 1, 1, 0),
        (2, 0.5, 1, 0),
        (1, 1, 1, 0),
        (33, 0.95, 0.7, 0),
        (64, 0.8, 1, 0.05),
    ]
    if not short:
        params += [(0, 1, 1, 0), (-1, 0.9, 1, 0), (65, 0.9, 1.3, 0), (500, 0.8, 0.7, 0.01), (vocab, 1, 0.8, 0.05)]
    seeds = [(i * 0x85EBCA6B + 421) % 2**32 for i in range(32)]
    live = [True] * 31 + [False]
    output = sample_full_vocab(logits, state)
    for replica in ttnn.get_device_tensors(output):
        ids = ttnn.to_torch(replica).flatten().tolist()
        assert ids[:4] == [0, 0, 0, 9]
        assert ids[28:31] == [0, 0, 0]
    with expect_error(ValueError, "interleaved DRAM"):
        sample_full_vocab(logits, state, output_tensor=logits)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        assert sample_full_vocab(logits, state, output_tensor=output) is output
    finally:
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    try:
        for i in range(3):
            rows = [params[(r + i) % len(params)] for r in range(32)]
            counters = [i * 13 + r for r in range(32)]
            # Reuse the captured buffers with different histogram pages, score
            # magnitudes and winners. Leave the cutoff and invalid rows intact.
            x[4:24, :vocab] = torch.randn(20, vocab, generator=torch.Generator().manual_seed(422 + i)).bfloat16()
            x[4, i] = 100
            x[5, [i, vocab - 1]] = torch.tensor([64.0, 63.75], dtype=torch.bfloat16)
            rows[4], rows[5] = (32, 1, 1, 0), (2, 1, 0.05, 0)
            # Exercise mixed rows, including ties at the maximum, and change
            # only the threshold between replays of each sampling program.
            rows[2] = (32, 1, 1, 1)
            rows[6] = (32, 0.9, 0.75, (0.0, 0.05, 1.0)[i])
            rows[7] = (64 if short else 65, 0.9, 0.75, 0.1)
            rows[8] = (32 if short else 0, 1, 1, 0.05)
            counters[5] = 2**32 - 1
            # Adding 63 to both BF16 scores must not move the top-p boundary.
            # Seed 2 selects the second token if both survive. Exercise the
            # nearest FP32 cutoff and its neighbors in both sampling programs.
            cutoff = 0.7523362040519714 + (i - 1) * 2**-24
            for r, offset in ((22, 0), (23, 63)):
                x[r, :vocab] = -torch.inf
                x[r, 0], x[r, vocab - 1] = offset + 1, offset
                rows[r] = (2 if short else 65, cutoff, 0.9, 0)
                seeds[r], counters[r] = 2, 0
                assert _expected(x[r, :vocab], rows[r], _draw(2, 0)) == (vocab - 1 if i == 2 else 0)
            host = ttnn.from_torch(
                x.view(1, 1, 32, -1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=3),
            )
            ttnn.copy_host_to_device_tensor(host, logits)
            if i == 0:
                for r, p in enumerate((2**-16 - 2**-40, 2**-16, 2**-16 + 2**-39), start=24):
                    rows[r] = (64 if short else 0, p, 1, 0)
                    seeds[r], counters[r] = 40, 0
                    assert _expected(x[r, :vocab], rows[r], _draw(40, 0)) == int(r == 26)
            if not short and i == 0:
                rows[27] = (0, 0.9, 1, 0)
                seeds[27] = 2149984201
                counters[27] = 4
                assert _expected(x[27, :vocab], rows[27], _draw(seeds[27], counters[27])) == 106998
            top_k, top_p, temperature, min_p = zip(*rows)
            controls = dict(
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                min_p=min_p,
                active=live,
                seeds=seeds,
                counters=counters,
            )
            for name, bad in (
                ("top_p", [0] * 32),
                ("seeds", [-1] * 32),
                ("active", live[:-1]),
                ("temperature", [float("nan")] * 32),
            ):
                with expect_error(ValueError, "Expected|Invalid"):
                    state.update(**{**controls, name: bad})
            if short:
                with expect_error(ValueError, "Short sampling requires"):
                    state.update(**{**controls, "top_k": [65] * 32})
            state.update(**controls)
            sample_full_vocab(logits, state, output_tensor=output)
            for replica in ttnn.get_device_tensors(output):
                assert ttnn.to_torch(replica).flatten()[22:24].tolist() == [vocab - 1 if i == 2 else 0] * 2
            # Replay from the same seed and counter as the eager call.
            state.update(**controls)
            for _ in range(2):
                ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
                expected = [_expected(x[r, :vocab], rows[r], _draw(seeds[r], counters[r])) for r in range(28)] + [0] * 4
                for replica in ttnn.get_device_tensors(output):
                    assert ttnn.to_torch(replica).flatten().tolist() == expected
                for r in range(28):
                    counters[r] = (counters[r] + int(top_k[r] != 1 and temperature[r] != 0)) % 2**32
                with expect_error(RuntimeError, r"rows \[28, 29, 30\]"):
                    state.check_errors()
                assert state.read_rng_state() == (seeds, counters)
                for replica in ttnn.get_device_tensors(state.controls):
                    words = ttnn.to_torch(replica).long()
                    assert words[:32, 5].tolist() == counters
                    assert words[:32, 13].tolist() == [0] * 28 + [1, 1, 1, 0]
    finally:
        ttnn.release_trace(mesh_device, tid)


@pytest.mark.merge_gate
@skip_for_slow_dispatch()
@_mesh_cases
@pytest.mark.parametrize("short", [True, False])
def test_full_vocab_tie_distribution(mesh_device, short):
    """Check all tied IDs across shards and the top-p boundary next to 0.5."""
    if not SamplingState.supports_device(mesh_device):
        pytest.skip("Full-vocabulary sampling requires a supported mesh")
    x = torch.full((32, 1024), -torch.inf, dtype=torch.bfloat16)
    x[:8, [16, 1000]] = 0
    x[8:16, [3, 511, 512, 1000]] = torch.tensor([2.0, 1.0, 1.0, 0.0]).bfloat16()
    x[16:, ::8] = 0
    logits = ttnn.from_torch(
        x.view(1, 1, 32, -1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=3),
    )
    state = SamplingState(mesh_device, vocab_size=1024, shard_width=1024 // mesh_device.get_num_devices(), short=short)
    output = sample_full_vocab(logits, state)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        sample_full_vocab(logits, state, output_tensor=output)
    finally:
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    try:
        state.update(
            top_k=[2] * 16 + [64] * 16,
            top_p=[0.5 - 2**-25, 0.5, 0.5 + 2**-24, 1] * 2 + [1] * 8 + [0.75] * 16,
            temperature=[1] * 32,
            min_p=[0] * 32,
            active=[True] * 32,
            seeds=[i + 421 for i in range(32)],
            counters=[0] * 32,
        )
        samples = []
        for _ in range(1024):
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            ids = [ttnn.to_torch(t).flatten().long() for t in ttnn.get_device_tensors(output)]
            assert all(torch.equal(other, ids[0]) for other in ids[1:])
            samples.append(ids[0])
        samples = torch.stack(samples)
        assert (samples[:, [0, 1, 4, 5]] == 16).all()
        assert samples[:, [2, 3, 6, 7]].unique().tolist() == [16, 1000]
        # All ties at the kth score survive. Top-p then keeps a stable prefix.
        # Fixed seeds make the chi-squared tests reproducible.
        for draws, support, probabilities, limit in (
            (samples[:, 8:16], [3, 511, 512], torch.tensor([2.0, 1.0, 1.0]).double().softmax(0), 18.43),
            (samples[:, 16:], list(range(0, 768, 8)), torch.ones(96, dtype=torch.double) / 96, 156.0),
        ):
            unique, counts = draws.unique(return_counts=True)
            assert unique.tolist() == support
            expected = draws.numel() * probabilities
            assert ((counts - expected).square() / expected).sum().item() < limit
    finally:
        ttnn.release_trace(mesh_device, tid)


@pytest.mark.merge_gate
@pytest.mark.parametrize(
    "blackhole,cores,shape,padded,expected",
    [
        (True, 96, (1, 4), 152064, True),
        (True, 95, (1, 4), 152064, False),
        (False, 64, (1, 8), 128256, True),
        (False, 63, (1, 8), 128256, False),
        (False, 64, (2, 4), 128256, False),
        (False, 64, (1, 8), 128288, False),
        (False, 64, (1, 1), 262016, True),
        (False, 64, (1, 1), 262048, False),
        (True, 96, (1, 1), 262144, True),
        (False, 64, (1, 8), 262400, True),
        (True, 96, (1, 8), 524288, False),
    ],
)
def test_full_vocab_layout(monkeypatch, blackhole, cores, shape, padded, expected):
    from types import SimpleNamespace

    device = SimpleNamespace(
        shape=shape,
        get_num_devices=lambda: shape[0] * shape[1],
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=cores, y=1),
    )
    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda d: blackhole)
    monkeypatch.setattr(ttnn.device, "is_wormhole_b0", lambda d: not blackhole)
    assert SamplingState.supports_layout(device, vocab_size=padded - 1, padded_vocab_size=padded) == expected
