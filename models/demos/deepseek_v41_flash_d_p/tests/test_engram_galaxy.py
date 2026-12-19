# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Exercise the production Galaxy lookup with small, fully populated tables."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v41_flash_d_p.reference.ngram import EngramHasher, bucket_primes, hash_multipliers
from models.demos.deepseek_v41_flash_d_p.tt.engram_device import (
    DeviceTable,
    EngramLookup,
    engine_ids,
    new_history,
    new_tail,
)

CHUNK = 5120
LAYERS = (1, 14)
VOCAB = 2048


def _hasher() -> EngramHasher:
    primes = bucket_primes(len(LAYERS), 4, 8, 4096)
    counts = primes.flatten(1)
    return EngramHasher(
        layer_ids=LAYERS,
        max_ngram_size=4,
        n_heads=8,
        token_map=torch.arange(VOCAB) % 1009,
        pad_id=2,
        multipliers=hash_multipliers(LAYERS, 4, VOCAB),
        primes=primes,
        offsets=counts.cumsum(1) - counts,
    )


def _tables(mesh, hasher):
    tables, reference = {}, {}
    for index, layer in enumerate(LAYERS):
        count = int(hasher.primes[index].sum())
        generator = torch.Generator().manual_seed(layer)
        # Exact BFP8 values: exponent 127 and magnitudes in [64, 127].
        # Vary sign, row and column so permutation and padding bugs are visible.
        data = torch.randint(64, 128, (count, 256), generator=generator, dtype=torch.uint8)
        data[:, 1::2] |= 128

        def fill(lo, hi, out):
            out[:, :16] = 127
            out[:, 16:] = data[lo:hi].numpy()

        table = DeviceTable(mesh, count, layer)
        table.load(fill)
        tables[layer] = table
        values = (data & 127).float() / 64
        values[:, 1::2] *= -1
        reference[layer] = values
    return tables, reference


def _shards(tensor):
    return [ttnn.to_torch(t).reshape(-1) for t in ttnn.get_device_tensors(tensor)]


def _snapshot(rows):
    # Outputs are persistent and overwritten on the next call. Queue readbacks
    # before reusing the buffers, without a host synchronization between calls.
    return [ttnn.from_device(rows[layer], blocking=False) for layer in LAYERS]


def _check_repeats(mesh, snapshots, expected):
    ttnn.synchronize_device(mesh)
    for index, snapshot in enumerate(snapshots):
        for layer, rows in zip(LAYERS, snapshot, strict=True):
            assert torch.equal(torch.stack(_shards(rows)).reshape_as(expected[layer]), expected[layer]), (index, layer)


def _verify(lookup, result, tokens, valid, hasher, tables, preceding):
    rows, embedding = result
    assert not any(map(any, lookup.read_status()))
    expected_ids = tokens.clone()
    expected_ids[valid:] = VOCAB - 1
    for q, shard in enumerate(_shards(embedding)):
        assert torch.equal(shard.long(), expected_ids.view(8, -1)[q // 4])
    actual = {}
    for layer in LAYERS:
        indices, _ = hasher.hashes(tokens[:valid], layer, preceding)
        actual[layer] = torch.stack(_shards(rows[layer])).reshape(CHUNK, 24, 256)
        torch.testing.assert_close(actual[layer][:valid], tables[layer][indices], rtol=0, atol=0)
        assert not torch.count_nonzero(actual[layer][valid:])
    return actual


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(l1_small_size=24576, trace_region_size=32 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_engram_galaxy(mesh_device, expect_error):
    """Check exact rows, new buffers and state, then change IDs in a captured trace."""
    mesh = mesh_device
    hasher = _hasher()
    tables, reference = _tables(mesh, hasher)
    lookup = EngramLookup(mesh, hasher, tables, CHUNK)
    tokens = torch.randint(VOCAB, (CHUNK,), generator=torch.Generator().manual_seed(14))
    ids = engine_ids(mesh, tokens, 0, CHUNK)
    history = new_history(mesh, CHUNK)
    with expect_error(ValueError, "span"):
        lookup(ids, history, 0, CHUNK + 1)
    with expect_error(ValueError, "span"):
        lookup(ids, history, 1, CHUNK - 1)
    with expect_error(ValueError, "history"):
        lookup(ids, history, 32, CHUNK)
    args = (ids, history, 0, CHUNK)
    expected = _verify(lookup, lookup(*args), tokens, CHUNK, hasher, reference, hasher.new_tail())
    assert lookup.cores == 89  # catch unintended dispatch to the range program

    _check_repeats(mesh, [_snapshot(lookup(*args)[0]) for _ in range(10)], expected)

    # Nonzero, page-aligned start rotates the server's input. The tail applies
    # only to this call. Keep the old buffers alive to force address rebinding.
    start = 32
    next_history = new_history(mesh, start + 2 * CHUNK)
    previous = torch.tensor([81, 65, 27])
    tail = new_tail(mesh, previous)
    for offset, valid in ((start, CHUNK), (start + CHUNK, 97)):
        rotated = engine_ids(mesh, tokens, offset, CHUNK)
        assert rotated.buffer_address() != ids.buffer_address()
        result = lookup(rotated, next_history, offset, valid, tail)
        _verify(lookup, result, tokens, valid, hasher, reference, previous)
        for shard in _shards(next_history):
            assert torch.equal(shard[offset : offset + valid].long(), tokens[:valid])
        assert all(not shard[0] for shard in _shards(tail))
        previous = hasher.token_map[tokens[-3:]]

    # Repeated IDs stress the largest possible group and empty peer lists.
    repeated = torch.full_like(tokens, 42)
    inputs = [ttnn.from_device(engine_ids(mesh, x, 0, CHUNK)) for x in (tokens, repeated)]
    result = lookup(*args)
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        lookup(*args)
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        for index in (0, 1, 0):
            ttnn.copy_host_to_device_tensor(inputs[index], ids)
            snapshots = []
            for _ in range(10 if index == 0 else 1):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
                snapshots.append(_snapshot(result[0]))
            ttnn.synchronize_device(mesh)
            _verify(lookup, result, repeated if index else tokens, CHUNK, hasher, reference, hasher.new_tail())
            if index == 0:
                _check_repeats(mesh, snapshots, expected)
    finally:
        ttnn.release_trace(mesh, trace)

    # A one-link mesh plan retains the original range protocol and the same API.
    fallback = EngramLookup(mesh, hasher, tables, CHUNK, links=1)
    _verify(fallback, fallback(*args), tokens, CHUNK, hasher, reference, hasher.new_tail())
    assert fallback.cores != lookup.cores
