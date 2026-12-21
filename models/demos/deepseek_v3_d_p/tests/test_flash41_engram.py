# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Exercise the production Galaxy lookup with small, fully populated tables."""

import shutil

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tests.flash41.payload import CAPACITY, build_payload
from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.engram import DeviceTable, EngramLookup
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.input import FlashInput
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.ngram import EngramHasher, bucket_primes, hash_multipliers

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


def _reference_rows(hasher: EngramHasher, tokens: torch.Tensor, layer: int) -> torch.Tensor:
    """Compute all n-grams from the full prompt, independently of device chunk boundaries."""
    i = hasher.layer_ids.index(layer)
    ids = torch.nn.functional.pad(hasher.token_map[tokens], (hasher.tail_len, 0), value=hasher.pad_id)
    windows = ids.unfold(0, hasher.max_ngram_size, 1).flip(1)
    products = windows * hasher.multipliers[i]
    rolling = products[:, 0]
    rows = []
    for j in range(1, hasher.max_ngram_size):
        rolling = rolling ^ products[:, j]
        rows.append(rolling[:, None] % hasher.primes[i, j - 1])
    return torch.cat(rows, dim=1) + hasher.offsets[i]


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


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(l1_small_size=24576, trace_region_size=32 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_engram_galaxy(mesh_device, monkeypatch, tmp_path):
    """Compare both layers on all chips with whole-sequence hashes, including slot reuse."""
    mesh = mesh_device
    hasher = _hasher()
    tables, reference = _tables(mesh, hasher)
    stage = FlashInput(mesh, 2, CAPACITY)
    lookup = EngramLookup(stage, hasher, tables)
    assert lookup.cores == 81
    first = PrefillChunk(0, 0, CHUNK)
    host_ids, host_meta, _ = build_payload(mesh, first, 0, VOCAB)
    ids, meta = ttnn.to_device(host_ids, mesh), ttnn.to_device(host_meta, mesh)
    streams = {}

    def run():
        stage(ids, meta)
        lookup()

    def check(chunk, seed, trace=None):
        h_ids, h_meta, values = build_payload(mesh, chunk, seed, VOCAB)
        ttnn.copy_host_to_device_tensor(h_ids, ids)
        ttnn.copy_host_to_device_tensor(h_meta, meta)
        if trace is None:
            run()
        else:
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        slot, start = chunk.slot_id, chunk.actual_start
        streams[slot] = torch.cat((streams[slot][:start], values)) if start else values
        for layer in LAYERS:
            indices = _reference_rows(hasher, streams[slot], layer)
            actual = torch.stack(_shards(lookup.out[layer])).reshape(CHUNK, 24, 256)
            torch.testing.assert_close(actual[: len(values)], reference[layer][indices[start:]], rtol=0, atol=0)
            assert not torch.count_nonzero(actual[len(values) :])

    def capture():
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            run()
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        return trace

    check(first, 0)
    check(first, 1)

    # Stall owner zero before sending any data in each wave, beyond the former
    # 2**22 poll budget. Use the same inbox, counters and outputs throughout.
    kernels = tmp_path / "delayed"
    shutil.copytree(engram._KERNELS, kernels)
    sender = kernels / "send.cpp"
    source = sender.read_text()
    loop = "for (uint32_t wave = 0; wave < 2u; ++wave) {"
    assert source.count(loop) == 1
    sender.write_text(source.replace(loop, loop + " if (my_q == 0) { riscv_wait(500000000u); }"))
    normal = lookup.program
    with monkeypatch.context() as patch:
        patch.setattr(engram, "_KERNELS", kernels)
        lookup.program = lookup._plan.build(lookup, lookup.io)
    check(first, 41)
    delayed = capture()
    try:
        check(first, 42, delayed)
    finally:
        ttnn.release_trace(mesh, delayed)

    lookup.program = normal
    check(first, 43)
    trace = capture()
    try:
        check(first, 44, trace)
        for seed, bounds in enumerate(((1, 0, 67), (0, 32, 5152), (1, 64, 225), (0, 5120, 5121), (1, 0, 1))):
            check(PrefillChunk(*bounds), seed + 2, trace)
        for _ in range(10):
            check(first, 0, trace)
    finally:
        ttnn.release_trace(mesh, trace)
