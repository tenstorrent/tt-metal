# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Exercise the production Galaxy lookup with small, fully populated tables."""

import shutil
import time
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.ngram import EngramHasher, bucket_primes, hash_multipliers
from models.demos.deepseek_v3_d_p.tests.flash41.payload import CAPACITY, ServingInput, build_payload
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.engram import DeviceTable, EngramLookup
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.input import FlashInput
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.slot_storage import SlotStorage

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


def _tables(mesh, hasher, seed=0):
    tables, reference = {}, {}
    for index, layer in enumerate(LAYERS):
        count = int(hasher.primes[index].sum())
        generator = torch.Generator().manual_seed(layer + seed)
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
def test_engram_galaxy(mesh_device, monkeypatch, tmp_path, expect_error):
    """Compare both layers on all chips with whole-sequence hashes, including slot reuse."""
    mesh = mesh_device
    hasher = _hasher()
    tables, reference = _tables(mesh, hasher)
    stage = FlashInput(SlotStorage(mesh, 2, CAPACITY))
    lookup = EngramLookup(stage, hasher, tables)
    op = ttnn.experimental.deepseek_prefill
    with expect_error(RuntimeError, "Engram upload exceeds table capacity"):
        op.upload_engram_table(tables[1].tensor, tables[1].tensor, 1)

    def run_with_output(output):
        op.engram_lookup(
            stage.tokens,
            stage.preceding,
            lookup.tmap,
            tables[1].tensor,
            tables[14].tensor,
            lookup.out[1],
            output,
            VOCAB,
            hasher.pad_id,
            lookup.primes,
            lookup.multipliers,
        )

    with expect_error(RuntimeError, "Engram outputs must be distinct"):
        run_with_output(lookup.out[1])
    for tile in (ttnn.Tile([16, 32]), ttnn.Tile([32, 32], transpose_tile=True)):
        spec = ttnn.TensorSpec([1, 1, 160, 6144], ttnn.bfloat8_b, ttnn.TILE_LAYOUT, tile=tile)
        output = ttnn.allocate_tensor_on_device(spec, mesh)
        with expect_error(RuntimeError, "Engram outputs require standard non-transposed 32x32 tiles"):
            run_with_output(output)
    first = PrefillChunk(0, 0, CHUNK)
    host_ids, host_meta, _ = build_payload(mesh, first, 0, VOCAB)
    ids, meta = ttnn.to_device(host_ids, mesh), ttnn.to_device(host_meta, mesh)
    stream = ServingInput()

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
            start_time = time.monotonic()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            elapsed = time.monotonic() - start_time
        begin, prompt = stream.append(chunk, values)
        live = len(prompt[begin:])
        for layer in LAYERS:
            actual = torch.stack(_shards(lookup.out[layer])).reshape(CHUNK, 24, 256)
            if live:
                indices = _reference_rows(hasher, prompt, layer)
                torch.testing.assert_close(actual[:live], reference[layer][indices[begin:]], rtol=0, atol=0)
            assert not torch.count_nonzero(actual[live:])

        if trace is not None:
            return elapsed

    def capture():
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            run()
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        return trace

    check(first, 0)
    check(first, 1)

    # Exercise arbitrary local counts directly. Serving only emits complete blocks.
    def replicate(values, dst):
        host = ttnn.from_torch(values, dtype=ttnn.uint32, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        ttnn.copy_host_to_device_tensor(host, dst)

    tokens = torch.arange(160, dtype=torch.int32)
    replicate(tokens[None], stage.tokens)
    prefix = torch.full((1, 16), -1, dtype=torch.int32)
    for count in (67, 1):
        prefix[0, 3] = count
        replicate(prefix, stage.preceding)
        for layer, output in lookup().items():
            indices = _reference_rows(hasher, tokens[:count], layer)
            expected = reference[layer][indices].expand(32, -1, -1, -1)
            actual = torch.stack(_shards(output)).reshape(32, 160, 24, 256)
            torch.testing.assert_close(actual[:, :count], expected, rtol=0, atol=0)
            assert not torch.count_nonzero(actual[:, count:])

    # An out-of-range count cannot expose the previous plan or its results.
    prefix[0, 3] = 161
    replicate(prefix, stage.preceding)
    for output in lookup().values():
        assert not torch.count_nonzero(torch.stack(_shards(output)))
    check(first, 2)

    # Keep the old allocations live. Change all addresses and the table
    # contents, token map and payload while retaining the program key.
    previous = lookup
    hasher.token_map = hasher.token_map.flip(0)
    entries = mesh.num_program_cache_entries()
    tables, reference = _tables(mesh, hasher, seed=100)
    assert entries > 0 and mesh.num_program_cache_entries() == entries
    stage = FlashInput(SlotStorage(mesh, 2, CAPACITY))
    lookup = EngramLookup(stage, hasher, tables)
    assert previous.tokens.buffer_address() != lookup.tokens.buffer_address()
    for layer in LAYERS:
        assert previous.out[layer].buffer_address() != lookup.out[layer].buffer_address()
    stage(ids, meta)
    entries = mesh.num_program_cache_entries()
    check(first, 40)
    assert mesh.num_program_cache_entries() == entries

    # Request a new specialization by changing the pad ID. The JIT resolves
    # kernel sources relative to the working directory first. Stall owner zero
    # in both waves beyond the old poll budget, without a production debug API.
    kernels = Path("ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/engram_lookup/device/kernels/dataflow")
    shutil.copytree(kernels, tmp_path / kernels)
    sender = tmp_path / kernels / "send.cpp"
    source = sender.read_text()
    loop = "for (uint32_t wave = 0; wave < 2u; ++wave) {"
    assert source.count(loop) == 1
    sender.write_text(source.replace(loop, loop + " if (my_q == 0) { riscv_wait(500000000u); }"))
    with monkeypatch.context() as patch:
        patch.chdir(tmp_path)
        patch.setattr(hasher, "pad_id", 3)
        patch.setattr(lookup, "pad_id", 3)
        check(first, 41)
        delayed = capture()
        try:
            # Two 500M-cycle waits exceed half a second on Blackhole.
            assert check(first, 42, delayed) > 0.5
            check(first, 43, delayed)
        finally:
            ttnn.release_trace(mesh, delayed)

    check(first, 44)
    trace = capture()
    try:
        check(first, 45, trace)
        # Slot 1 retains through 224 but computes only through 192. The next
        # request must hash that pending page with its original three predecessors.
        plan = [(1, 0, 67), (0, 32, 5152), (1, 64, 225), (1, 224, 320), (0, 5120, 5121), (1, 0, 1)]
        for seed, bounds in enumerate(plan):
            check(PrefillChunk(*bounds), seed + 2, trace)
        for _ in range(10):
            check(first, 0, trace)
    finally:
        ttnn.release_trace(mesh, trace)
