# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Exercise the production Galaxy lookup with small, fully populated tables."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.engram import DeviceTable, EngramLookup

LAYERS = (1, 14)
VOCAB = 2048


def _hasher():
    # Input parameters are supplied by the N-gram stage in serving.
    counts = torch.full((2, 24), 257)
    rng = torch.Generator().manual_seed(70775)
    return SimpleNamespace(
        layer_ids=LAYERS,
        n_heads=8,
        max_ngram_size=4,
        tail_len=3,
        pad_id=2,
        token_map=torch.arange(VOCAB) % 1009,
        multipliers=torch.randint(1 << 51, 1 << 58, (2, 4), generator=rng) * 2 + 1,
        primes=counts.view(2, 3, 8),
        offsets=counts.cumsum(1) - counts,
    )


def _reference_rows(hasher, tokens: torch.Tensor, layer: int) -> torch.Tensor:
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
def test_engram_galaxy(mesh_device, expect_error):
    """Compare both layers on all chips with whole-sequence hashes, including a change of live rows under replay."""
    mesh = mesh_device
    hasher = _hasher()
    tables, reference = _tables(mesh, hasher)

    def allocate(width):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, width]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    stage = SimpleNamespace(mesh=mesh, tokens=allocate(160), preceding=allocate(16))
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

    def update(seed, count):
        generator = torch.Generator().manual_seed(seed)
        # Distinct IDs per chip exercise all-to-all routing. The three preceding IDs
        # are in chronological order and precede the 160 local positions.
        prompts = torch.randint(VOCAB, (32, 163), generator=generator)
        context = torch.zeros(32, 16, dtype=torch.int32)
        context[:, :3] = prompts[:, :3]
        context[:, 3] = count
        for rows, dst in ((prompts[:, 3:], stage.tokens), (context, stage.preceding)):
            shards = [ttnn.from_torch(row[None].contiguous(), dtype=ttnn.uint32) for row in rows]
            ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, mesh.shape), dst)
        return prompts

    def check(prompts, count):
        for layer, output in lookup.out.items():
            actual = torch.stack(_shards(output)).reshape(32, 160, 24, 256)
            for chip, prompt in enumerate(prompts):
                indices = _reference_rows(hasher, prompt, layer)[3 : 3 + count]
                torch.testing.assert_close(actual[chip, :count], reference[layer][indices], rtol=0, atol=0)
            assert not torch.count_nonzero(actual[:, count:])

    prompts = update(seed=0, count=160)
    lookup()
    check(prompts, 160)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        lookup()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        for seed, count in ((1, 67), (2, 1), (3, 0)):
            prompts = update(seed, count)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            check(prompts, count)
    finally:
        ttnn.release_trace(mesh, trace)
