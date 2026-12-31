# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0


import torch
import pytest
import ttnn
import numpy as np

from tests.ttnn.unit_tests.operations.eltwise.keyed_rand_reference import reference_draw31
from tt_py_test_utils_common.utility_functions import is_quasar


def test_dopout(device):
    t = torch.ones(
        (
            4,
            1,
            32,
            64,
        )
    )
    t_tt = ttnn.from_torch(t, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    tt_ratios = []
    s = 124
    prob = 0.2
    for _ in range(1000):
        output = ttnn.experimental.dropout(t_tt, probability=prob, scale=1.0 / (1.0 - prob), seed=s + 1)
        s = s + 1
        output_torch = ttnn.to_torch(output)
        r = 1.0 - (torch.count_nonzero(output_torch) / torch.count_nonzero(t)).item()
        tt_ratios.append(r)

    mean = np.mean(tt_ratios)
    std = np.std(tt_ratios)
    # current dropout has pretty high variance so we just checking with some reasonable nubmers
    assert np.allclose(mean, prob, rtol=0.02)
    assert std < prob


def test_dropout_output_tensor(device):
    """Test that dropout correctly uses the output_tensor parameter for in-place operation.

    This is a regression test for https://github.com/tenstorrent/tt-metal/issues/30284
    """
    t = torch.ones((1, 1, 32, 64))
    tensor = ttnn.from_torch(t, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    # Call dropout with output_tensor=tensor (in-place)
    output = ttnn.experimental.dropout(tensor, probability=0.5, scale=2.0, seed=12345, output_tensor=tensor)

    # Both tensor and output should reference the same underlying data
    # After the operation, the original tensor should be modified
    tensor_torch = ttnn.to_torch(tensor)
    output_torch = ttnn.to_torch(output)

    # The tensors should have the same values (both should show the dropout result)
    assert torch.allclose(
        tensor_torch, output_torch
    ), "output_tensor parameter not working: input tensor was not modified in place"


def test_dropout_rejects_mismatched_output_shape(device, expect_error):
    input_tensor = ttnn.from_torch(
        torch.ones((1, 1, 256, 256)), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
    )
    output_tensor = ttnn.from_torch(
        torch.ones((1, 1, 32, 32)), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
    )
    with expect_error(RuntimeError, "shape to match the input"):
        ttnn.experimental.dropout(input_tensor, probability=0.5, scale=2.0, seed=1, output_tensor=output_tensor)


@pytest.mark.parametrize("probability", [-0.1, 1.5, float("nan")])
def test_dropout_rejects_probability_out_of_range(device, probability, expect_error):
    # The program factory bakes (uint32_t)(INT_MAX * probability), which wraps for a value
    # outside [0, 1] or NaN, so a bad probability silently changes the drop pattern instead
    # of raising like torch.
    input_tensor = ttnn.from_torch(
        torch.ones((1, 1, 32, 64)), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
    )
    with expect_error(RuntimeError, "probability must be in"):
        ttnn.experimental.dropout(input_tensor, probability=probability, scale=1.0, seed=1)


@pytest.mark.parametrize("in_place", [False, True])
@pytest.mark.parametrize("use_per_device_seed", [False, True])
def test_dropout_seed_distinguishes_cache_entries(device, in_place, use_per_device_seed):
    """Regression guard for dropout's seed static/dynamic contract, on both the distinct-output and
    in-place (output_tensor==input) fast paths, and both program factories.

    `use_per_device_seed` selects the factory and the cache-hit seed-derivation branch in
    override_runtime_arguments: True -> DropoutMeshWorkloadFactory (per-device offset), False ->
    DropoutProgramFactory (raw seed, the branch distributed tt-train uses).

    `seed` is excluded from compute_program_hash (so calls differing only in seed cache-hit) but
    must be re-applied to the cached program on every dispatch. Pins both halves:
      * different seed must NOT grow the cache  -> guards against re-adding seed to the hash.
      * different seed must change the dropout mask -> guards against the frozen-seed bug on the
        fast path (the in_place case is only reachable since resolve_bindings allows input==output).

    Parametrized over `use_per_device_seed` so both cache-hit override hooks are exercised:
    the mesh path (`DropoutMeshWorkloadFactory::override_runtime_arguments`, per-device seed offset)
    and the single-program path (`DropoutProgramFactory::override_runtime_arguments`).
    """
    t = torch.ones((1, 1, 32, 64))
    tensor = ttnn.from_torch(t, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    device.enable_program_cache()
    device.clear_program_cache()

    def run(seed):
        out_kwargs = {"output_tensor": tensor} if in_place else {}
        out = ttnn.experimental.dropout(
            tensor, probability=0.5, scale=2.0, seed=seed, use_per_device_seed=use_per_device_seed, **out_kwargs
        )
        return ttnn.to_torch(out).float().clone()

    out_a = run(1234)
    entries_a = device.num_program_cache_entries()
    run(1234)
    entries_b = device.num_program_cache_entries()
    out_c = run(5678)
    entries_c = device.num_program_cache_entries()

    assert entries_a == 1, "the first dispatch must create exactly one cache entry"
    assert entries_b == entries_a, "same seed must reuse the cached program"
    assert entries_c == entries_a, "a different seed must NOT add a cache entry -- seed is dynamic, not hashed"
    assert not torch.equal(out_a, out_c), "a different seed must change the dropout mask (seed re-patched on fast path)"

    device.disable_and_clear_program_cache()


def test_dropout_cache_hit_rederives_buffer_address(device):
    """On a cache hit the override must re-derive the input/output buffer addresses from the current
    tensors (not reuse the first-miss addresses). Reallocate a fresh input with different VALUES between
    two same-shape dispatches: the kept (non-dropped) outputs must reflect the second input, proving the
    program read the new buffer address."""
    device.enable_program_cache()
    device.clear_program_cache()

    scale = 2.0
    shape = (1, 1, 32, 64)

    # Hold both inputs and both outputs alive across the two dispatches: the second input/output cannot
    # reuse the first's freed slot, so their addresses are guaranteed to differ (asserted below). This
    # makes the re-derivation actually exercised -- if the allocator handed back the first-miss address a
    # frozen (never re-derived) dst_addr would still pass, a false negative.
    a = ttnn.from_torch(torch.ones(shape), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    out_a = ttnn.experimental.dropout(a, probability=0.5, scale=scale, seed=1234)  # miss
    ttnn.to_torch(out_a)

    b = ttnn.from_torch(torch.full(shape, 3.0), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    out_b_tensor = ttnn.experimental.dropout(b, probability=0.5, scale=scale, seed=1234)
    out_b = ttnn.to_torch(out_b_tensor).float()

    assert device.num_program_cache_entries() == 1, "same-shape dispatch must reuse the cached program"
    assert a.buffer_address() != b.buffer_address(), "second input must land at a different address"
    assert (
        out_a.buffer_address() != out_b_tensor.buffer_address()
    ), "second output must land at a different address (dst_addr re-derivation)"
    nonzero = out_b[out_b != 0.0]
    assert nonzero.numel() > 0, "expected some elements to survive dropout"
    assert torch.allclose(
        nonzero, torch.full_like(nonzero, 3.0 * scale)
    ), "kept outputs must be 3.0*scale -- proves the hit re-derived the new input buffer address"

    device.disable_and_clear_program_cache()


@pytest.mark.parametrize("use_per_device_seed", [False, True])
def test_dropout_mask_differs_across_cores(device, use_per_device_seed):
    """Each tile lands on its own core; every core must draw its own mask, and a fixed seed must reproduce the
    same masks whether the program is freshly built or served from the cache."""
    num_tiles = 8
    t = torch.ones((1, 1, num_tiles * 32, 32))
    tensor = ttnn.from_torch(t, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    def run(seed):
        out = ttnn.experimental.dropout(
            tensor, probability=0.5, scale=2.0, seed=seed, use_per_device_seed=use_per_device_seed
        )
        masks = (ttnn.to_torch(out).float().reshape(num_tiles, 32, 32) == 0).reshape(num_tiles, -1)
        for i in range(num_tiles):
            for j in range(i + 1, num_tiles):
                assert not torch.equal(masks[i], masks[j]), f"tiles {i} and {j} share an identical dropout mask"
        return masks

    device.enable_program_cache()
    device.clear_program_cache()

    miss = run(1234)
    hit_same_seed = run(1234)
    hit_new_seed = run(4321)
    assert device.num_program_cache_entries() == 1
    assert torch.equal(miss, hit_same_seed), "a fixed seed must give the same masks on a cache miss and hit"
    assert not torch.equal(miss, hit_new_seed)

    device.clear_program_cache()
    assert torch.equal(hit_new_seed, run(4321)), "a cache hit with a new seed must match a fresh build"
    device.disable_and_clear_program_cache()


def dropout_reference_mask(seed, probability, tiles_h, tiles_w):
    """The mask of a [tiles_h * 32, tiles_w * 32] tensor: tiles are indexed in row-major tile order."""
    draw31 = reference_draw31(seed, range(tiles_h * tiles_w))
    # As the factory converts it: the float32 probability times INT_MAX, and 2^31 for p = 1 (INT_MAX is itself a draw).
    probability = np.float32(probability)
    threshold = 2**31 if probability >= 1.0 else int(np.float64(2**31 - 1) * np.float64(probability))
    dropped = draw31 < threshold
    return torch.from_numpy(dropped.reshape(tiles_h, tiles_w, 32, 32).transpose(0, 2, 1, 3).reshape(tiles_h * 32, -1))


# On Quasar dropout_keyed_tile reseeds the stream kernel per tile instead of computing the counter hash.
@pytest.mark.skipif(is_quasar(), reason="Quasar falls back to reseeded stream kernels")
@pytest.mark.parametrize("seed", [0, 1234, 0xFFFFFFFF])
# 0.2498779129236368 rounds to a float32 whose threshold differs from the float64 one, which drops seed 0's first draw.
@pytest.mark.parametrize("probability", [0.1, 0.5, 0.2498779129236368])
def test_dropout_mask_matches_host_reference(device, seed, probability):
    """The mask of each element is a function of the seed and its position alone, reproducible on the host."""
    tiles_h, tiles_w = 3, 5
    t = torch.ones((1, 1, tiles_h * 32, tiles_w * 32))
    tensor = ttnn.from_torch(t, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    scale = 1.0 / (1.0 - probability)
    out = ttnn.to_torch(
        ttnn.experimental.dropout(tensor, probability=probability, scale=scale, seed=seed, use_per_device_seed=False)
    ).float()[0, 0]
    expected_mask = dropout_reference_mask(seed, probability, tiles_h, tiles_w)
    assert torch.equal(out == 0, expected_mask)
    kept = out[~expected_mask]
    assert torch.allclose(kept, torch.full_like(kept, scale), rtol=1e-2, atol=0)


def test_dropout_mask_does_not_depend_on_work_split(device):
    """A tile's mask depends on its index, not on how many tiles each core gets: the leading tiles of a large
    tensor, split over every core several tiles at a time, draw the masks of a small tensor's one tile per core."""
    grid = device.compute_with_storage_grid_size()
    small_tiles = 8
    large_tiles = grid.x * grid.y * 3 + 5

    def masks(num_tiles):
        t = torch.ones((1, 1, num_tiles * 32, 32))
        tensor = ttnn.from_torch(t, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        out = ttnn.experimental.dropout(tensor, probability=0.3, scale=2.0, seed=77, use_per_device_seed=False)
        return ttnn.to_torch(out).float()[0, 0] == 0

    assert torch.equal(masks(large_tiles)[: small_tiles * 32], masks(small_tiles))


def test_dropout_rebuilds_the_mask_for_another_tensor(device):
    """tt-train's dropout backward re-runs dropout on the gradient with the forward seed. The gradient has other
    values and may live in another memory config; the mask must be the same."""
    shape = (2, 3, 64, 96)
    forward = ttnn.from_torch(torch.ones(shape), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    gradient = ttnn.from_torch(
        torch.rand(shape) + 0.5,
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    kwargs = dict(probability=0.25, scale=1.0 / 0.75, seed=2024, use_per_device_seed=False)
    forward_mask = ttnn.to_torch(ttnn.experimental.dropout(forward, **kwargs)) == 0
    backward_mask = ttnn.to_torch(ttnn.experimental.dropout(gradient, **kwargs)) == 0
    assert torch.equal(forward_mask, backward_mask)


@pytest.mark.skipif(is_quasar(), reason="Quasar falls back to the per-lane stream kernel")
def test_dropout_drops_vertical_neighbours_independently(device):
    """With p = 0.1, an element below a dropped element is dropped with probability p, as for independent draws.
    The per-lane SFPU PRNG this replaced gave 0.49."""
    num_tiles = 64
    t = torch.ones((1, 1, num_tiles * 32, 32))
    tensor = ttnn.from_torch(t, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    out = ttnn.experimental.dropout(tensor, probability=0.1, scale=1.0, seed=5, use_per_device_seed=False)
    dropped = (ttnn.to_torch(out).float()[0, 0] == 0).reshape(num_tiles, 32, 32)
    above, below = dropped[:, :-1, :], dropped[:, 1:, :]
    assert abs(below[above].float().mean().item() - 0.1) < 0.02
    two_down, two_left = dropped[:, 2:, 1:], dropped[:, :-2, :-1]
    assert abs(two_down[two_left].float().mean().item() - 0.1) < 0.02


# 1 tile: one core. grid + 3 tiles: every core, in two compute groups with separate compute kernels.
@pytest.mark.parametrize(
    "mesh_device",
    [pytest.param((1, 2), id="1x2"), pytest.param((2, 4), id="2x4"), pytest.param((8, 4), id="8x4")],
    indirect=True,
)
@pytest.mark.parametrize("tiles", ["one", "two_groups"])
def test_dropout_per_device_seed_on_mesh(mesh_device, tiles):
    """use_per_device_seed on a mesh: each device draws the mask of use_per_device_seed=False with seed + its device
    id, on a cache miss and on a cache hit with a new seed."""
    grid = mesh_device.compute_with_storage_grid_size()
    num_tiles = 1 if tiles == "one" else grid.x * grid.y + 3
    x = ttnn.from_torch(
        torch.ones((1, 1, num_tiles * 32, 32)),
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
    )

    def shards(seed, use_per_device_seed):
        out = ttnn.experimental.dropout(
            x, probability=0.5, scale=2.0, seed=seed, use_per_device_seed=use_per_device_seed
        )
        return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)]

    mesh_device.clear_program_cache()
    per_device = {seed: shards(seed, True) for seed in (1234, 4321)}  # miss, then a hit with a new seed
    assert mesh_device.num_program_cache_entries() == 1, "a new seed must reuse the cached program"
    # get_device_ids() and get_device_tensors() are both in row-major mesh order (single host).
    for d, device_id in enumerate(int(i) for i in mesh_device.get_device_ids()):
        for seed, outputs in per_device.items():
            reference = shards(seed + device_id, False)[d]
            assert torch.equal(outputs[d], reference), f"device {d} (id {device_id}), seed {seed}"


def test_dropout_probability_one_drops_everything(device):
    """INT_MAX is itself a possible draw, so probability 1 must not map to it: this seed draws INT_MAX for one element."""
    t = torch.ones((1, 1, 2016, 32))
    tensor = ttnn.from_torch(t, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    out = ttnn.to_torch(
        ttnn.experimental.dropout(tensor, probability=1.0, scale=1.0, seed=17846, use_per_device_seed=False)
    )
    assert torch.count_nonzero(out) == 0


@pytest.mark.parametrize(
    "strategy, input_grid, output_grid",
    [
        ("HEIGHT", (1, 4), (1, 4)),
        ("HEIGHT", (1, 4), (2, 1)),
        ("WIDTH", (4, 1), (4, 1)),
        ("WIDTH", (2, 1), (4, 1)),
        ("BLOCK", (2, 2), (2, 2)),
        ("BLOCK", (4, 2), (2, 4)),
    ],
)
def test_dropout_mask_is_the_same_for_any_sharding(device, strategy, input_grid, output_grid):
    """The kernels key and address tiles by page id, the tile's index in the whole tensor, so neither the input's nor
    the output's shard spec changes which elements drop."""
    shape = [1, 1, 128, 128]

    def sharded(grid):
        return ttnn.create_sharded_memory_config(
            shape, ttnn.CoreGrid(x=grid[0], y=grid[1]), getattr(ttnn.ShardStrategy, strategy)
        )

    def run(in_config, out_config):
        tensor = ttnn.from_torch(
            torch.ones(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_config
        )
        out = ttnn.experimental.dropout(
            tensor, probability=0.5, scale=2.0, seed=1234, use_per_device_seed=False, memory_config=out_config
        )
        assert out.memory_config() == out_config
        return ttnn.to_torch(out)

    interleaved = run(ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG)
    assert 0 < (interleaved == 0).sum() < interleaved.numel()
    assert torch.equal(interleaved, run(sharded(input_grid), sharded(output_grid)))
