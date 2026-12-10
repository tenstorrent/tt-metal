# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""What the tests of rms_norm share: the torch reference, a value as the device stores it, the accuracy asked of a
result in an MX format, where a tensor is placed, and the program config that describes an input."""

import math

import torch

import ttnn

TILE_SIZE = 32


# ---------------------------------------------------------------------------
# The torch reference, and the accuracy asked of a result
# ---------------------------------------------------------------------------

# What tt-metal's own tests ask of a result in an MX format: a PCC against the reference rounded to that format
# (tests/ttnn/nightly/unit_tests/operations/experimental/quasar/mx_test_utils.py).
MX_PCC = {ttnn.mxint2: 0.90, ttnn.mxfp4: 0.98, ttnn.mxint4: 0.98, ttnn.mxfp6_e3m2: 0.99}
MX_PCC_OTHERS = 0.995


# (PCC >=, relative RMS <=) asked of a bfloat16 or float32 result, by `fp32_dest_acc_en`: with the 16-bit accumulator
# the PCC the models' tests assert of tt-metal's own op; with the 32-bit one a relative error of about 1 %.
ACCURACY = {False: (0.99, 0.13), True: (0.999, 0.011)}


def mx_pcc(dtype):
    """The PCC asked of a result in the MX format `dtype`."""
    return MX_PCC.get(dtype, MX_PCC_OTHERS)


def reference(x, epsilon=1e-12, weight=None, bias=None, residual=None):
    """(x + residual) / sqrt(epsilon + mean((x + residual)^2)) * gamma + beta over the last dimension, in float64.

    `x` and `residual` are torch tensors of the input's shape. `weight` and `bias` are torch tensors in any of the
    shapes the op takes them in: gamma and beta are their first W elements in row-major order."""
    x = x.double()
    if residual is not None:
        x = x + residual.double()
    if x.numel() == 0:
        return x
    width = x.shape[-1] if x.dim() else 1
    out = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + epsilon)
    if weight is not None:
        out = out * weight.double().reshape(-1)[:width].reshape(-1 if x.dim() else ())
    if bias is not None:
        out = out + bias.double().reshape(-1)[:width].reshape(-1 if x.dim() else ())
    return out


def as_stored(values, dtype, layout=ttnn.TILE_LAYOUT):
    """`values` as a tensor of `dtype` holds them, so that rounding to the dtype is not counted as the op's error.
    bfloat16 and float32 round each element alone; a block format (MX) rounds through a host tensor of that dtype."""
    if dtype == ttnn.float32:
        return values.to(torch.float32)
    if dtype == ttnn.bfloat16:
        return values.to(torch.bfloat16)
    return ttnn.to_torch(ttnn.from_torch(values, dtype=dtype, layout=layout))


def pcc(got, expected):
    """Pearson correlation of two tensors, over all their elements."""
    return torch.corrcoef(torch.stack([got.double().flatten(), expected.double().flatten()]))[0, 1].item()


def relative_rms(got, expected):
    """The RMS of the error over the RMS of `expected`."""
    got, expected = got.double(), expected.double()
    return ((got - expected).pow(2).mean().sqrt() / expected.pow(2).mean().sqrt()).item()


def assert_close(got, expected, pcc_min=0.9995, rms_max=0.02):
    """A result against its reference: the PCC above `pcc_min` and the relative RMS error below `rms_max`."""
    got, expected = got.double(), expected.double()
    found_pcc, found_rms = pcc(got, expected), relative_rms(got, expected)
    worst = (got - expected).abs().max().item()
    assert (
        found_pcc > pcc_min and found_rms < rms_max
    ), f"pcc={found_pcc:.6f} rel_rms={found_rms:.5f} max_abs={worst:.4f}"


# ---------------------------------------------------------------------------
# Placement: interleaved in DRAM or in L1, or sharded in L1 over as many cores as divide the tensor evenly
# ---------------------------------------------------------------------------


def _rows_and_width(shape, tile):
    """(rows, width, the multiple a shard's extent must have) of `shape`: every dimension but the last flattened into
    rows; in tile layout the padded shape, and a shard holds whole tiles."""
    shape = [1] * (2 - len(shape)) + [int(d) for d in shape]
    if tile:
        shape = shape[:-2] + [-(-shape[-2] // TILE_SIZE) * TILE_SIZE, -(-shape[-1] // TILE_SIZE) * TILE_SIZE]
    return math.prod(shape[:-1]), shape[-1], TILE_SIZE if tile else 1


def width_shards(shape, tile, cores):
    """(number of cores, (rows, columns per shard)) of a width-sharded tensor of `shape`: every core holds all the
    rows and a run of columns, dealt evenly to the largest number of cores, at most `cores`, that divides them."""
    rows, width, step = _rows_and_width(shape, tile)
    count = next(n for n in range(max(1, min(cores, width)), 0, -1) if width % n == 0 and (width // n) % step == 0)
    return count, (rows, width // count)


def block_shards(shape, tile, grid_x, grid_y):
    """((columns of cores, rows of cores), (rows per shard, columns per shard)) of a block-sharded tensor of `shape`:
    the rows are dealt to rows of cores and the columns to columns of cores, each evenly, to the largest number the
    grid has that divides them. A rectangle of cores from the grid's corner holds the tensor."""
    rows, width, step = _rows_and_width(shape, tile)
    down = next(n for n in range(max(1, min(grid_y, rows)), 0, -1) if rows % n == 0 and (rows // n) % step == 0)
    across = next(n for n in range(max(1, min(grid_x, width)), 0, -1) if width % n == 0 and (width // n) % step == 0)
    return (across, down), (rows // down, width // across)


def sharded_memory_config(sharding, shape, layout, device):
    """The L1 memory config of a width- or block-sharded tensor of `shape` and `layout`, sized for this device's
    grid."""
    grid = device.compute_with_storage_grid_size()
    tile = layout == ttnn.TILE_LAYOUT
    if sharding == "block":
        (across, down), shard = block_shards(shape, tile, grid.x, grid.y)
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(across - 1, down - 1))})
        strategy = ttnn.ShardStrategy.BLOCK
    else:
        count, shard = width_shards(shape, tile, grid.x * grid.y)
        cores = ttnn.num_cores_to_corerangeset(count, grid, row_wise=True)
        strategy = ttnn.ShardStrategy.WIDTH
    return ttnn.create_sharded_memory_config(
        shape=shard,
        core_grid=cores,
        strategy=strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def memory_config_for(device, shape, placement, layout=ttnn.TILE_LAYOUT):
    """The memory config a test names with a word: "DRAM" or "L1" (interleaved), or "width" or "block" (sharded in
    L1, sized for a tensor of `shape` and `layout`)."""
    if placement in ("width", "block"):
        return sharded_memory_config(placement, tuple(shape), layout, device)
    return {"L1": ttnn.L1_MEMORY_CONFIG, "DRAM": ttnn.DRAM_MEMORY_CONFIG}[placement]


# ---------------------------------------------------------------------------
# The program config a caller states beside an input
# ---------------------------------------------------------------------------


def shard_geometry(tensor):
    """Of a sharded tensor: ((columns of cores, rows of cores) of the bounding box of its shard grid, (shard height,
    shard width) in tiles). None for an interleaved tensor."""
    config = tensor.memory_config()
    if not config.is_sharded():
        return None
    spec = config.shard_spec
    box = spec.grid.bounding_box()
    grid = (box.end.x - box.start.x + 1, box.end.y - box.start.y + 1)
    return grid, (int(spec.shape[0]) // TILE_SIZE, int(spec.shape[1]) // TILE_SIZE)


def program_config_for(input_tensor, inplace=False, **fields):
    """The program config that describes `input_tensor`, as a caller states it.

    An interleaved input: a `LayerNormDefaultProgramConfig` (it has no in-place form, so `inplace` means nothing
    there). A sharded input: a `LayerNormShardedMultiCoreProgramConfig` with the grid of the bounding box of the
    input's shard grid, `block_h` and `block_w` the shard shape in tiles (what tt-metal's own op makes when none is
    passed) and `subblock_w` the largest of 1 to 4 that divides `block_w`, the models' choice. `fields` overrides a
    field; a function is given the field's own value (`block_w=lambda own: own + 1`, for a malformed call)."""
    shards = shard_geometry(input_tensor)
    if shards is None:
        legacy = ("legacy_reduction", "legacy_rsqrt", "use_welford")
        return ttnn.LayerNormDefaultProgramConfig(**{k: v for k, v in fields.items() if k in legacy})
    grid, (block_h, block_w) = shards
    stated = {
        "compute_with_storage_grid_size": grid,
        "block_h": block_h,
        "block_w": block_w,
        "subblock_w": max(n for n in (1, 2, 3, 4) if block_w % n == 0),
        "inplace": inplace,
    }
    for name, value in fields.items():
        stated[name] = value(stated[name]) if callable(value) else value
    stated["compute_with_storage_grid_size"] = tuple(stated["compute_with_storage_grid_size"])
    return ttnn.LayerNormShardedMultiCoreProgramConfig(**stated)
