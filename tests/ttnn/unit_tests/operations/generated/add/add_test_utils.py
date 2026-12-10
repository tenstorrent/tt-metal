# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""What the tests of add share: where a tensor is placed, the torch reference of a fused activation and of a number
operand, and a value as a block format stores it."""

import math

import torch

import ttnn

TILE = 32
SENTINEL = 12345.0  # fills a result tensor before a call: an element that still holds it was never written
TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}
SHARDINGS = ("height", "width", "block")


# ---------------------------------------------------------------------------
# Placement: interleaved in DRAM or in L1, or sharded in L1 over as many cores as divide the tensor evenly
# ---------------------------------------------------------------------------


def _rows_and_width(shape, tile):
    """(rows, width, the multiple a shard's extent must have) of `shape`: every dimension but the last flattened into
    rows; in tile layout the padded shape, and a shard holds whole tiles."""
    shape = [1] * (2 - len(shape)) + [int(d) for d in shape]
    if tile:
        shape = shape[:-2] + [-(-shape[-2] // TILE) * TILE, -(-shape[-1] // TILE) * TILE]
    return math.prod(shape[:-1]), shape[-1], TILE if tile else 1


def height_shards(shape, tile, cores):
    """(number of cores, (rows per shard, width)) of a height-sharded tensor of `shape`: the rows are dealt evenly to
    the largest number of cores, at most `cores`, that divides them. One core always qualifies."""
    rows, width, step = _rows_and_width(shape, tile)
    count = next(n for n in range(max(1, min(cores, rows)), 0, -1) if rows % n == 0 and (rows // n) % step == 0)
    return count, (rows // count, width)


def width_shards(shape, tile, cores):
    """(number of cores, (rows, columns per shard)) of a width-sharded tensor of `shape`: every core holds all the
    rows and a run of columns, dealt evenly to the largest number of cores, at most `cores`, that divides them."""
    rows, width, step = _rows_and_width(shape, tile)
    count = next(n for n in range(max(1, min(cores, width)), 0, -1) if width % n == 0 and (width // n) % step == 0)
    return count, (rows, width // count)


def block_shards(shape, tile, grid_x, grid_y):
    """((columns of cores, rows of cores), (rows per shard, columns per shard)) of a block-sharded tensor of `shape`:
    the rows are dealt to rows of cores and the columns to columns of cores, each as the other two schemes deal
    theirs. A rectangle of cores from the grid's corner holds the tensor."""
    rows, width, step = _rows_and_width(shape, tile)
    down = next(n for n in range(max(1, min(grid_y, rows)), 0, -1) if rows % n == 0 and (rows // n) % step == 0)
    across = next(n for n in range(max(1, min(grid_x, width)), 0, -1) if width % n == 0 and (width // n) % step == 0)
    return (across, down), (rows // down, width // across)


def sharded_memory_config(sharding, shape, layout, device):
    """The L1 memory config of a height-, width- or block-sharded tensor of `shape` and `layout`, sized for this
    device's grid."""
    grid = device.compute_with_storage_grid_size()
    tile = layout == ttnn.TILE_LAYOUT
    if sharding == "block":
        (across, down), shard = block_shards(shape, tile, grid.x, grid.y)
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(across - 1, down - 1))})
        strategy = ttnn.ShardStrategy.BLOCK
    else:
        sizer, strategy = {
            "height": (height_shards, ttnn.ShardStrategy.HEIGHT),
            "width": (width_shards, ttnn.ShardStrategy.WIDTH),
        }[sharding]
        count, shard = sizer(shape, tile, grid.x * grid.y)
        cores = ttnn.num_cores_to_corerangeset(count, grid, row_wise=True)
    return ttnn.create_sharded_memory_config(
        shape=shard,
        core_grid=cores,
        strategy=strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def memory_config_for(device, shape, word, layout=ttnn.TILE_LAYOUT):
    """The memory config a test names with a word: "DRAM" or "L1" (interleaved), or "height", "width" or "block"
    (sharded in L1, sized for a tensor of `shape` and `layout`)."""
    if word in SHARDINGS:
        return sharded_memory_config(word, tuple(shape), layout, device)
    return {"L1": ttnn.L1_MEMORY_CONFIG, "DRAM": ttnn.DRAM_MEMORY_CONFIG}[word]


def put(values, device, dtype, word="DRAM", layout=ttnn.TILE_LAYOUT):
    """`values` (a torch tensor) on the device, placed as `word` says (memory_config_for)."""
    config = memory_config_for(device, values.shape, word, layout)
    return ttnn.from_torch(values, dtype=dtype, layout=layout, device=device, memory_config=config)


def placement_of(tensor):
    """(buffer, layout) of a device tensor as two words: ("DRAM" | "L1", "interleaved" | "height" | "width" |
    "block")."""
    config = tensor.memory_config()
    tail = lambda value: str(value).replace("::", ".").rsplit(".", 1)[-1]  # noqa: E731
    return tail(config.buffer_type).upper(), tail(config.memory_layout).lower().replace("_sharded", "")


# ---------------------------------------------------------------------------
# The torch reference
# ---------------------------------------------------------------------------

# The activations a caller can fuse, by the name of their `ttnn.UnaryOpType`, each in float64.
ACTIVATIONS = {
    "relu": torch.relu,
    "silu": lambda x: x * torch.sigmoid(x),
    "gelu": lambda x: 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0))),
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
    "square": lambda x: x * x,
}


def activation_names(word):
    """A list of activations written as one word, "tanh+square" -> ["tanh", "square"]; None or "": none."""
    return word.split("+") if word else []


def unary_op_types(word):
    """The `ttnn.UnaryOpType` values of a list written as a word (activation_names)."""
    return [getattr(ttnn.UnaryOpType, name.upper()) for name in activation_names(word)]


def activated(values, names):
    """`values` with the activations `names` applied in order: a word (activation_names) or a sequence of names."""
    for name in activation_names(names) if isinstance(names, str) or names is None else names:
        values = ACTIVATIONS[name](values)
    return values


def number_as_computed(number, dtype):
    """A number operand as the op adds it, as a 0-dimensional float64 tensor: its float32 value beside a float32
    tensor, and beside a tensor of any other dtype the nearest bfloat16 value."""
    value = torch.tensor(float(number), dtype=torch.float64).to(torch.float32)
    return (value if dtype == ttnn.float32 else value.to(torch.bfloat16)).double()


def as_stored(values, dtype, layout=ttnn.TILE_LAYOUT):
    """`values` as a tensor of the block format `dtype` holds them: rounded through a host tensor of that dtype."""
    return ttnn.to_torch(ttnn.from_torch(values, dtype=dtype, layout=layout))


def bfloat16_ulps(got, expected):
    """The distance of each element of `got` from `expected`, both rounded to bfloat16, in bfloat16 steps."""

    def ordinal(values):  # a monotone integer of a bfloat16 value
        bits = values.to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF
        magnitude = bits & 0x7FFF
        return torch.where((bits & 0x8000) != 0, -magnitude, magnitude)

    return (ordinal(got) - ordinal(expected)).abs()


def pcc(got, expected):
    """Pearson correlation of two tensors, over all their elements."""
    return torch.corrcoef(torch.stack([got.double().flatten(), expected.double().flatten()]))[0, 1].item()
