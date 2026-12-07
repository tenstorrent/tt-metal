# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""R16 matmul: rank-16 slab-update matrix multiplication for Wormhole, launched through ttnn.generic_op.

C[M, N] = A[M, K] @ B[K, N], tile layout, bfloat16 or bfloat8_b operands, bfloat16 result. Each core owns a 2R x 2C tile region of C and
keeps its A strip (2R x Kt tiles) and B strip (Kt x 2C tiles) in L1. Cores of a region row share an
A strip and cores of a region column share a B strip; each strip is multicast once by one sender.
A core computes its region as Dst blocks of 2G x 2C tiles, with G * C <= 4 filling Dst.
Blocks of 4 x 4 tiles (G = C = 2) keep all four operand slabs of a k step in the Src register
banks and unpack each once; other block shapes re-read the B slabs for every row pair.
"""

from dataclasses import dataclass, replace

import ttnn

KERNEL_DIR = "models/experimental/r16_matmul/kernels"

TILE_DIM = 32
TILE_BYTES_BF16 = 2 * TILE_DIM * TILE_DIM
# A bfloat8_b tile: one exponent per 16-datum row, then one byte per datum.
TILE_BYTES = {ttnn.bfloat16: TILE_BYTES_BF16, ttnn.bfloat8_b: TILE_DIM * TILE_DIM // 16 + TILE_DIM * TILE_DIM}
ROW_PAIR_TILES = 2
COMBO_COL_TILES = 2
TILES_PER_COMBO = ROW_PAIR_TILES * COMBO_COL_TILES
# Column pairs per core that give a region one or two column blocks.
NARROW_P_DIMS = (4, 2, 1)

CB_A = 0
CB_B = 1
CB_OUT = 16

SEM_A = 0
SEM_B = 1
# Relay mode only: count of the second half of the B strip, and the source word of a sender's count.
SEM_B_ALT = 2
SEM_B_STAGING = 3
# Normal mode, on a core that sends a strip it does not own: chunks of it that the core's other
# mover kernel has read from the tensor so far.
SEM_A_READ = 4
SEM_B_READ = 5
# Output to DRAM: rounds of writing that have reached this core. See the writer kernel.
SEM_WRITE_TURN = 6

# L1 left for circular buffers once kernels, stacks and firmware are placed.
L1_CB_BUDGET_BYTES = 1200 * 1024
# The unpacker addresses the A strip with an 8-bit faces-per-tile-row field: 4 * Kt <= 255.
MAX_KT = 63
MVMUL_PER_COMBO = 32
FIDELITY_PHASES = {
    ttnn.MathFidelity.LoFi: 1,
    ttnn.MathFidelity.HiFi2: 2,
    ttnn.MathFidelity.HiFi3: 3,
    ttnn.MathFidelity.HiFi4: 4,
}
# From math completing a row pair to its 8 tiles being packed, measured: with a tail of at least
# this length the pack of the first row pair no longer delays the pack of the second.
ROW_PAIR_PACK_CYCLES = 340
# Dst holds 16 bfloat16 tiles or 8 float32 tiles; a (row pair, column pair) combo is 4 tiles.
DST_COMBOS_BF16 = 4
DST_COMBOS_FP32 = 2
# Operand chunk size in tiles. Compute starts once the first chunks have landed, so chunks are
# small when the sender owns the strip. A sender that has to read the strip opens one multicast
# transaction per chunk and each pays a fixed route reservation, so those chunks are larger.
OWNED_CHUNK_TILES = 4
# Unsharded operands: a strip goes through its one sender at about 14 B/cycle, and all senders
# together read about 170 B/cycle. So a tile of the largest strip costs as much time as reading
# 12 tiles.
STRIP_COST_TILES = 12
# Unsharded operands, a plan that fits the grid against a narrow one that does not: the plan that
# fits is taken while its read cost is at most this share of the other's, at K up to 256 and one
# or two fidelity phases. The narrow plan reads on more cores at once, which counts less the
# more FPU work a tile brings: the share grows by half of itself for each such amount of work
# more (twice the K, or three and more fidelity phases). Measured on DRAM, 117 cases.
FITTING_PLAN_COST_SHARE = 0.87
# Unsharded operands, two plans that fit: K times fidelity phases from which the one with more
# cores is faster whatever its region height. Below it the FPUs wait for DRAM either way.
# Measured on DRAM with N of 1536 (64 against 48 cores), 56 cases.
MORE_CORES_FPU_WORK = 2048
# Share of the tiles read from DRAM that NoC 1 carries at its best: its replies all pass through
# the two DRAM columns. Measured: about 70 of 200 B/cycle.
DRAM_NOC1_READ_SHARE = 0.35
# Tiles per chunk of a strip that is read from its tensor. Smaller chunks reach compute sooner but
# cost a sender more route set-ups. With 3 or 4 fidelity phases compute is the limit, and only
# reaching it sooner counts.
READ_CHUNK_TILES = 8
READ_CHUNK_TILES_SLOW_MATH = 4


@dataclass(frozen=True)
class R16Plan:
    mt: int
    nt: int
    kt: int
    r_dim: int  # row pairs per core
    p_dim: int  # column pairs per core
    regions_y: int  # regions along M
    regions_x: int  # regions along N
    a_chunk_kt: int
    b_chunk_kt: int
    fp32_dest_acc_en: bool = False

    @property
    def num_cores(self):
        return self.regions_y * self.regions_x

    @property
    def block(self):
        """(G, C): row pairs and column pairs per Dst block."""
        return _block_shape(self.r_dim, self.p_dim, self.fp32_dest_acc_en)

    @property
    def g_dim(self):
        return self.block[0]

    @property
    def c_dim(self):
        return self.block[1]

    @property
    def row_blocks(self):
        return self.r_dim // self.g_dim

    @property
    def col_blocks(self):
        return self.p_dim // self.c_dim

    @property
    def reuse(self):
        return self.block == (2, 2)

    @property
    def relay(self):
        """Regions 2 tiles tall and 8 wide: the B strip is 4x the A strip.

        One multicast per NoC is all a core can take in, so B on one NoC limits such a region.
        In relay mode B is sharded in two halves per region column, with one sender on each NoC,
        and A is passed core to core along the row by unicast writes.
        """
        return (
            self.r_dim == 1 and self.p_dim == 4 and self.col_blocks == 1 and self.regions_x >= 2 and self.regions_y >= 2
        )

    @property
    def src_rows_per_mvmul(self):
        return 2.0 if self.reuse else 2.0 * (1 + self.c_dim) / self.c_dim

    @property
    def region_rows(self):
        return ROW_PAIR_TILES * self.r_dim

    @property
    def region_cols(self):
        return COMBO_COL_TILES * self.p_dim

    @property
    def l1_bytes(self):
        out_tiles = TILES_PER_COMBO * self.g_dim * self.c_dim
        return ((self.region_rows + self.region_cols) * self.kt + out_tiles) * TILE_BYTES_BF16


def _block_shape(r_dim, p_dim, fp32_dest_acc_en=False):
    """Dst block shape (G, C) for a region of r_dim row pairs x p_dim column pairs.

    2 x 2 is preferred: it is the only shape whose slabs all fit the Src banks at once; it needs
    the 16-tile bfloat16 Dst. Otherwise one row pair and the widest block that fits Dst.

    One row pair, not several: the rows of A are then used block after block, so a block starts
    on a fraction of the A strip and its result is written while the next ones are computed.
    Columns are different: a block needs its whole share of B from its first k step.

    A block has 1, 2 or 4 combos: compute steps Dst by a whole fraction of itself per combo and
    has to be back at its start after the last one.
    """
    dst_combos = DST_COMBOS_FP32 if fp32_dest_acc_en else DST_COMBOS_BF16
    if dst_combos == 4 and r_dim % 2 == 0 and p_dim % 2 == 0:
        return 2, 2
    return 1, max(c for c in (1, 2, 4) if c <= dst_combos and p_dim % c == 0)


def _tail_steps(plan, math_fidelity, a_dtype, b_dtype):
    """K steps at the end of a reuse block that are done row pair by row pair.

    The first row pair's 8 tiles are then packed while the second is finished. The tail is as long
    as that pack takes. It needs half as many slab loads again as normal steps, so it is not used
    where loading slabs is already the limit: LoFi with a bfloat16 operand.
    """
    phases = FIDELITY_PHASES[math_fidelity]
    if not plan.reuse or (phases == 1 and ttnn.bfloat16 in (a_dtype, b_dtype)):
        return 0
    row_pair_cycles = 2 * MVMUL_PER_COMBO * phases
    steps = -(-ROW_PAIR_PACK_CYCLES // row_pair_cycles)
    return min(steps, 2 * plan.kt - 1)


def _chunk_kt(kt, tiles_per_kt, max_tiles):
    """Largest chunk length in k tiles that divides kt and stays within max_tiles."""
    return max(d for d in range(1, max(1, max_tiles // tiles_per_kt) + 1) if kt % d == 0)


def make_plan(
    m,
    n,
    k,
    max_cores,
    grid_x=8,
    fp32_dest_acc_en=False,
    grid_y=8,
    sharded=False,
    math_fidelity=ttnn.MathFidelity.HiFi4,
):
    """The plan for C = A @ B with A of M x K and B of K x N.

    sharded: the plan is for operands sharded onto their senders (see input_memory_configs).
    Regions of any width are then used, so that N of 1536 or of 2560 and more still gets 8
    region columns, and the plan always fits the grid if any does.
    For unsharded operands regions are 2, 4 or 8 tiles wide, unless a plan with wider ones, or
    with 6 tiles, was measured to be faster from and to DRAM. That depends on K and on
    math_fidelity, which the sharded plan ignores: see the end of the function.
    """
    for name, dim, multiple in (("M", m, ROW_PAIR_TILES), ("N", n, COMBO_COL_TILES), ("K", k, 1)):
        if dim % (TILE_DIM * multiple):
            raise ValueError(f"{name}={dim} must be a multiple of {TILE_DIM * multiple}")
    mt, nt, kt = m // TILE_DIM, n // TILE_DIM, k // TILE_DIM
    if kt > MAX_KT:
        raise ValueError(f"K={k} exceeds {MAX_KT * TILE_DIM}")
    row_pairs = mt // ROW_PAIR_TILES

    plans = []
    for p_dim in range(1, nt // COMBO_COL_TILES + 1):
        if nt % (COMBO_COL_TILES * p_dim):
            continue
        regions_x = nt // (COMBO_COL_TILES * p_dim)
        in_budget = [
            r for r in range(1, row_pairs + 1) if row_pairs % r == 0 and (row_pairs // r) * regions_x <= max_cores
        ]
        # Fewest row pairs per core within the core budget: most cores, least L1 per core. And the
        # fewest for which the region rows also fit the grid height.
        r_dims = in_budget[:1] + [r for r in in_budget if row_pairs // r <= grid_y][:1]
        for r_dim in dict.fromkeys(r_dims):
            block = _block_shape(r_dim, p_dim, fp32_dest_acc_en)
            plan = R16Plan(
                mt,
                nt,
                kt,
                r_dim,
                p_dim,
                row_pairs // r_dim,
                regions_x,
                _chunk_kt(kt, ROW_PAIR_TILES * block[0], READ_CHUNK_TILES),
                _chunk_kt(kt, COMBO_COL_TILES * block[1], READ_CHUNK_TILES),
                fp32_dest_acc_en,
            )
            if plan.l1_bytes <= L1_CB_BUDGET_BYTES:
                plans.append(plan)
    if not plans:
        raise ValueError(f"{m}x{n}x{k} does not fit {max_cores} cores and {L1_CB_BUDGET_BYTES} B of L1 per core")

    def choose(plans, must_fit):
        # Of the plans that fit the grid, the one with the most cores, then the fewest unpacked
        # Src rows per MVMUL. Only such a plan can have the operands sharded onto their senders,
        # and it reads every unsharded strip once. For unsharded operands a plan that does not
        # fit is taken when it has more than twice the cores (measured on DRAM: with up to twice
        # the cores it is slower, beyond that the results are mixed), and then the one that costs
        # least to feed.
        fitting = [p for p in plans if _in_grid(p, grid_x, grid_y)]
        best = max(fitting, key=lambda p: (p.num_cores, -p.src_rows_per_mvmul), default=None)
        others = [
            p
            for p in plans
            if p not in fitting and (best is None or (not must_fit and p.num_cores > 2 * best.num_cores))
        ]
        if others:
            return min(others, key=lambda p: (_read_cost(p, grid_x, grid_y), p.src_rows_per_mvmul))
        return best

    if sharded:
        return choose(plans, must_fit=True)
    plan = choose(plans, must_fit=False)
    narrow = choose([p for p in plans if p.p_dim in NARROW_P_DIMS], must_fit=False)
    if narrow is None:
        return plan
    phases = FIDELITY_PHASES[math_fidelity]
    if not _in_grid(plan, grid_x, grid_y):
        return narrow
    if not _in_grid(narrow, grid_x, grid_y):
        work = max(1.0, k / 256 * (2 if phases >= 3 else 1))
        cost_share = FITTING_PLAN_COST_SHARE * (1 + work) / 2
        cheap = _read_cost(plan, grid_x, grid_y) <= cost_share * _read_cost(narrow, grid_x, grid_y)
        return plan if cheap or plan.num_cores > 2 * narrow.num_cores else narrow
    if plan.num_cores > narrow.num_cores:
        # Regions up to 4 tiles tall: the plan with more cores is no slower at any K or fidelity.
        if plan.r_dim <= 2 or k * phases >= MORE_CORES_FPU_WORK:
            return plan
    return narrow


def _in_grid(plan, grid_x, grid_y):
    """The regions fit the core grid as they are: region (y, x) on core (x, y)."""
    return plan.regions_x <= grid_x and plan.regions_y <= grid_y


def _core_layout(plan, grid_x, grid_y):
    """Core of every region of C, region (0, 0) first, then along a region row.

    Region (y, x) runs on core (x, y) when the regions fit the grid that way: a region row is
    then one core row and a region column one core column, so every strip group is one rectangle.
    Otherwise the regions fill the grid row-major and strip groups can fall apart into several.
    """
    if _in_grid(plan, grid_x, grid_y):
        return [(x, y) for y in range(plan.regions_y) for x in range(plan.regions_x)]
    return [(i % grid_x, i // grid_x) for i in range(plan.num_cores)]


def _strip_groups(plan, coords):
    """Cores that share an A strip (a region row each) and cores that share a B strip (a region column each)."""
    a_groups = [coords[u * plan.regions_x : (u + 1) * plan.regions_x] for u in range(plan.regions_y)]
    b_groups = [coords[v :: plan.regions_x] for v in range(plan.regions_x)]
    return a_groups, b_groups


def _read_cost(plan, grid_x, grid_y):
    """Cost of moving unsharded operands, in tiles read: all tiles read, plus the largest strip.

    A strip group that is several rectangles on the grid has a sender in each, and each reads the
    whole strip. The largest strip counts because it goes through one sender (STRIP_COST_TILES).
    """
    a_groups, b_groups = _strip_groups(plan, _core_layout(plan, grid_x, grid_y))
    a_strip, b_strip = plan.region_rows * plan.kt, plan.region_cols * plan.kt
    senders = lambda groups: sum(len(_rectangles(group)) for group in groups)
    return senders(a_groups) * a_strip + senders(b_groups) * b_strip + STRIP_COST_TILES * max(a_strip, b_strip)


def _owners(plan):
    """Cores holding the A strips (one per region row) and the B strips (one per region column)."""
    return [(0, u) for u in range(plan.regions_y)], [(v, 0) for v in range(plan.regions_x)]


def _relay_owners(plan):
    """Relay mode: A strip owners, and B half-strip owners in shard order (two per region column).

    B halves sit at the two ends of their column: the first half on row 0, sent on NoC 1, the
    second on the last row, sent on NoC 0. A sender's NoC is tied up by its multicast, so the last
    row passes A along on NoC 1 and every other row on NoC 0, each in that NoC's own direction;
    the chain of the last row therefore starts at the other end.
    """
    last = plan.regions_y - 1
    a_cores = [(0, u) for u in range(last)] + [(plan.regions_x - 1, last)]
    b_cores = [(v, y) for v in range(plan.regions_x) for y in (0, last)]
    return a_cores, b_cores


def _sharded_plan(device, m, n, k, max_cores, fp32_dest_acc_en):
    grid = device.compute_with_storage_grid_size()
    max_cores = min(max_cores or grid.x * grid.y, grid.x * grid.y)
    return make_plan(m, n, k, max_cores, grid.x, fp32_dest_acc_en, grid.y, sharded=True)


def _input_configs(plan, grid, relay=False):
    """Memory configs of A and B for input_memory_configs, or None if the plan has none."""
    if not _in_grid(plan, grid.x, grid.y) or (relay and not plan.relay):
        return None
    if relay:
        # Shards follow the order of the core list.
        a_grid, b_grid = (
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*core), ttnn.CoreCoord(*core)) for core in cores])
            for cores in _relay_owners(plan)
        )
    else:
        a_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, plan.regions_y - 1))])
        b_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(plan.regions_x - 1, 0))])
    k = plan.kt * TILE_DIM
    a_shard = [plan.region_rows * TILE_DIM, k]
    b_shard = [k, plan.region_cols * TILE_DIM // (2 if relay else 1)]
    row_major = ttnn.ShardOrientation.ROW_MAJOR
    return (
        ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(a_grid, a_shard, row_major)
        ),
        ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(b_grid, b_shard, row_major)
        ),
    )


def _output_config(plan, grid):
    """Memory config of C for output_memory_config, or None if the plan has none."""
    if not _in_grid(plan, grid.x, grid.y):
        return None
    c_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(plan.regions_x - 1, plan.regions_y - 1))]
    )
    c_shard = [plan.region_rows * TILE_DIM, plan.region_cols * TILE_DIM]
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(c_grid, c_shard, ttnn.ShardOrientation.ROW_MAJOR),
    )


def input_memory_configs(device, m, n, k, max_cores=None, fp32_dest_acc_en=False, relay=False):
    """L1 memory configs that put every operand strip on its multicast sender, or None.

    With these configs no operand tile is read before it is sent. They exist when the regions
    fit the grid (see _core_layout): A strips then sit on grid column 0 and B strips on grid row 0.

    relay asks for the relay placement instead (see R16Plan.relay and _relay_owners); r16_matmul
    runs in relay mode when it is given tensors placed that way. None if the plan cannot relay.
    """
    plan = _sharded_plan(device, m, n, k, max_cores, fp32_dest_acc_en)
    return _input_configs(plan, device.compute_with_storage_grid_size(), relay)


def output_memory_config(device, m, n, k, max_cores=None, fp32_dest_acc_en=False):
    """L1 memory config that makes every core's region of C its own shard, or None.

    With it compute packs results straight into the output tensor and nothing is written out.
    """
    plan = _sharded_plan(device, m, n, k, max_cores, fp32_dest_acc_en)
    return _output_config(plan, device.compute_with_storage_grid_size())


def _strip_owners(tensor, expected_config, owners):
    """Owner core of each strip when the tensor is sharded exactly as input_memory_configs asks."""
    return owners if expected_config is not None and tensor.memory_config() == expected_config else None


def _cb(index, num_tiles, cores, dtype=ttnn.bfloat16):
    fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=TILE_BYTES[dtype])
    return ttnn.CBDescriptor(total_size=num_tiles * TILE_BYTES[dtype], core_ranges=cores, format_descriptors=[fmt])


def _rectangles(cores):
    """Split a set of (x, y) cores into rectangles ((x0, y0), (x1, y1)): maximal row runs, merged downwards."""
    left = set(cores)
    rects = []
    for x0, y0 in sorted(left, key=lambda c: (c[1], c[0])):
        if (x0, y0) not in left:
            continue
        x1 = x0
        while (x1 + 1, y0) in left:
            x1 += 1
        y1 = y0
        while all((x, y1 + 1) in left for x in range(x0, x1 + 1)):
            y1 += 1
        left -= {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
        rects.append(((x0, y0), (x1, y1)))
    return rects


def _core_ranges(cores):
    """The cores as a CoreRangeSet of the rectangles that _rectangles finds.

    A launch takes about half a microsecond for every range of a program, whatever the range
    holds: 64 ranges of one core 33 us, one range of 64 cores 6 us.
    """
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(*start), ttnn.CoreCoord(*end)) for start, end in _rectangles(cores)]
    )


def _strip_args(device, groups, noc, owners, strip_tiles, load, avoid=()):
    """Per-core multicast arguments [is_sender, source_is_local, num_dests, x_start, y_start, x_end, y_end].

    Each group shares one operand strip. Every rectangle of a group gets its own sender, which
    multicasts the strip to the rest of the rectangle over noc.

    owners[i], when given, is the core whose L1 already holds strip i; it sends without reading.
    Otherwise the sender's core reads the strip from the tensor, on both NoCs. The last hops of a
    reply run down the reader's column on NoC 0 and along its row on NoC 1, so readers of one
    column or row share links. load counts the tiles read per column ("x", x) and per row
    ("y", y), and a reader goes where the two are lowest.

    avoid: cores a reader should not be on if the rectangle has another.
    """
    args = {}
    for i, group in enumerate(groups):
        rects = _rectangles(group)
        for lo, hi in rects:
            rect = [(x, y) for y in range(lo[1], hi[1] + 1) for x in range(lo[0], hi[0] + 1)]
            local = owners is not None and len(rects) == 1
            if local:
                sender = owners[i]
            else:
                sender = min(rect, key=lambda c: (c in avoid, load.get(("x", c[0]), 0) + load.get(("y", c[1]), 0)))
                for axis in (("x", sender[0]), ("y", sender[1])):
                    load[axis] = load.get(axis, 0) + strip_tiles
            p_lo = device.worker_core_from_logical_core(ttnn.CoreCoord(*lo))
            p_hi = device.worker_core_from_logical_core(ttnn.CoreCoord(*hi))
            # NoC 1 routes in the opposite direction, so its rectangle is given end-first.
            bounds = [p_hi.x, p_hi.y, p_lo.x, p_lo.y] if noc == ttnn.NOC.NOC_1 else [p_lo.x, p_lo.y, p_hi.x, p_hi.y]
            for core in rect:
                args[core] = [int(core == sender), int(local), len(rect) - 1, *bounds]
    return args


def _write_turns(device, coords, to_dram, plan):
    """Per-core writer arguments [first, turn, next_x, next_y]. See the writer kernel.

    first: where in its bank order the core starts a block; spread evenly over the grid columns.
    turn: 0 no turns; 1 the core that starts a round in its grid column; 2 any other core of it.
    next: the core that writes after this one.

    Turns only for full Dst blocks to DRAM: passing a turn costs about as much as writing two
    tiles, which a block of 4 or 8 tiles does not win back.
    One writer per column, not two: with two, regions of several blocks stall each other and the
    run time varies by up to 1.7x.
    """
    block_tiles = TILES_PER_COMBO * plan.g_dim * plan.c_dim
    if not to_dram or block_tiles < TILES_PER_COMBO * DST_COMBOS_BF16:
        return {core: [i, 0, 0, 0] for i, core in enumerate(coords)}
    turns = {}
    columns = sorted({x for x, _ in coords})
    for i, x in enumerate(columns):
        column = sorted(core for core in coords if core[0] == x)
        for j, core in enumerate(column):
            after = device.worker_core_from_logical_core(ttnn.CoreCoord(*column[(j + 1) % len(column)]))
            turn = 0 if len(column) == 1 else 1 if j == 0 else 2
            turns[core] = [i * block_tiles // len(columns), turn, after.x, after.y]
    return turns


def _first_col_blocks(plan, num_banks):
    """Per region column, the column block its cores start with when C is written to DRAM.

    DRAM deals the pages of C round robin over its banks, and a bank takes in far less than the
    writers send. When a tile row of C is a whole number of rounds, a tile's bank follows from its
    column alone: regions that all start with their first column block can then all be writing
    the same few banks (N of 3072 in regions 12 tiles wide: 4 banks of 12). Each region column
    therefore starts with the column block whose banks the columns before it use least.
    """
    if plan.nt % num_banks:
        return [0] * plan.regions_x
    block_cols = COMBO_COL_TILES * plan.c_dim
    load = [0] * num_banks
    starts = []
    for column in range(plan.regions_x):
        first_col = column * plan.region_cols
        banks = lambda start: [(first_col + start * block_cols + tile) % num_banks for tile in range(block_cols)]
        start = min(range(plan.col_blocks), key=lambda start: max(load[bank] for bank in banks(start)))
        for bank in banks(start):
            load[bank] += 1
        starts.append(start)
    return starts


def _read_split(plan, a_from_tensor, b_from_tensor, in_dram):
    """(a, b): of every 8 tiles of an unsharded A (B) strip, the number read on NoC 0; the rest go on NoC 1.

    B is multicast on NoC 1, so all of it is read on NoC 0: its sender then issues nothing but
    the multicast and keeps one transaction open for the whole strip.
    A is multicast on NoC 0 and is read on NoC 1 as far as that NoC carries.
    """
    a_tiles = plan.mt * plan.kt
    read_tiles = a_tiles * a_from_tensor + plan.nt * plan.kt * b_from_tensor
    noc1_tiles = min(a_tiles, (DRAM_NOC1_READ_SHARE if in_dram else 0.5) * read_tiles)
    return round(8 * (1 - noc1_tiles / a_tiles)), 8


def _relay_args(device, plan):
    """Per-core strip arguments in relay mode, in the layout _strip_args gives.

    A: [has next core, owns the strip, 0, next core x, y, 0, 0].
    B: [sends a half, 1, cores of the column, column rectangle as its NoC wants it].
    """
    last = plan.regions_y - 1
    a_cores, b_cores = _relay_owners(plan)
    a_args, b_args = {}, {}
    for y in range(plan.regions_y):
        # The chain follows its NoC: x upwards on NoC 0, downwards on NoC 1.
        chain = [(x, y) for x in range(plan.regions_x)]
        if y == last:
            chain.reverse()
        assert chain[0] == a_cores[y]
        for core, after in zip(chain, chain[1:] + [None]):
            there = device.worker_core_from_logical_core(ttnn.CoreCoord(*after)) if after else None
            a_args[core] = [
                int(after is not None),
                int(core == chain[0]),
                0,
                *((there.x, there.y) if after else (0, 0)),
                0,
                0,
            ]
    for x in range(plan.regions_x):
        p_lo = device.worker_core_from_logical_core(ttnn.CoreCoord(x, 0))
        p_hi = device.worker_core_from_logical_core(ttnn.CoreCoord(x, last))
        for y in range(plan.regions_y):
            # NoC 1, used by all rows but the last, takes its rectangle end-first.
            bounds = [p_lo.x, p_lo.y, p_hi.x, p_hi.y] if y == last else [p_hi.x, p_hi.y, p_lo.x, p_lo.y]
            b_args[(x, y)] = [int((x, y) in b_cores), 1, plan.regions_y, *bounds]
    return a_args, b_args


def build_program(a, b, c, plan, math_fidelity, device, preload=False):
    """Build the ProgramDescriptor.

    preload makes compute wait for all operand tiles first; it is for timing the kernel alone.
    """
    grid = device.compute_with_storage_grid_size()
    coords = _core_layout(plan, grid.x, grid.y)
    cores = _core_ranges(coords)

    a_groups, b_groups = _strip_groups(plan, coords)
    m, n, k = plan.mt * TILE_DIM, plan.nt * TILE_DIM, plan.kt * TILE_DIM
    fp32 = plan.fp32_dest_acc_en
    sharded = _input_configs(plan, grid) or (None, None)
    relayed = _input_configs(plan, grid, relay=True)
    relay = relayed is not None and (a.memory_config(), b.memory_config()) == relayed
    a_owners = _strip_owners(a, sharded[0], _owners(plan)[0])
    b_owners = _strip_owners(b, sharded[1], _owners(plan)[1])
    out_config = _output_config(plan, grid)
    out_in_place = out_config is not None and c.memory_config() == out_config
    out_defines = [("R16_OUT_IN_PLACE", "1")] if out_in_place else []
    slow_math = FIDELITY_PHASES[math_fidelity] >= 3
    if a_owners or slow_math:
        chunk_tiles = OWNED_CHUNK_TILES if a_owners else READ_CHUNK_TILES_SLOW_MATH
        plan = replace(plan, a_chunk_kt=_chunk_kt(plan.kt, ROW_PAIR_TILES * plan.g_dim, chunk_tiles))
    if b_owners or slow_math:
        chunk_tiles = OWNED_CHUNK_TILES if b_owners else READ_CHUNK_TILES_SLOW_MATH
        plan = replace(plan, b_chunk_kt=_chunk_kt(plan.kt, COMBO_COL_TILES * plan.c_dim, chunk_tiles))
    if relay:
        plan = replace(plan, a_chunk_kt=1, b_chunk_kt=1)
        a_mcast, b_mcast = _relay_args(device, plan)
    else:
        # Readers of the two strips are kept apart: a sender's own kernel and the core's other
        # mover kernel both read its strip, and a kernel that sends a strip of its own reads the
        # other one only between its packets. Strips with a fixed owner are placed first.
        load = {}
        a_tiles, b_tiles = plan.region_rows * plan.kt, plan.region_cols * plan.kt
        senders = lambda mcast: {core for core, strip in mcast.items() if strip[0]}
        if b_owners and not a_owners:
            b_mcast = _strip_args(device, b_groups, ttnn.NOC.NOC_1, b_owners, b_tiles, load)
            a_mcast = _strip_args(device, a_groups, ttnn.NOC.NOC_0, a_owners, a_tiles, load, senders(b_mcast))
        else:
            a_mcast = _strip_args(device, a_groups, ttnn.NOC.NOC_0, a_owners, a_tiles, load)
            b_mcast = _strip_args(device, b_groups, ttnn.NOC.NOC_1, b_owners, b_tiles, load, senders(a_mcast))

    # Whether some sender has to read its strip from the tensor; the kernels compile no reading otherwise.
    from_tensor = [
        int(not relay and any(strip[:2] == [1, 0] for strip in mcast.values())) for mcast in (a_mcast, b_mcast)
    ]
    in_dram = ttnn.BufferType.DRAM in (a.memory_config().buffer_type, b.memory_config().buffer_type)
    split = _read_split(plan, *from_tensor, in_dram)
    a_rt, b_rt = {}, {}
    to_dram = c.memory_config().buffer_type == ttnn.BufferType.DRAM
    write_turns = _write_turns(device, coords, to_dram, plan)
    dram_grid = device.dram_grid_size()
    first_col_blocks = _first_col_blocks(plan, dram_grid.x * dram_grid.y) if to_dram else [0] * plan.regions_x
    compute_rt = ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(coords):
        row0 = (i // plan.regions_x) * plan.region_rows
        col0 = (i % plan.regions_x) * plan.region_cols
        # Only for the kernels that read it: an argument more for each kernel costs the fully
        # sharded program about 45 cycles (1024x1024x1024 LoFi).
        first_col_block = [first_col_blocks[i % plan.regions_x]]
        # A sender that does not own its strip reads it together with the core's other mover
        # kernel: A's kernel on NoC 0, B's on NoC 1. A kernel that sends a strip it owns has one
        # transaction open for the whole strip and cannot read: the other kernel then reads all.
        a_strip, b_strip = a_mcast[(x, y)], b_mcast[(x, y)]
        a_eighths = 8 if b_strip[:2] == [1, 1] else split[0]
        b_eighths = 0 if a_strip[:2] == [1, 1] else split[1]
        b_kernel_reads_a = not relay and a_strip[:2] == [1, 0] and a_eighths < 8
        a_kernel_reads_b = not relay and b_strip[:2] == [1, 0] and b_eighths > 0
        a_rt[(x, y)] = [a.buffer_address(), row0, *a_strip]
        a_rt[(x, y)] += [a_eighths, b.buffer_address(), col0, int(a_kernel_reads_b), b_eighths]
        a_rt[(x, y)] += first_col_block if from_tensor[1] else []
        b_rt[(x, y)] = [b.buffer_address(), col0, *b_strip]
        b_rt[(x, y)] += [b_eighths, a.buffer_address(), row0, int(b_kernel_reads_a), a_eighths]
        b_rt[(x, y)] += [c.buffer_address(), row0, *write_turns[(x, y)]]
        b_rt[(x, y)] += [] if out_in_place else first_col_block
        # A core that owns a strip computes from the tensor in place: [A strip address, B strip address].
        # In relay mode the first core of a chain owns A, and every core, senders too, gets B in its CB.
        owns_a = a_mcast[(x, y)][1] == 1 if relay else a_mcast[(x, y)][:2] == [1, 1]
        owns_b = b_mcast[(x, y)][:2] == [1, 1] and not relay
        strips = [a.buffer_address() if owns_a else 0, b.buffer_address() if owns_b else 0]
        compute_rt[x][y] = strips + ([] if out_in_place else first_col_block)

    a_ct = [CB_A, SEM_A, plan.kt, plan.row_blocks, plan.g_dim, plan.a_chunk_kt, int(relay)]
    a_ct.extend([CB_B, SEM_A_READ, SEM_B_READ, plan.col_blocks, plan.c_dim, plan.b_chunk_kt, plan.nt])
    a_ct.extend(from_tensor)
    a_ct.extend(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    a_ct.extend(ttnn.TensorAccessorArgs(b).get_compile_time_args())

    def b_ct(relay_half):
        args = [
            CB_B,
            CB_OUT,
            SEM_B,
            plan.kt,
            plan.row_blocks,
            plan.col_blocks,
            plan.g_dim,
            plan.c_dim,
            plan.b_chunk_kt,
            plan.nt,
            relay_half,
            SEM_B_ALT,
            SEM_B_STAGING,
            CB_A,
            SEM_A_READ,
            SEM_B_READ,
            plan.a_chunk_kt,
            *from_tensor,
            SEM_WRITE_TURN,
        ]
        args.extend(ttnn.TensorAccessorArgs(a).get_compile_time_args())
        args.extend(ttnn.TensorAccessorArgs(b).get_compile_time_args())
        args.extend(ttnn.TensorAccessorArgs(c).get_compile_time_args())
        return args

    def mover(source, processor, noc, where, compile_time_args, runtime_args, defines=()):
        """One data-movement kernel on the cores (x, y) for which where(x, y) holds."""
        on = [core for core in coords if where(*core)]
        on_args = ttnn.RuntimeArgs()
        for x, y in on:
            on_args[x][y] = runtime_args[(x, y)]
        return ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/{source}",
            core_ranges=_core_ranges(on),
            compile_time_args=compile_time_args,
            defines=list(defines),
            runtime_args=on_args,
            config=ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc),
        )

    ncrisc, brisc = ttnn.DataMovementProcessor.RISCV_1, ttnn.DataMovementProcessor.RISCV_0
    noc0, noc1 = ttnn.NOC.NOC_0, ttnn.NOC.NOC_1
    everywhere = lambda x, y: True
    if relay:
        # See _relay_owners: the last row sends its B half on NoC 0 and passes A along on NoC 1.
        last = plan.regions_y - 1
        last_row = lambda x, y: y == last
        other_rows = lambda x, y: y != last
        movers = [
            mover("r16_reader_a.cpp", ncrisc, noc0, other_rows, a_ct, a_rt),
            mover("r16_reader_a.cpp", ncrisc, noc1, last_row, a_ct, a_rt),
            mover("r16_reader_b_writer.cpp", brisc, noc1, other_rows, b_ct(1), b_rt, out_defines),
            mover("r16_reader_b_writer.cpp", brisc, noc0, last_row, b_ct(2), b_rt, out_defines),
        ]
    else:
        # A strip on NCRISC over NoC 0; B strip and the output on BRISC over NoC 1, so the two
        # operand streams of a core never share a link.
        movers = [
            mover("r16_reader_a.cpp", ncrisc, noc0, everywhere, a_ct, a_rt),
            mover("r16_reader_b_writer.cpp", brisc, noc1, everywhere, b_ct(0), b_rt, out_defines),
        ]

    kernels = [
        *movers,
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/r16_compute.cpp",
            core_ranges=cores,
            compile_time_args=[
                CB_A,
                CB_B,
                CB_OUT,
                plan.kt,
                plan.row_blocks,
                plan.col_blocks,
                plan.g_dim,
                plan.c_dim,
                plan.a_chunk_kt,
                plan.b_chunk_kt,
                int(a.dtype == ttnn.bfloat8_b),
                int(b.dtype == ttnn.bfloat8_b),
                _tail_steps(plan, math_fidelity, a.dtype, b.dtype),
            ],
            defines=out_defines + ([("R16_PRELOAD", "1")] if preload else []),
            runtime_args=compute_rt,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=math_fidelity,
                math_approx_mode=False,
                fp32_dest_acc_en=fp32,
                # A Dst block spreads its combos over the whole of Dst.
                dst_full_sync_en=True,
            ),
        ),
    ]
    cbs = [
        _cb(CB_A, plan.region_rows * plan.kt, cores, a.dtype),
        _cb(CB_B, plan.region_cols * plan.kt, cores, b.dtype),
        ttnn.cb_descriptor_from_sharded_tensor(CB_OUT, c)
        if out_in_place
        else _cb(CB_OUT, TILES_PER_COMBO * plan.g_dim * plan.c_dim, cores),
    ]
    semaphore_ids = (SEM_A, SEM_B, SEM_B_ALT, SEM_B_STAGING) if relay else (SEM_A, SEM_B, SEM_A_READ, SEM_B_READ)
    semaphore_ids += (SEM_WRITE_TURN,)
    semaphores = [ttnn.SemaphoreDescriptor(id=sem, core_ranges=cores, initial_value=0) for sem in semaphore_ids]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)


def r16_matmul(
    a,
    b,
    *,
    math_fidelity=ttnn.MathFidelity.HiFi4,
    fp32_dest_acc_en=False,
    memory_config=None,
    max_cores=None,
    preload=False,
):
    """C = A @ B for 2D-shaped tile tensors [..., M, K] and [..., K, N] with unit leading dims.

    A and B are each bfloat16 or bfloat8_b; C is bfloat16. bfloat8_b operands halve the bytes moved
    and unpacked, which is what limits LoFi.

    Inputs and output may live anywhere. They move least when the inputs are created with
    input_memory_configs() and memory_config is output_memory_config().

    fp32_dest_acc_en accumulates in float32 instead of bfloat16: far less rounding over long K,
    but Dst then holds half as many tiles, so blocks are smaller and B slabs are unpacked again
    for every row pair.
    """
    for name, tensor in (("a", a), ("b", b)):
        if tensor.dtype not in TILE_BYTES or tensor.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"{name} must be bfloat16 or bfloat8_b in TILE layout")
    m, k = a.shape[-2], a.shape[-1]
    k_b, n = b.shape[-2], b.shape[-1]
    if k != k_b:
        raise ValueError(f"inner dims differ: {k} vs {k_b}")

    device = a.device()
    grid = device.compute_with_storage_grid_size()
    max_cores = min(max_cores or grid.x * grid.y, grid.x * grid.y)
    # The plan made for sharded operands when a tensor is placed as it asks, else the plan for
    # unsharded ones. The two differ only for some N (see make_plan).
    plan = make_plan(m, n, k, max_cores, grid.x, fp32_dest_acc_en, grid.y, sharded=True)
    placed = [config for config in (a.memory_config(), b.memory_config(), memory_config) if config is not None]
    asked = [*(_input_configs(plan, grid) or ()), *(_input_configs(plan, grid, relay=True) or ())]
    asked.append(_output_config(plan, grid))
    if not any(config == wanted for config in placed for wanted in asked if wanted is not None):
        plan = make_plan(m, n, k, max_cores, grid.x, fp32_dest_acc_en, grid.y, math_fidelity=math_fidelity)

    out_shape = list(a.shape)[:-2] + [m, n]
    c = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    program = build_program(a, b, c, plan, math_fidelity, device, preload)
    return ttnn.generic_op([a, b, c], program)
