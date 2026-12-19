# SPDX-License-Identifier: Apache-2.0
"""Build and execute grouped expert tiles in device routing order."""

from pathlib import Path

import ttnn

from ... import read_channels
from ...dense import BF16, args, coords, stream
from ...terminal.head import compute
from .. import ranges
from ..reader_rows import reserve
from .rectangles import arrange

HERE = Path(__file__).resolve().parent


class Pipeline:
    partition = True
    lanes = 3
    pairs = 0
    balance = None
    prompt_activation = True
    phases = 4
    fast_dual = False
    dual_rows = 0
    pack_activation = 0
    assemble_up = False
    networks = 0
    lane_networks = 0
    asymmetric = 0
    bank_networks = 0
    column_reads = 0
    defer_scatter = False
    async_notify = 0
    latent_push = 0
    lane_pairing = 0
    move_readers = 0
    block = 0
    stages = 0
    w1_lag = 0
    packet_tiles = 4
    read_mode = 0
    vc_modes = ("auto", "inherit", "gdp4", "gdp5", "one", "bank", "split", "rotate", *read_channels.CHANNELS)
    expert_vc = "auto"
    pack_rows = None  # use packed writes on the 32-row partition only

    @classmethod
    def channel_mode(cls, rows, m, integrated):
        if cls.expert_vc != "auto":
            return cls.expert_vc
        # Dedicated NoC headers persist across kernel boundaries. Five
        # GDP readers leave the E lanes skewed unless reset and restored.
        if integrated and rows >= 512 and m == 32 and not (cls.read_mode or cls.pairs or cls.column_reads):
            return "one"
        return "inherit"

    @classmethod
    def packed(cls, m):
        return cls.partition and m == 32 if cls.pack_rows is None else cls.pack_rows

    small_groups = 32
    group_rows = 32
    multicast = False
    shared_network = 0
    reader_mode = 0
    ahead = 8
    rotate = 0
    issue = 1
    burst = 4
    combined_writes = False


def placement(mesh):
    grid = mesh.compute_with_storage_grid_size()
    free = {(x, y) for x in range(grid.x) for y in range(grid.y)} - {(0, 1), (0, 2)}
    groups = []
    banks = stream.bank_workers(mesh)
    if Pipeline.shared_network:
        assert not Pipeline.multicast
        rect = [(x, y) for y in range(1, 9) for x in range(3, 7)]
        assert set(rect) <= free
        free.difference_update(rect)
        shared = [ttnn.CoreCoord(*xy) for xy in rect]
        xy = coords(mesh, shared)
        assert xy == [xy[0] + (x << 16) + y for y in range(8) for x in range(4)]
    counts = [4, 3] if Pipeline.shared_network else [4, 3, 4]
    if Pipeline.latent_push >= 2:
        assert not (Pipeline.reader_mode or Pipeline.shared_network or Pipeline.multicast)
        cols = (Pipeline.latent_push - 2) % 3
        up, down = arrange(free, banks, cols)
        groups.extend([ttnn.CoreCoord(*xy) for xy in entries] for entries in (up, down))
        counts = [4]
    if Pipeline.reader_mode:
        assert not Pipeline.shared_network and not Pipeline.multicast and Pipeline.partition
        locations = reserve(free, banks, 6, Pipeline.reader_mode)
        up, down = [], []
        for group, bank in zip(locations, banks):
            up.extend(ttnn.CoreCoord(*xy) for xy in group[::2])
            down.extend(ttnn.CoreCoord(*xy) for xy in group[1::2])
            xy = min(free, key=lambda p: (2 * abs(p[1] - bank.y) + abs(p[0] - bank.x), p))
            free.remove(xy)
            up.append(ttnn.CoreCoord(*xy))
        groups.extend((up, down))
        counts = [4]
    for n in counts:
        if not groups and Pipeline.multicast:
            # One rectangle for the 32 W1 workers. Order its endpoints as
            # multicast corners. Neither fabric sender is a destination.
            rect = [(x, y) for y in range(1, 9) for x in range(3, 7)]
            assert set(rect) <= free
            free.difference_update(rect)
            groups.append([ttnn.CoreCoord(*xy) for xy in rect])
            continue
        group = []
        for bank in banks:
            for _ in range(n):
                xy = min(free, key=lambda p: (2 * abs(p[1] - bank.y) + abs(p[0] - bank.x), p))
                free.remove(xy)
                group.append(ttnn.CoreCoord(*xy))
        groups.append(group)
    if Pipeline.shared_network:
        groups.append(shared)
    if Pipeline.move_readers:
        # The two highest-latency reads in the original three-lane map
        # are one row beyond the bank-3 port. Borrow a tiler or a shared
        # worker. Roles are swapped before generating any endpoint tables.
        assert Pipeline.lanes == 3 and Pipeline.partition
        assert not (Pipeline.latent_push or Pipeline.reader_mode or Pipeline.shared_network or Pipeline.multicast)
        assert 1 <= Pipeline.move_readers < 64
        up, down, shared = groups
        mask = Pipeline.move_readers
        if mask & 1:
            spare = shared if mask & 16 else up
            target = 10 if mask & 16 else 15
            up[14], spare[target] = spare[target], up[14]
        if mask & 2:
            target = 11 if mask & 32 else 13
            down[10], shared[target] = shared[target], down[10]
        if mask & 4:
            down[4], shared[5] = shared[5], down[4]
        if mask & 8:
            down[19], shared[27] = shared[27], down[19]
        assert len({(c.x, c.y) for group in groups for c in group}) == 88
    if Pipeline.lane_pairing:
        # Exchange W2 worker ownership among the three lanes. Keep each
        # weight stripe on the same bank and leave gate placement alone.
        assert Pipeline.partition and Pipeline.lanes == 3
        permutations = ((2, 1, 0), (1, 2, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2))
        skew, code = divmod(Pipeline.lane_pairing - 1, len(permutations))
        down = groups[1]
        for i in range(8):
            start = 3 * i
            order = permutations[code]
            if skew and i % 2:
                order = (0, 1, 2)
            down[start : start + 3] = [down[start + lane] for lane in order]
    return (*groups, [ttnn.CoreCoord(*c) for c in sorted(free)])


def group_placement(groups, layout):
    """Two vertical quads per lane. Use the original bank and lane order."""
    up, down, shared, other = groups
    assert (len(up), len(down), len(shared), len(other)) == (32, 24, 32, 20)
    # Leave the two fabric senders untouched. The right four banks
    # stay at x >= 7 even on ranks with a more westerly DRAM endpoint.
    # Each table contains three W1 quads per side, followed by three W2
    # quads. The eight y indices in each row follow weight bank order.
    rows = {
        1: (
            (2, 10, (1, 0, 2, 3, 3, 2, 5, 4)),
            (3, 8, (9, 7, 8, 6, 5, 3, 6, 4)),
            (2, 9, (6, 5, 7, 4, 8, 5, 6, 7)),
            (0, 9, (9, 8, 7, 6, 2, 1, 3, 4)),
            (1, 7, (6, 4, 7, 5, 3, 1, 2, 4)),
            (1, 7, (2, 0, 1, 3, 9, 6, 8, 7)),
        ),
        2: (
            (2, 8, (1, 0, 2, 3, 3, 2, 5, 4)),
            (1, 8, (6, 4, 7, 5, 9, 6, 7, 8)),
            (3, 9, (6, 5, 7, 4, 8, 7, 6, 5)),
            (3, 9, (2, 0, 1, 3, 3, 1, 2, 4)),
            (1, 10, (2, 0, 1, 3, 3, 1, 2, 4)),
            (0, 7, (9, 6, 8, 7, 7, 4, 6, 5)),
        ),
    }[layout]
    nodes = {(c.x, c.y): c for part in groups for c in part}
    assert set(nodes) == {(x, y) for x in range(11) for y in range(10)} - {(0, 1), (0, 2)}
    targets = []
    for x, east, order in rows:
        targets.append([(x if b < 4 else east, y) for b, y in enumerate(order)])
    routed = [q for lane in targets for q in lane]
    assert len(set(routed)) == 48 and set(routed) <= nodes.keys()
    old = {(c.x, c.y) for i, c in enumerate(up) if i % 4 < 3} | {(c.x, c.y) for c in down}
    free = old.difference(routed)

    def keep(cores):
        result = []
        for c in cores:
            if (c.x, c.y) in routed:
                # Prefer the same column, then the same row for displaced helpers.
                xy = min(
                    free,
                    key=lambda p: (p[0] != c.x, p[1] != c.y, abs(p[0] - c.x) + abs(p[1] - c.y), p),
                )
                free.remove(xy)
                c = nodes[xy]
            result.append(c)
        return result

    tilers = keep(other[17:])
    sums = keep(up[3::4])
    helpers = keep(other[1:17])
    shared = keep(shared)
    rest = keep(other[:1]) + helpers + tilers
    assert not free
    up = [nodes[targets[j][b]] if j < 3 else sums[b] for b in range(8) for j in range(4)]
    down = [nodes[targets[3 + j][b]] for b in range(8) for j in range(3)]
    assert {(c.x, c.y) for c in up + down + shared + rest} == nodes.keys()
    return up, down, shared, rest


def raw(cores, index, size):
    return ttnn.CBDescriptor(
        total_size=size,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.uint32, page_size=32)],
    )


def kernel(name, grid, config, ct, rt, moe=False, group_rows=None, stages=None):
    balance = Pipeline.balance
    if balance is None:
        # Only the integrated 3-lane assignment has measured skew.
        rows = ct[2] if moe and name.startswith("partition_") and not Pipeline.pairs else 0
        balance = 5 if rows in (2048, 4096) else (9 if rows == 512 else 0)
    return ttnn.KernelDescriptor(
        kernel_source=str((HERE / name).resolve()),
        defines=([("MOE_PAYLOAD", "1")] if moe else [])
        + (
            [("MOE_READ_MODE", str(Pipeline.read_mode))]
            if name in {"partition_weights.cpp", "partition_io.cpp"}
            else []
        )
        + ([("MOE_PACKET_TILES", str(Pipeline.packet_tiles))] if name == "partition_weights.cpp" else [])
        + (
            [("NEMO_PROMPT_ACTIVATION", str(int(Pipeline.prompt_activation)))]
            if Pipeline.prompt_activation and name in {"shared_compute.cpp", "partition_compute.cpp"}
            else []
        )
        + (
            [
                ("MOE_GROUP", str(group_rows)),
                ("MOE_LANES", str(Pipeline.lanes)),
                ("MOE_LATENT_PUSH", str(Pipeline.latent_push if Pipeline.latent_push <= 4 else 0)),
                ("MOE_DEFER_SCATTER", str(int(Pipeline.defer_scatter))),
                ("MOE_ASYNC_NOTIFY", str(Pipeline.async_notify)),
                ("MOE_COLUMN_READS", str(Pipeline.column_reads)),
                ("MOE_BURST", str(Pipeline.burst)),
                ("MOE_COMBINED_WRITES", str(int(Pipeline.combined_writes))),
                ("MOE_AHEAD", str(Pipeline.ahead)),
                ("MOE_ROTATE", str(Pipeline.rotate)),
                ("MOE_ISSUE", str(Pipeline.issue)),
                ("MOE_PACK_ROWS", str(int(Pipeline.packed(group_rows)))),
                ("MOE_PAIRS", str(int(Pipeline.pairs))),
                ("MOE_BALANCE", str(balance)),
                ("MOE_ASSEMBLE_UP", str(int(Pipeline.assemble_up))),
                ("MOE_BLOCK", str(Pipeline.block)),
                ("MOE_STAGES", str(Pipeline.stages if stages is None else stages)),
                ("MOE_W1_LAG", str(Pipeline.w1_lag)),
                ("MOE_MCAST", str(int(Pipeline.multicast))),
            ]
            if group_rows
            else []
        ),
        core_ranges=grid,
        compile_time_args=ct,
        runtime_args=rt,
        config=config,
    )


def expert_parts(layer, rows, ids, latent, out, full=None, group_rows=None):
    if layer.dual:
        assert layer.input_groups and Pipeline.partition and (full is None or full.partitioned)
        if full is None and group_rows is None:
            group_rows = 32
    if rows > 2048:
        # The large prompt layout uses compact records, split W2 columns
        # and 32 independent sum markers. The legacy planner tops out at 16.
        from .partition import parts

        if rows == 8192:
            assert full is not None and full.rows == rows and full.local_plans and layer.dual
        else:
            assert rows <= 4096 and full is not None and full.rows == rows
        assert Pipeline.partition and full.partitioned and full.overlap_sum
        assert (group_rows or Pipeline.group_rows) == 32
        result = parts(layer, rows, ids, latent, out, 32, full)
    else:
        result = _expert_parts(layer, rows, ids, latent, out, full, group_rows)
    if Pipeline.phases < 4:
        assert Pipeline.partition and layer.input_groups and not Pipeline.block
        for op in result[0]:
            if Path(op.kernel_source).name == "partition_compute.cpp":
                op.defines = [*op.defines, ("NEMO_EXPERT_PHASES", str(Pipeline.phases))]
    if layer.input_groups:
        for op in result[0]:
            if Path(op.kernel_source).name in {"partition_compute.cpp", "experts.cpp"}:
                op.defines = [*op.defines, ("NEMO_INPUT_GROUPS", "1")]
    return result


def _expert_parts(layer, rows, ids, latent, out, full=None, group_rows=None):
    assert 1 <= rows <= 2048
    m = group_rows or (8 if rows <= 256 else 16 if rows <= 512 else Pipeline.group_rows)
    if full and full.partitioned and rows <= 512:
        m = Pipeline.small_groups
    assert m in (8, 16, 32)
    if Pipeline.partition and (full is None or full.partitioned):
        from .partition import parts

        return parts(layer, rows, ids, latent, out, m, full)
    assert Pipeline.burst % Pipeline.issue == 0
    if Pipeline.multicast:
        assert Pipeline.burst == 4
        assert m == 16 and Pipeline.ahead == 2 and Pipeline.issue == 1
    page = m * 64
    record = 32 * ((m + 17) // 16)
    streaming = m != 8
    assert streaming or rows <= 256
    mesh = layer.mesh
    up, down, _, other = placement(mesh)
    h, links = (full.h, full.links) if full else (0, 0)
    plan = other[0]
    planner = ranges([plan])
    workers = ranges(up + down)
    grid = workers.merge(planner)
    # One incomplete tile per expert, plus m rows per additional tile.
    groups = min(10 * rows, (10 * rows + (m - 1) * 512) // m)
    cbs = [raw(grid, 20, (groups + 1) * record), raw(planner, 22, 128 * rows + 2048)]
    common = stream._BankStreamOp.__new__(stream._BankStreamOp)
    common.cores = workers
    cbs.append(raw(workers, 24, 32 * 16))
    if Pipeline.multicast:
        # Two bursts of four K24 input groups share the old tilizer.
        # The raw W1 and reordered latent rings use separate, smaller CB16.
        cbs.append(common._cb(16, BF16, page, 16, tiny=True, rows=m))
    if full:
        # Offload top-k onto otherwise idle expert weight readers.
        if full.parallel:
            cbs.append(raw(workers, 22, 4224))
        # Routing must finish before any worker may fill CB16. Reuse the
        # projection tilizer storage, rounded to a full 96-tile panel.
        cbs.append(
            ttnn.CBDescriptor(
                total_size=196608 if streaming else ((groups + 383) // 384) * 384 * 512,
                core_ranges=workers,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=0 if Pipeline.multicast else 16,
                        data_format=BF16,
                        page_size=page,
                        tile=ttnn.TileDescriptor(ttnn.Tile([m, 32])),
                    ),
                    ttnn.CBFormatDescriptor(buffer_index=27, data_format=BF16, page_size=2048),
                ],
            )
        )
    else:
        cbs.append(
            common._cb(
                0 if Pipeline.multicast else 16, BF16, page, 196608 // page if streaming else groups, tiny=True, rows=m
            )
        )
    kernels = [
        kernel(
            "plan.cpp",
            planner,
            ttnn.ReaderConfigDescriptor(),
            [
                rows,
                len(up) + len(down) if full and full.parallel else h,
                *ttnn.TensorAccessorArgs(ids).get_compile_time_args(),
            ],
            args(plan, [ids.buffer_address(), *coords(mesh, up + down)]),
            group_rows=m,
        )
    ]
    for group, peers, weights in [(up, down, layer.up), (down, up, layer.down)]:
        k = len(peers)
        readers = 96 // k
        wr, rd, cm = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        common.cores = cores = ranges(group)
        cb = common._cb
        depth = 2 if full else 4
        assert depth % Pipeline.issue == 0
        if not Pipeline.multicast:
            cbs.append(cb(0, BF16, page, k * depth, tiny=True, rows=m))
        cbs.append(cb(1, ttnn.bfloat8_b, 1088, k * depth))
        if k == 32:
            if not full:
                cbs.append(raw(cores, 23, rows * 64))
            cbs.append(cb(17, BF16, page, Pipeline.burst, tiny=True, rows=m))
        address = coords(mesh, [plan])[0]
        endpoints = coords(mesh, peers)
        for i, c in enumerate(group):
            rd[c.x][c.y] = [*divmod(i, readers), *[w.buffer_address() for w in weights]]
            wr[c.x][c.y] = [i, address, latent.buffer_address(), out.buffer_address(), *endpoints]
            if full:
                bank, reader = divmod(i, readers)
                rd[c.x][c.y] = [
                    bank,
                    reader,
                    *[w.buffer_address() for w in weights],
                    layer.dense[1 if k == 24 else 2].buffer_address(),
                    i if k == 24 else i + 32,
                    address,
                    layer.router.bias.buffer_address(),
                    full.mem["scores"].buffer_address(),
                    ids.buffer_address(),
                ]
                wr[c.x][c.y] = [
                    i,
                    address,
                    latent.buffer_address(),
                    out.buffer_address(),
                    *endpoints,
                    *[0] * (32 - k),
                    *full.io_args(i, k),
                    *(coords(mesh, up + down) if k == 24 and full.parallel else []),
                ]
                cm[c.x][c.y] = [int(k == 32 or reader < 2)]
        ct = [k, groups, rows, h, links]
        kernels.extend(
            [
                kernel(
                    "weights.cpp",
                    cores,
                    ttnn.ReaderConfigDescriptor(),
                    [*ct, *ttnn.TensorAccessorArgs(ids).get_compile_time_args()],
                    rd,
                    moe=full is not None,
                    group_rows=m,
                ),
                kernel(
                    "exchange.cpp",
                    cores,
                    ttnn.WriterConfigDescriptor(),
                    [*ct, *ttnn.TensorAccessorArgs(latent).get_compile_time_args()],
                    wr,
                    moe=full is not None,
                    group_rows=m,
                ),
                kernel("experts.cpp", cores, compute(), ct, cm if full else [], moe=full is not None, group_rows=m),
            ]
        )
    sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, grid, 0) for i in [1, 2, 3, 5]]
    return kernels, cbs, sems, [ids, latent, *layer.up, *layer.down, out]


def bind_experts(layer, rows, ids, latent, group_rows=None):
    out = ttnn.empty(
        [10 * rows, 1024],
        device=layer.mesh,
        dtype=BF16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    kernels, cbs, sems, tensors = expert_parts(layer, rows, ids, latent, out, group_rows=group_rows)
    pd = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
    return lambda: ttnn.generic_op(tensors, pd), out
