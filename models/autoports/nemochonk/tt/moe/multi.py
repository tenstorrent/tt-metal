# SPDX-License-Identifier: Apache-2.0
"""Batch-parallel shortcut readers and shared/expert workers in one TP4 program."""

import ttnn

from ..dense import BF16, coords, ring, stream
from ..terminal.head import compute
from . import EXPERT, GATE, HERE, LATENT, SHARED, layout, ranges
from .reader_rows import reserve


def placement(b, routers, mode=0):
    mesh = b.mesh_device
    size = mesh.compute_with_storage_grid_size()
    free = {(x, y) for y in range(size.y) for x in range(size.x)} - set(b.exclude)
    banks = stream.bank_workers(mesh)
    groups = [[] for _ in range(4)]
    if mode:
        for i, lanes in enumerate(reserve(free, banks, 7, mode)):
            for j, xy in enumerate(lanes):
                role = LATENT if j in (1, 3, 5) else GATE if j < 4 else EXPERT
                groups[role].append((ttnn.CoreCoord(*xy), i, j // 2))
    for role in (SHARED,) if mode else (LATENT, GATE, EXPERT, SHARED):
        for i, bank in enumerate(banks):
            for j in range([4, 2, 3, 2][role]):
                xy = min(free, key=lambda p: (2 * abs(p[1] - bank.y) + abs(p[0] - bank.x), p))
                free.remove(xy)
                groups[role].append((ttnn.CoreCoord(*xy), i, j + (2 if role == EXPERT else 0)))
    assert len(free) >= routers
    return groups, [ttnn.CoreCoord(*xy) for xy in sorted(free)[:routers]]


class Group:
    shortcut = None
    _cb = stream._BankStreamOp._cb

    def __init__(self, mesh, role, workers):
        self.role = role
        self.workers = workers
        self.cores = ranges([w[0] for w in workers])
        self.peers = coords(mesh, [w[0] for w in workers])

    def fragment(
        self, layer, b, rows, routers, storage, depth, pipeline, reuse, striped, positions, ahead=None, staged=None
    ):
        role = self.role
        tile_out = layer.tail_tiles and role == SHARED and rows >= 8
        split = layer.split_expansion if rows == 16 else 0
        if split:
            assert layer.tail_tiles and split in (10, 12, 14, 16)
            assert layer.early_tp & 1 and not layer.half_row
        striped = striped and role in (GATE, LATENT)
        n = len(routers)
        shortcut, scores, selected, latent, acts = storage
        up = role in (GATE, EXPERT)
        pair = role == LATENT and bool(layer.routed_precision & 1)
        wide = bool(layer.routed_precision & 2)
        wide_shared = role == SHARED and layer.wide_shared
        rt, wt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        row_xy = b.rows[:rows]
        parallel = self.shortcut is not None
        bisect = rows == 16 and role == EXPERT and layer.batch_bisect
        if bisect:
            assert parallel and n == 1
        masked = parallel and positions is not None
        inactive = layer.skip_inactive and positions is not None and role != SHARED
        idle = layer.batch_idle if rows == 16 and role != SHARED else 0
        if idle:
            assert idle in (1, 2) and inactive and layer.early_tp and not layer.first_stripe
            assert layer.dual and layer.evict and layer.credits == (3, 3)
            assert not (layer.tagged_reads or layer.plane_reads or layer.share_scale)
        if inactive:
            assert pipeline and reuse and not layer.half_row and rows in (8, 16)
        if parallel:
            assert role == EXPERT and n == 1 and layer.correction and layer.precise
            assert self.shortcut.dtype == ttnn.float32
            assert len(layer.router.scalars) == 3
            from ..gdp.prefill_op import compute_config

            config = compute_config([35, 39, 40, 43, 45])
            scalars = ttnn.RuntimeArgs()
            ct = (
                ttnn.TensorAccessorArgs(layer.router.gamma).get_compile_time_args()
                + ttnn.TensorAccessorArgs(layer.router.bias).get_compile_time_args()
            )
            route_args = [
                self.shortcut.buffer_address(),
                layer.router.gamma.buffer_address(),
                layer.router.bias.buffer_address(),
            ]
            if masked:
                ct += ttnn.TensorAccessorArgs(positions).get_compile_time_args()
                route_args.append(positions.buffer_address())
        else:
            config, scalars, ct, route_args = compute(), [], [], []
        peers = self.peers if role == SHARED else routers
        shared_bus = layer.batch_transfer >> 2 if role == SHARED and rows == 16 else 0
        native = role == SHARED and getattr(layer, "batch_native_w1", False)
        extra = layer.up if up else layer.down if role == LATENT else []
        if native:
            assert layer.bfp8_w1 and layer.short_w1 is not None
            extra = [layer.short_w1]
        history = getattr(layer, "route_observer", ()) if role == EXPERT else ()
        if history:
            from ..route_observer import PAGES

            assert len(extra) == 8
        for k, (core, bank, r) in enumerate(self.workers):
            if parallel:
                scalars[core.x][core.y] = [*layer.router.scalars, 2 * bank + r - 2]
            stride = 264 if role == SHARED else 96
            main = layer.dense[role].buffer_address() if role != EXPERT else 0
            rt[core.x][core.y] = [
                bank,
                r,
                r * stride,
                main,
                selected.buffer_address(),
                *row_xy,
                *[t.buffer_address() for t in extra],
                *history,
                *(staged.produce(self.peers[k], bank) if staged is not None else []),
            ]
            wt[core.x][core.y] = [
                bank * (3 if role == LATENT else 4) + r,
                (b.x if role == SHARED else shortcut).buffer_address()
                + (6144 if (role == GATE or pair) and layer.gate_fraction else 0),
                b.partial.buffer_address(),
                scores.buffer_address(),
                selected.buffer_address(),
                (b.normed if role == SHARED else latent).buffer_address(),
                acts.buffer_address(),
                b.routed.buffer_address(),
                *row_xy,
                *peers,
                *(self.peers if striped else []),
                *route_args,
                *([main] if shared_bus else []),
            ]

        if role not in (GATE, LATENT):
            ahead = None
        if ahead is not None:
            assert striped and layer.dual and reuse
        capture = getattr(layer, "gate_capture", None) if role == GATE else None
        if capture is not None:
            assert striped
        route_input = layer.route_input if rows == 16 and role in (GATE, LATENT) else 0
        if route_input:
            assert striped and layer.dual and layer.correction and not layer.half_row
            assert route_input in (1, 2, 3, 5, 6, 7)
            route_input = 0 if role == LATENT and route_input & 4 else route_input & 3
        correction = layer.correction and role == GATE
        columns = 192 if correction or pair else 96

        credits = layer.credits[0 if up else 1] if rows == 16 else 3
        cache_level = layer.cache_level
        if cache_level is None:
            cache_level = 4 if striped and reuse else 2
        alias = rows == 16 and cache_level >= 3 and role in (GATE, LATENT)
        if alias:
            assert striped and reuse
        dual = layer.dual and role != SHARED
        mask = layer.stripe_unpack if layer.batch_unpack is None else layer.batch_unpack
        stripe_unpack = role != SHARED and mask & (1 if up else 2)
        if stripe_unpack:
            assert layer.input_groups and reuse and layer.expert_phases == 2
            assert not dual or layer.fast_dual
        publish = layer.publish_activation if up else 0
        if publish:
            assert publish in range(1, 8) and stripe_unpack and layer.row_activation
            assert not (layer.steady_up or layer.first_stripe or layer.half_row)
            assert dual and layer.fast_dual and pipeline and rows in (8, 16)
        if layer.steady_up:
            assert layer.row_activation and (not dual or layer.fast_dual)
            assert layer.steady_up in (1, 2)
        if dual:
            assert reuse and not layer.half_row and layer.bank_mode in (None, 0, 1)
        if layer.share_scale:
            assert rows == 16 and layer.dual and reuse and not layer.plane_reads
            assert layer.share_scale in (1, 2) and credits >= 3
        if reuse and role != SHARED:
            assert 2 <= credits <= 12
            depth = 17 if up else 13
            if rows == 16 and cache_level:
                # The gate also owns two 96-tile activation streams. Only
                # the dedicated W1 columns have room for 22 entries.
                depth = (22 if role == EXPERT and cache_level >= 2 else 18) if up else 16
                if alias:
                    depth = (22 if up else 18) if cache_level == 3 else (24 if up else 19)
                if cache_level >= 5:
                    assert dual and striped == (role != EXPERT)
                    # Split stripes occupy 896 B per tile. Keep the extra
                    # slots inside the BFP8 layout's static high water.
                    if up:
                        depth = 28 if cache_level == 6 and role == GATE else 26
                    else:
                        depth = 22 if cache_level == 6 else 21

        def kernel(name, config, values, cores=None):
            return ttnn.KernelDescriptor(
                kernel_source=str(HERE / ("multi_" + name + ".cpp")),
                core_ranges=self.cores if cores is None else cores,
                compile_time_args=[role, rows, n] + (ct if name == "traffic" else []),
                defines=([("NEMO_ROUTE_AUDIT", str(PAGES))] if name == "weight" and history else [])
                + (
                    [
                        ("NEMO_BATCH_NEXT_W1", str(staged.depth)),
                        ("NEMO_NEXT_W1_AT", str(5 + rows + len(extra) + len(history))),
                    ]
                    if staged is not None and name == "weight"
                    else []
                )
                + (
                    [("NEMO_REUSE", str(reuse)), ("NEMO_CACHE_DEPTH", str(depth)), ("NEMO_CREDITS", str(credits))]
                    if reuse and role != SHARED
                    else []
                )
                + (
                    [("NEMO_TAGGED_EXPERT", "1")]
                    if name == "weight" and reuse and role != SHARED and layer.tagged_reads & (1 if up else 2)
                    else []
                )
                + (
                    [("NEMO_BANK_MODE", str(layer.bank_mode if layer.bank_mode is not None else int(rows == 16)))]
                    if name == "weight" and reuse and role != SHARED
                    else []
                )
                + (
                    [("NEMO_FARTHEST", "1")]
                    if name == "weight" and reuse and role != SHARED and layer.evict and rows == 16
                    else []
                )
                + ([("NEMO_INPUT_GROUPS", "1")] if name == "compute" and layer.input_groups else [])
                + ([("NEMO_STEADY_UP", str(layer.steady_up))] if up and layer.steady_up and name == "compute" else [])
                + ([("NEMO_PUBLISH", str(publish))] if publish and name in ("compute", "traffic") else [])
                + ([("NEMO_FFN_TP", "1")] if role == SHARED and layer.shared_tp and name == "compute" else [])
                + ([("NEMO_SHARED_W1_BFP", "1")] if native else [])
                + ([("NEMO_SHARED_BUS", str(shared_bus))] if shared_bus and name != "compute" else [])
                + ([("NEMO_WIDE_SHARED", "1")] if wide_shared and name in ("traffic", "compute") else [])
                + ([("NEMO_SPLIT_EXPERT", "1")] if dual else [])
                + (
                    [("NEMO_SHARE_SCALE", str(layer.share_scale))]
                    if dual and name == "weight" and layer.share_scale
                    else []
                )
                + (
                    [("NEMO_PLANE_READS", str(layer.plane_reads))]
                    if dual and name == "weight" and layer.plane_reads
                    else []
                )
                + (
                    [("NEMO_EXPERT_PHASES", str(layer.expert_phases))]
                    if role != SHARED and name == "compute" and layer.expert_phases != 4
                    else []
                )
                + ([("NEMO_STRIPE_UNPACK", "1")] if stripe_unpack and name == "compute" else [])
                + ([("NEMO_FAST_DUAL", "1")] if dual and layer.fast_dual else [])
                + ([("NEMO_MOE_ALIAS_INPUT", "1")] if alias and not dual else [])
                + ([("NEMO_MOE_STRIPE", "1")] if striped else [])
                + ([("NEMO_ROUTE_INPUT", str(route_input))] if route_input and name != "weight" else [])
                + (
                    [("NEMO_EARLY_TP", str(layer.early_tp))]
                    if name == "traffic" and role == LATENT and rows == 16 and layer.early_tp
                    else []
                )
                + ([("NEMO_BATCH_AHEAD", str(ahead.pages))] if ahead is not None else [])
                + (
                    [("NEMO_ROW_ACTIVATION", "1")]
                    if name == "compute" and layer.row_activation and role != LATENT
                    else []
                )
                + ([("NEMO_MOE_TILED_OUT", "1")] if tile_out else [])
                + (
                    [("NEMO_SPLIT_EXPANSION", str(split))]
                    if split and (tile_out and name != "weight" or role == LATENT and name == "traffic")
                    else []
                )
                + (
                    [("NEMO_ROUTED_PRECISION", str(layer.routed_precision))]
                    if layer.routed_precision and role != SHARED and name != "weight"
                    else []
                )
                + ([("NEMO_GATE_CORRECTION", "1")] if correction or parallel else [])
                + ([("NEMO_GATE_FRACTION", str(layer.gate_fraction))] if parallel and layer.gate_fraction else [])
                + (
                    [("NEMO_GATE_CAPTURE", str(capture.buffer_address()))]
                    if capture is not None and name in ("traffic", "compute")
                    else []
                )
                + (
                    [("NEMO_GATE_ACCUMULATORS", str(layer.gate_accumulators))]
                    if name == "compute" and role == GATE and layer.gate_accumulators != 1
                    else []
                )
                + ([("NEMO_SKIP_INACTIVE", "1")] if inactive else [])
                + (
                    [("NEMO_BATCH_IDLE", str(idle))]
                    if idle == 2 or (idle == 1 and name == "traffic" and role == LATENT)
                    else []
                )
                + ([("NEMO_BISECT", "1")] if bisect and name in ("traffic", "weight") else [])
                + (
                    [("NEMO_PADDED_ROUTE", "1")]
                    if masked and (name == "traffic" or (bisect and name == "weight"))
                    else []
                )
                + ([("NEMO_PARALLEL_SHORTCUT", "1"), ("NEMO_FP32_IN", "1"), ("EXACT_MIX", "1")] if parallel else []),
                runtime_args=values,
                config=config,
            )

        # The activation mailbox belongs to BRISC. Swap only the
        # networks, keeping both requests and their barriers together.
        move = {LATENT: 1, EXPERT: 2, GATE: 4, SHARED: 8}[role]
        swap = bool(rows == 16 and layer.batch_networks & move)
        lanes = layer.batch_lanes if rows == 16 and role != SHARED else 0
        runs = [(swap, self.cores, rt, wt)]
        if lanes:
            assert 1 <= lanes <= 8 and layer.batch_networks == 14 and layer.dual
            # r is the original bank-local stripe. Keep the full peer lists
            # and record offsets, including the two noncontiguous W1 groups.
            # Each bank exchanges 24 W1 tiles for 32 W2. Reversing the odd
            # banks also balances aggregate high and low traffic per NoC.
            selected = (lanes - 1) % 4
            if role == LATENT:
                selected = min(selected, 2)
            runs = []
            for network in (False, True):
                workers = [
                    c
                    for c, bank, r in self.workers
                    if (swap ^ (r == selected) ^ (lanes > 4 and bool(bank % 2))) == network
                ]
                if workers:
                    rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                    for c in workers:
                        rd[c.x][c.y] = rt[c.x][c.y]
                        wr[c.x][c.y] = wt[c.x][c.y]
                    runs.append((network, ranges(workers), rd, wr))
        kernels = []
        for network, cores, rd, wr in runs:
            if network:
                assert layer.dual and striped == (role in (GATE, LATENT))
                reader = ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
                )
                writer = ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                )
            else:
                reader = ttnn.ReaderConfigDescriptor()
                writer = ttnn.WriterConfigDescriptor()
            kernels.extend([kernel("weight", reader, rd, cores), kernel("traffic", writer, wr, cores)])
        kernels.append(kernel("compute", config, scalars))
        cb = self._cb

        def vec(index, count):
            return cb(index, BF16, 64, count, tiny=True)

        cbs = [ahead.consumer(self)] if ahead is not None else []
        if striped:
            m = min(rows, 8)
            groups = rows // m
            f32 = role == GATE or wide
            if capture is not None:
                cbs.append(cb(30, ttnn.float32, 128 * m, groups, tiny=True, rows=m))
            activation = cb(0, BF16, 64 * m, columns * groups, tiny=True, rows=m)
            if not alias:
                cbs.append(activation)
            cbs.extend(
                [
                    cb(16, ttnn.float32 if f32 else BF16, (128 if f32 else 64) * m, groups, tiny=True, rows=m),
                    cb(10, BF16, 2048, 6 if correction else 4 if pair else 3 if role == GATE else 2),
                ]
            )
        elif role != EXPERT:
            cbs.extend(
                [
                    vec(0, rows * columns),
                    (
                        cb(16, ttnn.float32, 128, rows, tiny=True)
                        if role == GATE or (role == LATENT and wide) or wide_shared
                        else vec(16, rows)
                    ),
                ]
            )
        if role == SHARED:
            # The three W2 stripes retire in order. With space for all
            # three, the reader can also fill the expansion CB before
            # the expert paths begin their selected reads.
            down_depth = layer.shared_depth if rows == 16 else 1
            assert 1 <= down_depth <= 3
            cbs.extend(
                [
                    cb(1, layout.BFP, 1088, 96) if native else cb(1, BF16, 2048, 96),
                    cb(2, ttnn.float32, 128, rows * 32, tiny=True) if wide_shared else vec(2, rows * 32),
                    cb(3, BF16, 2048, 32 * down_depth),
                    cb(4, BF16, 512, rows // 8 * 24, tiny=True, rows=8) if tile_out else vec(4, rows * 24),
                    cb(5, BF16, 2048, 72 if tile_out else 24),
                    vec(17, rows),
                    cb(18, BF16, 512, rows // 8 * 3, tiny=True, rows=8) if tile_out else vec(18, rows),
                ]
            )
        else:
            if reuse:
                cbs.extend([cb(8, ttnn.uint32, 32, credits), cb(9, ttnn.uint32, 32, 84)])
            columns_size = depth * (24 if up else 32)
            if dual:
                from ...encoding.descriptor import bridge

                # The helper cores run their projection before the router
                # releases the first cache load. High and low queues alias
                # the weights and activations independently.
                high = 576 * ((columns_size + 31) // 32 * 32)
                low = 320 * columns_size
                initial = []
                if role != EXPERT:
                    assert high >= 96 * 2048 and high % 2048 == 0
                    initial.append(ttnn.CBFormatDescriptor(buffer_index=1, data_format=BF16, page_size=2048))
                if alias:
                    # B16 gate activations may be larger than the low stream.
                    low = (max(low, activation.total_size) + 2559) // 2560 * 2560
                    assert low % 320 == 0 and low % (64 * m) == 0
                cbs.extend(
                    [
                        ttnn.CBDescriptor(
                            total_size=high,
                            core_ranges=self.cores,
                            format_descriptors=[
                                ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.bfloat4_b, page_size=576),
                                *initial,
                            ],
                        ),
                        ttnn.CBDescriptor(
                            total_size=low,
                            core_ranges=self.cores,
                            format_descriptors=[bridge().bfp2(14), *(activation.format_descriptors if alias else [])],
                        ),
                    ]
                )
            elif reuse and role in (GATE, LATENT):
                # Semaphore 3 from every router implies both projections have
                # consumed their initial weight tiles. CB3 then reuses CB1's
                # space for a direct-indexed, credit-managed expert cache.
                # 32 BFP8_B tiles and 17 BF16 tiles occupy identical space.
                size = (columns_size + 31) // 32 * 32 * 1088
                assert size >= 96 * 2048
                if alias:
                    # Projection stripes use disjoint ranges in this allocation.
                    # All consumers finish before any selected weight is read.
                    assert size >= 96 * 2048 + activation.total_size
                    assert size % (64 * m) == 0
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=size,
                        core_ranges=self.cores,
                        format_descriptors=[
                            ttnn.CBFormatDescriptor(buffer_index=1, data_format=BF16, page_size=2048),
                            ttnn.CBFormatDescriptor(buffer_index=3, data_format=layout.BFP, page_size=1088),
                            *(activation.format_descriptors if alias else []),
                        ],
                    )
                )
            else:
                if role != EXPERT:
                    cbs.append(cb(1, BF16, 2048, 96))
                cbs.append(cb(3, layout.BFP, 1088, columns_size))
            cbs.extend(
                [
                    (
                        cb(2, ttnn.float32, 128, rows * 24, tiny=True)
                        if up and wide
                        else vec(2, rows * 24 if up else (640 if pipeline else 320))
                    ),
                    vec(17, (8 if pipeline else 1) if up else rows),
                    cb(6, BF16, 2048, 1),
                ]
            )
            if bisect:
                # The mover gathers exactly 16 raw 64 B weight blocks in CB7.
                # Spend some of its spare KiB on one local request and reply.
                cbs.extend([cb(7, ttnn.uint32, 1024, 1), cb(15, ttnn.uint32, 64, 1), cb(16, ttnn.uint32, 128, 1)])
            elif up:
                cbs.append(cb(7, BF16, 2048, 1))
        return cbs, kernels


class Routes:
    _cb = ring.DecodeBoundary._cb

    def __init__(self, b, cores):
        self.workers = cores
        self.cores = ranges(cores)
        self.peers = coords(b.mesh_device, cores)

    def fragment(self, layer, b, batch, old, storage, workers, parallel=None):
        r = layer.router
        n = len(self.workers)
        rows = batch // n if parallel is None else 1

        def cb(index, size, dtype=BF16):
            if parallel is not None:
                return ring.DecodeBoundary._cb(parallel, index + 32, size, dtype)
            return self._cb(index, size, dtype)

        cbs = [
            cb(3, rows * (36864 if old.dtype == ttnn.float32 else 18432), old.dtype),
            cb(5, 6144),
            cb(6, 2048),
            cb(7, 12288, ttnn.float32) if layer.precise else cb(7, 6144),
            cb(8, 4096, ttnn.float32),
            cb(9, 4096, ttnn.float32),
            cb(10, 18432 if layer.gate_fraction else 12288 if layer.correction else 6144),
            cb(11, 12288, ttnn.float32),
            cb(14, 6144),
        ]
        if layer.correction:
            assert layer.precise
            if not layer.gate_fraction:
                cbs.extend([cb(12, 6144), cb(13, 12288, ttnn.float32)])
        rd, cm = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.workers):
            rd[c.x][c.y] = [
                i,
                old.buffer_address(),
                *[s.buffer_address() for s in storage[:3]],
                r.gamma.buffer_address(),
                r.bias.buffer_address(),
                *b.rows[:batch],
                *workers,
            ]
            cm[c.x][c.y] = r.scalars
        wide = [("NEMO_FP32_IN", "1")] if old.dtype == ttnn.float32 else []
        if layer.correction:
            wide.append(("NEMO_GATE_CORRECTION", "1"))
            if layer.gate_fraction:
                wide.append(("NEMO_GATE_FRACTION", str(layer.gate_fraction)))
        read = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "multi_route.cpp"),
            defines=wide,
            core_ranges=self.cores,
            compile_time_args=[batch, n]
            + ttnn.TensorAccessorArgs(r.gamma).get_compile_time_args()
            + ttnn.TensorAccessorArgs(r.bias).get_compile_time_args(),
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        )
        if parallel is not None:
            read.defines = [*read.defines, ("NEMO_PARALLEL_SHORTCUT", "1")]
            return cbs, [read]
        mix = ttnn.KernelDescriptor(
            kernel_source=str(HERE.parent / "terminal/readout.cpp"),
            core_ranges=self.cores,
            compile_time_args=[rows],
            defines=wide + ([("EXACT_MIX", "1")] if layer.precise else []),
            runtime_args=cm,
            config=layer.wide.compute(old, precise=layer.precise, correction=layer.correction),
        )
        return cbs, [read, mix]


def bind_moe(
    layer,
    b,
    site,
    old,
    res,
    out,
    batch,
    *,
    depth=4,
    pipeline=False,
    profile=False,
    reuse=0,
    striped=False,
    positions=None,
    ahead=None,
    staged=None,
):
    parallel = layer.parallel_shortcut and batch >= 8
    lead = layer.batch_lead if batch == 16 else 0
    if lead:
        assert lead in (1, 2) and layer.batch_startup == 3
        assert layer.cache_level == 6 and layer.batch_networks == 14 and layer.shared_depth == 3
        assert not layer.routed_precision and layer.batch_idle in (0, 1)
        assert not layer.first_stripe and staged is None
    transfer = layer.batch_transfer if batch == 16 else 0
    if transfer:
        assert 0 < transfer < 16 and transfer & 3 != 3
        assert parallel and layer.dual and striped and reuse and pipeline
        assert layer.batch_networks == 14 and layer.shared_depth == 3
        # The BRISC must fill all three expansion stripes before their consumer can run.
        assert not (transfer & 8) or layer.tail_tiles
        assert not (layer.half_row or layer.first_stripe or layer.publish_activation)
    if positions is not None:
        assert parallel and reuse and tuple(positions.shape) == (1, 32)
    mode = layer.reader_mode if layer.reader_mode is not None else (5 if batch == 16 else 0)
    stage = ahead if getattr(ahead, "mode", 0) else None
    if stage is not None:
        assert batch == 16 and parallel and old is stage.old and layer is stage.layer
    assignments, routers = placement(b, 1 if parallel else min(batch, 4), mode)
    groups = [Group(layer.mesh, i, cores) for i, cores in enumerate(assignments)]
    shared, gate, down, up = groups
    if staged is not None:
        assert batch == 16 and layer.dual and parallel and reuse and striped and pipeline
        assert staged.buf is b.projection and (ahead is None or stage is not None)
        staged.connect(shared, gate, down, up)
    router = Routes(b, routers)
    if parallel:
        up.shortcut = old
    producers = shared.cores.merge(down.cores)
    involved = producers.merge(gate.cores).merge(up.cores).merge(router.cores).merge(b.cores)
    # The diagnostic trace occupies 9 groups of 32 worker records
    # after the route row. Each record is 64 bytes.
    selection_pages = 10 if profile == "workers" else 1
    storage = [
        b.scratch(k, p)
        for k, p in zip(
            ("shortcut", "scores", "selection", "latent", "acts"),
            (9 if layer.gate_fraction else 6 if layer.correction else 3, 1, selection_pages, layer.latent_pages, 10),
        )
    ]

    def build():
        cbs, kernels = b.program(
            layer.wide,
            site,
            shared.peers,
            res,
            out,
            batch,
            gamma=layer.gamma,
            routed_tp=bool(layer.routed_precision & 4),
            ffn_tp=layer.shared_tp,
            split_expansion=batch == 16 and bool(layer.split_expansion),
        )

        def add(part):
            cbs.extend(part[0])
            kernels.extend(part[1])

        add(
            router.fragment(layer, b, batch, old, storage, down.peers + gate.peers + up.peers, up if parallel else None)
        )
        for group in groups:
            add(
                group.fragment(
                    layer,
                    b,
                    batch,
                    router.peers,
                    storage,
                    depth,
                    pipeline,
                    reuse,
                    striped,
                    positions,
                    None if stage else ahead,
                    staged,
                )
            )
        if stage is not None:
            for group in (gate, down):
                assert group.peers == stage.peers[group.role]
            assert stage.out is (storage[0] if stage.mode == 1 else stage.buf)
            for desc in kernels:
                if desc.kernel_source in (str(HERE / "multi_traffic.cpp"), str(HERE / "multi_compute.cpp")):
                    desc.defines = [
                        *desc.defines,
                        ("NEMO_ROUTE_STAGE", str(stage.mode)),
                        ("NEMO_STAGE_ADDR", str(stage.buf.buffer_address())),
                    ]
        if transfer & 3:
            # Use the coordinator's existing 32-group counter protocol only
            # for two releases. Either layout uses the same row scratch.
            for desc in kernels:
                traffic = desc.kernel_source == str(HERE / "multi_traffic.cpp") and desc.compile_time_args[0] != SHARED
                if traffic:
                    desc.defines = [*desc.defines, ("NEMO_DISTRIBUTE_ACTS", "1")]
                if transfer & 2 and (traffic or desc.kernel_source == str(HERE / "multi_route.cpp")):
                    desc.defines = [*desc.defines, ("NEMO_HALF_ROW", "1")]
        if lead:
            for desc in kernels:
                if (
                    desc.kernel_source == str(HERE / "multi_route.cpp")
                    or (desc.kernel_source == str(HERE / "multi_weight.cpp") and desc.compile_time_args[0] != SHARED)
                    or (
                        desc.kernel_source == str(HERE / "multi_traffic.cpp")
                        and desc.compile_time_args[0] in (GATE, EXPERT)
                    )
                ):
                    desc.defines = [*desc.defines, ("NEMO_BATCH_LEAD", str(lead))]
        if batch == 16 and layer.batch_startup:
            assert layer.batch_startup in (1, 2, 3)
            assert parallel and layer.dual and striped and reuse and pipeline and not layer.half_row
            if layer.batch_startup & 2:
                assert layer.evict and layer.credits == (3, 3) and layer.bank_mode in (None, 1)
                assert not (layer.tagged_reads or layer.plane_reads or layer.share_scale)
            for desc in kernels:
                if layer.batch_startup & 1 and (
                    desc.kernel_source == str(HERE / "multi_route.cpp")
                    or (desc.kernel_source == str(HERE / "multi_traffic.cpp") and desc.compile_time_args[0] == LATENT)
                ):
                    desc.defines = [*desc.defines, ("NEMO_SELECT_EARLY", "1")]
                if (
                    layer.batch_startup & 2
                    and desc.kernel_source == str(HERE / "multi_weight.cpp")
                    and desc.compile_time_args[0] != SHARED
                ):
                    desc.defines = [*desc.defines, ("NEMO_PRIME_CACHE", "1")]
        if layer.batch_routing:
            for desc in kernels:
                if desc.kernel_source in (str(HERE / "multi_route.cpp"), str(HERE / "multi_traffic.cpp")) or (
                    batch == 16
                    and layer.batch_bisect
                    and desc.kernel_source == str(HERE / "multi_weight.cpp")
                    and desc.compile_time_args[0] == EXPERT
                ):
                    desc.defines = [*desc.defines, ("NEMO_MOE_SCHEDULE", str(layer.batch_routing << 21))]
        if profile or pipeline:
            defines = [("NEMO_MOE_PIPELINE", str(int(pipeline)))]
            if pipeline and parallel and layer.half_row:
                defines.append(("NEMO_HALF_ROW", "1"))
            if layer.first_stripe:
                assert pipeline and parallel and not layer.half_row and 1 <= layer.first_stripe <= 9
                defines.append(("NEMO_FIRST_STRIPE", str(layer.first_stripe)))
            if profile:
                defines.append(("NEMO_MOE_PROFILE", str(storage[2].buffer_address())))
                if profile == "workers":
                    assert selection_pages * 2048 >= 128 + 9 * 32 * 64
                    defines.append(("NEMO_WORKER_TIMES", "1"))
                # Keep each timeline on exactly the worker ranges of
                # its producer. A union rectangle can reuse an address
                # occupied by a smaller per-role diagnostic allocation.
                for group in [*groups, router]:
                    for index in (28, 29):
                        cbs.append(
                            ttnn.CBDescriptor(
                                total_size=64,
                                core_ranges=group.cores,
                                format_descriptors=[
                                    ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.uint32, page_size=64)
                                ],
                            )
                        )
            for kernel in kernels:
                if kernel.kernel_source in {
                    str(HERE / name) for name in ("multi_route.cpp", "multi_weight.cpp", "multi_traffic.cpp")
                }:
                    kernel.defines = [*kernel.defines, *defines]
        sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, involved, 0) for i in range(1, 8)]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)

    plan = b.sending_program(build, site, producers, batch, moe=True, early_tp=layer.early_tp if batch == 16 else 0)
    tensors = [
        old,
        res,
        layer.wide.gamma,
        layer.router.gamma,
        layer.router.bias,
        layer.gamma,
        *layer.dense,
        *([layer.short_w1] if getattr(layer, "batch_native_w1", False) else []),
        *layer.up,
        *layer.down,
        *storage,
        *b.tensors(site, moe=True),
        *([positions] if positions is not None else []),
        *([ahead.buf] if ahead is not None else []),
        *([staged.buf] if staged is not None and ahead is None else []),
        *(staged.tensors if staged is not None else []),
        *([layer.gate_capture] if getattr(layer, "gate_capture", None) is not None else []),
        out,
    ]
    return lambda: ttnn.generic_op(tensors, plan), dict(
        shortcut=storage[0],
        scores=storage[1],
        gate_capture=getattr(layer, "gate_capture", None),
        selected=storage[2],
        latent=storage[3],
        normalized=b.normed,
        routed_output=b.routed,
        ffn_input=b.x,
        ffn_output=b.update,
        output=out,
        **({"tp_recv": b.sites[site][0]} if layer.routed_precision & 4 else {}),
    )
