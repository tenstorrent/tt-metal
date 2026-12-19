# SPDX-License-Identifier: Apache-2.0
"""TT projection pairs using the same bank-sharded weights for generation and prompt chunks."""

import math

import ttnn

from ...reference.value_columns import shadow_panel
from ..attention import Attention
from ..dense import BF16, coords, stream
from ..dsa.prefill.paired_up import PairedUp
from ..dsa.prefill.stage import DSA
from ..dsa.prefill.strips import Strips
from . import history as projection_history
from . import prefill_op
from .op import HERE, wide_gate
from .prefill_op import cb, core_set

WINDOW = 512


def row_offset_bytes(offset):
    """Offset [T,3072] BF16 after whole rounds of eight interleaved DRAM banks."""
    assert offset >= 0 and offset % 8 == 0
    return offset // 8 * 6144


def windows(rows, bind):
    """Reuse bounded L1 and local DRAM scratch in successive programs on CQ0."""
    assert rows > 0
    ops = [bind(start, min(WINDOW, rows - start)) for start in range(0, rows, WINDOW)]
    if len(ops) == 1:
        return ops[0]

    def run():
        for op in ops:
            op()

    return run


def allocate(mesh, rows, width, *, dtype=BF16):
    return ttnn.empty(
        [rows, width],
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class Sync:
    """Disjoint phase dependencies within one program."""

    def __init__(self, mesh, counters=0, streaming=False):
        self.streaming = streaming
        self.counters = counters
        self.mesh = mesh
        self.needs = {}
        self.signals = {}
        self.cores = {}
        self.peers = {}
        self.weight_cache = []
        self.direct_groups = 0
        self.w1_packets = False
        self.edge_packets = False
        self.head_ready = False
        self.wave_heads = False
        self.x_stripes = 0
        self.short_w2 = False

    def link(self, source, producers, target, consumers, slot, panels=False):
        assert target not in self.needs and source not in self.signals
        self.needs[target] = [slot, len(producers)]
        self.signals[source] = [slot, len(consumers), *coords(self.mesh, consumers)]
        self.cores.setdefault(slot, {}).update({(c.x, c.y): c for c in producers + consumers})
        if panels:
            self.pipeline(source, producers, target)

    def pipeline(self, source, producers, target):
        if self.counters:
            # Byte counters use the actual number of producers. A zero
            # peer count selects this mode for each sender.
            assert 1 < len(producers) < 256
            if self.counters == 2:
                slot = self.needs[target][0]
                self.cores[slot + 6] = self.cores[slot]
            self.peers[source] = producers[0], []
        else:
            self.needs[target][1] = 1
            self.peers[source] = producers[0], coords(self.mesh, producers)
            slot = 7 if self.streaming and source == "down" else 6
            self.cores.setdefault(slot, {}).update({(c.x, c.y): c for c in producers})

    def __call__(self, core, tag):
        deps = self.needs.get(tag, [0, 0]) + self.signals.get(tag, [0, 0])
        if tag in self.peers:
            leader, xy = self.peers[tag]
            deps.extend([int(core.x == leader.x and core.y == leader.y), len(xy), *xy])
        return deps

    def semaphores(self):
        return [
            ttnn.SemaphoreDescriptor(id=i, core_ranges=core_set(list(c.values())), initial_value=0)
            for i, c in self.cores.items()
        ]


def assembled(parts, sync, tensors):
    kernels, cbs, sems = [], [], sync.semaphores()
    tensors = list(tensors)
    result = tensors.pop()
    for k, c, s, t in parts:
        kernels.extend(k)
        cbs.extend(c)
        sems.extend(s)
        tensors.extend(t)
    tensors.append(result)
    program = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
    return lambda: ttnn.generic_op(tensors, program)


def cache_routes(peers, mode):
    """Pair even producers with odd consumers and vice versa on the QB2 torus."""
    from scipy.optimize import linear_sum_assignment

    n = len(peers)
    assert mode in (1, 2, 3) and n % 2 == 0

    def distance(i, j):
        # A data payload goes from producer i to consumer j. The
        # logical coordinates omit harvested and non-compute columns.
        src, dst = peers[i], peers[j]
        dx, dy = src.x - dst.x, src.y - dst.y
        if mode == 3:
            return abs(dx) + abs(dy)
        sign = 1 if mode == 1 else -1
        return (sign * dx) % 17 + (sign * dy) % 12

    incoming = [None] * n
    outgoing = [None] * n
    for parity in (0, 1):
        src = range(parity, n, 2)
        dst = range(1 - parity, n, 2)
        cost = [[distance(i, j) ** 2 for j in dst] for i in src]
        r, c = linear_sum_assignment(cost)
        for i, j in zip(r, c):
            outgoing[src[i]] = dst[j]
            incoming[dst[j]] = src[i]
    return incoming, outgoing


class ProjectionPair:
    """Bind one GDP or DSA projection pair to buffers holding contiguous prompt rows."""

    dsa_mode = 3
    short_w1_depth = 0
    short_pipeline = "control"
    short_pipelines = ("control", "split", "pair", "prep", "compact", "fold", "lag")
    # Codes 32..34 keep all 32 low-precision slices through both
    # panels and prefetch 0..2 next-panel activation slices.
    short_w1_choices = (0, 4, 8, 12, 32, 33, 34)
    tp_plan = "control"
    tp_profile = False
    # Pull and publication group sizes, direct W2, heartbeat lead in sender rows.
    tp_plans = {
        "control": (None, 1, False, 0),
        "pull4": (4, 1, False, 0),
        "pull8": (8, 1, False, 0),
        "batch4": (4, 4, False, 0),
        "batch8": (8, 8, False, 0),
        "direct": (1, 1, True, 0),
        "direct4": (4, 4, True, 0),
        "direct8": (8, 8, True, 0),
        "lead4": (None, 1, False, 4),
        "lead8": (None, 1, False, 8),
        "direct8lead8": (8, 8, True, 8),
        "direct8lead16": (8, 8, True, 16),
        "direct8lead24": (8, 8, True, 24),
    }

    def __init__(self, decode, stage=None, groups=8, mode=0, profile=None):
        self.profile = profile
        self.mode = mode
        self.mesh = decode.mesh_device
        if stage is None:
            stage = DSA.from_decode(decode.stage) if isinstance(decode.stage, Attention) else decode.stage
        self.stage = stage
        self.decode = decode
        self.groups = groups
        self.dsa = hasattr(self.stage, "normalized_cols")
        self.pages = 1 if self.dsa else 6
        self.mask = None if self.dsa else prefill_op.constants(self.mesh)
        avoid = getattr(self.stage, "norm_cores", ())
        self.layout = stream._BankStreamOp(self.mesh, decode.readers, exclude=(*avoid, (0, 1), (0, 2)))
        self.workers = [a[0] for a in self.layout.assignments]
        self.up_layout = None
        if mode & (2097152 | 4194304) and not (self.dsa or (decode.bfp8 and not decode.shadow_v) or decode.head_waves):
            assert mode & 393216 == 393216 and decode.readers == 4 and decode.cols == 5
            readers = 5 if mode & 2097152 else 4
            exclude = ((0, 1), (0, 2))
            placed = None
            if mode & 4194304:
                cores = stream.row_placement(self.mesh, readers, exclude=exclude)
                placed = [(c, b, r) for b in range(8) for r, c in enumerate(cores[b])]
            self.up_layout = stream._BankStreamOp(self.mesh, readers, exclude=exclude, placed=placed)
            if placed or mode & (1 << 34):
                # Skip only W1 padding. W2 still has all 32 helpers.
                active = math.ceil(self.stage.in_width / (32 * (20 // readers)))
                if mode & (3 << 27):
                    # Retain one padding stripe if the last reader needs a peer.
                    active += active % 2
                self.up_layout._keep(lambda b, r: readers * b + r < active)

    def up_plan(self, rows):
        """W1 layout and optional weight ring depth for a wide GDP launch."""
        if rows != 128 or not self.short_w1_depth:
            return self.up_layout if rows >= 512 else None, 0
        if self.short_w1_depth not in self.short_w1_choices:
            raise ValueError(f"Unsupported short W1 depth {self.short_w1_depth}")
        # Four columns per reader, ordered K, helper W2, byte credits,
        # and a direct destination on the preparation workers.
        if (
            self.up_layout is None
            or len(self.up_layout.assignments) != 38
            or self.mode & 8184 != 8184
            or self.mode & 4
            or not self.mode & (1 << 43)
        ):
            raise ValueError("Short W1 requires 38 ordered readers, panel helpers and direct GDP input")
        return self.up_layout, self.short_w1_depth

    def fragment(
        self,
        x,
        projected,
        mixed,
        partial,
        rows,
        first,
        stop,
        sync,
        tiled=None,
        helpers=None,
        local_gate=None,
        row_offset=0,
        helper_outputs=None,
        norm_helpers=None,
        strips=None,
        up_layout=None,
        short_depth=0,
        local_w2=False,
        wide=False,
    ):
        pair = self.decode
        m = 4 if tiled is not None else 1 if rows <= 32 else 2
        k = self.stage.out_k
        down = 12 // pair.readers
        chunk = 6 if tiled is not None else math.gcd(96, k)
        tagged = bool(self.mode & 16) and not self.dsa and tiled is None
        fast_dsa = self.dsa and bool(sync.peers)
        retain_down = fast_dsa and first == 1 and self.stage.retain_down
        if fast_dsa:
            assert m == 2 and not pair.bfp8 and first + 1 == stop
            tagged = True
            chunk = 8 if first else 12
            if first and self.stage.down128 and rows % 128 == 0:
                m = 4
        tiles = 96 * pair.cols + down * k
        layout = up_layout or self.layout
        up_cols = 20 // layout.readers if up_layout else pair.cols
        grid = core_set(helper_outputs) if helper_outputs else layout.cores
        blocked = bool(self.mode & 512) and local_gate and rows > 64 and "entry" in sync.peers
        ordered = blocked and bool(self.mode & 131072)
        if ordered:
            assert self.mode & 1024
        half_flags = projection_history.flags() if not self.dsa and first == 0 else []
        if half_flags and not (ordered and stop == 1):
            raise ValueError("Binary16 GDP history requires ordered W1 with separate W2 helpers")
        wide_x = first == 0 and not self.dsa and projection_history.wide_input("prompt")
        if wide_x and not (ordered and stop == 1 and up_cols == 4):
            raise ValueError("Wide GDP input requires ordered four-column W1 with separate W2 helpers")
        shadow = ordered and pair.shadow_v and stop == 1
        dedicated = ordered and (not pair.bfp8 or shadow) and stop == 1
        # Bits 64–65 select 64-row waves on the shadow-V prompt path.
        # Values 1–3 fetch up to 0–2 slices of the next wave before writing.
        wave_w1 = (self.mode >> 64) & 3 if shadow and sync.streaming and rows == 4096 else 0
        wave_heads = bool(wave_w1 and self.mode & (1 << 71))
        wave_pull = (self.mode >> 69) & 3 if wave_w1 else 0
        x_stripes = sync.x_stripes if wave_w1 else 0
        if x_stripes:
            assert x_stripes in (2, 3) and not wave_pull and helpers and len(helpers) == 32
        if wave_w1:
            assert dedicated and up_layout is not None and up_cols == 4 and len(layout.assignments) == 38
            assert sync.direct_groups == 5 and not sync.counters and sync.weight_cache
            assert sync.head_ready == wave_heads and not self.mode & (1 << 56)
            if wave_heads:
                assert not self.mode & ((1 << 38) | (1 << 49) | (1 << 67))
            assert not sync.w1_packets and self.mode & 8192
            if sync.edge_packets:
                assert wave_w1 == 3 and not wave_pull and not wave_heads and x_stripes == 3
            assert self.profile is None or self.profile.shape[0] == prefill_op.CADENCE_ROWS
        preload_k2 = bool(wave_w1 and self.mode & (1 << 77))
        if preload_k2:
            assert wave_w1 == 3 and not wave_pull
        rolling_w1 = bool(wave_w1 and self.mode & (1 << 66))
        if rolling_w1:
            assert not wave_heads
            assert all(i == b * layout.readers + r for i, (_, b, r, _) in enumerate(layout.assignments))
        if short_depth >= 32:
            assert rows == 128 and dedicated and sync.direct_groups == 5 and sync.counters == 1
            # The first, all-BF16 layer is too large to retain.
            if shadow:
                wave_w1 = short_depth - 31
            short_depth = 8
        if wide_x:
            # Retain low weights at T4096, with one FP32 activation slice.
            # Otherwise double-buffer slices and stream both weight types.
            wave_w1 = 1 if wave_w1 else 0
        sliced = short_depth or wave_w1 or wide_x
        cached = dedicated and rows >= 512 and bool(self.mode & 262144) and not (wave_w1 or wide_x)
        assert up_layout is None or cached or sliced
        if short_depth:
            assert rows == 128 and dedicated and not cached and up_cols == 4 and sync.direct_groups
        paired = bool(cached and self.mode & 1048576)
        share = (self.mode >> 27) & 3 if sync.streaming and paired else 0
        rotate = bool(share and self.mode & 536870912 and math.ceil(rows / 128) <= len(layout.assignments))
        if rotate:
            assert share >= 2 and self.mode & 16777216
            assert all(i == b * layout.readers + r for i, (_, b, r, _) in enumerate(layout.assignments))
        ahead = bool(share and self.mode & (1 << 39))
        if ahead:
            assert share == 2 and not rotate and not sync.counters
        directed = (self.mode >> 52) & 3 if share else 0
        joint = (self.mode >> 54) & 3 if share else 0
        head_ready = sync.head_ready and stop == 1
        if head_ready:
            assert len(layout.assignments) == 38 and up_cols == 4 and rows <= 4096
        publish_x = ((self.mode >> 60) & 3) if ahead else 0
        if publish_x:
            assert publish_x in (1, 3) and directed and not joint and not head_ready and sync.direct_groups
        if directed or joint or (head_ready and not wave_heads):
            assert share == 2 and ahead and not self.mode & (1 << 42)
        if share:
            assert self.mode & 524288 and not self.mode & 33554432
            assert not pair.head_waves
            # W1 and W2 are on disjoint workers in this schedule.
            peers = {b * layout.readers + r: c for c, b, r, _ in layout.assignments}
            assert len(peers) % 2 == 0
            sync.cores.setdefault(1, {}).update({(c.x, c.y): c for c in peers.values()})
            if publish_x:
                # W2 uses this slot only on the disjoint helper and sender grids.
                assert not set(sync.cores.get(2, {})).intersection((c.x, c.y) for c in peers.values())
                sync.cores.setdefault(2, {}).update({(c.x, c.y): c for c in peers.values()})
            peer_xy = coords(self.mesh, [peers[i] for i in range(len(peers))])
            if directed:
                sources, targets = cache_routes(peers, directed)
        cache_xy = coords(self.mesh, sync.weight_cache) if (cached or wave_w1) and sync.weight_cache else []
        if cache_xy:
            assert (paired or wave_w1) and not pair.head_waves and len(cache_xy) in (32, 38, 40)
            assert layout.readers == (4 if len(cache_xy) == 32 else 5)
        block_m = 4 if cached else 2 if ordered or self.mode & 32768 else 4
        if helper_outputs:
            assert blocked and first == 1 and stop == 2 and len(helper_outputs) == 32
            # The reader and compute kernel already serve the normalization
            # and TP reduction. Use the helper's spare writer for down I/O.
            cbs = [
                cb(grid, [15], 12 if wide else 24, ttnn.float32 if wide else BF16),
                cb(grid, [17], 6, BF16),
                cb(grid, [19], 36, BF16),
            ]
        elif wave_w1:
            # Each worker reads one weight format only. The low stream fits
            # exactly in L1. The same bytes give a 17-slot BF16 ring.
            cbs = [
                ttnn.CBDescriptor(
                    total_size=384 * 1088,
                    core_ranges=grid,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat8_b, page_size=1088),
                        ttnn.CBFormatDescriptor(buffer_index=19, data_format=BF16, page_size=2048),
                    ],
                ),
                (
                    cb(grid, [2], block_m * chunk, ttnn.float32)
                    if wide_x
                    else cb(grid, [2], (4 if preload_k2 else 3) * block_m * chunk, BF16)
                ),
                cb(grid, [16], 2 * block_m * up_cols, BF16),
            ]
        elif dedicated:
            # The helper cores own all of the down-projection storage.
            depth = (short_depth or 8) if wide_x else short_depth or (3 if shadow else 4)
            cbs = [
                *(
                    [layout._cb(1, ttnn.bfloat8_b, 1088, depth * chunk), cb(grid, [19], depth * chunk, BF16)]
                    if shadow
                    else [cb(grid, [1], depth * chunk, BF16)]
                ),
                (
                    cb(grid, [2], 2 * block_m * chunk, ttnn.float32)
                    if wide_x
                    else cb(grid, [2], 2 * block_m * chunk if cached or short_depth else 2 * 96, BF16)
                ),
                cb(grid, [16], block_m * up_cols * (2 if short_depth or wide_x else 1), BF16),
            ]
            if cached:
                # First 12 K tiles of the 48-tile cache use local CB52.
                cbs.append(cb(grid, [18], 3 * block_m * chunk, BF16))
        elif blocked:
            assert pair.cols == 5 and down == 3 and k == 12
            wt_type = ttnn.bfloat8_b if pair.bfp8 else BF16
            cbs = [
                self.layout._cb(
                    1, wt_type, 1088 if pair.bfp8 else 2048, 4 * chunk if ordered else 2 * chunk * pair.cols
                ),
                cb(grid, [2], 2 * 96 if ordered else 2 * block_m * chunk, BF16),
                cb(grid, [3], 2 * k, BF16),
                cb(grid, [16], 10 if self.mode & 1024 else 8, BF16),
                cb(grid, [19], (120 if block_m == 2 and not ordered else 48) if pair.protect_v else down * k, BF16),
            ]
            if not ordered:
                cbs.append(cb(grid, [18], block_m * pair.cols))
            if self.mode & 1024:
                # Keep five-tile and three-tile stripes in separate rings.
                # Their pointer positions are not mutually aligned.
                cbs.append(cb(grid, [17], 6, BF16))
        elif fast_dsa:
            kt, cols = (k, down) if first else (96, pair.cols)
            if retain_down:
                assert (kt, cols, chunk, m) == (32, 4, 8, 2)
            sizes = [(1, cols * kt if retain_down else 4 * chunk), (2, kt * m), (16, cols * m)]
            if strips:
                assert helpers and first == 0 and m == 2 and kt == 96
                sizes.remove((2, kt * m))
            if not helpers:
                sizes.insert(0, (0, kt))
            cbs = [cb(grid, [i], n, BF16) for i, n in sizes]
        elif tiled is not None:
            assert not self.dsa and k == 12
            # Separate producer pointers for the same storage: the NoC reader
            # loads tiled X, then the compute kernel tilizes 384-wide mixed rows.
            cbs = [
                cb(grid, [0], k, BF16),
                cb(grid, [1], chunk * 2, BF16),
                cb(grid, [2, 3], 96 * m, BF16),
                cb(grid, [16], m, BF16),
            ]
        else:
            cbs = [
                cb(grid, [2, 3] if i == 2 and local_gate else [i], n, BF16)
                for i, n in [(0, 96), (1, chunk * (4 if tagged else 2)), (2, 96 * m), (16, m * 2)]
            ]
        if wide_x:
            # The first 32 readers hold the normalized X ring. All
            # readers use the same base for remote X and direct outputs.
            assert dedicated and sliced and not cached
            cbs.insert(0, cb(grid, [52], 3 * min(rows // 32, 16), ttnn.float32))
        if half_flags:
            # CB16 holds only W1 on this grid. W2 has its own packer on the helpers.
            (index,) = [i for i, c in enumerate(cbs) if c.format_descriptors[0].buffer_index == 16]
            cbs[index] = projection_history.storage(cbs[index])
        if self.profile is not None:
            assert not self.dsa and len(layout.assignments) <= 48
            cbs.append(cb(grid, [55 if helper_outputs else 51], 1, BF16))
        rt, wt, ct = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        helper_xy = coords(self.mesh, helpers) if helpers else []
        norm_xy = coords(self.mesh, norm_helpers) if norm_helpers else []
        gate_xy = coords(self.mesh, local_gate) if local_gate else []
        for c, b, r, vc in layout.assignments:
            index = pair.logical_stripe(b * layout.readers + r)
            if helper_outputs:
                c = helper_outputs[index]
            src = x if tiled is None else tiled
            if self.dsa:
                lower, upper = self.stage.normalized_cols
                assert lower % (32 * pair.cols) == upper % (32 * pair.cols) == 0
                if lower <= index * pair.cols * 32 < upper:
                    src = self.stage.normalized_x
            if shadow and up_cols == 4:
                high, start = shadow_panel(b, r)
                base = pair.projection_weights[2 if high else 0].buffer_address()
                slot = 0
            else:
                base, slot, high = pair.up_weight(b, r)
                start = r * up_cols
            # On BFP8_B W1 workers all weights are resident after the
            # initial DMA. Select the same owner of CB2 on both RISCs.
            pull = False
            if wave_pull:
                assert len(helper_xy) == 32 and len(gate_xy) == 6 and len(cache_xy) == 38
                # 1 moves all resident workers. 2 moves even stripes,
                # 3 only those spanning two heads (two writes per row).
                cross = (index * 256) % 1568 + 256 > 1568 and index * 256 < 5 * 1568
                pull = not high and (wave_pull == 1 or (wave_pull == 2 and index % 2 == 0) or cross)
            if blocked:
                # An offset past the final slice selects direct DRAM only.
                cache_start = 9 * r if up_cols == 5 else 40 if r < 2 else 9 * (r - 2)
                up = slot * (96 * pair.cols * (2048 if high else 1088) if pair.bfp8 else tiles * 2048)
                output = r * down * k * 2048 if pair.bfp8 else up + 96 * pair.cols * 2048
                rt[c.x][c.y] = [
                    base,
                    b,
                    start if up_layout and up_cols == 4 else up,
                    rows,
                    vc,
                    pair.projection_weights[int(pair.bfp8)].buffer_address(),
                    output,
                    high,
                    *([cache_xy[index], cache_start] if cache_xy else []),
                    *([int(pull), index, sync(c, "up")[0], *helper_xy] if wave_pull else []),
                ]
            else:
                rt[c.x][c.y] = [pair.weights.buffer_address(), b, r * tiles * 2048, rows, vc]
            deps = [len(helper_xy), *helper_xy] if helpers else []
            if fast_dsa and helpers:
                # LayerNorm has its own row-local ring with 32 workers.
                deps[0] = int(src is x)
                if src is not x and norm_xy:
                    if len(norm_xy) == 24:
                        # Keep the panel handshake at offset 39, just as
                        # for the 32 sources of ordinary normalized X.
                        deps = [24, *norm_xy, *([0] * 8)]
                    else:
                        deps = [1, *norm_xy]
            if strips:
                deps = strips.peers[index].copy()
            deps.extend(gate_xy)
            if wave_pull:
                deps.append(int(pull))
            if directed:
                deps.extend([peer_xy[sources[index]], peer_xy[targets[index]]])
            elif share:
                deps.append(peer_xy[index ^ 1])
            for i in range(first, stop):
                deps.extend(sync(c, ("up", "down")[i]))
            wt[c.x][c.y] = [
                index,
                rows,
                src.buffer_address() + (row_offset_bytes(row_offset) if src is x else 0),
                projected.buffer_address(),
                mixed.buffer_address(),
                partial.buffer_address(),
                *deps,
            ]
            if helper_outputs:
                wt[c.x][c.y] = [
                    index,
                    rows,
                    pair.projection_weights[int(pair.bfp8)].buffer_address(),
                    b,
                    output,
                    partial.buffer_address(),
                    *deps,
                ]
            ct[c.x][c.y] = [rows, high] + ([index % 2] if cached else [])
        args = [m, k, up_cols, down, first, stop, chunk, self.pages, self.stage.in_width]

        def kernel(name, config, rt, extra=()):
            return ttnn.KernelDescriptor(
                kernel_source=str(HERE / "projection" / (name + ".cpp")),
                core_ranges=grid,
                compile_time_args=[*args, *extra],
                runtime_args=rt,
                config=config,
                defines=(
                    [
                        (flag, "1")
                        for bit, flag in [(1, "NEMO_GDP_ROW_MOP"), (2, "NEMO_GDP_FAST_TILIZE")]
                        if self.mode & bit
                    ]
                    if name == "compute"
                    else []
                )
                + ([("NEMO_GDP_INPUT", "1")] if wide_x and name in ("short", "io") else [])
                + (half_flags if name in ("ordered", "short") else [])
                + ([("NEMO_GDP_PANELS", "1")] if sync.peers and name in ("io", "dsa_io") else [])
                + ([("NEMO_GDP_STREAM", "1")] if sync.streaming and name == "io" else [])
                + (prefill_op.cadence(self.profile) if (helper_outputs or cached or wave_w1) and name == "io" else [])
                + ([("DSA_RETAIN_DOWN", "1")] if retain_down else [])
                + ([("DSA_SHARED_STRIPS", "1")] if strips else [])
                + ([("DSA_NORM24", "1")] if name == "dsa_io" and len(norm_xy) == 24 else [])
                + ([("DSA_PREFETCH", "1")] if name == "dsa_io" and self.stage.prefetch_panels and not strips else [])
                + ([("NEMO_GDP_EDGES", "1")] if "entry" in sync.peers and name in ("io", "dsa_io") else [])
                + ([("NEMO_L1_GATE", "1")] if local_gate else [])
                + ([("NEMO_L1_X", "1")] if helpers else [])
                + ([("NEMO_WAVE_K2", "1")] if preload_k2 and name == "io" else [])
                # Short W1 reuses the sliced activation reader in io.cpp.
                + ([("NEMO_ORDERED_K", "1")] if ordered and not (sliced and name == "io") else [])
                + (
                    [("NEMO_SHORT_W1", str(short_depth or 8))]
                    if (short_depth or wide_x) and not wave_w1 and name == "block_read"
                    else []
                )
                + ([("NEMO_WAVE_W1", str(wave_w1 - 1))] if wave_w1 else [])
                + ([("NEMO_WAVE_PULL_X", "1")] if wave_pull else [])
                + ([("NEMO_X_STRIPES", str(x_stripes))] if x_stripes and name == "io" else [])
                + ([("NEMO_WAVE_HEAD", "1")] if wave_heads and name == "io" else [])
                + ([("NEMO_ROLLING_W1", "38")] if rolling_w1 and name == "io" else [])
                + ([("NEMO_CACHE_X", "1")] if cached else [])
                + (
                    [("NEMO_PANEL_DETAIL", str(rows // 128))]
                    if name == "io"
                    and (cached or wave_w1)
                    and rows in (2048, 4096)
                    and self.profile is not None
                    and self.profile.shape[0] >= prefill_op.PROFILE_ROWS
                    else []
                )
                + ([("NEMO_PAIR_X", "1")] if paired else [])
                + (
                    [("NEMO_W1_STALLS", "1")]
                    if paired
                    and share == 2
                    and self.profile is not None
                    and self.profile.shape[0] == prefill_op.STALL_ROWS
                    else []
                )
                # Preserve the direct ring address on preparers. The mixed
                # weights stream from DRAM without filling the remote cache.
                + ([("NEMO_MIXED_W1", "1")] if shadow and name == "block_read" else [])
                + ([("NEMO_W1_REMOTE", "1")] if cache_xy and not shadow and name == "block_read" else [])
                + ([("NEMO_NEIGHBOR_X", str(share))] if share and name == "io" else [])
                + ([("NEMO_DIRECTED_X", "1")] if directed and name == "io" else [])
                + ([("NEMO_HEAD_READY", "1")] if head_ready and name == "io" else [])
                + ([("NEMO_JOINT_X", str(joint))] if joint and name == "io" else [])
                + ([("NEMO_ROTATE_W1", "1")] if rotate and name == "io" else [])
                + ([("NEMO_AHEAD_X", "1")] if ahead and name in ("io", "ordered") else [])
                + ([("NEMO_PUBLISH_X", str(publish_x))] if publish_x and name in ("io", "ordered") else [])
                + ([("NEMO_OVERLAP_X", "1")] if ahead and self.mode & (1 << 42) and name in ("io", "ordered") else [])
                + (
                    [("NEMO_PAIR_PUBLISH", "1")]
                    if name == "io" and cached and sync.streaming and self.mode & 16777216
                    else []
                )
                + (
                    [("NEMO_DIRECT_W1", str(sync.direct_groups))]
                    if name == "io" and (cached or sliced) and sync.direct_groups
                    else []
                )
                + (
                    [("NEMO_DIRECT_CACHE", "1")]
                    if name == "io" and sync.direct_groups and (cache_xy or (wide_x and sync.weight_cache))
                    else []
                )
                + ([("NEMO_W1_PACKETS", "1")] if name == "io" and cached and sync.w1_packets else [])
                + ([("NEMO_W1_EDGES", "1")] if name == "io" and wave_w1 and sync.edge_packets else [])
                + (
                    [("NEMO_W1_PREFETCH", "1")]
                    if cached and not shadow and self.mode & 8388608 and name == "block_read"
                    else []
                )
                + ([("NEMO_ALTERNATE_X", "1")] if cached and self.mode & 524288 else [])
                + (
                    [("NEMO_TWIN_X", "1")]
                    if cached and name == "io" and self.mode & 524288 and self.mode & 33554432
                    else []
                )
                + ([("NEMO_GDP_K_BLOCK", str(block_m))] if blocked else [])
                + ([("NEMO_HELPER_DOWN", "1")] if helper_outputs else [])
                + ([("NEMO_GDP_WIDE_GATE", "1")] if wide and name == "io" else [])
                + ([("NEMO_SHORT_W2", "1")] if helper_outputs and sync.short_w2 else [])
                + ([("NEMO_LOCAL_W2", "1")] if local_w2 else [])
                + (
                    [("NEMO_ROTATE_HELPER", "1")] + ([("NEMO_ROLLING_DOWN", "1")] if rows > 2048 else [])
                    if name == "io"
                    and helper_outputs
                    and sync.streaming
                    and (rows <= 2048 or self.mode & 8192)
                    and self.mode & (1 << 36)
                    else []
                )
                + ([("NEMO_PACK_STRIPES", "1")] if blocked and self.mode & 1024 else [])
                + ([("NEMO_BFP_UP", "1")] if pair.bfp8 and name in ("compute", "block_read") else [])
                + ([("NEMO_PROTECT_V", "1")] if pair.protect_v else [])
                + ([("NEMO_TAGGED", "1")] if tagged else [])
                + ([("NEMO_TILED_X", "1")] if tiled is not None else [])
                + (
                    [("NEMO_PROFILE", str(self.profile.buffer_address()))]
                    if self.profile is not None and name == "io"
                    else []
                ),
            )

        if helper_outputs:
            writer = kernel("io", ttnn.WriterConfigDescriptor(), wt, ttnn.TensorAccessorArgs(x).get_compile_time_args())
            return [writer], cbs, [], []
        if blocked:
            reader = kernel("block_read", ttnn.ReaderConfigDescriptor(), rt)
        elif pair.bfp8:
            assert tiled is None
            reader, wcbs = pair.weight_reader(self.layout, 4, math.ceil(rows / (32 * m)))
            cbs[1:2] = wcbs
        else:
            reader = kernel("read", ttnn.ReaderConfigDescriptor(), rt)
        compute = "dsa_compute" if fast_dsa else "ordered" if ordered else "block_compute" if blocked else "compute"
        kernels = [
            reader,
            kernel(
                "dsa_io" if fast_dsa else "io",
                ttnn.WriterConfigDescriptor(),
                wt,
                ttnn.TensorAccessorArgs(x).get_compile_time_args(),
            ),
            kernel(
                "short" if sliced else compute,
                (
                    prefill_op.compute_config([18])
                    if blocked and not ordered
                    else ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4,
                        fp32_dest_acc_en=True,
                        math_approx_mode=False,
                        dst_full_sync_en=paired or bool(sliced),
                    )
                ),
                ct,
            ),
        ]
        return kernels, cbs, [], pair.projection_weights

    def bind_wide(self, exchange, res, out, rows, *, lane=0, start=0, metadata=None, cache=None, table=None):
        """Bind a capacity to a sequential queue, returning the op and two shared scratch tensors.

        Metadata is replicated int32 [1,32] with start position, state slot
        and valid token count in the first three words. Residual tensors are
        BF16 [3*capacity,3072] or larger. For DSA, pass the decode page table
        and layer cache. For GDP the cache holds (history, state). Mode
        bit 51 returns None for both diagnostic tensors on streamed GDP.
        """
        if not self.dsa and projection_history.wide_input("prompt"):
            x = exchange.scratch("gdp_input", rows, 3072)
        else:
            x = exchange.scratch("mixer_input", rows, 3072)
        update = exchange.scratch("mixer_update", rows, 3072)

        def piece(offset, count):
            run, _, _, _ = self.bind(
                x,
                count,
                lane=lane,
                start=start + offset if metadata is None else offset,
                wide=(exchange, res, update, out),
                metadata=metadata,
                cache=cache,
                table=table,
                row_offset=offset,
            )
            return run

        if not self.dsa and self.mode & 65536 and rows > WINDOW:
            assert self.mode & 16376 == 16376 and not self.mode & 4
            if self.mode & (1 << 51):
                return piece(0, rows), None, None
            return piece(0, rows), x, update
        if (
            self.dsa
            and getattr(self.stage, "windows384", False)
            and table is not None
            and table.shape[-1] * 32 >= 32768
        ):
            return self.stage.windowed(rows, piece), x, update
        return windows(rows, piece), x, update

    def bind(
        self,
        x,
        rows,
        *,
        lane=0,
        start=0,
        wide=None,
        metadata=None,
        cache=None,
        table=None,
        row_offset=0,
        attention_offset=None,
        packed_gdp=False,
        cold_segments=False,
    ):
        stage = self.stage
        if cold_segments:
            assert self.dsa and rows == 512 and row_offset % rows == 0 and attention_offset == 0
            assert not start and not lane and wide is not None and metadata is not None
        if packed_gdp:
            assert not self.dsa and rows in (512, 1024, 2048) and not (start or row_offset or lane)
            assert self.mode & 65536 and wide is not None and cache is not None and metadata is not None

        def temp(tag, width, pages=1):
            if wide is not None:
                return wide[0].scratch(tag, rows, width, pages, limit=WINDOW)
            return allocate(self.mesh, rows * pages, width)

        # Independent T4096 trials for sender scheduling, normalization
        # and the three residual gains. None changes the W1 input layout.
        trial_flags = self.mode >> 80 & 7
        if trial_flags and (
            rows != 4096
            or self.dsa
            or wide is None
            or not self.decode.shadow_v
            or (self.mode >> 64 & 3) != 3
            or self.mode & 8188 != 8184
            or not self.mode & 65536
            or self.tp_plan != "direct8lead8"
        ):
            raise ValueError("GDP sender and fold trials require T4096 streaming shadow wave64 and direct8lead8")
        # Three independently selectable data paths specific to the
        # ordered shadow-V, lag-two, 24-source streaming schedule.
        feed = self.mode >> 83 & 7
        if feed and (
            rows != 4096
            or self.dsa
            or wide is None
            or packed_gdp
            or not self.decode.shadow_v
            or not self.decode.bfp8
            or self.tp_plan != "direct8lead8"
            or self.mode & ~((7 << 83) | (1 << 66)) != 80636200382240944783355
        ):
            raise ValueError("GDP feed trials require wave64_lag_compact_x24 shadow W1 at T4096")
        wide_x = not self.dsa and projection_history.wide_input("prompt")
        if wide_x:
            # Packed callers pass a generic BF16 placeholder. Use the
            # same full-capacity FP32 diagnostic as ordinary launches.
            normal = 5658840892669947
            rolling = normal | (1 << 36) | (1 << 62)
            modes = (normal, rolling, rolling | (3 << 64)) if rows == 4096 else (normal,)
            if (
                (self.mode & ~(7 << 80)) not in modes
                or wide is None
                or rows not in (128, 256, 512, 1024, 2048, 4096)
                or self.up_layout is None
                or len(self.up_layout.assignments) != 38
                or self.short_w1_depth not in (0, 8)
                or self.profile is not None
            ):
                raise ValueError("Wide GDP input requires the unprofiled ordered 38-reader prompt schedule")
            if x.dtype != ttnn.float32:
                x = wide[0].scratch("gdp_input", rows + row_offset, 3072)

        projected = temp("projected", stage.in_width // self.pages, self.pages)
        mixed = temp("mixed", 32 * stage.out_k // self.pages, self.pages)
        partial = temp("mixer_partial", 3072)
        args = x, projected, mixed, partial, rows
        fast_dsa = self.dsa and self.dsa_mode and wide is not None and 64 <= rows <= WINDOW
        counter_words = math.ceil(rows / 256) if (self.mode & 256 and rows <= WINDOW) or fast_dsa else 0
        streaming = bool(self.mode & 65536) and not self.dsa and rows > WINDOW and wide is not None
        sync = Sync(self.mesh, counters=counter_words, streaming=streaming)
        grid = self.layout.cores
        if wide is not None:
            exchange, res, update, out = wide
            weights = self.decode.wide
        if self.dsa:
            if cache is not None:
                assert metadata is not None and table is not None
                stage.cache = (metadata, table, *cache)
            stage.normalized_x = temp("indexer_input", 3072)
            norm = [ttnn.CoreCoord(*xy) for xy in stage.norm_cores]
            twin = None
            if fast_dsa and stage.paired_up and rows % 128 == 0:
                assert self.dsa_mode >= 3 and len(norm) == 32 and not stage.shared_strips
                norm = norm[:24]
                twin = PairedUp(self, norm)
            strips = None
            shared = fast_dsa and stage.shared_strips and rows % 64 == 0 and self.dsa_mode >= 3 and len(norm) == 32
            if not shared:
                sync.link("qnorm", norm, "up", twin.workers if twin else self.workers, 0)
            blank = Sync(self.mesh, counters=counter_words)
            if wide is not None:
                entry = exchange.plan(
                    weights,
                    res,
                    x,
                    None,
                    None,
                    None,
                    rows,
                    (twin.grid if twin else grid).merge(core_set(norm)),
                    sync,
                    first=("qnorm", norm),
                )
                receivers = stage.exit_workers if fast_dsa and rows % 64 == 0 else 32
                assert receivers in (32, 64)
                exit = exchange.plan(
                    weights,
                    res,
                    None,
                    partial,
                    update,
                    out,
                    rows,
                    grid,
                    blank,
                    last=("down", self.workers),
                    workers=receivers,
                )
                entry.row_offset = exit.row_offset = row_offset
                if shared:
                    strips = Strips(self, entry.helpers, norm)
                    sync.link("qnorm", norm, "up", strips.workers, 0)
                if fast_dsa:
                    assert len(entry.helpers) == 32 and len(exit.helpers) == receivers
                    entry.panels = exit.panels = exit.rowwise = True
                    exit.dsa_exit64 = receivers == 64
                    exit.pull_rows = stage.pull_rows
                    if rows % 64 == 0:
                        exit.publish_rows = stage.publish_rows
                    sync.pipeline("entry", entry.helpers, "qnorm")
                    sync.pipeline("qnorm", norm, "up")
                    blank.pipeline("down", self.workers, "publish")
            extra = dict(row_offset=row_offset) if row_offset else {}
            helpers = None
            if fast_dsa and self.dsa_mode >= 2:
                helpers = entry.helpers
                entry.local_x = grid
                # The same CB52 address on the projection workers holds
                # one full 32-row tilize input (32 pages of 6144 bytes).
                entry.depth = 32
            local_norm = helpers and self.dsa_mode >= 3 and len(norm) == 32
            if twin:
                entry.local_x = twin.grid.merge(core_set(norm))
                extra.update(workers=norm, helpers=helpers)
            elif local_norm:
                entry.local_x = grid.merge(core_set(norm + (strips.workers if strips else [])))
            parts = [
                stage.qnorm(x, rows, sync, **extra, **({"helpers": helpers} if local_norm else {})),
                (
                    twin.fragment(rows, helpers, projected, sync)
                    if twin
                    else self.fragment(
                        *args,
                        0,
                        1,
                        sync,
                        helpers=helpers,
                        norm_helpers=norm if local_norm else None,
                        strips=strips,
                        **extra,
                    )
                ),
            ]
            if strips:
                parts.insert(0, strips.fragment(rows, sync))
            up = entry.bind(parts, [projected]) if wide is not None else assembled(parts, sync, [x, projected])
            # Packed prompts read disjoint residual windows but each has its
            # own KV table. The normal windowed path retains its logical offset.
            offset = row_offset if attention_offset is None else attention_offset
            body = stage.bind(
                projected,
                mixed,
                rows,
                metadata=metadata,
                **({"cold_segments": True} if cold_segments else {"row_offset": offset} if offset else {}),
            )
            parts = [self.fragment(*args, 1, 2, blank)]
            down = exit.bind(parts, [mixed]) if wide is not None else assembled(parts, blank, [mixed, partial])

            def run():
                up()
                body()
                down()

            run.parts = (up, body, down)
            if (
                fast_dsa
                and stage.overlap_projections
                and rows in (384, 512)
                and (attention_offset is None or cold_segments)
            ):
                from ..dsa.prefill.adjacent import bind

                run.overlap = lambda: bind(self, args, wide, row_offset)
            if (
                fast_dsa
                and stage.overlap_projections
                and stage.join_first
                and rows == 256
                and row_offset == 0
                and attention_offset is None
            ):
                from ..dsa.prefill.adjacent import bind

                # Called only for the full 4096-row split after all windows
                # have been bound. W2 still consumes only these 256 rows.
                run.join_first = lambda: bind(self, (*args[:4], 384), wide, 0, first256=True)
        else:
            tiled = None
            helpers = None
            helper_outputs = None
            up_layout, short_depth = self.up_plan(rows) if wide is not None else (None, 0)
            if wide_x:
                up_layout = self.up_layout
            trial = self.short_pipeline if rows == 128 and short_depth else "control"
            if trial != "control":
                if trial not in self.short_pipelines or short_depth != 8 or self.mode != 5658840892669947:
                    raise ValueError("Short GDP pipeline needs the ordered 128-row depth-eight projection")
                assert not streaming and counter_words == 1 and up_layout and not packed_gdp
                sync.short_w2 = True
            short_prep = trial in ("prep", "compact", "fold", "lag")
            up_workers = self.workers
            if up_layout:
                grid = up_layout.cores
                up_workers = [a[0] for a in up_layout.assignments]
            panels = bool(self.mode & 32) and rows > 64 and not self.mode & 4
            if wide is not None:
                if self.mode & 4:
                    tiled = exchange.scratch("tiled_norm", math.ceil(max(rows, exchange.capacity) / 128) * 128, 3072)
                helper_down = (
                    panels and (rows <= WINDOW or streaming) and (self.mode & 4096) and (self.mode & 4088 == 4088)
                )
                assert up_layout is None or helper_down
                edge = exchange.plan(
                    weights,
                    res,
                    x,
                    partial,
                    update,
                    out,
                    rows,
                    grid,
                    sync,
                    tiled=tiled,
                    first=("up", up_workers),
                    last=None if helper_down else ("down", self.workers),
                )
                if helper_down:
                    helper_outputs = edge.helpers
                    edge.helper_down = True
                    edge.pair_entry = streaming and bool(self.mode & 16777216)
                    edge.rotate_entry = streaming and (
                        (rows <= 2048 and bool(self.mode & (1 << 35))) or (rows > 2048 and bool(self.mode & (1 << 50)))
                    )
                    edge.skip_diagnostics = streaming and bool(self.mode & (1 << 51))
                    edge.combine_pipeline = streaming and bool(self.mode & 1073741824)
                    edge.fused_gains = streaming and bool(self.mode & (1 << 59))
                    edge.stateful_x = streaming and bool(self.mode & (1 << 37))
                    edge.wave128 = streaming and bool(self.mode & (1 << 38))
                    if streaming:
                        edge.pull_rows = (1, 8, 16, 4)[self.mode >> 45 & 3]
                        edge.extra_lag = (self.mode >> 47) & 3
                        edge.entry_ahead = bool(self.mode & (1 << 49))
                        if rows == 4096 and self.decode.shadow_v and self.mode & (3 << 64):
                            edge.mix_between = bool(self.mode & (1 << 67))
                            edge.defer_direct = bool(self.mode & (1 << 68))
                            edge.causal_tp = bool(self.mode & (1 << 78))
                            edge.tp_duplex = bool(trial_flags & 1)
                            edge.tp_headers = edge.tp_duplex or bool(self.mode & (1 << 79))
                            edge.fold_mix = bool(trial_flags & 2)
                            edge.fold_gains = bool(trial_flags & 4)
                            # Split every 6144-byte normalized X run across
                            # two or three helpers. Only the two DM kernels
                            # need to know the resulting placement in CB52.
                            stripes = (self.mode >> 75) & 3
                            if stripes:
                                assert stripes != 3 and up_layout and self.mode & 131072
                                sync.x_stripes = stripes + 1
                        if rows in (2048, 4096, 8192) and (self.tp_plan != "control" or self.tp_profile):
                            pull, edge.publish_rows, edge.local_w2, edge.heartbeat_lead = self.tp_plans[self.tp_plan]
                            edge.pull_rows = pull or edge.pull_rows
                            edge.tp_profile = self.tp_profile
                    edge.lagged_output = bool(self.mode & 8192)
                    if sync.short_w2:
                        edge.short_lag = 2 if trial == "lag" else 1
                        edge.pull_rows = edge.publish_rows = 8
                        edge.local_w2 = True
                        edge.pair_entry = edge.stateful_x = trial != "split"
                        edge.short_fold = edge.fused_gains = trial in ("fold", "lag")
                    sync.link("down", helper_outputs, "publish", edge.senders, 2)
                edge.row_offset = row_offset
                edge.profile = self.profile
                if panels and self.mode & 64 and len(edge.helpers) == 32:
                    edge.panels = True
                    edge.rowwise = bool(self.mode & 2048)
                    sync.pipeline("entry", edge.helpers, "up")
                    sync.pipeline("down", helper_outputs or self.workers, "publish")
                if self.mode & 8:
                    assert tiled is None
                    if rows <= 512 or streaming:
                        if wide_x:
                            # Preserve the helper synchronization grid. Only
                            # the 32 X storage destinations move to W1.
                            edge.x_workers = helpers = up_workers[:32]
                        else:
                            edge.local_x = grid
                            helpers = edge.helpers
                grid = grid.merge(edge.reserved)
            history, memory = (stage.history, stage.state) if cache is None else cache
            state = [stage.packed, history, memory]
            local_gate = [] if helpers and len(helpers) == 32 and self.mode & 128 else None
            direct = streaming and bool(self.mode & (1 << 43))
            sync.wave_heads = (
                rows == 4096 and self.decode.shadow_v and bool(self.mode & (3 << 64)) and bool(self.mode & (1 << 71))
            )
            sync.head_ready = direct and (bool(self.mode & (1 << 56)) or sync.wave_heads)
            sync.w1_packets = direct and bool(self.mode & (1 << 63))
            sync.edge_packets = bool(feed & 1)
            if sync.w1_packets:
                assert helper_outputs and self.mode & 8192 and self.mode & 2147483648
            if direct:
                assert self.mode & 16777216 and self.mode & 262144 and helper_outputs
                assert not self.decode.bfp8 or self.decode.shadow_v
            remote_gate = (
                (self.mode >> 73) & 3 if rows == 4096 and self.decode.shadow_v and self.mode & (3 << 64) else 0
            )
            batch_gate = local_gate is not None and panels and bool(self.mode & 16384)
            use_wide_gate = (
                wide_gate("prompt") and bool(helper_outputs) and batch_gate and not remote_gate and rows % 64 == 0
            )
            body = prefill_op.stage(
                self.mesh,
                *state,
                projected,
                mixed,
                self.mask,
                rows,
                self.groups,
                grid,
                sync=sync,
                workers=up_workers,
                down_workers=helper_outputs,
                remote_gate=remote_gate,
                local_query_gate=bool(feed & 2),
                fast_scatter=bool(feed & 4),
                batch_gate=batch_gate,
                wide_gate=use_wide_gate,
                round_sources=bool(self.mode & 67108864),
                direct=direct or bool(short_depth),
                cache_weights=streaming and bool(self.mode & 2147483648),
                overlap_prepare=bool(self.mode & (1 << 32)),
                reuse_tail=bool(self.mode & (1 << 33)),
                batch_masks=direct and bool(self.mode & (1 << 57)),
                conv_sum=short_prep or (direct or bool(short_depth)) and bool(self.mode & (1 << 58)),
                half_decay=short_prep or (direct or bool(short_depth)) and bool(self.mode & (1 << 62)),
                active_prep=trial in ("compact", "fold", "lag")
                or bool(rows == 4096 and self.decode.shadow_v and self.mode & (3 << 64) and self.mode & (1 << 72)),
                grouped_state=bool(self.mode & (1 << 40)),
                column_norm=bool(self.mode & (1 << 41)),
                pipeline_scan=(streaming or bool(short_depth)) and bool(self.mode & (1 << 44)),
                packed_gdp=packed_gdp,
                snapshot_lane=getattr(stage, "snapshot_lane", None),
                lane=lane,
                start=start,
                metadata=metadata,
                profile=self.profile,
                panels=panels,
                local_gate=local_gate,
            )
            if metadata is not None:
                state.append(metadata)
            if local_gate:
                edge.blocks = bool(self.mode & 512) and edge.panels
                edge.wide_gate = use_wide_gate
                if not use_wide_gate:
                    edge.local_x = core_set(local_gate) if wide_x else edge.local_x.merge(core_set(local_gate))
                if remote_gate:
                    # Put CB52 first on all gate workers so each scanner
                    # can address their input ring immediately after it.
                    assert edge.depth == 16
                    edge.local_x = edge.local_x.merge(core_set(sync.gate_workers))
            parts = [
                (*body, [*state, self.mask]),
                self.fragment(
                    *args,
                    0,
                    1 if helper_outputs else 2,
                    sync,
                    tiled=tiled,
                    helpers=helpers,
                    local_gate=local_gate,
                    row_offset=row_offset,
                    up_layout=up_layout,
                    short_depth=short_depth,
                ),
            ]
            if helper_outputs:
                parts.append(
                    self.fragment(
                        *args,
                        1,
                        2,
                        sync,
                        local_gate=local_gate,
                        helper_outputs=helper_outputs,
                        local_w2=edge.local_w2,
                        wide=use_wide_gate,
                    )
                )
            run = (
                edge.bind(parts, [projected, mixed])
                if wide is not None
                else assembled(parts, sync, [x, projected, mixed, partial])
            )
        return run, projected, mixed, partial
