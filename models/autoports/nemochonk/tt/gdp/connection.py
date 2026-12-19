# SPDX-License-Identifier: Apache-2.0
"""TP4 prompt boundary with one global entry barrier and rank-ordered receives."""

import ttnn

from ..dense import BF16, coords
from ..dense import ring as fabric
from .mixer import Sync, allocate, row_offset_bytes
from .op import FP32, HERE, tp_prompt
from .prefill_op import cadence, cb, compute_config, core_set


class Port:
    cluster_axis = 1
    ring = 4
    fwd_hops = 2
    bwd_hops = 1
    _neighbor = fabric.DecodeBoundary._neighbor
    _add_sender = fabric.DecodeBoundary._add_sender

    def __init__(self, mesh, core):
        self.mesh_device = mesh
        self.core = core


class Exchange:
    """One instance per mesh. Reuse on sequential launches and within traces."""

    precise = False
    direct_update = False

    def __init__(self, mesh, links=1):
        assert links in (1, 2)
        self.mesh_device = mesh
        self.senders = [ttnn.CoreCoord(0, i + 1) for i in range(links)]
        self.core = self.senders[0]
        self.cores = core_set(self.senders)
        self.barrier = ttnn.create_global_semaphore(mesh, self.cores, 0)
        self.chunk = min(6144, int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 2048 * 2048)
        assert self.chunk > 0
        self.capacity = 0
        self._scratch = {}

    def reserve(self, rows):
        """Call before binding any length to share scratch across prompt buckets."""
        assert rows >= 1
        self.capacity = max(self.capacity, rows)
        return self

    def scratch(self, role, rows, width, pages=1, *, limit=None):
        """One row-major workspace per role, reused sequentially on CQ0."""
        key = (role, width, pages)
        capacity = self.capacity if limit is None else min(limit, self.capacity)
        size = max(capacity, rows) * pages
        if key not in self._scratch or self._scratch[key].shape[-2] < size:
            dtype = FP32 if role == "gdp_input" else BF16
            self._scratch[key] = allocate(self.mesh_device, size, width, dtype=dtype)
        return self._scratch[key]

    def plan(
        self, wide, res, x, partial, update, out, rows, excluded, sync, *, first=None, last=None, workers=32, tiled=None
    ):
        """Attach to an optional producer and consumer within the program.

        first=(tag,cores) receives normalized X from wide. last=(tag,cores)
        publishes locally projected partials to the sender. Cores are lists
        of logical CoreCoord, excluded a CoreRangeSet. Reserve (0,1) and,
        for two links, (0,2) if partial is present. Use sync(core,tag) runtime
        arguments with projection/sync.hpp on the producer and consumer.
        """
        return Boundary(self, wide, res, x, partial, update, out, rows, excluded, sync, first, last, workers, tiled)

    def entry(self, wide, res, x, rows):
        return self.plan(wide, res, x, None, None, None, rows, None, Sync(self.mesh_device)).bind([], [])

    def exit(self, wide, res, partial, update, out, rows):
        return self.plan(wide, res, None, partial, update, out, rows, None, Sync(self.mesh_device)).bind([], [])


class Boundary:
    def __init__(self, b, wide, res, x, partial, update, out, rows, excluded, sync, first, last, n, tiled):
        self.exchange = b
        self.mesh = b.mesh_device
        self.wide = wide
        self.sync = sync
        self.rows = rows
        self.row_offset = 0
        self.entry = x is not None
        self.exit = partial is not None
        self.io = (res, wide.gamma, x, update, out)
        self.partial = partial
        self.tiled = tiled
        self.profile = None
        self.local_x = None
        self.x_workers = []
        self.panels = False
        self.blocks = False
        self.rowwise = False
        self.helper_down = False
        self.wide_gate = False
        self.short_lag = 0
        self.short_fold = False
        self.lagged_output = False
        self.pair_entry = False
        self.rotate_entry = False
        self.skip_diagnostics = False
        self.combine_pipeline = False
        self.fused_gains = False
        self.stateful_x = False
        self.wave128 = False
        self.pull_rows = 1
        self.publish_rows = 1
        self.local_w2 = False
        self.tp_profile = False
        self.heartbeat_lead = 0
        self.dsa_exit64 = False
        self.next_entry = False
        self.dsa_tiled_up = None
        self.dsa_first256 = False
        self.dsa_static_tp = False
        self.extra_lag = 0
        self.entry_ahead = False
        self.mix_between = False
        self.defer_direct = False
        self.causal_tp = False
        self.tp_headers = False
        self.tp_duplex = False
        self.fold_mix = False
        self.fold_gains = False
        assert self.entry or self.exit
        self.streaming = sync.streaming
        assert 0 < rows and (self.streaming or rows <= 1024)
        if self.streaming:
            assert self.entry and self.exit and n == 32
        self.senders = b.senders[:rows]
        self.sender_grid = core_set(self.senders)
        if excluded is not None and self.exit:
            assert not any(excluded.contains(c) for c in self.senders)
        grid = self.mesh.compute_with_storage_grid_size()
        free = [ttnn.CoreCoord(i, j) for j in range(grid.y) for i in range(grid.x)]
        free = [
            c
            for c in free
            if (not self.exit or not self.sender_grid.contains(c)) and (excluded is None or not excluded.contains(c))
        ]
        if self.exit and n == 32 and not self.streaming:
            n = max(n, (rows + 30) // 31)
        self.helpers = free[: min(n, rows)]
        assert self.helpers
        self.depth = 16 if self.streaming else (rows + len(self.helpers) - 1) // len(self.helpers)
        assert not self.exit or self.depth <= 40, "Reserve more workers for receiving TP partials"
        self.grid = core_set(self.helpers)
        self.reserved = self.grid.merge(self.sender_grid) if self.exit else self.grid
        if first is not None:
            sync.link("entry", self.helpers, first[0], first[1], 0)
        if last is not None:
            sync.link(last[0], last[1], "publish", self.senders, 2)

    def parts(self):
        b = self.exchange
        rows = self.rows
        n = len(self.helpers)
        grid = self.grid
        ct = [int(self.entry), int(self.exit), n, (6144 + b.chunk - 1) // b.chunk]
        rt, wts = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        delta = row_offset_bytes(self.row_offset)
        # Residuals carry three pages per token, gamma is shared, x and
        # update are single-page streams. Partial is always window-local.
        res, _, _, _, out = self.io
        wide = res.dtype == FP32
        assert res.dtype in (BF16, FP32) and (out is None or out.dtype == res.dtype)
        assert not wide or b.precise
        stride = 6 if wide else 3
        # Wide GDP X records each normalized value in FP32, including
        # disjoint row ranges of packed diagnostics.
        x_advance = 2 if self.x_workers else 1
        io = [
            t.buffer_address() + n * delta if t is not None else 0
            for t, n in zip(self.io, (stride, 0, x_advance, 1, stride))
        ]
        previous = 256 if self.dsa_first256 else rows
        first_flags = []
        if self.dsa_first256:
            assert self.dsa_tiled_up is not None and self.next_entry and rows == 384
            assert not self.row_offset and len(self.senders) == 2 and n == 32
            first_flags = [("DSA_FIRST_256", "1")]
        if self.next_entry:
            assert self.entry and self.exit and self.panels and self.rowwise and not self.streaming
            assert self.local_x is not None and rows in (384, 512) and n == 32
            assert self.depth == rows // n and self.pull_rows <= 8 and not self.pair_entry
            # x belongs to the next window. update and out retain the
            # current window's offset and partial is window-local.
            io[2] += row_offset_bytes(previous)
        for i, c in enumerate(self.helpers):
            rt[c.x][c.y] = [
                *io,
                i,
                rows,
                len(self.senders) if self.exit else 0,
                *(coords(self.mesh, self.senders) if self.exit else []),
                *([self.tiled.buffer_address()] if self.tiled is not None else []),
                *(coords(self.mesh, self.x_workers or self.helpers) if self.blocks else []),
                *self.sync(c, "entry"),
            ]
            wts[c.x][c.y] = [
                *self.wide.scalars,
                (rows + n - 1 - i) // n,
                *([rows] if self.helper_down or self.streaming else []),
            ]
        config = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        precision = []
        fp32 = (8, 9, 11)
        if b.precise:
            fp32 = (7, 8, 9, 11)
            config = compute_config([3, 7, 8, 11] if wide else [7, 8, 11])
            precision = [("EXACT_MIX", "1"), ("NEMO_ACCUM_UPDATE", "1")]
            if getattr(self.wide, "scalar_mode", None) in ("prompt", "both"):
                precision.append(("NEMO_RMS_SCALE", "1"))
        if wide:
            fp32 += (3, 12)
            precision.append(("NEMO_FP32_IN", "1"))
            if b.direct_update and self.exit:
                precision.append(("NEMO_DIRECT_UPDATE", "1"))
        stream_flags = [("NEMO_GDP_STREAM", "1")] if self.streaming else []
        if self.x_workers:
            assert self.entry and self.exit and self.blocks and self.helper_down and not self.tiled
            assert len(self.x_workers) == n == 32 and self.depth <= 16
            assert self.skip_diagnostics or self.io[2].dtype == FP32
            fp32 += (10,)
            stream_flags.append(("NEMO_GDP_INPUT", "1"))
        if self.skip_diagnostics:
            assert self.streaming and self.helper_down and self.blocks and (self.local_x is not None or self.x_workers)
        if self.extra_lag or self.entry_ahead:
            assert self.streaming and self.helper_down and self.lagged_output and not self.wave128
            assert self.rows > 512 and 0 <= self.extra_lag <= 3
            if self.extra_lag:
                stream_flags.append(("NEMO_GDP_EXTRA_LAG", str(64 * self.extra_lag)))
            if self.entry_ahead:
                stream_flags.append(("NEMO_GDP_AHEAD", "448"))
        if self.wave128:
            assert self.streaming and self.helper_down and self.lagged_output
            stream_flags.append(("NEMO_WAVE128", "1"))
        if self.dsa_exit64:
            assert n == 64 and self.exit and not self.entry and not self.streaming and self.panels
        if self.heartbeat_lead:
            if self.heartbeat_lead in (16, 24):
                # The first eight rows still precede the next announcement.
                # Keep the same receive credits and both parity counters.
                assert rows == 4096 and self.local_w2 and self.entry and self.exit and self.pair_entry
                assert self.pull_rows == self.publish_rows == 8
            else:
                assert self.rows in (2048, 4096, 8192) and self.heartbeat_lead in (4, 8)
            assert self.heartbeat_lead % self.publish_rows == 0
        if self.causal_tp or self.tp_headers:
            # W2 p is always after every helper's TP p-2 or p-3.
            # Require one W2 per panel and complete direct rank slots.
            assert rows == 4096 and self.streaming and self.entry and self.exit and self.local_w2
            assert self.pair_entry and self.pull_rows == self.publish_rows == 8
            assert self.heartbeat_lead in (8, 16, 24) and self.depth == 16
            assert not self.mix_between and not self.combine_pipeline and not self.sync.counters
        if self.tp_duplex or self.fold_mix or self.fold_gains:
            assert rows == 4096 and self.streaming and self.entry and self.exit and self.local_w2
            assert self.pair_entry and self.pull_rows == self.publish_rows == 8 and self.heartbeat_lead == 8
            assert not self.causal_tp and not self.mix_between and not self.combine_pipeline
            assert not self.sync.counters and not self.short_lag
            if self.tp_duplex:
                assert self.tp_headers and b.chunk in (2048, 4096, 6144)
            if self.fold_mix:
                precision.append(("NEMO_FUSED_MIX", "2") if b.precise else ("NEMO_SHORT_FOLD", "1"))
            if self.fold_gains and not (wide and b.direct_update):
                # Direct FP32 already uses this six-product SFPU operation.
                precision.append(("NEMO_GDP_FOLD_GAINS", "1"))
        if self.sync.x_stripes:
            assert self.sync.x_stripes in (2, 3) and rows == 4096 and self.streaming
            assert self.entry and self.exit and self.blocks and self.stateful_x and self.pair_entry
            assert self.helper_down and self.panels and self.rowwise and n == 32 and self.depth == 16
            assert self.local_x is not None and self.tiled is None and not self.wave128
        if self.defer_direct:
            # Give the TP senders a second panel. Shorten the entry lead
            # by one so that W1 n+8 still requires all helpers to have
            # consumed both rank bundles from n before reuse of CB4.
            assert rows == 4096 and self.entry and self.exit and self.local_w2 and self.pair_entry
            assert not self.mix_between
            assert not self.combine_pipeline and not self.extra_lag and not self.entry_ahead
            stream_flags.extend([("NEMO_GDP_AHEAD", "320"), ("NEMO_GDP_EXTRA_LAG", "64")])
        if self.mix_between:
            assert rows == 4096 and self.streaming and self.entry and self.exit
            assert self.helper_down and self.pair_entry and self.lagged_output and self.rowwise and n == 32
            assert not self.wave128 and not self.combine_pipeline and not self.extra_lag and not self.entry_ahead
            stream_flags.append(("NEMO_MIX_BETWEEN", "1"))
        if self.short_lag:
            # Four 32-row pages. Every CB4 receive slot is used once.
            # Both TP links retain the two original 64-row heartbeats.
            assert self.short_lag in (1, 2) and self.sync.short_w2 and self.sync.counters == 1
            assert rows == 128 and not self.streaming and n == 32 and len(self.senders) == 2 and self.depth == 4
            assert self.entry and self.exit and self.panels and self.blocks and self.rowwise and self.local_w2
            assert self.helper_down and self.lagged_output and self.pull_rows == self.publish_rows == 8
            assert not self.wave128 and not self.extra_lag and not self.entry_ahead and not self.tp_profile
            assert not self.heartbeat_lead and not self.combine_pipeline and not self.skip_diagnostics
            if self.short_fold:
                assert self.fused_gains and self.pair_entry
                precision.append(("NEMO_FUSED_MIX", "2") if b.precise else ("NEMO_SHORT_FOLD", "1"))
        elif self.dsa_tiled_up is not None and self.tp_profile:
            assert self.profile is not None and self.next_entry and self.rowwise and self.panels
            assert not (self.streaming or self.local_w2 or self.heartbeat_lead)
            assert rows == 384 and len(self.senders) == 2 and n == 32
        elif self.heartbeat_lead or self.local_w2 or self.tp_profile or (self.streaming and self.publish_rows != 1):
            assert self.streaming and self.helper_down and self.panels and self.blocks and self.rowwise
            assert n == 32 and len(self.senders) == 2 and self.depth == 16 and rows % 128 == 0
            assert self.lagged_output and not self.wave128 and not self.extra_lag and not self.entry_ahead
            assert not self.tp_profile or (self.profile is not None and rows in (2048, 4096))
        panel_flags = [("NEMO_GDP_PANELS", "1")] if self.panels else []
        if cadence(self.profile):
            assert self.streaming and self.helper_down and self.panels and self.blocks and self.rowwise
            assert n == 32 and len(self.senders) == 2 and rows == 4096
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(HERE / "connection" / "io.cpp"),
                core_ranges=grid,
                compile_time_args=ct + ttnn.TensorAccessorArgs(self.io[0]).get_compile_time_args(),
                runtime_args=rt,
                defines=([("NEMO_TILED_X", "1")] if self.tiled is not None else [])
                # The entry path groups 32 workers into a 64-row panel.
                # An exit-only receiver only needs the per-row counters.
                + ([] if self.dsa_exit64 else panel_flags)
                + stream_flags
                + ([("NEMO_ROW_READY", "1")] if self.rowwise else [])
                + ([("NEMO_GDP_K_BLOCK", "1")] if self.blocks else [])
                + ([("NEMO_PAIR_ENTRY", "1")] if self.pair_entry else [])
                + first_flags
                + ([("NEMO_FP32_IN", "1")] if wide else [])
                + ([("DSA_NEXT_ENTRY", "1")] if self.next_entry else [])
                + ([("DSA_TILED_UP", "1")] if self.dsa_tiled_up is not None else [])
                + ([("NEMO_STATEFUL_X", "1")] if self.stateful_x else [])
                + ([("NEMO_X_STRIPES", str(self.sync.x_stripes))] if self.sync.x_stripes else [])
                + ([("NEMO_ROTATE_HELPER", "1")] if self.rotate_entry else [])
                + ([("NEMO_ROLLING_ENTRY", "1")] if self.rotate_entry and rows > 2048 else [])
                + ([("NEMO_SKIP_DIAGNOSTICS", "1")] if self.skip_diagnostics else [])
                + ([("NEMO_COMBINE_PIPELINE", "1")] if self.combine_pipeline else [])
                + cadence(self.profile)
                + ([("NEMO_L1_X", "1")] if self.local_x is not None else [])
                + ([("NEMO_PROFILE", str(self.profile.buffer_address()))] if self.profile is not None else []),
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(HERE / "connection" / "wide.cpp"),
                core_ranges=grid,
                compile_time_args=ct,
                runtime_args=wts,
                defines=([("NEMO_HELPER_DOWN", "1"), ("NEMO_PACK_STRIPES", "1")] if self.helper_down else [])
                + stream_flags
                + ([("NEMO_GDP_WIDE_GATE", "1")] if self.wide_gate else [])
                + ([("NEMO_GDP_PROMPT_TP", "1")] if self.helper_down and tp_prompt() else [])
                + precision
                + ([("NEMO_SHORT_W2", str(self.short_lag))] if self.short_lag else [])
                + first_flags
                + ([("NEMO_PROMPT_GAINS", "1")] if self.fused_gains or self.fold_gains else [])
                + ([("NEMO_LAGGED_OUTPUT", "1")] if self.lagged_output else []),
                config=config,
            ),
        ]
        cbs = [cb(self.reserved, [4], self.depth * 12 if self.exit else 12, BF16)]
        if self.rowwise:
            assert self.exit and self.depth <= 32
            cbs.append(cb(self.reserved, [53], 1, BF16))
        sizes = {3: 9, 5: 3, 6: 1, 7: 3, 8: 1, 9: 1, 10: 3, 11: 3, 12: 9, 13: 3}
        if self.short_lag and self.pair_entry:
            # Allow both 32-row halves to arrive while MATH starts the first.
            sizes[3] = 18
        if self.combine_pipeline:
            assert self.streaming and self.rowwise and self.helper_down
            # The reciprocal in CB9 is packed only after reducing all
            # of CB8. Both hold one F32 tile and wrap after each row.
            cbs.append(cb(grid, [8, 9], 1))
            del sizes[8], sizes[9]
            sizes[12], sizes[13] = 18, 6
        cbs.extend(cb(grid, [i], size, FP32 if i in fp32 else BF16) for i, size in sizes.items())
        sems = []
        tensors = [t for t in self.io if t is not None]
        if self.exit:
            ts = ttnn.RuntimeArgs()
            for link, core in enumerate(self.senders):
                ts[core.x][core.y] = [
                    self.partial.buffer_address(),
                    previous,
                    link,
                    len(self.senders),
                    *self.sync(core, "publish"),
                ]
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(HERE / "connection" / "pull.cpp"),
                    core_ranges=self.sender_grid,
                    compile_time_args=ttnn.TensorAccessorArgs(self.partial).get_compile_time_args(),
                    runtime_args=ts,
                    defines=panel_flags
                    + ([("NEMO_SHORT_W2", "1")] if self.short_lag else [])
                    + ([("NEMO_PULL_ROWS", str(self.pull_rows))] if self.pull_rows > 1 else [])
                    + ([("NEMO_LOCAL_W2", "1")] if self.local_w2 else [])
                    + (
                        [("NEMO_PROFILE", str(self.profile.buffer_address())), ("NEMO_TIMED_READER", "1")]
                        + cadence(self.profile)
                        if self.tp_profile
                        else []
                    ),
                    config=ttnn.ReaderConfigDescriptor(),
                )
            )
            # Keep two complete bursts on each sender without crossing a
            # 64-row panel boundary, including when two links split a panel.
            assert self.pull_rows in (1, 4, 8, 16)
            if self.publish_rows != 1:
                if self.dsa_static_tp:
                    assert self.next_entry and self.dsa_tiled_up is not None and not self.streaming
                    assert rows == 384 and previous in (256, 384) and self.depth == 12 and n == 32
                    assert self.pull_rows == self.publish_rows == 8 and self.rowwise and self.panels
                    assert b.chunk in (2048, 4096, 6144) and not self.local_w2
                elif self.short_lag:
                    assert rows == 128 and self.local_w2 and self.panels and self.rowwise and self.helper_down
                else:
                    assert (self.streaming or not self.entry) and self.rowwise and self.panels
                assert self.publish_rows in (2, 4, 8) and rows % 64 == 0 and len(self.senders) == 2
                assert self.pull_rows % self.publish_rows == 0
            cbs.append(cb(self.sender_grid, [15], max(12, 6 * self.pull_rows), BF16))
            if self.tp_profile:
                cbs.extend(cb(self.sender_grid, [i], 1, BF16) for i in (51, 55))
            sems.append(ttnn.SemaphoreDescriptor(id=5, core_ranges=self.reserved, initial_value=0))
            tensors.insert(0, self.partial)
        if self.x_workers:
            # X lives on the W1 grid. Helpers only need a pointer to
            # the base of the scan workers' CB52 for W2 operand reads.
            cbs.insert(0, cb(self.reserved, [52], 1, BF16))
            if self.local_x is not None:
                cbs.insert(0, cb(self.local_x, [52], 3 * self.depth, BF16))
        elif self.local_x is not None:
            # Allocate before any per-role buffers to give both roles the same address.
            # Adjacent DSA projections need a 32-row tilization buffer
            # on W1 even though CB4 only holds 12 or 16 rows per helper.
            depth = 32 if self.next_entry else self.depth
            if self.dsa_tiled_up is not None:
                # W1 reads tiles from CB2. CB52 only needs the 12 X rows
                # per entry helper and 16 normalized rows per LayerNorm.
                depth = 16
            cbs.insert(0, cb(self.reserved.merge(self.local_x), [52], 3 * depth, BF16))
        if self.dsa_tiled_up is not None:
            assert self.next_entry and self.local_x is not None and rows == 384
            # CB2 starts at the same address on all producers and consumers.
            # It holds immutable tiles on entry and norm, two slices on W1.
            cbs.insert(0, cb(self.local_x.merge(self.dsa_tiled_up), [2], 48, BF16))
            cbs.insert(2, cb(self.local_x, [14], 16, BF16))
        if self.tiled is not None:
            tensors.insert(0, self.tiled)
        if self.profile is not None:
            cbs.append(cb(grid, [51], 1, BF16))
            tensors.insert(0, self.profile)
        return kernels, cbs, sems, tensors

    def bind(self, parts, tensors):
        """Include descriptor fragments of the form kernels, CBs, semaphores, tensors."""
        b = self.exchange
        kernels, cbs, sems, io = self.parts()
        inputs = list(tensors)
        sems.extend(self.sync.semaphores())
        for k, c, s, t in parts:
            kernels.extend(k)
            cbs.extend(c)
            sems.extend(s)
            inputs.extend(t)
        inputs.extend(io)

        def build():
            return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)

        if self.exit:
            stream_flags = [("NEMO_GDP_STREAM", "1")] if self.streaming else []
            program = ttnn.MeshProgramDescriptor()
            if self.heartbeat_lead:
                stream_flags.append(("NEMO_HEARTBEAT_LEAD", str(self.heartbeat_lead)))
            if self.dsa_static_tp:
                stream_flags.append(("DSA_STATIC_TP", "1"))
            if self.causal_tp:
                stream_flags.append(("NEMO_GDP_CAUSAL_TP", "1"))
            if self.tp_headers:
                stream_flags.append(("NEMO_GDP_HEADERS", "1"))
            if self.tp_duplex:
                stream_flags.append(("NEMO_GDP_DUPLEX", "1"))
            destinations = coords(self.mesh, self.helpers)
            if self.local_w2:
                stream_flags.append(("NEMO_LOCAL_W2", "1"))
                # W2 writers and both pullers use the same rank-ordered
                # receive slot as the fabric sender. Bind after the copy.
                local = [i for i, k in enumerate(kernels) if ("NEMO_LOCAL_W2", "1") in k.defines]
                assert len(local) == 2
            profile_args = []
            if self.tp_profile:
                stream_flags.append(("NEMO_PROFILE", str(self.profile.buffer_address())))
                stream_flags.extend(cadence(self.profile))
                profile_args = ttnn.TensorAccessorArgs(self.profile).get_compile_time_args()
            batch_flag = "NEMO_GDP_PUBLISH" if self.streaming else "NEMO_DSA_PUBLISH"
            for rank in range(4):
                pos = ttnn.MeshCoordinate(0, rank)
                descriptor = build()
                if self.local_w2:
                    for i in local:
                        descriptor.kernels[i].common_runtime_args = [rank, *destinations]
                for link, core in enumerate(self.senders):
                    sx = self.mesh.worker_core_from_logical_core(core)
                    args = ttnn.RuntimeArgs()
                    args[core.x][core.y] = [
                        rank,
                        256 if self.dsa_first256 else self.rows,
                        ttnn.get_global_semaphore_address(b.barrier),
                        sx.x,
                        sx.y,
                        *destinations,
                    ]
                    kernel = ttnn.KernelDescriptor(
                        kernel_source=str(HERE / "connection" / "publish.cpp"),
                        core_ranges=core_set([core]),
                        compile_time_args=[len(destinations), b.chunk, link, len(self.senders), *profile_args],
                        runtime_args=args,
                        defines=stream_flags
                        + ([("NEMO_ROW_READY", "1")] if self.rowwise else [])
                        + ([(batch_flag, str(self.publish_rows))] if self.publish_rows > 1 else []),
                        config=ttnn.WriterConfigDescriptor(),
                    )
                    Port(self.mesh, core)._add_sender(pos, descriptor, kernel, link)
                program[ttnn.MeshCoordinateRange(pos, pos)] = descriptor
        else:
            program = build()

        def run():
            # Keep the persistent semaphore alive for every launch.
            if b.barrier is not None:
                ttnn.generic_op(inputs, program)

        return run
