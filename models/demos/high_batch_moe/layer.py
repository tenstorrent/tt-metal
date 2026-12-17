# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""High-batch Galaxy MoE. A plan owns the buffers of one in-flight layer."""
import torch

import ttnn

from . import common, config, ep, head, schedule, shared, stream, tree, weights


def device_params():
    router = ttnn._ttnn.fabric.FabricRouterConfig()
    router.max_packet_payload_size_bytes = config.PAYLOAD
    return dict(
        fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY, fabric_router_config=router, trace_region_size=64 << 20
    )


def empty(mesh, shape, dtype=ttnn.bfloat16):
    return ttnn.empty(
        shape, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


class MoE:
    def __init__(self, mesh, tokens_per_chip, method="WS", bits=4, *, striped=False):
        if striped and method != "WS":
            raise ValueError("Only WS has both torus cycles available")
        n = tokens_per_chip
        c = {"WS": 1, "EP4WS8": 4, "EP8WS4": 8, "EP32": 32}[method]
        if tuple(mesh.shape) != (8, 4) or bits not in (4, 8) or not 160 <= n <= 31250:
            raise ValueError("Expected an 8x4 mesh, 4 or 8 bit weights and 160..31250 tokens per chip")
        if c == 32 and n > 3488:
            raise ValueError("EP32 accepts at most 3488 tokens per chip")
        self.mesh, self.c, self.traces = mesh, c, []
        eight = bits == 8
        dt = ttnn.bfloat16 if eight else ttnn.bfloat8_b
        wd = ttnn.bfloat8_b if eight else ttnn.bfloat4_b
        self.lc = lc = config.LayerConfig(T=n) if c == 1 else ep.EPConfig(T=n, C=c)
        if c == 32 and n in (1216, 2400):
            lc.SP = 1248  # Keep each dispatch piece within one or two calls.
        hybrid = c in (4, 8)
        if hybrid and lc.TX * c > 1 << 17:
            raise ValueError("EP group exceeds the 17-bit token index")
        rows = lc.TX * c if hybrid else n * c
        self.cfg = cfg = config.GroupConfig(
            nexp=640 // c, T=rows, MMAX=3072 if c == 32 else rows, x_dt=dt, h_dt=dt, NS=4 if eight else 5, w_dt=wd
        )
        kw = dict(fk_tl=8, fk_x_ring=2 if eight else 3, fk_xst=4 if eight else 8)
        if c == 4 and eight and n == 31250:
            # At 1M the hub reads three K blocks and a spare worker reads two.
            kw.update(hub_x=True, fk_feed=True, fk_t4_reads=16, fk_feed_reads=12)
        if c == 32:
            sc = config.stationary_stream(
                (8, 4),
                fk_fixed_reads=True,
                slots="any,any" if eight else "any,any,any,any",
                CHT=5 if eight else 10,
                fk_t4_reads=32,
                **kw,
            )
        else:
            if hybrid:
                sc = config.StreamConfig(
                    cycles=ep.column_cycles(mesh, lc),
                    subcycles=True,
                    oneway=True,
                    slots="d0,d0,any,any",
                    nbuf=3,
                    oside=1,
                    **kw,
                )
            else:
                sc = config.torus_stream(
                    (8, 4), oneway=eight, striped=striped, nbuf=3, mux_rows=((1, 3), (6, 7), (1, 3), (6, 7)), **kw
                )
            if eight:
                sc = config.bfp8_stream(sc)
            if not hybrid:
                sc = stream.fit_mux_rows(mesh, sc)
        self.sc = sc
        self.placement = stream.lane_placement(mesh, cfg, sc)
        precision = dict(w_dt=cfg.w_dt, x_dt=cfg.x_dt, h_dt=cfg.h_dt, fidelity=cfg.math_fidelity)
        if eight:
            # Resident BFP8 weights leave room for two BF16 H rows and four X blocks.
            precision.update(NS=2, NX=4)
        self.y = empty(mesh, [n, lc.H])
        self.bar = ttnn.zeros([1, 1, 32, 32], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
        if c > 1:
            self.res = ep.dispatch_resources(mesh, lc)
            self.hout = ep.head_outputs(mesh, lc)
            self.xbuf = empty(mesh, [1, 1, ep.x_rows(lc, 32), lc.H])
        else:
            self.hout = head.head_outputs(mesh, lc)
        if hybrid:
            self.table, pos = ep.lane_tables(mesh, cfg, sc)
            self.scfg = shared.SharedConfig(**precision, T=n, S=c + 1, KSH=c, avoid=tuple(ep.port_cores_xy(self.res)))
            self._init_hybrid(pos)
        else:
            self.table = schedule.make_tables((8, 4), cfg, sc)
            self.scfg = shared.SharedConfig(**precision, T=n, S=lc.K, KSH=lc.K, row0=2)
            self.result = ttnn.zeros(
                [n * lc.K + 16, lc.H],
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            if c == 32:
                self._init_tree()
            else:
                self.east = {rc: stream.east_lanes(sc, pm) for rc, pm in self.placement.items()}
                self._barrier((0, 1))
        self.tab = schedule.tables_tensor(mesh, self.table["tabs"])
        rank = lambda i: {1: 0, 4: i % 4, 8: i // 4, 32: i}[c]
        self.owners = [[e + cfg.nexp * rank(i) for e in group] for i, group in enumerate(self.table["own"])]
        assert sorted(sum(self.owners, [])) == list(range(640))

    def pack(self, gate, up, down):
        """Pack CPU weights in global expert order. Gate/up are [640,H,I], down is [640,I,H]."""
        h, i = self.lc.H, self.lc.I
        if gate.shape != (640, h, i) or up.shape != gate.shape or down.shape != (640, i, h):
            raise ValueError("Invalid routed expert dimensions")
        packed = torch.empty((32, 20 * 3 * h * i // 32, 32), dtype=torch.bfloat16)
        for out, ids in zip(packed, self.owners):
            out.copy_(weights.slice_layout(self.cfg, self.sc.CHT, gate[ids], up[ids], down[ids]))
        return ttnn.from_torch(
            packed.flatten(0, 1),
            dtype=self.cfg.w_dt,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )

    def bind(self, router, shared_gate, shared_up, shared_down, packed):
        """Bind CPU router and shared weights, plus routed device weights from pack()."""
        h, i = self.lc.H, self.lc.IS
        if (
            router.shape != (h, 640)
            or shared_gate.shape != (h, i)
            or shared_up.shape != (h, i)
            or shared_down.shape != (i, h)
        ):
            raise ValueError("Invalid router or shared expert dimensions")
        self._validate(packed, (20 * 3 * h * 640 // 32, 32), self.cfg.w_dt, ttnn.TILE_LAYOUT)
        if self.traces:
            raise RuntimeError("Release traces before replacing weights")
        self.wr, self.ids = head.router_inputs(self.mesh, router)
        self.w13, self.w2 = shared.shared_weights(self.mesh, self.scfg, shared_gate, shared_up, shared_down)
        self.packed = packed

    def _barrier(self, axes):
        t = self.bar
        for axis in axes:
            g = ttnn.all_gather(t, 3, cluster_axis=axis, num_links=1, topology=ttnn.Topology.Ring)
            if t is not self.bar:
                ttnn.deallocate(t)
            t = g
        ttnn.deallocate(t)

    def _launch(self, build, axes=(), keep=()):
        # A neighbour may start writing as soon as it clears the barrier. Protect
        # the cleared state while the collective borrows the rest of L1.
        with common.allocations() as pending:
            b = build()
        common.zero_pending(pending)
        if axes:

            def state(io):
                return [t for t in io if t.dtype == ttnn.uint32 and t.memory_config().buffer_type == ttnn.BufferType.L1]

            held = state(b[1])
            addresses = [t.buffer_address() for t in held]
            common.free_l1(b[1], held)
            self._barrier(axes)
            common.free_l1(held, keep)
            del b
            b = build()
            if addresses != [t.buffer_address() for t in state(b[1])]:
                raise RuntimeError("L1 state moved across fabric barrier")
        common.submit(b, keep)

    def _experts(self, x, idx, counts, dest, out, fence_row, axes):
        self._launch(
            lambda: stream.build_stream_fk(
                self.mesh, self.cfg, self.sc, x, idx, counts, self.packed, out, self.tab, self.table, dest, fence_row
            ),
            axes,
        )

    def _fold(self):
        common.submit(
            shared.build_fold(
                self.mesh,
                self.scfg,
                self.lc.K,
                self.x,
                self.w13,
                self.w2,
                self.result,
                self.hout["w"],
                self.y,
                self.hout["fence_t"],
            )
        )

    def _ws(self):
        h = self.hout
        common.submit(head.build_head(self.mesh, self.lc, self.x, self.wr, self.ids, h, self.east))
        self._experts(self.x, h["idx_t"], h["counts_t"], h["dest_t"], self.result, self.lc.T * self.lc.K, (0, 1))
        self._fold()

    def _init_hybrid(self, pos):
        m, l = self.mesh, self.lc
        self.pos = ep.pos_tensor(m, pos)
        self.grp = ep.grp_tensor(m, l)
        self.lo = ep.lists_outputs(m, l)
        self.lo["trace_relay"] = empty(m, [(8 if l.C == 8 else 2) * l.TX, l.H + 32])
        self.o, self.partial = ep.o_tensor(m, l), ep.p_tensor(m, l)
        self.fence = empty(m, [16, 16], ttnn.uint32)
        self.sides = ep.expert_side_masks(m, self.table, 4, self.placement, self.sc)
        self.axis = 1 if l.C == 8 else 0
        self.mgr = None
        with common.allocations() as pending:
            self.counters = ep.counters_tensor(m, l)
        common.zero_pending(pending)
        self._barrier((0,))
        self._barrier((1,))

    def _route(self):
        dev = dict(x_rm=self.x, wrT=self.wr, ids_t=self.ids)
        common.submit(ep.head_program(self.mesh, self.lc, dev, self.hout))

    def _front(self):
        self._route()
        ttnn.all_gather(self.hout["w"], 0, cluster_axis=1 - self.axis, output_tensor=self.grp)
        common.submit(ep.local_rows(self.mesh, self.lc, self.x, self.xbuf))

    def _middle(self, capture):
        mesh, lc, sc = self.mesh, self.lc, self.scfg
        dispatch = (lc, self.xbuf, self.hout["route_pieces"], self.res, 32)
        if self.mgr is None:
            # Initialize dispatch's persistent words before switching allocators.
            ep.dispatch(*dispatch)
            ttnn.synchronize_device(mesh)
            self.mgr = ep.port_subdevices(mesh, self.res)[0]
        sh = shared.build_shared(mesh, sc, self.x, self.w13, self.w2, self.partial)
        cores = [c for rect, _, _ in shared.clusters(mesh, sc) for c in rect]
        # List construction follows the shared expert on the same workers. Reuse
        # its two dead rings for scratch while the ports finish dispatch.
        xr, hr = sh[1][3:5]
        arena = (
            xr.buffer_address(),
            sc.NX * sc.BK * common.TILE_BYTES[sc.x_dt],
            hr.buffer_address(),
            sc.NS * sc.KTD * common.TILE_BYTES[sc.h_dt],
        )
        ls = ep.build_lists(mesh, lc, self.grp, self.pos, self.lo, cores=cores, arena=arena)

        def body():
            ttnn.generic_op(sh[1], sh[0])
            # Lists wait for the shared expert. Queueing them too early stalls later
            # dispatch calls. The longer HiFi2 shared path benefits from a later handoff.
            if lc.C == 8:
                point = (lc.KP + 1) // 2
            elif sc.w_dt == ttnn.bfloat8_b and lc.KP >= 8:
                point = lc.KP - lc.KP // 8
            else:
                point = (2 * lc.KP + 2) // 3
            ep.dispatch(*dispatch, after=point, submit=lambda: ttnn.generic_op(ls[1], ls[0]))

        mesh.load_sub_device_manager(self.mgr)
        try:
            self._phase(body, capture)
        finally:
            mesh.clear_loaded_sub_device_manager()
            common.free_l1(ls[1])
            common.free_l1(sh[1])

    def _tail(self):
        lo = self.lo
        x = ttnn.reshape(self.xbuf, [self.xbuf.shape[-2], self.lc.H])
        self._experts(x, lo["idx"], lo["counts"], lo["dest"], self.o, ep.o_pages(self.lc), (self.axis,))

        def combine():
            return ep.build_combine(
                self.mesh,
                self.lc,
                self.res,
                lo,
                self.o,
                self.partial,
                self.counters,
                self.fence,
                self.sides,
                (self.hout["w"], lo["rcounts"], self.y),
            )

        self._launch(combine, (1 - self.axis,), [self.counters])

    def _phase(self, body, capture):
        if capture:
            trace = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        try:
            body()
        finally:
            if capture:
                ttnn.end_trace_capture(self.mesh, trace, cq_id=0)
                self.traces.append(trace)

    def _run(self, capture=False):
        if self.c in (4, 8):
            self._phase(self._front, capture)
            self._middle(capture)
            self._phase(self._tail, capture)
        else:
            self._phase(self._ws if self.c == 1 else self._tree, capture)
        return self.y

    def _validate(self, tensor, shape, dtype, layout):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != dtype
            or tensor.layout != layout
            or tensor.memory_config().buffer_type != ttnn.BufferType.DRAM
            or tensor.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        ):
            raise ValueError(f"Expected {shape} {dtype} {layout} in interleaved DRAM on each chip")

    def forward(self, x):
        self._validate(x, (self.lc.TX, self.lc.H), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        if self.traces:
            raise RuntimeError("Release traces before changing buffers")
        self.x = x
        return self._run()

    def capture(self, x):
        """Warm and record with a stable device input address."""
        self.forward(x)
        ttnn.synchronize_device(self.mesh)
        # The first dispatch allocates persistent semaphores. Warm the
        # programs whose L1 addresses changed before recording them.
        if self.c > 1:
            self._run()
            ttnn.synchronize_device(self.mesh)
        try:
            self._run(capture=True)
        except Exception:
            self.release()
            raise

    def replay(self):
        if not self.traces:
            raise RuntimeError("Call capture first")
        for index, trace in enumerate(self.traces):
            middle = index == 1
            if middle:
                self.mesh.load_sub_device_manager(self.mgr)
            try:
                ttnn.execute_trace(self.mesh, trace, cq_id=0, blocking=False)
            finally:
                if middle:
                    self.mesh.clear_loaded_sub_device_manager()
        return self.y

    def release(self):
        if self.traces:
            ttnn.synchronize_device(self.mesh)
            for i, trace in enumerate(self.traces):
                if i == 1:
                    self.mesh.load_sub_device_manager(self.mgr)
                try:
                    ttnn.release_trace(self.mesh, trace)
                finally:
                    if i == 1:
                        self.mesh.clear_loaded_sub_device_manager()
            self.traces.clear()
        if getattr(self, "mgr", None) is not None:
            self.mesh.remove_sub_device_manager(self.mgr)
            self.mgr = None

    def _init_tree(self):
        m, l = self.mesh, self.lc
        tx = l.TX

        def alloc(*shape):
            return empty(m, list(shape), ttnn.uint32)

        self.grp = ep.grp_tensor(m, l)
        self.row = alloc(4 * tx // 32, 1024)
        self.idx, self.dest = alloc(tree.E, tree.M), alloc(tree.E, tree.M)
        self.counts, self.back = alloc(1, tree.E), alloc(32, tx + 16)
        self.gates = alloc(tx, 16)
        self.fence = alloc(16, 16)
        self.o = empty(m, [32 * tx + 32, l.H])
        self.pages = (tx + 63) // 64 if tx <= 2432 else (tx + 79) // 80
        self.status = alloc(32 + tree.E + 8, 16)
        self.meta = alloc(8 * self.pages, 1024)
        self.lookup = tree.shard(m, tree.span_tables(tree.ring))
        self.ports = tree.ports(m, self.res)
        pcs = {tuple(v[:2]) for v in self.ports.values()}
        self.gate, self.home = [p for p in common.end_cores(m) if p not in pcs][:2]
        with common.allocations() as pending:
            self.counters = common.sharded_l1(
                m, sorted(pcs | {self.gate, self.home}), [65, 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
            )
        common.zero_pending(pending)

    def _tree(self):
        m, l = self.mesh, self.lc
        self._route()
        ttnn.all_gather(self.hout["w"], 0, cluster_axis=1, output_tensor=self.row)
        ttnn.all_gather(self.row, 0, cluster_axis=0, output_tensor=self.grp)
        tensors = [self.grp, self.x, self.xbuf, self.idx, self.dest, self.counts, self.back, self.gates]
        common.submit(tree.lists(m, l, tensors, self.meta, self.lookup, self.pages, self.status))
        ep.dispatch(l, self.xbuf, self.hout["route_pieces"], self.res, 32)
        self._experts(self.xbuf, self.idx, self.counts, self.dest, self.o, 32 * l.TX + 8, ())
        common.submit(
            tree.tree_program(
                m,
                l,
                self.res,
                self.o,
                self.back,
                self.result,
                self.meta,
                self.gate,
                self.home,
                self.counters,
                self.ports,
                self.pages,
            ),
            [self.counters],
        )
        common.submit(
            shared.build_fold(m, self.scfg, l.K, self.x, self.w13, self.w2, self.result, self.gates, self.y, self.fence)
        )

    def check_capacity(self):
        """Synchronize and check the last routing result before consuming it."""
        if self.c == 1:
            return
        status = self.status if self.c == 32 else self.lo["rcounts"]
        for chip, tensor in enumerate(ttnn.get_device_tensors(status)):
            data = ttnn.to_torch(tensor).long() & 0xFFFFFFFF
            if self.c == 32:
                failed = data[:, 0].any()
            else:
                used = data.flatten()
                n = self.lc.EPC
                failed = used[n] >= ep.o_rows(self.lc) or (used[:n] == 0xFFFFFFFF).any()
            if failed:
                raise RuntimeError(f"Routing capacity exceeded on chip {chip}. Discard output and use WS.")
