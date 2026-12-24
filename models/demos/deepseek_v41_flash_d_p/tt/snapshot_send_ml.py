# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""rf-pstep2 (DSV41_RFP2_APC_HALO=2): the owner-only snapshot send of MANY layers in ONE program.

snapshot_send.SnapshotSend moves one layer's 4 ring blocks a call (P.65's dynamic program: ~30-70 us a call, latency-bound: a block crosses
the broadcast tree hop by hop, store-and-forward through each relay chip's slab). ``SnapshotSendML`` runs the same tree for ``nl`` layers in
one program: the home and port kernels loop over the layers of a per-call table (DRAM, uint32 rows [ring address, page0, packed ring rows,
packed codes]), so the hops of successive layers pipeline and the program's fixed cost is paid once.

Ordering (why one arrival counter a block is enough): every layer of a call has the SAME 4 block codes (``__call__`` refuses otherwise),
so block b of every layer reaches a chip from the same parent port core over the same fabric connection, in layer order (one sender, one
connection: FIFO); the home waits for its counter to reach (layers of b seen so far + 1), relays in layer order, and takes the call's
arrivals back at the end (an atomic add of -count). The port cores count the home's relay signals the same way. The arrival counters are
this instance's own global semaphores (never P's served-snapshot sends'), so only this instance's calls share them, and two calls are
separated by a P chunk (its CCLs: no chip runs a whole call ahead of a receiver).

Data movement only: every row is a ring row of its owner (or each chip's own copy of a local block, or zeros), as SnapshotSend writes it.
"""

from __future__ import annotations

import torch

import ttnn

from .snapshot_send import _TREE_CODE, BLOCKS, BROWS, DIRS, HOME, SnapshotSend, _geom

ROW_WORDS = 8  # a table row: [ring address, page0, packed ring rows, packed codes, 0 x 4] (32 B pages)

_HOME_ML = (
    r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/bringup/prepared_program/device/kernels/pp_scalars.hpp"
"""
    + _TREE_CODE
    + r"""
constexpr uint32_t PAGE = get_compile_time_arg_val(0);
constexpr uint32_t NLMAX = get_compile_time_arg_val(1);
constexpr uint32_t NB = 4;
constexpr uint32_t BR = 32;
constexpr uint32_t RW = 8;  // words a table row (DRAM page 32 B; in L1 each row at a 64 B stride: DRAM reads keep 64 B alignment)
constexpr auto g_args = TensorAccessorArgs<2>();
constexpr auto s_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
constexpr auto t_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();

void kernel_main() {
    PP_RESOLVE_SCALARS();  // (indirect values: use_ov / rrp / codes from the chunk scalar table; empty otherwise)
    // [table, slab, ring0 (geometry only), use_ov, rrp_ov, cp_ov, mr, mc, R, C, wx, wy, sem0..3, nports, (px, py, nr, nc) x nports]
    // (use_ov 1: every layer's packed ring rows / codes are rrp_ov / cp_ov, not the table's: a traced chunk's per-chunk values)
    const uint32_t table = get_arg_val<uint32_t>(0);
    const uint32_t slab = get_arg_val<uint32_t>(1);
    const uint32_t use_ov = get_arg_val<uint32_t>(3), rrp_ov = get_arg_val<uint32_t>(4), cp_ov = get_arg_val<uint32_t>(5);
    const uint32_t mr = get_arg_val<uint32_t>(6), mc = get_arg_val<uint32_t>(7);
    const uint32_t R = get_arg_val<uint32_t>(8), C = get_arg_val<uint32_t>(9);
    const uint32_t wx = get_arg_val<uint32_t>(10), wy = get_arg_val<uint32_t>(11);
    const uint32_t nports = get_arg_val<uint32_t>(16);
    const uint32_t me = mr * C + mc;
    const auto S = TensorAccessor(s_args, slab, PAGE);
    const auto T = TensorAccessor(t_args, table, RW * 4);
    const uint32_t tab = (get_write_ptr(0) + 63) & ~63u;           // (NLMAX + 1) rows of RW words
    const uint32_t buf = (tab + (NLMAX + 1) * 64 + 63) & ~63u;  // BR rows
    const uint32_t zbuf = buf + BR * PAGE;                          // one zero row
    noc_async_read(T.get_noc_addr(0), tab, RW * 4);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* tw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tab);
    const uint32_t nl = tw[0] < NLMAX ? tw[0] : NLMAX;
    for (uint32_t l = 0; l < nl; ++l) {
        noc_async_read(T.get_noc_addr(1 + l), tab + (1 + l) * 64, RW * 4);
    }
    noc_async_read_barrier();
    bool zeroed = false;
    uint32_t seen[NB] = {0, 0, 0, 0};
    for (uint32_t l = 0; l < nl; ++l) {
        volatile tt_l1_ptr uint32_t* row = tw + (1 + l) * 16;
        const auto G = TensorAccessor(g_args, row[0], PAGE);
        const uint32_t page0 = row[1], rrp = use_ov ? rrp_ov : row[2], cp = use_ov ? cp_ov : row[3];
        uint32_t kind[NB], codes[NB];
        for (uint32_t b = 0; b < NB; ++b) {
            codes[b] = snap_code(cp, b);
            kind[b] = codes[b] == CODE_ZERO ? 0 : (codes[b] == CODE_LOCAL || codes[b] == me) ? 1 : 2;
            if (kind[b] == 0) {
                if (!zeroed) {
                    volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zbuf);
                    for (uint32_t i = 0; i < PAGE / 4; ++i) {
                        z[i] = 0;
                    }
                    zeroed = true;
                }
                for (uint32_t i = 0; i < BR; ++i) {
                    noc_async_write(zbuf, S.get_noc_addr(page0 + b * BR + i), PAGE);
                }
            } else if (kind[b] == 1) {
                const uint32_t rr = (rrp >> (8 * b)) & 0xFFu;
                for (uint32_t i = 0; i < BR; ++i) {
                    noc_async_read(G.get_noc_addr(rr + i), buf + i * PAGE, PAGE);
                }
                noc_async_read_barrier();
                for (uint32_t i = 0; i < BR; ++i) {
                    noc_async_write(buf + i * PAGE, S.get_noc_addr(page0 + b * BR + i), PAGE);
                }
                noc_async_write_barrier();  // (buf is reused by the next block)
            }
        }
        for (uint32_t b = 0; b < NB; ++b) {
            if (kind[b] != 2) {
                continue;
            }
            const uint32_t code = codes[b];
            volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(12 + b));
            seen[b] += 1;
            noc_semaphore_wait_min(arrived, seen[b]);  // (FIFO per block: the seen[b]-th arrival is layer l's)
            for (uint32_t k = 0; k < nports; ++k) {
                const uint32_t nr = get_arg_val<uint32_t>(19 + 4 * k), nc = get_arg_val<uint32_t>(20 + 4 * k);
                if (snap_child(code, mr, mc, nr, nc, R, C, wx, wy)) {
                    const uint32_t px = get_arg_val<uint32_t>(17 + 4 * k);
                    const uint32_t py = get_arg_val<uint32_t>(18 + 4 * k);
                    noc_semaphore_inc(get_noc_addr(px, py, get_semaphore(b)), 1);
                }
            }
        }
    }
    noc_async_write_barrier();
    for (uint32_t b = 0; b < NB; ++b) {
        if (seen[b]) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(12 + b)), 0u - seen[b]);
        }
    }
    noc_async_atomic_barrier();
}
"""
)

_PORT_ML = (
    r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/bringup/prepared_program/device/kernels/pp_scalars.hpp"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
using namespace tt::tt_fabric;
"""
    + _TREE_CODE
    + r"""
constexpr uint32_t PAGE = get_compile_time_arg_val(0);
constexpr uint32_t K = get_compile_time_arg_val(1);
constexpr uint32_t NLMAX = get_compile_time_arg_val(2);
constexpr uint32_t NB = 4;
constexpr uint32_t BR = 32;
constexpr uint32_t RW = 8;
constexpr auto g_args = TensorAccessorArgs<3>();
constexpr auto s_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
constexpr auto t_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();

void kernel_main() {
    PP_RESOLVE_SCALARS();
    // [table, slab, ring0 (geometry only), use_ov, rrp_ov, cp_ov, mr, mc, R, C, wx, wy, nr, nc, sem0..3, hx, hy, mesh_id, chip_id, conn..]
    size_t a = 0;
    const uint32_t table = get_arg_val<uint32_t>(a++);
    const uint32_t slab = get_arg_val<uint32_t>(a++);
    a++;
    const uint32_t use_ov = get_arg_val<uint32_t>(a++);
    const uint32_t rrp_ov = get_arg_val<uint32_t>(a++);
    const uint32_t cp_ov = get_arg_val<uint32_t>(a++);
    const uint32_t mr = get_arg_val<uint32_t>(a++), mc = get_arg_val<uint32_t>(a++);
    const uint32_t R = get_arg_val<uint32_t>(a++), C = get_arg_val<uint32_t>(a++);
    const uint32_t wx = get_arg_val<uint32_t>(a++), wy = get_arg_val<uint32_t>(a++);
    const uint32_t nr = get_arg_val<uint32_t>(a++), nc = get_arg_val<uint32_t>(a++);
    uint32_t sem[NB];
    for (uint32_t b = 0; b < NB; ++b) {
        sem[b] = get_arg_val<uint32_t>(a++);
    }
    const uint32_t hx = get_arg_val<uint32_t>(a++);
    const uint32_t hy = get_arg_val<uint32_t>(a++);
    const uint16_t mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t me = mr * C + mc;
    const auto S = TensorAccessor(s_args, slab, PAGE);
    const auto T = TensorAccessor(t_args, table, RW * 4);
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    const uint32_t tab = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t buf = (tab + (NLMAX + 1) * 64 + 63) & ~63u;
    noc_async_read(T.get_noc_addr(0), tab, RW * 4);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* tw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tab);
    const uint32_t nl = tw[0] < NLMAX ? tw[0] : NLMAX;
    for (uint32_t l = 0; l < nl; ++l) {
        noc_async_read(T.get_noc_addr(1 + l), tab + (1 + l) * 64, RW * 4);
    }
    noc_async_read_barrier();
    bool busy = false;  // (a port with no block this call never touches its fabric connection)
    for (uint32_t l = 0; l < nl && !busy; ++l) {
        const uint32_t cp = use_ov ? cp_ov : tw[(1 + l) * 16 + 3];
        for (uint32_t b = 0; b < NB; ++b) {
            const uint32_t code = snap_code(cp, b);
            busy = busy || (code != CODE_ZERO && code != CODE_LOCAL && snap_child(code, mr, mc, nr, nc, R, C, wx, wy));
        }
    }
    if (!busy) {
        return;
    }
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::allocate_header();
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0))
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)fabric_set_unicast_route<false>(reinterpret_cast<volatile tt_l1_ptr LowLatencyPacketHeader*>(hdr), 1);
#endif
    conn.open();
    uint32_t used[NB] = {0, 0, 0, 0};
    for (uint32_t l = 0; l < nl; ++l) {
        volatile tt_l1_ptr uint32_t* row = tw + (1 + l) * 16;
        const auto G = TensorAccessor(g_args, row[0], PAGE);
        const uint32_t page0 = row[1], rrp = use_ov ? rrp_ov : row[2], cp = use_ov ? cp_ov : row[3];
        for (uint32_t b = 0; b < NB; ++b) {
            const uint32_t code = snap_code(cp, b);
            if (code == CODE_ZERO || code == CODE_LOCAL || !snap_child(code, mr, mc, nr, nc, R, C, wx, wy)) {
                continue;
            }
            const bool own = code == me;
            if (!own) {
                volatile tt_l1_ptr uint32_t* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(b));
                used[b] += 1;
                noc_semaphore_wait_min(flag, used[b]);  // (the home's used[b]-th relay signal: layer l's block b is in my slab)
            }
            const uint32_t rr = (rrp >> (8 * b)) & 0xFFu;
            const uint32_t p0 = page0 + b * BR;
            for (uint32_t i = 0; i < BR; ++i) {
                noc_async_read(own ? G.get_noc_addr(rr + i) : S.get_noc_addr(p0 + i), buf + i * PAGE, PAGE);
            }
            noc_async_read_barrier();
            const uint64_t arrival = get_noc_addr(hx, hy, sem[b]);
            for (uint32_t i = 0; i < BR; i += K) {
                const uint64_t dst = S.get_noc_addr(p0 + i);
                const bool run = (K > 1) && (S.get_noc_addr(p0 + i + K - 1) == dst + (K - 1) * PAGE);
                const uint32_t n = run ? K : 1;
                for (uint32_t j = 0; j < K; j += n) {
                    const uint64_t d = run ? dst : S.get_noc_addr(p0 + i + j);
                    const uint32_t bytes = n * PAGE;
                    if (i + j + n == BR) {
                        hdr->to_noc_fused_unicast_write_atomic_inc(NocUnicastAtomicIncFusedCommandHeader{d, arrival, 1, true}, bytes);
                    } else {
                        hdr->to_noc_unicast_write(NocUnicastCommandHeader{d}, bytes);
                    }
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(buf + (i + j) * PAGE, bytes, reinterpret_cast<uint32_t>(hdr));
                    noc_async_writes_flushed();
                }
            }
        }
    }
    conn.close();
    for (uint32_t b = 0; b < NB; ++b) {
        if (used[b]) {
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(b)), 0);
        }
    }
}
"""
)


class SnapshotSendML(SnapshotSend):
    """``__call__(rings, slab, page0s, blocks)``: layer j's 4 blocks of ``rings[j]`` ([1, 1, 192, 512] bf16 ROW_MAJOR, one geometry)
    into slab pages [page0s[j], page0s[j] + 128); ``blocks`` the 4 (kind, ring row) of EVERY layer (one code pattern a call; the ring rows
    too: the layers' positions are the same). Its own global semaphores (SnapshotSend.__init__ makes a fresh set)."""

    def __init__(self, mesh, nl_max: int):
        super().__init__(mesh)
        self.nl_max = int(nl_max)
        self.table = ttnn.from_torch(
            torch.zeros((self.nl_max + 1, ROW_WORDS), dtype=torch.int32),
            device=mesh,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self._ml = {}

    def _build_ml(self, ring, slab):
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        hct = [self.page, self.nl_max] + acc(ring) + acc(slab) + acc(self.table)
        pct = [self.page, self.k, self.nl_max] + acc(ring) + acc(slab) + acc(self.table)
        io_head = [int(self.table.buffer_address()), int(slab.buffer_address()), int(ring.buffer_address()), 0, 0, 0]
        node = lambda ch: self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(*ch))  # noqa: E731
        dm = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
        )
        geo = [self.R, self.C, int(bool(self.wrap_x)), int(bool(self.wrap_y))]
        tab_b = (self.nl_max + 1) * 64 + 64
        md = ttnn.MeshProgramDescriptor()
        hc = ttnn.CoreCoord(*HOME)
        for r in range(self.R):
            for c in range(self.C):
                ds = sorted(DIRS.index(d) for d in self.chips[(r, c)])
                pcs = [ttnn.CoreCoord(HOME[0] + 1 + d, HOME[1]) for d in ds]
                all_crs = ttnn.CoreRangeSet([ttnn.CoreRange(x, x) for x in [hc] + pcs])
                hcrs = ttnn.CoreRangeSet([ttnn.CoreRange(hc, hc)])
                pcrs = ttnn.CoreRangeSet([ttnn.CoreRange(x, x) for x in pcs])
                prog = ttnn.ProgramDescriptor()
                hsz = tab_b + (BROWS + 1) * self.page + 64
                psz = tab_b + BROWS * self.page + 64
                prog.cbs = [
                    ttnn.CBDescriptor(
                        total_size=hsz,
                        core_ranges=hcrs,
                        format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint8, hsz)],
                    ),
                    ttnn.CBDescriptor(
                        total_size=psz,
                        core_ranges=pcrs,
                        format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint8, psz)],
                    ),
                ]
                prog.semaphores = [
                    ttnn.SemaphoreDescriptor(id=b, core_ranges=all_crs, initial_value=0) for b in range(BLOCKS)
                ]
                peers = [tuple(self.chips[(r, c)][DIRS[d]]["peer"]) for d in ds]
                hrt = ttnn.RuntimeArgs()
                hargs = io_head + [r, c] + geo + list(self.sem_addr) + [len(ds)]
                for d, pr in zip(ds, peers):
                    hargs += list(self.port_xy[d]) + [int(pr[0]), int(pr[1])]
                hrt[hc.x][hc.y] = hargs
                prt = ttnn.RuntimeArgs()
                for d, pc, pr in zip(ds, pcs, peers):
                    port = self.chips[(r, c)][DIRS[d]]
                    pn = node(pr)
                    args = io_head + [r, c] + geo + [int(pr[0]), int(pr[1])] + list(self.sem_addr)
                    args += [self.home_xy[0], self.home_xy[1], int(pn.mesh_id), int(pn.chip_id)]
                    args += list(ttnn.setup_fabric_connection(self.mesh, node((r, c)), pn, port["links"][0], prog, pc))
                    prt[pc.x][pc.y] = args
                prog.kernels = [
                    ttnn.KernelDescriptor(
                        kernel_source=_HOME_ML,
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=hcrs,
                        compile_time_args=hct,
                        runtime_args=hrt,
                        config=dm,
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=_PORT_ML,
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=pcrs,
                        compile_time_args=pct,
                        runtime_args=prt,
                        config=dm,
                    ),
                ]
                md[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = prog
        return md

    def new_table(self):
        """another per-call table (a test's second pattern in one trace; the program reads whichever io[0] is)"""
        return ttnn.from_torch(
            torch.zeros((self.nl_max + 1, ROW_WORDS), dtype=torch.int32),
            device=self.mesh,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def write_table(self, rings, page0s, blocks, table=None) -> None:
        rrp, cp = self.packed(blocks)
        n = len(rings)
        assert 0 < n <= self.nl_max and len(page0s) == n, (n, self.nl_max, len(page0s))
        t = torch.zeros((self.nl_max + 1, ROW_WORDS), dtype=torch.int64)
        t[0, 0] = n
        for j, (ring, p0) in enumerate(zip(rings, page0s)):
            t[1 + j, :4] = torch.tensor([int(ring.buffer_address()), int(p0), int(rrp), int(cp)])
        host = ttnn.from_torch(
            _as_i32(t),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        ttnn.copy_host_to_device_tensor(host, self.table if table is None else table)

    def __call__(self, rings, slab, page0s, blocks, table=None, write=True) -> None:
        """``table``: another table tensor (new_table) instead of the instance's; ``write`` False: the table already holds this call's
        rows (a traced replay)"""
        assert len(blocks) == BLOCKS, blocks
        ring0 = rings[0]
        g = _geom(ring0)
        assert all(_geom(r) == g for r in rings), "SnapshotSendML: one ring geometry a call"
        assert int(ring0.shape[-1]) == 512 and ring0.dtype == ttnn.bfloat16, (ring0.shape, ring0.dtype)
        assert int(slab.shape[-1]) == 512 and int(slab.shape[-2]) == BLOCKS * BROWS, slab.shape
        tab = self.table if table is None else table
        if write:
            self.write_table(rings, page0s, blocks, tab)
        io = [tab, slab, ring0]
        key = (g, _geom(slab))
        pp = self._ml.get(key)
        if pp is None:
            pp = self._ml[key] = ttnn.bringup.prepare_program(self._build_ml(ring0, slab), [self.table, slab, ring0])
        ttnn.bringup.run_prepared(pp, io)

    def call_ov(self, rings, slab, page0s, rrp, cp) -> bool:
        """P's served snapshots of many layers in one call, the 4 blocks' packed ring rows ``rrp`` and codes ``cp`` the same for every
        layer (ints, or indirect.Ind words of the chunk scalar table: a traced chunk's per-chunk values, as SnapshotSend.call_ind). The
        per-layer table (ring address, page0) depends only on the rings and the slab rows, so it is written once (eagerly) and kept; a
        table first asked inside a trace capture cannot be written -> False (the caller sends layer by layer)."""
        from .indirect import any_ind, split
        from .p_trace_set import capturing

        ring0 = rings[0]
        g = _geom(ring0)
        if not all(_geom(r) == g for r in rings) or len(rings) > self.nl_max:
            return False
        tkey = (
            tuple(int(r.buffer_address()) for r in rings),
            tuple(int(p) for p in page0s),
            int(slab.buffer_address()),
        )
        tabs = self.__dict__.setdefault("_tabs", {})
        tab = tabs.get(tkey)
        if tab is None:
            if capturing():
                return False
            tab = tabs[tkey] = self.new_table()
            self.write_table(rings, page0s, [("zero", 0)] * BLOCKS, tab)
        ind = any_ind((rrp, cp))
        key = ("ov", ind, g, _geom(slab))
        pp = self._ml.get(key)
        if pp is None:
            if capturing():
                return False
            md = self._build_ml(ring0, slab)
            slots = [(k, i) for k in (0, 1) for i in (3, 4, 5)]
            if ind:
                from .indirect import table as scalar_table

                pp = ttnn.bringup.prepare_program(
                    md,
                    [self.table, slab, ring0, scalar_table(self.mesh)],
                    slots,
                    indirect=list(range(6)),
                    scalar_table=3,
                )
            else:
                pp = ttnn.bringup.prepare_program(md, [self.table, slab, ring0], slots)
            self._ml[key] = pp
        if ind:
            from .indirect import table as scalar_table

            specs, affine = split([1, rrp, cp] * 2)
            ttnn.bringup.run_prepared(pp, [tab, slab, ring0, scalar_table(self.mesh)], specs, affine=affine)
        else:
            ttnn.bringup.run_prepared(pp, [tab, slab, ring0], [1, int(rrp), int(cp)] * 2)
        return True


def _as_i32(t: torch.Tensor) -> torch.Tensor:
    """uint32 words (addresses up to 2^32) as int32 bit patterns for ttnn.from_torch(dtype=uint32)"""
    t = t.to(torch.int64) & 0xFFFFFFFF
    return torch.where(t >= 2**31, t - 2**32, t).to(torch.int32)


def ml_for(mesh, nl: int, cls=None) -> "SnapshotSendML":
    """a P model's multi-layer snapshot send: a new SnapshotSendML (default), or with DSV41_RFP2_FINAL_SIZES the one of (mesh, nl) every
    P size shares (snapshot_send.share_across_sizes: its semaphores return to 0 after each call, _HOME_ML's -seen[b] add, and P runs one
    chunk at a time)"""
    from .snapshot_send import share_across_sizes, shared_instance

    cls = SnapshotSendML if cls is None else cls
    if share_across_sizes():
        return shared_instance("snap_ml", mesh, int(nl), lambda: cls(mesh, int(nl)))
    return cls(mesh, int(nl))
