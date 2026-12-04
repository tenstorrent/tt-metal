# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""WINDOW_KV_FORMAT=bfp8_tiles (P.18, owner 2026-10-30 A12): the window region's neighbour send.

Every chip holds its own window region (tt/attention.TtWindowAttention.region): [carry 128 | its own q_rows rows] as
bfloat8_b blocks of one tile row (32 rows) a page. Its own rows are its queries' positions; the carry is the 128
positions before them, which (q_rows >= 128) are the last 128 rows of the previous chip in sequence order
(chip-linear q = r TP + c, natural chunk order: tt/attention.WindowGeometry.query_offsets). One program per call:

    chip q < N - 1   its region pages [P0, P0 + 4) (its last 128 rows)  -> chip q + 1's region pages [0, 4)
    chip N - 1       its kept tail [0, 4) (the carry of chip 0: positions [start - 128, start))
                                                                         -> chip 0's region pages [0, 4); then its own
                     region pages [P0, P0 + 4) -> its kept tail (the next chunk's carry of chip 0)
    every chip       waits for the one arrival (the sender's last packet carries an atomic increment, issued after its
                     write landed) and takes it back (an atomic add of -1: a sender one call ahead keeps its increment)

One core per chip (logical (0, 0)), one fabric connection to the route's first hop (tt-metal's dimension-order routes,
torus wraps where the open fabric has them: tt/mesh_plan.route), packets of whole 64 B
lines of a page (the fabric's payload size), one in flight. No ready fence: a sender writes a receiver's region of
the same layer only, and a whole chunk later at the earliest: in the model every layer's MoE exchange orders a chip's
next write after the receiver's attention read of the last one (the region is per layer). Built once per (mesh, page
geometry); dispatched prepared (ttnn.bringup.prepare_program / run_prepared, OV-23): only the region's and the tail's
addresses change between calls (io tensors [region, tail]).

WINDOW_KV_FORMAT=bf16_tiles (P.26): the same send on a bf16 ROW_MAJOR region (one 1 KiB row a page): the carry is
128 pages (``carry_pages``), read B pages (B x 1 KiB <= 16 KiB) a NoC barrier into L1 before their packets go out
(``BATCH``; 1 for the 18496 B bfloat8_b block pages: the P.18 loop as it was).

ATTN_FUSE=on (P.64, bf16_tiles regions only): ``WindowSend.fused`` adds the window write's local copies to the same
program, so the chip's own rows reach the region, the ring and the neighbour in one launch (was: ttnn.bringup.
slice_write into the region, up to 4 x (ttnn.slice + ttnn.experimental.slice_write) into the ring, then the send):

    copy kernel      (the second data-movement RISC of the send's core row, cores (0, 0) .. (NC - 1, 0)): rows of the
                     chip's own untilized rows ``rows`` [1, 1, q_rows, 512] -> region rows [128, 128 + q_rows) and
                     the ring pieces (src row, ring row, rows; per-call values), the concatenated rows split evenly
                     over the NC cores
    send             as above, but the pages sent (and the last chip's kept tail) are read from ``rows``' last 128
                     rows (the same bytes the region gets), so the send does not wait for the copy

NC.3 (OWNER 2026-11-27, native C++ port series): both programs run as the native C++ op ttnn.layer_send
(ttnn/cpp/ttnn/operations/layer_send: the same kernels, moved verbatim to device/kernels; the routes and constants of
this module, made once into a ttnn.layer_send_plan). P1.8 (OWNER 2026-12-01): the Python prepared route is gone with
ttnn.bringup.prepare_program / run_prepared. CU.1 (OWNER 2026-12-02) removed the Python kernel strings and descriptor
builders (``_KERNEL``, ``_KERNEL_FUSED``, ``_COPY_KERNEL``, ``_build`` / ``_build_fused``; bringup/REMOVED.md).
"""

from __future__ import annotations

import ttnn

from .settings import fabric_mesh

WINDOW_ROW0 = 128  # bf16 regions: the chip's own rows start at region row 128 (after the carry)
PAGES = 4  # 128 rows: the window's carry (bfloat8_b block pages)
BATCH_BYTES = 16384  # bf16_tiles (P.26): L1 bytes of the pages read before their packets go out

# NC.3: ttnn.layer_send kinds (ttnn/cpp/ttnn/operations/layer_send/device/layer_send_device_operation_types.hpp)
K_WINDOW, K_WINDOW_FUSED, K_SNAP_STATIC, K_SNAP_DYN, K_SNAP_MULTI, K_GLUED = range(6)


def native_plan(mesh, kind: int, hops: list, consts: list, sems: list, pattern=(), wraps=(False, False)):
    """NC.3: the ttnn.layer_send plan of one send instance (made once; its hash once)."""
    R, C = tuple(mesh.shape)
    return ttnn.bringup.ds41.layer_send_plan(
        kind, R, C, bool(wraps[0]), bool(wraps[1]), hops, [int(x) for x in consts], [int(x) for x in sems],
        [int(x) for x in pattern],
    )  # fmt: skip


RING_PIECES = 4  # ATTN_FUSE=on: ring pieces a call (192 rows over stripes of >= 128 rows: <= 3, one split by the wrap)
# ATTN_FUSE=on: copy cores a chip (one row from (0, 0)); P.64 probe on 8x4 (tests/test_window_write_fused.py), 1 / 2 /
# 4 / 8 cores: host 74 / 81 / 96 / 123 us a call, device 54 / 62 / 75 / 54 us (the send dominates)
COPY_CORES = 1
COPY_BATCH = 8  # ATTN_FUSE=on: rows a copy core reads a NoC barrier (8 KiB of L1)


def _torus(mesh) -> tuple[bool, bool]:
    """(wrap X, wrap Y) of the open fabric (as the MoE block's routing stream reads it)."""
    cfg = ttnn.get_fabric_config()
    fc = ttnn.FabricConfig
    tx = {getattr(fc, n) for n in ("FABRIC_2D_TORUS_XY", "FABRIC_2D_TORUS_X") if hasattr(fc, n)}
    ty = {getattr(fc, n) for n in ("FABRIC_2D_TORUS_XY", "FABRIC_2D_TORUS_Y") if hasattr(fc, n)}
    return cfg in tx, cfg in ty


def segments(page_bytes: int, payload: int) -> tuple[int, int]:
    """(bytes a packet, packets a page): whole 64 B lines, at most the fabric's payload."""
    line = 64
    cap = payload // line * line
    assert cap >= line, f"fabric payload {payload} B"
    n = -(-page_bytes // cap)
    seg = -(-(-(-page_bytes // n)) // line) * line
    assert seg <= cap and (n - 1) * seg < page_bytes, (seg, n, page_bytes)
    return seg, n


class WindowSend:
    """The neighbour send of every window layer on one mesh (module docstring). ``__call__(region, tail)``: region
    [1, 1, pages, page_bytes] uint8 ROW_MAJOR DRAM (the layer's per-chip region), tail [1, 1, carry_pages,
    page_bytes] (the slot's kept tail of that layer, read and written on the last chip only). bf16_tiles (P.26): a
    bf16 region [1, 1, rows, 512], one row a page (page_bytes 1024, carry_pages 128): shapes checked in bytes."""

    CORE = (0, 0)

    def __init__(self, mesh, pages: int, page_bytes: int, carry_pages: int = PAGES, copy_cores: int = COPY_CORES):
        from .mesh_plan import mesh_plan, route

        self.mesh, self.pages, self.page_bytes = mesh, pages, page_bytes
        R, C = tuple(mesh.shape)
        self.n = R * C
        assert self.n > 1, "the window send needs at least two chips"
        self.carry = carry_pages
        assert pages >= 2 * carry_pages, f"a region of {pages} pages: the carry needs a chip's own rows >= 128"
        self.p0 = pages - carry_pages
        self.seg, self.nseg = segments(page_bytes, int(ttnn.get_tt_fabric_max_payload_size_bytes()))
        slot = -(-self.seg // 64) * 64
        self.batch = max(1, min(carry_pages, BATCH_BYTES // slot)) if self.nseg == 1 else 1
        torus = _torus(mesh)
        chips, _, (wrap_x, wrap_y) = mesh_plan(mesh, 1, torus)
        cc = ttnn.CoreCoord(*self.CORE)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(cc, cc)])
        # (load time: an L1_SMALL counter, left at 0 after every call)
        self.sem = ttnn.create_global_semaphore(mesh, crs, 0, ttnn.BufferType.L1_SMALL)
        sem_addr = int(ttnn.get_global_semaphore_address(self.sem))
        v = mesh.worker_core_from_logical_core(cc)
        node = lambda ch: mesh.get_fabric_node_id(ttnn.MeshCoordinate(*ch))  # noqa: E731
        self._ct = [self.page_bytes, self.seg, self.nseg, carry_pages, self.p0, self.batch]
        self._hops = []  # NC.3: chip q's hop to q + 1 (ttnn.layer_send_plan)
        self._sem_addr = sem_addr
        self._chips = {}  # q: (program, runtime args without the io addresses, cores)
        self._links = {}  # q: ((src node, first hop node, link), the args before the connection's, L1 slot bytes)
        self.routes = {}
        for q in range(self.n):
            src, dst = divmod(q, C), divmod((q + 1) % self.n, C)
            hops = route(src, dst, R, C, wrap_x, wrap_y, 0)
            assert hops, (src, dst)
            first = hops[0][1]
            port = chips[src][first]
            self.routes[src] = (dst, [d for _, d in hops])
            self._hops.append([(0, int(port["peer"][0]), int(port["peer"][1]), int(port["links"][0]), dst[0], dst[1])])
            prog = ttnn.ProgramDescriptor()
            prog.cbs = [
                ttnn.CBDescriptor(
                    total_size=self.batch * slot + 64,
                    core_ranges=crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint8, self.batch * slot + 64)],
                )
            ]
            dn = node(dst)
            args = [0, 0, int(q == self.n - 1), sem_addr, v.x, v.y, int(dn.mesh_id), int(dn.chip_id)]
            link = (node(src), node(port["peer"]), port["links"][0])
            args += list(ttnn.setup_fabric_connection(mesh, *link, prog, cc))
            self._chips[q] = (prog, args, crs)
            self._links[q] = (link, args[:8], slot)  # (ATTN_FUSE=on: the fused program sets up its own connection)
        self.copy_cores = int(copy_cores)
        self._nplan = self._nfplan = None  # NC.3: the native plans (made at the first call of each)

    def _consts(self) -> list:
        return self._ct + [-(-self.seg // 64) * 64]

    @staticmethod
    def _geom(t: ttnn.Tensor) -> list[int]:
        """[pages, bytes a page] of a ROW_MAJOR tensor (one last-dim row a page)."""
        return [int(t.shape[-2]), int(t.shape[-1]) * (2 if t.dtype == ttnn.bfloat16 else 1)]

    def fused(self, region: ttnn.Tensor, tail: ttnn.Tensor, rows: ttnn.Tensor, ring: ttnn.Tensor, pieces) -> None:
        """ATTN_FUSE=on (P.64, bf16 regions): ``rows`` [1, 1, q_rows, 512] bf16 ROW_MAJOR (the chip's own rows, pad
        rows zero) -> region rows [128, 128 + q_rows) and the ring pieces [(src row, ring row, rows), ..] (<=
        RING_PIECES; WindowRing.plan), and the neighbour send of rows' last 128 rows: one prepared program."""
        assert self._geom(region) == [self.pages, self.page_bytes], (region.shape, self.pages)
        assert self._geom(tail) == [self.carry, self.page_bytes], tail.shape
        assert self._geom(rows) == [self.pages - WINDOW_ROW0, self.page_bytes], (rows.shape, self.pages)
        assert self._geom(ring)[1] == self.page_bytes and self.carry == WINDOW_ROW0, (ring.shape, self.carry)
        assert len(pieces) <= RING_PIECES, pieces
        io = [region, tail, rows, ring]
        vals = []
        for src, dst, n in pieces:
            vals += [int(src), int(dst), int(n)]
        vals += [0] * (3 * RING_PIECES - len(vals))
        if self._nfplan is None:
            consts = self._consts() + [self.copy_cores, COPY_BATCH, RING_PIECES, WINDOW_ROW0]
            self._nfplan = native_plan(self.mesh, K_WINDOW_FUSED, self._hops, consts, [self._sem_addr])
        ttnn.bringup.ds41.layer_send(io, self._nfplan, vals, mesh_program=fabric_mesh())  # (OP.1)

    def __call__(self, region: ttnn.Tensor, tail: ttnn.Tensor) -> None:
        assert self._geom(region) == [self.pages, self.page_bytes], (region.shape, self.pages)
        assert self._geom(tail) == [self.carry, self.page_bytes], tail.shape
        io = [region, tail]
        if self._nplan is None:
            self._nplan = native_plan(self.mesh, K_WINDOW, self._hops, self._consts(), [self._sem_addr])
        ttnn.bringup.ds41.layer_send(io, self._nplan, [])
