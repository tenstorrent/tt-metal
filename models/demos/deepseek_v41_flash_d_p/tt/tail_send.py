# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DECODER_SKIP=replay128 (P.31): the decoder tail's input, moved over the 2D fabric.

The last chunk's layers 0-19 leave their output on the chips' own rows (OWN_ROWS: chip q = r TP + c holds chunk rows
[q R, (q + 1) R), R = chunk / (SP TP); 160 on 8x4). The decoder tail (tt/model.py TtDS41Model.tail) runs those rows'
last <= 128 positions as a chunk of its own, tail_chunk = 1024 rows on 8x4: chip q holds its rows [q Rt, (q + 1) Rt),
Rt = 32, so the 128 rows sit on mesh row 0 (4 chips, one tile row each) and nothing is padded to 32 rows on 32 chips.

``TailSend(mesh, src_rows, dst_rows, width, dtype)`` moves the tail rows [a, a + n) of a [1, 1, R, width] TILE tensor
(interleaved DRAM, the main model's own rows) into a [1, 1, Rt, width] TILE tensor of the same dtype (the tail's own
rows; rows not written keep their values): piece p = rows a + 32 p .. + 32 (one tile row; a is 32-aligned, R and Rt
multiples of 32, so a piece lies on one source and one destination chip) goes from chip (a + 32 p) // R, tile row
((a + 32 p) % R) / 32, to chip (32 p) // Rt, tile row ((32 p) % Rt) / 32.

One program a (a, pieces) pattern: DS.4 (rule 21) runs it as the native op ttnn.bringup.ds41.layer_send, kind TAIL (its
kernel device/kernels/tail_send.cpp, moved verbatim from this file); this class makes one plan a (a, pieces) pattern
(the structure; the two tensors' addresses are patched each call). Per chip, one core per first fabric hop its pieces take
(tt-metal's dimension-order routes, Y then X: tt/mesh_plan.route; never two connections
to one router channel, DS41-118), and one core for its local pieces (source = destination chip: NoC copies). A remote
piece is written page by page in packets of whole 64 B lines (the fabric's payload size), its last packet carrying an
atomic increment of the receiver's arrival counter (core (0, 0), an L1_SMALL global semaphore); core (0, 0) of every
receiving chip waits for its pieces' arrivals and takes them back (an atomic add of -count). No ready fence: the
destination buffer is the tail's load-time input, read by the tail's first layer of the same chunk only, a whole
chunk before the next send writes it (as tt/window_send.py).
"""

from __future__ import annotations

import ttnn

from .window_send import _torus, native_plan, segments

K_TAIL = 6  # ttnn.bringup.ds41.layer_send kind TAIL (layer_send_device_operation_types.hpp)

_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096}


class TailSend:
    """Rows [a, a + n) (n <= 4 tile rows' worth of chunk rows, a 32-aligned) of a [1, 1, src_rows, width] TILE tensor ->
    rows [0, n) of the tail layout, [1, 1, dst_rows, width] TILE (module docstring). ``__call__(src, dst, a, n)``."""

    def __init__(self, mesh, src_rows: int, dst_rows: int, width: int, dtype):
        from .mesh_plan import mesh_plan

        self.mesh, self.dtype = mesh, dtype
        assert dtype in _TILE_BYTES, f"tail send: {dtype} pages not supported"
        assert src_rows % 32 == 0 and dst_rows % 32 == 0, (src_rows, dst_rows)
        self.src_rows, self.dst_rows = int(src_rows), int(dst_rows)
        self.wt = -(-int(width) // 32)  # tiles a tile row (the padded width)
        self.page = _TILE_BYTES[dtype]
        self.seg, self.nseg = segments(self.page, int(ttnn.get_tt_fabric_max_payload_size_bytes()))
        self.R, self.C = tuple(mesh.shape)
        self.torus = _torus(mesh)
        self.chips, _, self.wraps = mesh_plan(mesh, 1, self.torus)
        cc = ttnn.CoreCoord(0, 0)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(cc, cc)])
        # (load time: an L1_SMALL counter on core (0, 0), left at 0 after every call)
        self.sem = ttnn.create_global_semaphore(mesh, crs, 0, ttnn.BufferType.L1_SMALL)
        self.sem_addr = int(ttnn.get_global_semaphore_address(self.sem))
        v = mesh.worker_core_from_logical_core(cc)
        self.pxy = (int(v.x), int(v.y))
        self._pp = {}  # (a, pieces) -> its layer_send TAIL plan

    def pieces(self, a: int, n: int) -> list[tuple[tuple[int, int], int, tuple[int, int], int]]:
        """[(source chip, its tile row, destination chip, its tile row)] of rows [a, a + n)."""
        assert a % 32 == 0 and 0 < n, (a, n)
        out = []
        for p in range(-(-n // 32)):
            q, u = divmod(a + 32 * p, self.src_rows)
            qd, ud = divmod(32 * p, self.dst_rows)
            assert q < self.R * self.C and qd < self.R * self.C, (a, n, q, qd)
            out.append((divmod(q, self.C), u // 32, divmod(qd, self.C), ud // 32))
        return out

    def _plan(self, a: int, n: int):
        """The layer_send TAIL plan of rows [a, a + n) (DS.4: the native op; was the Python program _build): per chip
        its core groups in order, (1 fabric | 0 local, first hop row, col, link, 0, 0), and per group its pieces
        (source page, destination page, pages, destination row, col)."""
        from .mesh_plan import route

        work = {}  # chip -> {first hop direction or "local": [(src page, dst page, pages, dst chip)]}
        for s, tr, d, trd in self.pieces(a, n):
            item = (tr * self.wt, trd * self.wt, self.wt, d)
            if s == d:
                work.setdefault(s, {}).setdefault("local", []).append(item)
                continue
            hops = route(s, d, self.R, self.C, self.wraps[0], self.wraps[1], 0)
            assert hops and hops[0][0] == s, (s, d, hops)
            work.setdefault(s, {}).setdefault(hops[0][1], []).append(item)
        hop_lists, pattern = [], []
        for r in range(self.R):
            for c in range(self.C):
                chip = (r, c)
                groups = list(work.get(chip, {}).items())
                if not groups:
                    groups = [("local", [])]  # (core (0, 0): only the wait for arrivals, or nothing)
                hl = []
                for port_dir, items in groups:
                    if port_dir == "local":
                        hl.append((0, 0, 0, 0, 0, 0))
                    else:
                        port = self.chips[chip][port_dir]
                        hl.append((1, int(port["peer"][0]), int(port["peer"][1]), int(port["links"][0]), 0, 0))
                    pattern.append(len(items))
                    for s0, d0, np_, d in items:
                        pattern += [s0, d0, np_, int(d[0]), int(d[1])]
                hop_lists.append(hl)
        consts = [self.page, self.seg, self.nseg, self.pxy[0], self.pxy[1]]
        return native_plan(self.mesh, K_TAIL, hop_lists, consts, [self.sem_addr], pattern, self.wraps)

    def __call__(self, src: ttnn.Tensor, dst: ttnn.Tensor, a: int, n: int) -> None:
        assert src.layout == ttnn.TILE_LAYOUT and dst.layout == ttnn.TILE_LAYOUT, (src.layout, dst.layout)
        assert src.dtype == self.dtype and dst.dtype == self.dtype, (src.dtype, dst.dtype, self.dtype)
        assert int(src.padded_shape[-2]) == self.src_rows and int(dst.padded_shape[-2]) == self.dst_rows, (
            src.shape,
            dst.shape,
        )
        key = (int(a), -(-int(n) // 32))
        plan = self._pp.get(key)
        if plan is None:
            if len(self._pp) >= 64:
                self._pp.pop(next(iter(self._pp)))
            plan = self._pp[key] = self._plan(int(a), int(n))
        ttnn.bringup.ds41.layer_send([src, dst], plan, [])
