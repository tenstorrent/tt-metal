# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""rf-pstep2 DSV41_RFP2_IDX_BIAS (default off): the re-index layers' candidate block bias in two small programs.

The stock path (tt/indexer.py TtReindexer.__call__, INDEXER_GLUE=on) builds the score op's block bias [1, 1, Sq, NB] bf16 TILE (0 on the
row's candidate blocks, -inf elsewhere; NB = the capacity's blocks, ceil32) as ttnn.scatter of zeros into a copy of the load-time -inf
row tensor (ROW_MAJOR, 41.8 MB a chip at 1M) and ttnn.to_layout to TILE: ~4 x 42 MB of DRAM traffic and two programs, 0.55 ms a call
(a2_b8v1 cold_one [M]). Here:

  pass 1 (bits)  the chip's Sq rows over many cores: a row's candidate ids (uint32 [Sq, K]) -> a bitmap of NB bits in L1 -> its page of a
                 persistent [Sq, NB / 32] uint32 tensor (ids >= NB set nothing)
  pass 2 (tiles) (tile row, tile-column range) over many cores: the 32 rows' bitmap words of the range -> each bias tile: a tile with no
                 candidate is the -inf tile, else 0 / -inf per bit, in the TILE layout's face order -> the persistent bias tensor

Every bias tile is written each call (no state carried between calls), so the tensor equals the stock to_layout(scatter(...)) bit for
bit by construction (tests/test_cand_bias.py). The two passes are two programs (a program boundary orders pass 1's DRAM writes before
pass 2's reads on every core). Data movement and integer work only."""

from __future__ import annotations

import torch

import ttnn

NEG_INF_BF16 = 0xFF80

_BITS = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t K = get_compile_time_arg_val(0);      // candidates a row
constexpr uint32_t NBW = get_compile_time_arg_val(1);    // bitmap words a row (NB / 32)
constexpr auto c_args = TensorAccessorArgs<2>();
constexpr auto b_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();

void kernel_main() {
    const uint32_t cands = get_arg_val<uint32_t>(0);
    const uint32_t bits = get_arg_val<uint32_t>(1);
    const uint32_t r0 = get_arg_val<uint32_t>(2), r1 = get_arg_val<uint32_t>(3);  // my rows [r0, r1)
    const auto C = TensorAccessor(c_args, cands, K * 4);
    const auto B = TensorAccessor(b_args, bits, NBW * 4);
    const uint32_t cbuf = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t bbuf = (cbuf + K * 4 + 63) & ~63u;
    volatile tt_l1_ptr uint32_t* cw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbuf);
    volatile tt_l1_ptr uint32_t* bw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bbuf);
    for (uint32_t r = r0; r < r1; ++r) {
        noc_async_read(C.get_noc_addr(r), cbuf, K * 4);
        for (uint32_t i = 0; i < NBW; ++i) {
            bw[i] = 0;
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t c = cw[k];
            if (c < NBW * 32) {
                bw[c >> 5] |= 1u << (c & 31u);
            }
        }
        noc_async_write(bbuf, B.get_noc_addr(r), NBW * 4);
        noc_async_write_barrier();
    }
}
"""

_TILES = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NBW = get_compile_time_arg_val(0);    // bitmap words a row = tile columns
constexpr uint32_t TCMAX = get_compile_time_arg_val(1);  // tile columns a core at most
constexpr uint32_t RISC = get_compile_time_arg_val(2);   // 0 / 1: this RISC takes the core's tiles j with j % 2 == RISC
constexpr auto b_args = TensorAccessorArgs<3>();
constexpr auto o_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
constexpr uint32_t TILE_B = 2048;

void kernel_main() {
    const uint32_t bits = get_arg_val<uint32_t>(0);
    const uint32_t out = get_arg_val<uint32_t>(1);
    const uint32_t tr = get_arg_val<uint32_t>(2);                                   // my tile row
    const uint32_t t0 = get_arg_val<uint32_t>(3), t1 = get_arg_val<uint32_t>(4);   // the core's tile columns [t0, t1)
    if (t1 <= t0) {
        return;
    }
    const auto B = TensorAccessor(b_args, bits, NBW * 4);
    const auto O = TensorAccessor(o_args, out, TILE_B);
    const uint32_t n = t1 - t0;
    const uint32_t rowb = ((TCMAX + 16) * 4 + 63) & ~63u;
    const uint32_t mine = 32 * rowb + 4 * TILE_B + 4096 + 64;            // this RISC's share of the CB
    const uint32_t wbuf = ((get_write_ptr(0) + 63) & ~63u) + RISC * mine;  // 32 rows x the range's words
    const uint32_t ninf = wbuf + 32 * rowb;                                // the -inf tile
    const uint32_t tbuf = ninf + TILE_B;                                   // two tiles being assembled
    const uint32_t lutb = tbuf + 2 * TILE_B;                               // 256 x 4 words: a byte of bits -> 8 bf16
    const uint32_t a0 = (t0 * 4) & ~63u;
    const uint32_t off = t0 * 4 - a0;
    const uint32_t len = ((off + n * 4) + 63) & ~63u;
    for (uint32_t i = 0; i < 32; ++i) {
        noc_async_read(B.get_noc_addr(tr * 32 + i, a0), wbuf + i * rowb, len);
    }
    volatile tt_l1_ptr uint32_t* ni = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ninf);
    for (uint32_t i = 0; i < TILE_B / 4; ++i) {
        ni[i] = 0xFF80FF80u;
    }
    volatile tt_l1_ptr uint32_t* lut = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lutb);
    for (uint32_t v = 0; v < 256; ++v) {  // (word q of byte v: bits 2q (low half) and 2q + 1; 0 where set, -inf where not)
        for (uint32_t q = 0; q < 4; ++q) {
            lut[v * 4 + q] = (((v >> (2 * q)) & 1u) ? 0u : 0xFF80u) | (((v >> (2 * q + 1)) & 1u) ? 0u : 0xFF800000u);
        }
    }
    noc_async_read_barrier();
    uint32_t slot = 0;
    for (uint32_t j = RISC; j < n; j += 2) {
        uint32_t any = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            any |= reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wbuf + i * rowb + off)[j];
        }
        const uint64_t dst = O.get_noc_addr(tr * NBW + t0 + j);
        if (!any) {
            noc_async_write(ninf, dst, TILE_B);
            continue;
        }
        if (slot == 0) {
            noc_async_writes_flushed();  // (the slot's previous tile has left L1)
        }
        volatile tt_l1_ptr uint32_t* tw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tbuf + slot * TILE_B);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wbuf + i * rowb + off)[j];
            // faces: 0 rows 0-15 cols 0-15, 1 rows 0-15 cols 16-31, 2 rows 16-31 cols 0-15, 3 rows 16-31 cols 16-31; 16 x 16 row-major
            const uint32_t fr = (i >> 4) * 2, rr = i & 15u;
            for (uint32_t h = 0; h < 2; ++h) {
                volatile tt_l1_ptr uint32_t* d = tw + ((fr + h) * 256 + rr * 16) / 2;
                const uint32_t half = (w >> (16 * h)) & 0xFFFFu;
                if (half == 0) {
                    for (uint32_t q = 0; q < 8; ++q) {
                        d[q] = 0xFF80FF80u;
                    }
                    continue;
                }
                volatile tt_l1_ptr uint32_t* l0 = lut + (half & 0xFFu) * 4;
                volatile tt_l1_ptr uint32_t* l1 = lut + (half >> 8) * 4;
                d[0] = l0[0], d[1] = l0[1], d[2] = l0[2], d[3] = l0[3];
                d[4] = l1[0], d[5] = l1[1], d[6] = l1[2], d[7] = l1[3];
            }
        }
        noc_async_write(tbuf + slot * TILE_B, dst, TILE_B);
        slot ^= 1;
    }
    noc_async_write_barrier();
}
"""


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


class CandBias:
    """One capacity's persistent bias [1, 1, Sq, NB] bf16 TILE + bitmap [1, 1, Sq, NB / 32] uint32 on every chip of ``mesh``.
    ``__call__(cands)`` (uint32 ROW_MAJOR [1, 1, Sq, K]) rewrites the whole bias and returns it (persistent: never free it).
    """

    def __init__(self, mesh, sq: int, nb: int, k: int):
        assert sq % 32 == 0 and nb % 32 == 0, (sq, nb)
        self.mesh, self.sq, self.nb, self.k = mesh, int(sq), int(nb), int(k)
        self.nbw = self.nb // 32
        rep = ttnn.ReplicateTensorToMesh(mesh)
        self.bias = ttnn.from_torch(
            torch.full((1, 1, self.sq, self.nb), float("-inf")),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        self.bits = ttnn.from_torch(
            torch.zeros((1, 1, self.sq, self.nbw), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        g = mesh.compute_with_storage_grid_size()
        self.gx, self.gy = int(g.x), int(g.y)
        self.ncores = self.gx * self.gy
        self._pp = {}

    def _cores(self, n):
        return [ttnn.CoreCoord(i % self.gx, i // self.gx) for i in range(n)]

    def _prog(self, src, kernel, cores, args, ct, cb_bytes, riscs=None):
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        rt = ttnn.RuntimeArgs()
        for c, a in zip(cores, args):
            rt[c.x][c.y] = a
        prog = ttnn.ProgramDescriptor()
        prog.cbs = [
            ttnn.CBDescriptor(
                total_size=cb_bytes,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint8, cb_bytes)],
            )
        ]
        procs = [
            (ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default),
            (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default),
        ]
        prog.kernels = [
            ttnn.KernelDescriptor(
                kernel_source=kernel,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=crs,
                compile_time_args=ct if riscs is None else ct[:2] + [r] + ct[2:],
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(processor=procs[r][0], noc=procs[r][1]),
            )
            for r in ([0] if riscs is None else riscs)
        ]
        md = ttnn.MeshProgramDescriptor()
        R, C = tuple(self.mesh.shape)
        md[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(R - 1, C - 1))] = prog
        return md

    def _build_bits(self, cands):
        n = min(self.ncores, self.sq)
        per = -(-self.sq // n)
        n = -(-self.sq // per)
        cores = self._cores(n)
        a = [int(cands.buffer_address()), int(self.bits.buffer_address())]
        args = [a + [i * per, min(self.sq, (i + 1) * per)] for i in range(n)]
        cb = 64 + self.k * 4 + 64 + self.nbw * 4 + 64
        return self._prog(cands, _BITS, cores, args, [self.k, self.nbw] + _acc(cands) + _acc(self.bits), cb)

    def _build_tiles(self):
        trs = self.sq // 32
        per_tr = max(1, self.ncores // trs)
        span = -(-self.nbw // per_tr)
        cores = self._cores(trs * per_tr)
        a = [int(self.bits.buffer_address()), int(self.bias.buffer_address())]
        args = []
        for tr in range(trs):
            for s in range(per_tr):
                args.append(a + [tr, min(self.nbw, s * span), min(self.nbw, (s + 1) * span)])
        rowb = (((span + 16) * 4) + 63) // 64 * 64
        mine = 32 * rowb + 4 * 2048 + 4096 + 64
        cb = 64 + 2 * mine + 64
        return self._prog(
            self.bits, _TILES, cores, args, [self.nbw, span] + _acc(self.bits) + _acc(self.bias), cb, riscs=[0, 1]
        )

    def __call__(self, cands):
        assert cands.dtype == ttnn.uint32 and int(cands.shape[-1]) == self.k and int(cands.shape[-2]) == self.sq, (
            cands.shape,
            cands.dtype,
        )
        key = ("bits", tuple(_acc(cands)))
        if key not in self._pp:
            self._pp[key] = ttnn.bringup.prepare_program(self._build_bits(cands), [cands, self.bits])
        ttnn.bringup.run_prepared(self._pp[key], [cands, self.bits])
        if "tiles" not in self._pp:
            self._pp["tiles"] = ttnn.bringup.prepare_program(self._build_tiles(), [self.bits, self.bias])
        ttnn.bringup.run_prepared(self._pp["tiles"], [self.bits, self.bias])
        return self.bias


_SHARED: dict = {}  # (id(mesh), sq, nb, k) -> (mesh, CandBias)


def shared(mesh, sq: int, nb: int, k: int) -> "CandBias":
    """One CandBias per (mesh, Sq, NB, K) for every re-index layer of every P model on the mesh: each call rewrites the whole bias
    (no state between calls) and the score op of that layer consumes it before the next layer's call (one command queue), so the
    layers share the buffers. The stock path keeps a 41.8 MB -inf row per layer and P size (4 layers x 2 sizes)."""
    key = (id(mesh), int(sq), int(nb), int(k))
    hit = _SHARED.get(key)
    if hit is None or hit[0] is not mesh:
        hit = _SHARED[key] = (mesh, CandBias(mesh, sq, nb, k))
    return hit[1]


def reference(neg_rm, cands, src):
    """the stock path's bias (indexer.TtReindexer.__call__, INDEXER_GLUE=on): a new TILE tensor (free it)"""
    brm = ttnn.scatter(neg_rm, -1, cands, src, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out = ttnn.to_layout(brm, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(brm)
    return out
