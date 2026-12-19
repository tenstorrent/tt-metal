// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul row-major output (NAT12b / NAT17 / NAT19, DESIGN.md "Row-major output"): tt-metal's untilize_out / a
// ROW_MAJOR output_tensor, written natively by every family (1D / 2D: one output block per core; BANDS / ROWS).
// Compute. The final tiles are packed exactly as for a tiled output (every epilogue: bias, ReLU, the pack- and
// math-thread activations) into cb_out; untilize_rows then turns tile rows of cb_out into row-major rows of the
// row-major CB AMM_OUT_RM (each tile row is W tiles' bytes, 32 rows of W x 32 datums):
// - FAST (host AMM_RM_FAST: a bf16 output, W >= 2, each tile row's W tiles contiguous in cb_out): tt-metal's fast
//   untilize (api/compute/experimental/fast_untilize.h, the path ttnn's untilize ops take for bf16), unpack + math +
//   packer from cb_out's tiles;
// - else (fp32 output, W = 1, or tile rows split over subblocks): copy_tile back into Dst, UB tiles at a time (UB the
//   largest divisor of W <= 4) and pack_untilize_dest<UB, W>, as tt-metal's reblock_and_untilize.
// Both need the BH Dst remap (remap_addrs + swizzle_32b): remap_on() sets it on the math thread where no Dst tile is
// live (the LLK waits for the pending packs); it stays on (BH LLK canonical state; matmuls and tile packs under it are
// unchanged: Galaxy 295753, every bias-pass row-major test). pack_untilize_dest straight from a matmul's Dst is wrong:
// the packer expects Dst as an A2D datacopy (or an eltwise op) lays it out (tt-llk llk_pack_untilize.h), and Galaxy
// 295753 failed every row-major test that packed a matmul's (or matmul + pack-thread SFPU) Dst untilized, and hung on
// one (2D, silu): NAT19's first form, removed.
// - mm2d_compute (1D / 2D): per subblock row of the last K block, right after its last subblock's pack (the writer takes
//   it while the next subblock row computes); cb_out holds one subblock row, the row-major CB the whole block.
// - compute.cpp (BANDS / ROWS): after the copy-out pass, tile row by tile row into a two-row row-major CB.
// Writers (AMM_OUT_RM in the data-movement kernels): block() takes the row-major CB tile row by tile row and writes each
// of its 32 datum rows as row pages: page = the output's row, one write per run of consecutive output tile columns (the
// writer's page remap, AMM_OPAGE / AMM_OCOL, gives each tile's column), clipped at AMM_RM_M rows and AMM_RM_N columns;
// AMM_RM_E bytes per datum, AMM_RM_ROWB the row pages' aligned size. A row segment is the largest request the layout
// allows: consecutive pages of an interleaved row-major tensor sit in different banks, and the rows of one bank (d, d + 8,
// ...) are not contiguous in the CB. DRAM (NAT19): per tile row, bank by bank (the rows d = b, b + 8, b + 16, b + 24 of
// bank b), the bank's door and static VC set once (noc_async_write_set_state) and each segment issued with only its
// addresses and size (noc_async_write_with_state); the banks in an order rotated per block (rot), so the cores that write
// the same rows at once spread over the eight banks instead of all writing bank d % 8 together. AMM_RM_RING (BANDS /
// ROWS: a two-row CB the compute refills): the tile row's writes have left L1 (flushed) before it is popped.
#pragma once
#include <cstdint>

namespace amm_rm {
// the largest divisor of W that is <= cap
constexpr uint32_t ub_of(uint32_t W, uint32_t cap) {
    uint32_t u = cap < W ? cap : W;
    while (u > 1 && W % u != 0) {
        --u;
    }
    return u;
}
}  // namespace amm_rm

#if defined(AMM_OUT_RM) && (defined(TRISC_MATH) || defined(TRISC_PACK) || defined(TRISC_UNPACK) || defined(COMPILE_FOR_TRISC))
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/experimental/fast_untilize.h"
#ifndef AMM_RM_FAST
#define AMM_RM_FAST 0
#endif

namespace amm_rm {
// the Dst remap the untilize needs (math thread; no Dst tile live; stays on)
ALWI void remap_on() { MATH((llk_math_reconfig_remap(true))); }

// nsr x SH tile rows of W tiles from out_cb (nsr x (W / SW) subblocks of SH x SW tiles in push order) -> rm_cb, each tile
// row reserved and pushed as W tiles' bytes; pops them from out_cb. FAST: tt-metal's fast untilize (each tile row's W
// tiles contiguous: SH == 1 or SW == W). The remap must be on (remap_on). The caller restores its own unpack / math /
// pack configuration after (both end with the packer in tile mode on rm_cb's format)
template <uint32_t SW, uint32_t SH, uint32_t W, bool FAST>
inline void untilize_rows(uint32_t out_cb, uint32_t rm_cb, uint32_t nsr) {
    static_assert(W % SW == 0, "amm_rm: whole subblocks along the block's width");
    const uint32_t rows = nsr * SH;
    cb_wait_front(out_cb, rows * W);
    if constexpr (FAST) {
        static_assert(W >= 2 && (SH == 1 || SW == W), "amm_rm: fast untilize takes contiguous tile rows of >= 2 tiles");
        // the unpacker's and math's SrcA / SrcB formats as a standalone untilize program starts with them (its input's):
        // fast_untilize_init does not reconfigure them, and after a matmul on a bf8 / bf4 weight or the fp32 partials'
        // copy-out they hold those formats (Galaxy 295926: every bf16 fast untilize after a bf8 weight read garbage)
        reconfig_data_format(out_cb, out_cb);
        fast_untilize_init_skip_remap<W>(out_cb, rm_cb);
        for (uint32_t r = 0; r < rows; ++r) {
            cb_reserve_back(rm_cb, W);
            fast_untilize_block<W>(out_cb, rm_cb, r * W, 0);
            cb_push_back(rm_cb, W);
        }
        fast_untilize_uninit<W>(rm_cb);
    } else {
        constexpr uint32_t UB = ub_of(W, 4);  // (four fp32 Dst tiles at any sync mode)
        constexpr uint32_t NSC = W / SW;
        reconfig_data_format_srca(out_cb);
        copy_init(out_cb);
        pack_untilize_dest_init<UB, W, false, TILE_C_DIM, false, false>(rm_cb);
        for (uint32_t r = 0; r < rows; ++r) {
            cb_reserve_back(rm_cb, W);
            const uint32_t sb_row = (r / SH) * NSC * SH * SW + (r % SH) * SW;
            for (uint32_t c = 0; c < W / UB; ++c) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < UB; ++j) {
                    const uint32_t col = c * UB + j;
                    copy_tile(out_cb, sb_row + (col / SW) * SH * SW + col % SW, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_untilize_dest<UB, W>(rm_cb, 1, c);
                tile_regs_release();
            }
            cb_push_back(rm_cb, W);
        }
        pack_untilize_uninit(rm_cb);
    }
    cb_pop_front(out_cb, rows * W);
}
}  // namespace amm_rm
#endif

#if defined(AMM_OUT_RM) && !(defined(TRISC_MATH) || defined(TRISC_PACK) || defined(TRISC_UNPACK) || defined(COMPILE_FOR_TRISC))
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"  // (O_RMR: profiler builds only)
namespace amm_rm {
constexpr uint32_t RMAX = 16;  // runs of consecutive output columns per block row kept (more: computed per write)

// the block's rows (rows_t tile rows of W tiles; its first output tile tile0, NF output tiles per row) from rm_cb.
// opage(p): the writer's page remap (output tile p -> the tile it lands on). Pops every tile row (rows past AMM_RM_M are
// popped unwritten). valid: the block lies inside the output (a padded block of the grid is popped unwritten); its
// columns past the output's last tile column are not written either. fence: the writer's AmmOwFence (AMM_OUT_POSTED; any
// pointer otherwise), addr: the output's base address, vc_of(b): bank b's static write VC.
#ifdef AMM_RMG
// NAT19 row assembly (2D, host AMM_RMG; DESIGN.md 2.82 "Row assembly"): the AMM_RMG_N cores of a block row own the same
// output rows, each W tiles of their columns. Per tile row, datum row d is assembled on the row's core d % N (its slot of
// the assembly CB AMM_RMG_CB: 2 slots x AMM_RMG_K rows x AMM_RM_ROWB): every core writes its segment of each row there
// (posted L1 writes, static VC; the posted flush, then one semaphore increment per owner on the same VC, so it lands
// after the data: one source, one destination, one static VC), then, as owner, waits for all N increments and writes its
// rows to DRAM whole (one request per row: the door's per-packet cost once per row, not once per core and row), flushes
// and frees the slot at every core of the row (semaphore AMM_RMG_SEM_FREE). A slot is reused two tile rows later, after
// every owner freed it. AMM_RMG_CX / _CY: the NoC0 coordinates of block (column j, row i)'s core at [i N + j]
// (transposed grids included). Race-test plants: AMM_RMG_PLANT, the owner writes without waiting for the contributions;
// AMM_RMG_PLANT_FREE, a sender refills a slot without waiting for its owners' frees (the slot of tile row r - 2).
template <typename OPage, typename Fence, typename Vc>
FORCE_INLINE void block_gather(uint32_t rm_cb, uint32_t tile0, uint32_t rows_t, uint32_t W, uint32_t NF, bool valid,
                               OPage opage, Fence* fence, uint32_t addr, Vc vc_of) {
    constexpr uint32_t E = AMM_RM_E, SRC_ROW = 32 * E, GN = AMM_RMG_N, GK = AMM_RMG_K;
    constexpr uint8_t CX[] = AMM_RMG_CX;
    constexpr uint8_t CY[] = AMM_RMG_CY;
    constexpr uint32_t SLOT = GK * AMM_RM_ROWB;
    const uint32_t m0 = tile0 / NF, n0 = tile0 % NF;
    const uint32_t bi = m0 / rows_t, bj = n0 / W;  // this core's block row and column
    const uint32_t WV = valid ? (n0 + W <= NF ? W : (n0 < NF ? NF - n0 : 0)) : 0;
    const uint32_t ROW_L1 = W * SRC_ROW;
    const uint32_t buf = get_write_ptr(AMM_RMG_CB);
    volatile tt_l1_ptr uint32_t* full_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_RMG_SEM_FULL));
    volatile tt_l1_ptr uint32_t* free_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_RMG_SEM_FREE));
    const uint32_t full_a = get_semaphore(AMM_RMG_SEM_FULL), free_a = get_semaphore(AMM_RMG_SEM_FREE);
    constexpr uint32_t VCW = NOC_UNICAST_WRITE_VC;
    for (uint32_t r = 0; r < rows_t; ++r) {
        cb_wait_front(rm_cb, W);
        const uint32_t l1 = get_read_ptr(rm_cb);
        const uint32_t row0 = (m0 + r) * 32;
        const uint32_t nv = row0 >= AMM_RM_M ? 0 : (AMM_RM_M - row0 < 32 ? AMM_RM_M - row0 : 32);
        const uint32_t slot = buf + (r & 1) * SLOT;
#ifndef AMM_RMG_PLANT_FREE
        if (r >= 2) {
            noc_semaphore_wait_min(free_p, (r - 1) * GN);  // every owner wrote and freed tile row r - 2's slot
        }
#endif
        {
#if defined(PROFILE_KERNEL)
            DeviceZoneScopedN("O_RMG_S");
#endif
            // my column runs of every valid row, into the row's owner
            for (uint32_t d = 0; d < nv && WV > 0; ++d) {
                const uint32_t o = d % GN;
                const uint32_t dst_l1 = slot + (d / GN) * AMM_RM_ROWB;
                uint32_t w = 0;
                while (w < WV) {
                    const uint32_t col = opage(tile0 + w) % NF;
                    uint32_t n = 1;
                    while (w + n < WV && opage(tile0 + w + n) % NF == col + n) {
                        ++n;
                    }
                    const uint32_t c0 = col * 32;
                    if (c0 < AMM_RM_N) {
                        const uint32_t cols = (c0 + n * 32 <= AMM_RM_N) ? n * 32 : AMM_RM_N - c0;
                        noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(
                            l1 + d * ROW_L1 + w * SRC_ROW, get_noc_addr(CX[bi * GN + o], CY[bi * GN + o], dst_l1 + c0 * E),
                            cols * E, noc_index, VCW);
                    }
                    w += n;
                }
            }
            noc_async_posted_writes_flushed();  // (the segments have left this L1: the CB row can go)
            for (uint32_t o = 0; o < GN; ++o) {  // then each owner's count, behind the data on the same static VC
                noc_semaphore_inc(get_noc_addr(CX[bi * GN + o], CY[bi * GN + o], full_a), 1, noc_index, VCW);
            }
        }
        cb_pop_front(rm_cb, W);
        {
#if defined(PROFILE_KERNEL)
            DeviceZoneScopedN("O_RMG_O");
#endif
#ifndef AMM_RMG_PLANT
            noc_semaphore_wait_min(full_p, (r + 1) * GN);  // every core's segments of my rows have landed
#endif
            for (uint32_t d = bj; d < nv; d += GN) {  // my rows, whole
                const uint32_t row = row0 + d;
                const uint32_t bank = row % NUM_DRAM_BANKS;
                const uint64_t dst = get_noc_addr_from_bank_id<true>(bank, addr + (row / NUM_DRAM_BANKS) * AMM_RM_ROWB);
#ifdef AMM_OUT_POSTED
                fence->write_rm(slot + (d / GN) * AMM_RM_ROWB, dst, AMM_RM_N * E, bank, vc_of(bank));
#else
                (void)fence;
                noc_async_write(slot + (d / GN) * AMM_RM_ROWB, dst, AMM_RM_N * E, noc_index, vc_of(bank));
#endif
            }
#ifdef AMM_OUT_POSTED
            noc_async_posted_writes_flushed();
#else
            noc_async_writes_flushed();
#endif
            for (uint32_t s = 0; s < GN; ++s) {  // the slot is free at every core of the row
                noc_semaphore_inc(get_noc_addr(CX[bi * GN + s], CY[bi * GN + s], free_a), 1, noc_index, VCW);
            }
        }
    }
    // (every increment to this core has arrived before the program ends: each core waits for all N of the last row's
    // frees, so no increment is in flight when the next program starts)
    noc_semaphore_wait_min(free_p, rows_t * GN);
    noc_async_atomic_barrier();
}
#endif

template <typename OPage, typename Fence, typename Vc>
FORCE_INLINE void block(uint32_t rm_cb, uint32_t tile0, uint32_t rows_t, uint32_t W, uint32_t NF, bool valid,
                        OPage opage, Fence* fence, uint32_t addr, Vc vc_of) {
#ifdef AMM_RMG
    if (true) {
        block_gather(rm_cb, tile0, rows_t, W, NF, valid, opage, fence, addr, vc_of);
        return;
    }
#endif
    constexpr uint32_t E = AMM_RM_E;
    constexpr uint32_t SRC_ROW = 32 * E;  // bytes of one tile's datum row in the CB
    const uint32_t m0 = tile0 / NF;       // the block's first tile row
    const uint32_t n0 = tile0 % NF;       // its first tile column (before the page remap)
    const uint32_t WV = valid ? (n0 + W <= NF ? W : NF - n0) : 0;
    // the runs: the page remap permutes columns within a row, so they are the same in every tile row
    uint32_t r_w[RMAX], r_off[RMAX], r_b[RMAX];
    uint32_t nr = 0;
    {
        uint32_t w = 0;
        while (w < WV && nr < RMAX) {
            const uint32_t col = opage(tile0 + w) % NF;
            uint32_t n = 1;
            while (w + n < WV && opage(tile0 + w + n) % NF == col + n) {
                ++n;
            }
            const uint32_t c0 = col * 32;
            if (c0 < AMM_RM_N) {
                r_w[nr] = w * SRC_ROW;
                r_off[nr] = c0 * E;
                r_b[nr] = ((c0 + n * 32 <= AMM_RM_N) ? n * 32 : AMM_RM_N - c0) * E;
                ++nr;
            }
            w += n;
        }
        if (w < WV) {
            nr = RMAX + 1;  // too many runs: the generic loop below
        }
    }
    const uint32_t ROW_L1 = W * SRC_ROW;  // one datum row of the block in the CB
#if AMM_RM_DRAM
    static_assert(NUM_DRAM_BANKS == 8, "amm_rm: eight DRAM banks");
#ifdef AMM_OUT_POSTED
    constexpr bool POSTED = true;
#else
    constexpr bool POSTED = false;
#endif
    // the bank order's rotation: the block's column index plus its first tile row (debug hook RM_ROT=0: none)
#ifdef AMM_RM_NOROT
    const uint32_t rot = 0;
#else
    const uint32_t rot = (W ? n0 / W : 0) + m0;
#endif
#endif
    for (uint32_t r = 0; r < rows_t; ++r) {
        cb_wait_front(rm_cb, W);
#if defined(PROFILE_KERNEL)
        DeviceZoneScopedN("O_RMR");  // NAT19 probe: one tile row's row writes (issue only; the fence drains after)
#endif
        const uint32_t l1 = get_read_ptr(rm_cb);
        const uint32_t row0 = (m0 + r) * 32;
        const uint32_t nv = (WV == 0 || row0 >= AMM_RM_M) ? 0 : (AMM_RM_M - row0 < 32 ? AMM_RM_M - row0 : 32);
#if AMM_RM_DRAM
        if (nr <= RMAX) {
            for (uint32_t bi = 0; bi < 8 && nr > 0; ++bi) {
                const uint32_t b = (bi + rot) & 7;  // rows b, b + 8, ...: row0 is a multiple of 32, so their bank is b
                if (b >= nv) {
                    continue;
                }
                const uint32_t v = vc_of(b);
                const uint64_t base = get_noc_addr_from_bank_id<true>(b, addr + (row0 >> 3) * AMM_RM_ROWB);
                const uint32_t lo = static_cast<uint32_t>(base);
                noc_async_write_set_state<POSTED>(base, noc_index, v);
                uint32_t d = b;
                for (; d < nv; d += 8) {
                    const uint32_t src = l1 + d * ROW_L1, dst = lo + (d >> 3) * AMM_RM_ROWB;
                    for (uint32_t k = 0; k < nr; ++k) {
                        noc_async_write_with_state<POSTED>(src + r_w[k], dst + r_off[k], r_b[k]);
                    }
                }
#ifdef AMM_OUT_POSTED
                // the fence reads the 64 B block holding this bank's last byte (the row pages are 64 B aligned)
                const uint32_t last = lo + ((d - 8) >> 3) * AMM_RM_ROWB + r_off[nr - 1] + r_b[nr - 1] - 1;
                fence->note_rm((base & ~uint64_t(0xffffffffu)) | (last & ~63u), b, v);
#else
                (void)fence;
#endif
            }
        } else
#endif
        {
            // generic: one write per run, computed per row (L1 outputs; blocks with more than RMAX runs)
            for (uint32_t d = 0; d < nv; ++d) {
                const uint32_t src = l1 + d * ROW_L1;
                uint32_t w = 0;
                while (w < WV) {
                    const uint32_t col = opage(tile0 + w) % NF;
                    uint32_t n = 1;
                    while (w + n < WV && opage(tile0 + w + n) % NF == col + n) {
                        ++n;
                    }
                    const uint32_t c0 = col * 32;
                    if (c0 < AMM_RM_N) {
                        const uint32_t cols = (c0 + n * 32 <= AMM_RM_N) ? n * 32 : AMM_RM_N - c0;
                        const uint32_t row = row0 + d;
                        constexpr uint32_t NB = AMM_RM_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
                        const uint32_t bank = row % NB;
                        const uint64_t dst = get_noc_addr_from_bank_id<AMM_RM_DRAM == 1>(
                            bank, addr + (row / NB) * AMM_RM_ROWB + c0 * E);
#ifdef AMM_OUT_POSTED
                        fence->write_rm(src + w * SRC_ROW, dst, cols * E, bank, vc_of(bank));
#else
                        (void)fence;
                        noc_async_write(src + w * SRC_ROW, dst, cols * E, noc_index,
                                        AMM_RM_DRAM ? vc_of(bank) : NOC_UNICAST_WRITE_VC);
#endif
                    }
                    w += n;
                }
            }
        }
#ifdef AMM_RM_RING
        // (a two-row CB the compute refills: this row's posted / plain writes have left L1 first)
#ifdef AMM_OUT_POSTED
        noc_async_posted_writes_flushed();
#else
        noc_async_writes_flushed();
#endif
#endif
        cb_pop_front(rm_cb, W);
    }
}
}  // namespace amm_rm
#endif
