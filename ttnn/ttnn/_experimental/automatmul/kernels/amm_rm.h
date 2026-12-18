// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul row-major output (NAT12b / NAT17 / NAT19, DESIGN.md "Row-major output"): tt-metal's untilize_out / a
// ROW_MAJOR output_tensor, written natively by every family (1D / 2D: one output block per core; BANDS / ROWS).
// Compute (NAT19: the untilize fused into the final pack). The row-major CB AMM_OUT_RM holds the core's whole block (the
// tiled out CB shrinks to one tile: the same L1 as the tiled plan); each tile row is W tiles' bytes, 32 rows of W x 32
// datums. The final Dst tiles are packed untilized straight into it (pack_untilize_dest), where the tiled output packs
// them into cb_out:
// - mm2d_compute (1D / 2D): each final subblock (SH x SW Dst tiles, row-major) at column c SW of its SH tile rows
//   (pack_sub; the SH tile rows reserved at the row's first subblock and pushed after its last), so the writer takes a
//   subblock row while the next one computes;
// - compute.cpp (BANDS / ROWS): the copy-out pass the tiled output already runs (fp32 partials, + bias, epilogue) takes
//   each tile row in pieces of UB tiles (ub_of: UB divides W, UB <= the pass's 8 Dst tiles) and packs them untilized;
//   SPILL 0 (the whole MR x W block in Dst) packs tile row by tile row from Dst.
// pack_untilize_dest reads Dst with a 16-row stride, which needs the BH Dst remap (remap_addrs + swizzle_32b); remap_on()
// sets it on the math thread where no Dst tile is live (the LLK waits for every pending pack first) and it stays on to
// the kernel's end, as in the BH LLK's canonical state (llk_math_hw_cleanup) and tt-metal's deepseek kernels, which run
// every op under it: the remap is transparent to the math, unpack-to-Dst, SFPU and tile packs. NAT12b / NAT17 ran a
// serial pass after the last pack instead (copy_tile back, pack_untilize_dest), which QB2 293494 measured at 0.98-1.29 x
// the tiled plan + to_layout.
// Writers (AMM_OUT_RM in the data-movement kernels): block() takes the row-major CB tile row by tile row and writes each
// of its 32 datum rows as row pages: page = the output's row, one write per run of consecutive output tile columns (the
// writer's page remap, AMM_OPAGE / AMM_OCOL, gives each tile's column), clipped at AMM_RM_M rows and AMM_RM_N columns;
// AMM_RM_E bytes per datum, AMM_RM_ROWB the row pages' aligned size. A row segment is the largest request the layout
// allows: consecutive pages of an interleaved row-major tensor sit in different banks, and the rows of one bank (d, d + 8,
// ...) are not contiguous in the CB. DRAM (NAT19): per tile row, bank by bank (the rows d = b, b + 8, b + 16, b + 24 of
// bank b), the bank's door and static VC set once (noc_async_write_set_state) and each segment issued with only its
// addresses and size (noc_async_write_with_state); the banks in an order rotated per block (rot), so the cores that write
// the same rows at once spread over the eight banks instead of all writing bank d % 8 together.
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
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"

namespace amm_rm {
// the Dst remap pack_untilize_dest needs (math thread; no Dst tile live; stays on)
ALWI void remap_on() { MATH((llk_math_reconfig_remap(true))); }

// the packer in untilize mode for the row-major CB: pieces of SW tiles of rows of W tiles (the remap: remap_on())
template <uint32_t SW, uint32_t W>
ALWI void pack_init(uint32_t rm_cb) {
    pack_untilize_dest_init<SW, W, false, TILE_C_DIM, false, false>(rm_cb);
}

// SH x SW Dst tiles (row-major, from Dst tile t0) -> columns c SW .. c SW + SW - 1 of the SH tile rows at the CB's write
// pointer (the caller waits for Dst and releases it)
template <uint32_t SW, uint32_t W>
ALWI void pack_sub(uint32_t rm_cb, uint32_t SH, uint32_t c, uint32_t t0 = 0) {
    pack_untilize_dest<SW, W>(rm_cb, SH, c, t0);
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
template <typename OPage, typename Fence, typename Vc>
FORCE_INLINE void block(uint32_t rm_cb, uint32_t tile0, uint32_t rows_t, uint32_t W, uint32_t NF, bool valid,
                        OPage opage, Fence* fence, uint32_t addr, Vc vc_of) {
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
        cb_pop_front(rm_cb, W);
    }
}
}  // namespace amm_rm
#endif
