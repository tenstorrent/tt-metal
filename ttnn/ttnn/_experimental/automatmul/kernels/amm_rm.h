// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul row-major output (NAT12b, DESIGN.md "Row-major output"): tt-metal's untilize_out / a ROW_MAJOR
// output_tensor, written natively by the 1D / 2D programs (one output block per core).
// Compute (mm2d_compute.cpp, AMM_OUT_RM = the row-major CB's index): the block's final tiles are packed into cb_out as
// always (subblock order: nsr x nsc subblocks of SH x SW tiles, epilogue applied); after the K loop one pass copies each
// tile row's W = nsc SW tiles back into Dst, UB at a time (the largest divisor of W <= 4: four fp32 Dst tiles at any
// sync mode), and pack_untilize_dest<UB, W> writes them as 32 rows of W x 32 datums into the row-major CB (reserve /
// push W tiles' bytes per tile row), as tt-metal's reblock_and_untilize and GCB4's amm_epi::untilize_rows (which takes
// a row-major-ordered block). It runs once, after every matmul of the kernel (the BH untilize init reprograms the math
// thread's Dst remap: nothing packs tiles after it).
// Writers (AMM_OUT_RM in the data-movement kernels): amm_rm_block() takes the row-major CB tile row by tile row and
// writes each of its 32 datum rows as row pages: page = the output's row, one write per run of consecutive output tile
// columns (the writer's page remap, AMM_OPAGE / AMM_OPAGE_R1, gives each tile's column), clipped at AMM_RM_M rows and
// AMM_RM_N columns; AMM_RM_E bytes per datum, AMM_RM_ROWB the row pages' aligned size.
#pragma once
#include <cstdint>

#if defined(AMM_OUT_RM) && (defined(TRISC_MATH) || defined(TRISC_PACK) || defined(TRISC_UNPACK) || defined(COMPILE_FOR_TRISC))
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"

namespace amm_rm {
constexpr uint32_t ub_of(uint32_t W) { return W % 4 == 0 ? 4 : (W % 3 == 0 ? 3 : (W % 2 == 0 ? 2 : 1)); }

// out_cb: nsr x nsc subblocks of SH x SW tiles in push order; W = nsc SW
template <uint32_t SW, uint32_t SH, uint32_t W>
inline void untilize_block(uint32_t out_cb, uint32_t rm_cb, uint32_t nsr) {
    constexpr uint32_t UB = ub_of(W);
    constexpr uint32_t NSC = W / SW;
    static_assert(W % SW == 0, "amm_rm: whole subblocks along the block's width");
    reconfig_data_format_srca(out_cb);
    pack_reconfig_data_format(rm_cb);
    copy_init(out_cb);
    pack_untilize_dest_init<UB, W>(rm_cb);
    const uint32_t rows = nsr * SH;
    cb_wait_front(out_cb, rows * W);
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
    cb_pop_front(out_cb, rows * W);
}
}  // namespace amm_rm
#endif

#if defined(AMM_OUT_RM) && !(defined(TRISC_MATH) || defined(TRISC_PACK) || defined(TRISC_UNPACK) || defined(COMPILE_FOR_TRISC))
#include "api/dataflow/dataflow_api.h"
namespace amm_rm {
// the block's rows (rows_t tile rows of W tiles; its first output tile tile0, NF output tiles per row) from rm_cb.
// opage(p): the writer's page remap (output tile p -> the tile it lands on); wr(src, row, byte_off, bytes): one write
// of row page `row` at byte_off. Pops every tile row (rows past AMM_RM_M are popped unwritten).
// valid: the block lies inside the output (a padded block of the grid is popped unwritten); its columns past the
// output's last tile column are not written either.
template <typename OPage, typename Wr>
FORCE_INLINE void block(uint32_t rm_cb, uint32_t tile0, uint32_t rows_t, uint32_t W, uint32_t NF, bool valid,
                        OPage opage, Wr wr) {
    constexpr uint32_t E = AMM_RM_E;
    const uint32_t m0 = tile0 / NF;  // the block's first tile row
    const uint32_t n0 = tile0 % NF;  // its first tile column (before the page remap)
    const uint32_t WV = valid ? (n0 + W <= NF ? W : NF - n0) : 0;
    for (uint32_t r = 0; r < rows_t; ++r) {
        cb_wait_front(rm_cb, W);
        const uint32_t l1 = get_read_ptr(rm_cb);
        const uint32_t row0 = (m0 + r) * 32;
        for (uint32_t d = 0; d < 32 && WV > 0 && row0 + d < AMM_RM_M; ++d) {
            const uint32_t src = l1 + d * W * 32 * E;
            uint32_t w = 0;
            while (w < WV) {
                const uint32_t col = opage(tile0 + r * NF + w) % NF;  // the output tile column of tile w
                uint32_t n = 1;
                while (w + n < WV && opage(tile0 + r * NF + w + n) % NF == col + n) {
                    ++n;
                }
                const uint32_t c0 = col * 32;
                if (c0 < AMM_RM_N) {
                    const uint32_t cols = (c0 + n * 32 <= AMM_RM_N) ? n * 32 : AMM_RM_N - c0;
                    wr(src + w * 32 * E, row0 + d, c0 * E, cols * E);
                }
                w += n;
            }
        }
        cb_pop_front(rm_cb, W);
    }
}

// one row segment: page `row` of the row-major output at base `addr` (interleaved over the banks, AMM_RM_ROWB bytes per
// page), byte_off into it; DRAM (AMM_RM_DRAM 1) posted through the writer's fence (AMM_OUT_POSTED) on the page's static
// VC (vc_of(row)), else a plain write
template <typename Fence, typename Vc>
FORCE_INLINE void write_row(Fence* fence, uint32_t addr, uint32_t src, uint32_t row, uint32_t off, uint32_t bytes,
                            Vc vc_of) {
    constexpr uint32_t NB = AMM_RM_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
    const uint32_t bank = row % NB;
    const uint64_t dst = get_noc_addr_from_bank_id<AMM_RM_DRAM == 1>(bank, addr + (row / NB) * AMM_RM_ROWB + off);
#ifdef AMM_OUT_POSTED
    fence->write_rm(src, dst, bytes, bank, vc_of(row));
#else
    (void)fence;
    noc_async_write(src, dst, bytes, noc_index, AMM_RM_DRAM ? vc_of(row) : NOC_UNICAST_WRITE_VC);
#endif
}
}  // namespace amm_rm
#endif
