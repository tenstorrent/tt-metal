// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// kwalk_unpack_balance bench: the op's raw K-walk (kw::matmul_accumulate_interm, packer-L1-acc fp32 partials) alone,
// operands resident in L1 (A: BM x BK, B: BK x BN tiles, tile row-major), walked NKB times (every K-block re-reads
// the same resident pages, so the result is NKB * A @ B accumulated block by block in the same order as the op).
//
// The block is tiled by two pass shapes, grouped by shape within each K-block:
//   rows [ROWS_COL, BM): 1 x SBW row passes   (SrcB = A tile reused across the row, SrcA streams B tiles)  <- the op
//   rows [0, ROWS_COL):  SBHC x 1 column passes (SrcA = B tile reused down the column, SrcB streams A tiles)
// ROWS_COL = 0 is the op's walk. ALT: odd K-blocks run the column group first (one unpack re-init per K-block).
// Each output tile sums the same MVMUL products in the same K order under every tiling (bit-identical).
//
// RAW-LLK (same justification as the op's kwalk.hpp: DEST advance by address modifier instead of the per-tile SETC16
// of every matmul_block flavour; one reserve / push of the partials block). The pass functions are verbatim copies of
// the op's pass_begin / math_call / subblock_pass, plus diagnostic hooks:
//   DIAG bit 0 (unpack-only): math issues only each tile's last MVMUL (which releases the streamed source): the walk
//          runs at the unpackers' (and packer's) pace. Wrong output by construction.
//   DIAG bit 1 (math-only):   the unpack thread marks the sources valid with UNPACR_NOP (zero-source, no L1 read):
//          the walk runs at the FPU's (and packer's) pace. Wrong output by construction.
//   DIAG bit 2 (no-pack):     the pass packs nothing. Bits combine (3 = sync / call overhead floor).

#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include <api/debug/kernel_profiler.hpp>

constexpr uint32_t CB_A = 0;   // in0 -> SrcB
constexpr uint32_t CB_B = 1;   // in1 -> SrcA
constexpr uint32_t CB_P = 24;  // fp32 partials (the output shard)

constexpr uint32_t BM = get_compile_time_arg_val(0);
constexpr uint32_t BN = get_compile_time_arg_val(1);
constexpr uint32_t BK = get_compile_time_arg_val(2);
constexpr uint32_t NKB = get_compile_time_arg_val(3);
constexpr uint32_t ROWS_COL = get_compile_time_arg_val(4);
constexpr uint32_t DIAG = get_compile_time_arg_val(5);
constexpr bool ALT = get_compile_time_arg_val(6) != 0;
constexpr uint32_t SBW = get_compile_time_arg_val(7);
constexpr uint32_t SBHC = get_compile_time_arg_val(8);
constexpr uint32_t FLAG_ADDR = get_compile_time_arg_val(9);  // 0: no noise writer

static_assert(ROWS_COL % SBHC == 0 && ROWS_COL <= BM);
static_assert(BN % SBW == 0);
static_assert(SBW >= 1 && SBHC >= 2);

namespace kwb {

#ifdef TRISC_MATH
constexpr uint32_t mm_phases = to_underlying(MATH_FIDELITY) == 0 ? 1 : to_underlying(MATH_FIDELITY);
constexpr uint8_t AM_ADVANCE = ADDR_MOD_3;
constexpr uint8_t AM_RESET = ADDR_MOD_6;
constexpr uint8_t AM_PHASE = ADDR_MOD_7;

ALWI void set_addrmods() {
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 64, .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(AM_ADVANCE);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 1, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(AM_RESET);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 1, .clr = 0},
    }
        .set(AM_PHASE);
}

static bool pass_throttled = false;

template <uint32_t rt, uint32_t ct>
ALWI void pass_begin(uint32_t in0_cb, uint32_t in1_cb) {
    const bool thr = (*throttle_ptr % 2) != 0;
    if (!thr && throttled_mop_status != 0) {
        llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE>(in0_cb, in1_cb, 0, ct, rt);
        throttled_mop_status = 0;
        set_addrmods();
    }
    pass_throttled = thr;
    if (!thr) {
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    }
}

template <uint32_t rt, uint32_t ct>
ALWI void math_call(uint32_t in0_cb, uint32_t in1_cb) {
    constexpr bool reuse_a = ct >= rt;
    constexpr uint32_t t_dim = reuse_a ? rt : ct;
    constexpr uint32_t rut_dim = reuse_a ? ct : rt;
    if (pass_throttled) {
        matmul_block_math_dynamic_throttle(in0_cb, in1_cb, 0, 0, ct, rt);
        return;
    }
    constexpr uint32_t clr_tile = reuse_a ? p_setrwc::CLR_A : p_setrwc::CLR_B;
    constexpr uint32_t clr_row = reuse_a ? p_setrwc::CLR_B : p_setrwc::CLR_A;
#pragma GCC unroll 8
    for (uint32_t t = 0; t < t_dim; ++t) {
#pragma GCC unroll 8
        for (uint32_t u = 0; u < rut_dim; ++u) {
            if constexpr ((DIAG & 1) == 0) {
                for (uint32_t p = 0; p + 1 < mm_phases; ++p) {
                    lltt::replay(ckernel::math::replay_buf_offset, 15);
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, AM_PHASE, 0);
                }
                lltt::replay(ckernel::math::replay_buf_offset, 15);
            }
            if (u + 1 == rut_dim && t + 1 == t_dim) {
                TTI_MVMUL(clr_tile, 0, AM_RESET, 0);
            } else {
                TTI_MVMUL(clr_tile, 0, AM_ADVANCE, 0);
            }
        }
        if (t + 1 == t_dim) {
            TTI_SETRWC(clr_row, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
        } else {
            TTI_SETRWC(clr_row, 0, 0, 0, 0, 0);
        }
    }
}
#endif

#ifdef TRISC_UNPACK
// DIAG 2: mark the sources valid in the real walk's order, no L1 reads.
template <uint32_t rt, uint32_t ct>
ALWI void unpack_fake() {
    constexpr bool reuse_a = ct >= rt;
    constexpr uint32_t t_dim = reuse_a ? rt : ct;
    constexpr uint32_t rut_dim = reuse_a ? ct : rt;
    for (uint32_t t = 0; t < t_dim; ++t) {
        if constexpr (reuse_a) {
            TTI_UNPACR_NOP(SrcB, 0, 0, p_unpacr_nop::SET_DVALID, 0, 1, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
            for (uint32_t u = 0; u < rut_dim; ++u) {
                TTI_UNPACR_NOP(SrcA, 0, 0, p_unpacr_nop::SET_DVALID, 0, 1, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
            }
        } else {
            TTI_UNPACR_NOP(SrcA, 0, 0, p_unpacr_nop::SET_DVALID, 0, 1, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
            for (uint32_t u = 0; u < rut_dim; ++u) {
                TTI_UNPACR_NOP(SrcB, 0, 0, p_unpacr_nop::SET_DVALID, 0, 1, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
            }
        }
    }
}
#endif

template <uint32_t sb_h, uint32_t W>
ALWI void subblock_pass(uint32_t inner, uint32_t in0_index, uint32_t in1_index, uint32_t pack0) {
    tile_regs_acquire();
    MATH((pass_begin<sb_h, W>(CB_A, CB_B)));
    for (uint32_t k = 0; k < inner; ++k) {
        if constexpr ((DIAG & 2) != 0) {
            UNPACK((unpack_fake<sb_h, W>()));
        } else {
            UNPACK((llk_unpack_AB_matmul(CB_A, CB_B, in0_index, in1_index, W, sb_h, BK)));
        }
        MATH((math_call<sb_h, W>(CB_A, CB_B)));
        in0_index++;
        in1_index += BN;
    }
    tile_regs_commit();
    tile_regs_wait();
    if constexpr ((DIAG & 4) == 0) {
        for (uint32_t r = 0; r < sb_h; ++r) {
            for (uint32_t c = 0; c < W; ++c) {
                pack_tile<true>(r * W + c, CB_P, pack0 + r * BN + c);
            }
        }
    }
    tile_regs_release();
}

// 1 x SBW row passes over rows [ROWS_COL, BM)
ALWI void row_group() {
    for (uint32_t m = ROWS_COL; m < BM; ++m) {
        for (uint32_t n = 0; n < BN / SBW; ++n) {
            subblock_pass<1, SBW>(BK, m * BK, n * SBW, m * BN + n * SBW);
        }
    }
}

// SBHC x 1 column passes over rows [0, ROWS_COL)
ALWI void col_group() {
    for (uint32_t g = 0; g < ROWS_COL / SBHC; ++g) {
        for (uint32_t n = 0; n < BN; ++n) {
            subblock_pass<SBHC, 1>(BK, g * SBHC * BK, n, g * SBHC * BN + n);
        }
    }
}

// Only the unpack MOP depends on the walk direction (reuse_a): the math replay (15 MVMULs) is shared and the raw walk
// issues each tile's 16th MVMUL itself, so switching shapes re-programs the unpack MOP only.
ALWI void unpack_mode(bool col) {
    if (col) {
        UNPACK((llk_unpack_AB_matmul_init(CB_A, CB_B, 0, 1, SBHC, BK)));
    } else {
        UNPACK((llk_unpack_AB_matmul_init(CB_A, CB_B, 0, SBW, 1, BK)));
    }
}

}  // namespace kwb

void kernel_main() {
    constexpr uint32_t a_tiles = BM * BK, b_tiles = BK * BN, p_tiles = BM * BN;
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_A, CB_B, CB_P);
    cb_reserve_back(CB_A, a_tiles);
    cb_push_back(CB_A, a_tiles);
    cb_reserve_back(CB_B, b_tiles);
    cb_push_back(CB_B, b_tiles);
    cb_wait_front(CB_A, a_tiles);
    cb_wait_front(CB_B, b_tiles);

    constexpr bool has_rows = ROWS_COL < BM;
    constexpr bool has_cols = ROWS_COL > 0;
    reconfig_data_format(CB_B, CB_A);
    PACK((pack_reconfig_data_format(CB_P)));
    if constexpr (has_rows) {
        matmul_block_init(CB_A, CB_B, 0, SBW, 1, BK);
    } else {
        matmul_block_init(CB_A, CB_B, 0, 1, SBHC, BK);
    }
    MATH((kwb::set_addrmods()));
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_reserve_back(CB_P, p_tiles);
    bool col_mode = !has_rows;
    {
        DeviceZoneScopedN("kwalk");
        for (uint32_t kb = 0; kb < NKB; ++kb) {
            if (kb == 1) {
                PACK((llk_pack_reconfig_l1_acc(1)));
            }
            if constexpr (has_rows && has_cols) {
                const bool cols_first = ALT && (kb & 1);
                if (cols_first) {
                    if (!col_mode) {
                        kwb::unpack_mode(true);
                        col_mode = true;
                    }
                    kwb::col_group();
                    kwb::unpack_mode(false);
                    col_mode = false;
                    kwb::row_group();
                } else {
                    if (col_mode) {
                        kwb::unpack_mode(false);
                        col_mode = false;
                    }
                    kwb::row_group();
                    kwb::unpack_mode(true);
                    col_mode = true;
                    kwb::col_group();
                }
            } else if constexpr (has_rows) {
                kwb::row_group();
            } else {
                kwb::col_group();
            }
        }
    }
    cb_push_back(CB_P, p_tiles);
    PACK((llk_pack_reconfig_l1_acc(0)));
    if constexpr (FLAG_ADDR != 0) {
        PACK((*reinterpret_cast<volatile uint32_t*>(FLAG_ADDR) = 1));
    }
}
