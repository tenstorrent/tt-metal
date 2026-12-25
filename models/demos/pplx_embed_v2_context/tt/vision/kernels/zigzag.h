// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// LoFi matmul of a block of 2 x N tiles (or N x 2) that unpacks each tile as rarely as possible:
//
//   DEST(p, s) += sum over k of pair(p, k) * stream(s, k)      p = 0, 1, s = 0 .. N - 1
//
// The usual order of the products keeps one operand and loads a tile of the other one for every product. A product takes 16 cycles and
// so does an unpack at best, so the unpacker sets the pace. Here the products go (s0 p0) (s0 p1) (s1 p1) (s1 p0) (s2 p0) ...: each step
// changes one operand only, in turns, which makes N + 1 and N unpacks on the two unpackers for 2 N products.
// The result does not depend on the order: the sum over k is the same for every DEST tile.
//
// PairInB: the pair is the two rows of in0 (SrcB) and the stream the columns of in1 (SrcA); else the pair is two columns of in1 and the
// stream the rows of in0. Product j goes to DEST tile j: stream s = j / 2, pair p = zigzag_pair(j).
//
// zigzag_begin() after the usual hardware set-up (formats in place), zigzag_end() before any other unpack or math call; both wait for the
// unpack thread's queue, since the addresses here are set by Tensix instructions and elsewhere by the RISC.

#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/experimental/matmul_custom.h"
#include "api/compute/matmul.h"

constexpr uint32_t zigzag_pair(uint32_t j) { return ((j + 1) / 2) % 2; }

#ifdef TRISC_UNPACK
namespace zigzag {
// GPRs of the unpack thread: addresses of the next stream tile and of the two pair tiles, and their steps
constexpr uint32_t S = p_gpr_unpack::TMP0, S_STEP = p_gpr_unpack::TMP1, P0 = 14, P1 = 15, S_NEXT_K = 17, P_NEXT_K = 40;

inline void set_gpr(uint32_t r, uint32_t v) {
    TT_SETDMAREG(0, v & 0xFFFF, 0, 2 * r);
    TT_SETDMAREG(0, v >> 16, 0, 2 * r + 1);
}

template <bool PairInB>
inline void unpack_begin() {
    tensix_sync();
    wait_for_next_context(1);
    if (unp_cfg_context) {
        switch_config_context(unp_cfg_context);  // the addresses below are those of context 0
    }
    constexpr uint32_t PAIR = PairInB ? p_srcs::SrcB : p_srcs::SrcA, STREAM = PairInB ? p_srcs::SrcA : p_srcs::SrcB;
    constexpr uint32_t PAIR_AT = PairInB ? THCON_SEC1_REG3_Base_address_ADDR32 : THCON_SEC0_REG3_Base_address_ADDR32;
    constexpr uint32_t STREAM_AT = PairInB ? THCON_SEC0_REG3_Base_address_ADDR32 : THCON_SEC1_REG3_Base_address_ADDR32;
#define ZZ_UNPACK(src) TTI_UNPACR(src, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1)
#define ZZ_STREAM_THEN(pair)                          \
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON); \
    TTI_WRCFG(S, 0, STREAM_AT);                       \
    TTI_NOP;                                          \
    ZZ_UNPACK(STREAM);                                \
    TTI_ADDDMAREG(0, S, S, S_STEP);                   \
    TTI_WRCFG(pair, 0, PAIR_AT);                      \
    TTI_NOP;                                          \
    ZZ_UNPACK(PAIR)
    load_replay_buf(0, 23, [] {
        ZZ_STREAM_THEN(P1);  // 0 .. 7
        ZZ_STREAM_THEN(P0);  // 8 .. 15
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);  // 16 .. 19: first tile of a step
        TTI_WRCFG(P0, 0, PAIR_AT);
        TTI_NOP;
        ZZ_UNPACK(PAIR);
        TTI_ADDDMAREG(0, S, S, S_NEXT_K);  // 20 .. 22: to the next k
        TTI_ADDDMAREG(0, P0, P0, P_NEXT_K);
        TTI_ADDDMAREG(0, P1, P1, P_NEXT_K);
    });
#undef ZZ_STREAM_THEN
#undef ZZ_UNPACK
}

// pair / stream: tile sizes and first tiles; all steps in tiles
inline void unpack(uint32_t pair_cb, uint32_t stream_cb, uint32_t p0, uint32_t p1, uint32_t p_next_k, uint32_t s0, uint32_t s_step,
                   uint32_t s_next_k, uint32_t n, uint32_t steps) {
    const auto &pc = get_local_cb_interface(get_operand_id(pair_cb)), &sc = get_local_cb_interface(get_operand_id(stream_cb));
    const uint32_t pb = pc.fifo_page_size, sb = sc.fifo_page_size;
    set_gpr(P0, pc.fifo_rd_ptr - 1 + p0 * pb);
    set_gpr(P1, pc.fifo_rd_ptr - 1 + p1 * pb);
    set_gpr(P_NEXT_K, p_next_k * pb);
    set_gpr(S, sc.fifo_rd_ptr - 1 + s0 * sb);
    set_gpr(S_STEP, s_step * sb);
    set_gpr(S_NEXT_K, (s_next_k - n * s_step) * sb);
    for (uint32_t k = 0; k < steps; ++k) {
        TTI_REPLAY(16, 4, 0, 0);
        for (uint32_t i = 0; i + 1 < n; i += 2) {
            TTI_REPLAY(0, 16, 0, 0);
        }
        if (n % 2) {
            TTI_REPLAY(0, 8, 0, 0);
        }
        TTI_REPLAY(20, 3, 0, 0);
    }
}
}  // namespace zigzag
#endif

#ifdef TRISC_MATH
namespace zigzag {
template <bool PairInB>
inline void math_begin() {
    addr_mod_t{  // the last MVMUL of a product: to the next DEST tile
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 64, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_5);
    addr_mod_t{  // the last one of a step: back to the first DEST tile
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 1, .cr = 1},
    }
        .set(ADDR_MOD_3);
#define ZZ_PRODUCT(last_clear)                             \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);       \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);       \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);       \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);       \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);       \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);       \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);       \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);       \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);       \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);       \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);       \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);       \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);       \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);       \
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);       \
    TTI_MVMUL(last_clear, 0, ADDR_MOD_5, 0)
    load_replay_buf(0, 32, [] {
        ZZ_PRODUCT(PairInB ? p_setrwc::CLR_B : p_setrwc::CLR_A);
        ZZ_PRODUCT(PairInB ? p_setrwc::CLR_A : p_setrwc::CLR_B);
    });
#undef ZZ_PRODUCT
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
}

inline void math(uint32_t n, uint32_t steps) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    for (uint32_t k = 0; k < steps; ++k) {
        for (uint32_t i = 0; i + 1 < n; ++i) {
            TTI_REPLAY(0, 32, 0, 0);
        }
        TTI_REPLAY(0, 31, 0, 0);
        TTI_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);
    }
}
}  // namespace zigzag
#endif

template <bool PairInB>
ALWI void zigzag_begin(uint32_t in0, uint32_t in1) {
    // counters, tile sizes and address modes of a LoFi matmul; its replay image is replaced below
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, false, 2, 1, 1)));
    MATH((llk_math_matmul_init_no_mop<MathFidelity::LoFi, 0>(in0, in1, false, 2, 1)));
    UNPACK((zigzag::unpack_begin<PairInB>()));
    MATH((zigzag::math_begin<PairInB>()));
}

ALWI void zigzag_end() { UNPACK((tensix_sync())); }

// Rows r0, r1 of in0 (first tiles i0, i1; the k are consecutive) times n columns of in1 from tile j0 on, k_stride tiles from one k to the next
ALWI void zigzag_rows(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t j0, uint32_t k_stride, uint32_t n, uint32_t steps) {
    UNPACK((zigzag::unpack(in0, in1, i0, i1, 1, j0, 1, k_stride, n, steps)));
    MATH((zigzag::math(n, steps)));
}

// n rows of in0 from tile i0 on (row_stride tiles apart, the k are consecutive) times the columns j0, j0 + 1 of in1
ALWI void zigzag_columns(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t row_stride, uint32_t j0, uint32_t k_stride, uint32_t n, uint32_t steps) {
    UNPACK((zigzag::unpack(in1, in0, j0, j0 + 1, k_stride, i0, row_stride, 1, n, steps)));
    MATH((zigzag::math(n, steps)));
}
