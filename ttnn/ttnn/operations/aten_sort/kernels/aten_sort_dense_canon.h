// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_sort dense canonicalize, TTI (Perf 2, block_sort_v2): one FULL dense tile (every position < pos2_end) of the
// long paths' block sorts (dense_row, long_line_sort phase A) -> the same canonical (key, position word) pairs as
// aten_sort_sfpu.h canonicalize_dense_tile (aten_sort_common.h encoding), bit for bit. Partial tiles (at most one per
// line) keep the sfpi version. Included by aten_sort_compute.cpp on Blackhole only (SFPSHFT's copy-shift mode 5 does
// not exist elsewhere: inexpressible there, the sfpi version stays).
//
// RAW-LLK / sfpi bypass (measured, Blackhole p150b; do not "fix" back): canonicalize_dense_tile is op-local sfpi (no
// kernel_lib helper writes a 2-out key / position pair); it costs 2.66 us per 2-tile slab (~56 cycles / vector: a
// runtime-built 32-bit position constant per vector, the sentinel test on every vector, v_if / v_elseif chains,
// constants re-loaded). Here: ~28 TTI per vector, every position offset a compile-time SFPIADD immediate on a
// lane-position register (as aten_sort_net.h raw::dense_tile), constants resident in LREG4..6, the class overrides
// under single SETCC / SFPIADD-CC windows: ~1.49 us per slab. Whole op (perf_experiments/block_sort_v2, medians of 3):
// golden sort_one_row 33.0 -> 31.8 us, sort_2048 37.4 -> 36.4, topk_large_k 31.1 -> 30.0; (4096, 2048) 916 -> 873.
//
// Registers (index tracking OFF): LREG0 x word -> magnitude, LREG1 sign, LREG2 position word, LREG3 scratch / key;
// LREG4 = KEY_EXP_ONE, LREG5 = 0x7FFFFFFF, LREG6 = -(INF_MAG + 1) (float), LREG7 = lane 2p + face base.
// Element (R, C) of dense tile u is position p = 32 (t0 + 32 u + R) + C; the lane / vector offsets of 2p are
// raw::dense_tile's: lane2 = ((tid & 0x30) << 2) + ((tid & 0xE) << 1), vector V of face F: 1024 (F >> 1) +
// 256 (V >> 1) + 32 (F & 1) + 2 (V & 1).
#pragma once

namespace aten_sort_dense_canon {

#ifdef TRISC_MATH
using namespace ckernel;

constexpr auto CI32 = InstrModLoadStore::INT32;
constexpr uint32_t shr_imm(uint32_t n) { return (0u - n) & 0xFFFu; }
constexpr uint32_t IADD_IMM = sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE;
constexpr uint32_t IADD_REG = sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE;
constexpr uint32_t SHFT_IMM = 1;      // dest <<= imm (negative: logical >>)
constexpr uint32_t SHFT_IMM_SRC = 5;  // dest = lreg_c << imm

template <uint32_t LREG>
ALWI void loadi32_rt(uint32_t v) {
    TT_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_USHORT, v & 0xFFFF);
    TT_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_UPPER, v >> 16);
}
template <uint32_t LREG, uint32_t V>
ALWI void loadi32_ct() {
    TTI_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_USHORT, V & 0xFFFF);
    TTI_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_UPPER, V >> 16);
}

template <bool DESC, bool INTK, uint32_t V>
ALWI void canon_vec() {
    using namespace aten_sort;
    constexpr uint32_t ADDR = 2 * V;
    constexpr uint32_t OFF = 256 * (V >> 1) + 2 * (V & 1);
    TTI_SFPLOAD(p_sfpu::LREG0, CI32, ADDR_MOD_7, ADDR);
    TTI_SFPIADD(OFF, p_sfpu::LREG7, p_sfpu::LREG2, IADD_IMM);  // 2p
    // tie bit 30: bit 0 of (w ^ sign) (float) / of x (int32), inverted when descending
    TTI_SFPSHFT(31, p_sfpu::LREG0, p_sfpu::LREG3, SHFT_IMM_SRC);  // bit 31 = bit 0
    if constexpr (!INTK) {
        TTI_SFPXOR(0, p_sfpu::LREG0, p_sfpu::LREG3, 0);  // bit 31 ^= sign
    }
    if constexpr (DESC) {
        TTI_SFPNOT(0, p_sfpu::LREG3, p_sfpu::LREG3, 0);
    }
    TTI_SFPSHFT(shr_imm(31), 0, p_sfpu::LREG3, SHFT_IMM);
    TTI_SFPSHFT(30, 0, p_sfpu::LREG3, SHFT_IMM);
    TTI_SFPOR(0, p_sfpu::LREG3, p_sfpu::LREG2, 0);
    if constexpr (INTK) {
        // sign-magnitude word: negative words flip their magnitude bits
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPXOR(0, p_sfpu::LREG5, p_sfpu::LREG0, 0);
        TOPK_SFPENCC_ALL_LANES_ON();
        TTI_SFPSHFT(shr_imm(31), p_sfpu::LREG0, p_sfpu::LREG1, SHFT_IMM_SRC);
        TTI_SFPSHFT(31, 0, p_sfpu::LREG1, SHFT_IMM);  // sign bit
        TTI_SFPAND(0, p_sfpu::LREG5, p_sfpu::LREG0, 0);
        TTI_SFPSHFT(shr_imm(1), 0, p_sfpu::LREG0, SHFT_IMM);
        TTI_SFPIADD(0, p_sfpu::LREG4, p_sfpu::LREG0, IADD_REG);
        TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, CI32, ADDR_MOD_7, ADDR);
    } else {
        TTI_SFPSHFT(shr_imm(31), p_sfpu::LREG0, p_sfpu::LREG1, SHFT_IMM_SRC);  // sign 0 / 1
        TTI_SFPAND(0, p_sfpu::LREG5, p_sfpu::LREG0, 0);                        // magnitude
        TTI_SFPSHFT(shr_imm(1), p_sfpu::LREG0, p_sfpu::LREG3, SHFT_IMM_SRC);
        TTI_SFPIADD(0, p_sfpu::LREG4, p_sfpu::LREG3, IADD_REG);  // key magnitude: (m >> 1) + KEY_EXP_ONE
        // +-0: key 0, position 2p | sign
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
        TTI_SFPIADD(OFF, p_sfpu::LREG7, p_sfpu::LREG2, IADD_IMM);
        TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG2, 0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
        TOPK_SFPENCC_ALL_LANES_ON();
        // NaN (m > INF_MAG): key NAN_KEY (no sign), position 2p
        TTI_SFPIADD(0, p_sfpu::LREG6, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_GTE0);
        TTI_SFPIADD(OFF, p_sfpu::LREG7, p_sfpu::LREG2, IADD_IMM);
        TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_USHORT, NAN_KEY & 0xFFFF);
        TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_UPPER, NAN_KEY >> 16);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
        TOPK_SFPENCC_ALL_LANES_ON();
        TTI_SFPSHFT(31, 0, p_sfpu::LREG1, SHFT_IMM);
        TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG3, 0);
        TTI_SFPSTORE(p_sfpu::LREG3, CI32, ADDR_MOD_7, ADDR);
    }
    TTI_SFPSTORE(p_sfpu::LREG2, CI32, ADDR_MOD_7, 128 + ADDR);
}

template <bool DESC, bool INTK, uint32_t... V>
ALWI void canon_face(std::integer_sequence<uint32_t, V...>) {
    (canon_vec<DESC, INTK, V>(), ...);
}

// One full dense key tile (DEST tile dst_tile) and its position tile (+2 tiles).
template <bool DESC, bool INTK>
__attribute__((noinline)) void canon_dense_full(uint32_t dst_tile, uint32_t tile_pos2) {
    using namespace aten_sort;
    TTI_SFPCONFIG(0x000, 0xF, 1);  // index tracking off (ALU writes to LREG4..7)
    TTI_SFPNOP;
    TTI_SFPNOP;
    TOPK_SFPENCC_ALL_LANES_ON();
    TTI_SFPMOV(0, p_sfpu::LTILEID, p_sfpu::LREG7, 0);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, 0x30);
    TTI_SFPAND(0, p_sfpu::LREG7, p_sfpu::LREG1, 0);
    TTI_SFPSHFT(2, 0, p_sfpu::LREG1, SHFT_IMM);
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_USHORT, 0xE);
    TTI_SFPAND(0, p_sfpu::LREG7, p_sfpu::LREG2, 0);
    TTI_SFPSHFT(1, 0, p_sfpu::LREG2, SHFT_IMM);
    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG2, IADD_REG);
    loadi32_rt<p_sfpu::LREG7>(tile_pos2);
    TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG7, IADD_REG);
    loadi32_ct<p_sfpu::LREG4, KEY_EXP_ONE>();
    loadi32_ct<p_sfpu::LREG5, 0x7FFFFFFFu>();
    if constexpr (!INTK) {
        loadi32_ct<p_sfpu::LREG6, 0u - (INF_MAG + 1u)>();
    }
#pragma GCC unroll 0
    for (uint32_t f = 0; f < 4; ++f) {
        sfpu::set_dst_write_addr(64 * dst_tile + 16 * f);
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        canon_face<DESC, INTK>(std::make_integer_sequence<uint32_t, 8>{});
        if (f == 1) {
            TTI_SFPIADD(1024 - 32, p_sfpu::LREG7, p_sfpu::LREG7, IADD_IMM);
        } else {
            TTI_SFPIADD(32, p_sfpu::LREG7, p_sfpu::LREG7, IADD_IMM);
        }
    }
    sfpu::set_dst_write_addr(64 * dst_tile);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
#endif  // TRISC_MATH

}  // namespace aten_sort_dense_canon
