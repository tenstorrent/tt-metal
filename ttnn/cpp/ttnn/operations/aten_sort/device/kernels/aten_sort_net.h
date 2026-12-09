// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_sort SFPU sort networks on the 2-tile slab in DEST (Perf 1): compile-time-addressed passes over the slab's key
// tiles (DEST 0, 1) and their position tiles (DEST 2, 3), included by aten_sort_compute.cpp after its constants.
//
// RAW-LLK JUSTIFICATION (measured, Blackhole p150b; do not "fix" back to topk_local_sort — the verifier's helper-usage
// pass must leave this alone): no kernel_lib helper sorts or merges, and the topk LLK's own entry points
// (topk.h topk_local_sort -> ckernel_sfpu_topk.h _bitonic_topk_phases_steps) encode every load / store at run time
// (RISC-issue bound), run one load / store pass per merge step, and take one direction per call (so the op needed
// separate lane-reversal passes and 11 slab transposes per 2-tile block sort). Here:
//   1. one pass = 4 key vectors + their 4 tracked position vectors in LREG0..7 (two DEST address bits in the register
//      index, two in the lane row groups, SFPTRANSP swapping the pairs): up to 4 network steps per load / store, every
//      address a TTI immediate;
//   2. per-lane run directions without reversal passes: a direction bit in the register index is operand order, in a
//      lane row group an SFPSWAP ROWS mode, in the group base a per-group body; the cross-column passes of the block
//      sort store at permuted addresses so the next in-column merge's direction bit lands on a whole-vector bit
//      (plan: perf_experiments/block_sort_2tile/layout_plan_search.py); level 1 needs no transposes (9 instead of 11);
//   3. the stable comparator's tie test is one Blackhole SFPLE (after SFPSWAP the first register holds the max, so
//      "VC <= VD" holds exactly on equal keys) instead of the LLK's XOR / SETCC / XOR: 8 -> 6 cycles per vector CE;
//   4. the long topk column sort (topk's tie order is free) runs an UNSTABLE network: one SFPSWAP per compare-exchange
//      on x's raw sign-magnitude words (index tracking carries the positions), with a TTI raw canonicalize.
//   5. (Perf 2) the long topk column sort split per dense tile (sort32_tile: stages 0..4 of a tile while the next one
//      is in flight) and a cross-column TOP-K REDUCTION instead of a full sort (reduce_top64: 32 column runs -> 8,
//      register-to-register, the reduced column bits being DEST address bits; reduce_top32_one, k <= 32: -> ONE run,
//      the last three levels across lane columns with SFPSHFT2 SUBVEC_SHFLROR1 rotations and per-lane sign flips as
//      run directions, index tracking off there because the shuffles do not carry the tracked positions). No
//      kernel_lib helper or topk LLK entry point reduces across columns with per-lane directions or lane shuffles.
// Measured (perf_experiments/block_sort_2tile, perf_experiments/long_topk_colsort; bit-exact / contract-exact):
//   2-tile block sort 35.5 -> 19.3 us (canonical in/out), 37.9 -> 21.7 (dense in), 37.2 -> 20.9 (restored out);
//   long topk per-slab column sort 6.7 -> 2.3 us, its dense canonicalize 1.7 -> 0.7 us per tile.
//   Perf 2 (perf_experiments/hftopk_tail): with the RISC collector changes, hf_topk 26.3 -> 22.2 us (the reduction +
//   overlap alone: 26.3 -> 24.9 us; the one-run lane levels with the shared-threshold collector: -> 22.2).
//
// Layout (C domain, columns are lines), per DEST tile t (keys 0, 1; positions +128): SFPLOAD address
// 64 t + 32 fr + 16 fc + 4 g + 2 par, lane row group rg (4 rows), lane column li (8 columns); rank down a column
// q = 32 t + 16 fr + 4 g + rg; column c = 16 fc + 2 li + par (identity layout). T domain = C transposed.

#pragma once

#include <utility>

namespace aten_sort_net {

// group-base weights of a C-domain merge pass's direction bit
constexpr uint32_t DIR_PAR = 2;
constexpr uint32_t DIR_FC = 16;
constexpr uint32_t DIR_T = 64;
constexpr uint32_t DIR_NONE = 0;

#ifdef TRISC_MATH
using namespace ckernel;

constexpr auto I32 = InstrModLoadStore::INT32;
constexpr uint32_t POS = 128;  // position tiles: DEST tiles 2, 3
constexpr uint32_t ALL = p_sfpswap::ALL_ROWS_MAX;
constexpr uint32_t B0 = p_sfpswap::ROWS_02_MAX;  // max-set: lane row groups with row-group bit 0 == 0
constexpr uint32_t B1 = p_sfpswap::ROWS_01_MAX;  // max-set: row-group bit 1 == 0

#ifdef ARCH_BLACKHOLE
constexpr bool CMP_LE = true;  // SFPLE tie test
#else
constexpr bool CMP_LE = false;  // SFPLE is Blackhole-only: the LLK's XOR tie test (inexpressible elsewhere)
#endif

ALWI void transp() { TTI_SFPTRANSP(0, 0, 0, 0); }

ALWI void set_base(uint32_t addr) {
    sfpu::set_dst_write_addr(addr);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

// Group i (0..15) of a pass: the DEST base address from the 4 loop bits' weights.
template <uint32_t W0, uint32_t W1, uint32_t W2, uint32_t W3>
ALWI uint32_t gbase(uint32_t i) {
    return ((i & 1) ? W0 : 0) + ((i & 2) ? W1 : 0) + ((i & 4) ? W2 : 0) + ((i & 8) ? W3 : 0);
}

ALWI void pass_begin() { TOPK_SFPENCC_ALL_LANES_ON(); }
ALWI void pass_end() { set_base(0); }

template <uint32_t A0, uint32_t A1, uint32_t A2, uint32_t A3>
ALWI void ld4() {
    // keys first: with index tracking on, a load into LREG0..3 also writes LREG4..7
    TTI_SFPLOAD(p_sfpu::LREG0, I32, ADDR_MOD_7, A0);
    TTI_SFPLOAD(p_sfpu::LREG1, I32, ADDR_MOD_7, A1);
    TTI_SFPLOAD(p_sfpu::LREG2, I32, ADDR_MOD_7, A2);
    TTI_SFPLOAD(p_sfpu::LREG3, I32, ADDR_MOD_7, A3);
    TTI_SFPLOAD(p_sfpu::LREG4, I32, ADDR_MOD_7, POS + A0);
    TTI_SFPLOAD(p_sfpu::LREG5, I32, ADDR_MOD_7, POS + A1);
    TTI_SFPLOAD(p_sfpu::LREG6, I32, ADDR_MOD_7, POS + A2);
    TTI_SFPLOAD(p_sfpu::LREG7, I32, ADDR_MOD_7, POS + A3);
}

template <uint32_t A0, uint32_t A1, uint32_t A2, uint32_t A3>
ALWI void st4() {
    TTI_SFPSTORE(p_sfpu::LREG0, I32, ADDR_MOD_7, A0);
    TTI_SFPSTORE(p_sfpu::LREG1, I32, ADDR_MOD_7, A1);
    TTI_SFPSTORE(p_sfpu::LREG2, I32, ADDR_MOD_7, A2);
    TTI_SFPSTORE(p_sfpu::LREG3, I32, ADDR_MOD_7, A3);
    TTI_SFPSTORE(p_sfpu::LREG4, I32, ADDR_MOD_7, POS + A0);
    TTI_SFPSTORE(p_sfpu::LREG5, I32, ADDR_MOD_7, POS + A1);
    TTI_SFPSTORE(p_sfpu::LREG6, I32, ADDR_MOD_7, POS + A2);
    TTI_SFPSTORE(p_sfpu::LREG7, I32, ADDR_MOD_7, POS + A3);
}

// The passes of one network: STABLE = the comparator-stable (key, position) order on canonical pairs (tie order from
// TIE_DESC, the global direction's), else one plain SFPSWAP per compare-exchange (raw keys, tie order free). NET_DESC:
// the order an "ascending" compare-exchange produces is reversed (the global descending order). Index tracking must be
// on (topk_tile_init) and ADDR_MOD_7 the zero-increment mode.
template <bool STABLE, bool NET_DESC, bool TIE_DESC>
struct Net {
    // Stable: the LLK's compare-exchange (min to VD in the (key, position) order) with the SFPLE tie test.
    template <uint32_t VC, uint32_t VD, uint32_t MODE>
    static ALWI void cmpx() {
        if constexpr (!STABLE) {
            TTI_SFPSWAP(0, VC, VD, MODE);  // index tracking: LREG4..7 follow LREG0..3
        } else if constexpr (CMP_LE) {
            constexpr uint32_t IDX_VC = p_sfpu::LREG4 + (VC & 0x3);
            constexpr uint32_t IDX_VD = p_sfpu::LREG4 + (VD & 0x3);
            TTI_SFPSWAP(0, VC, VD, MODE);
            TTI_SFPLE(0, VD, VC, 1);  // SET_CC: VC <= VD (equal keys: VC >= VD after the swap)
            if constexpr (MODE != ALL) {
                TTI_SFPLE(0, VC, VD, 1);  // under a ROWS mode some lanes hold the max in VD: both tests
            }
            if constexpr (!TIE_DESC) {
                TTI_SFPSWAP(0, IDX_VC, IDX_VD, MODE);
            } else {
                TTI_SFPSWAP(0, IDX_VD, IDX_VC, MODE);
            }
            TOPK_SFPENCC_ALL_LANES_ON();
        } else {
            sfpu::topk_cmp_swap_stable_min_to_vd<
                VC,
                VD,
                MODE,
                TIE_DESC ? sfpu::TopkTieOrder::Descending : sfpu::TopkTieOrder::Ascending>();
        }
    }

    // Compare-exchange of registers LO (lower rank) and HI: ascending for the lanes in MODE's max-set when ASC,
    // descending there otherwise; the other lanes the opposite; NET_DESC flips every one.
    template <uint32_t LO, uint32_t HI, bool ASC, uint32_t MODE = ALL>
    static ALWI void cx() {
        if constexpr (ASC != NET_DESC) {
            cmpx<HI, LO, MODE>();
        } else {
            cmpx<LO, HI, MODE>();
        }
    }

    // ---- C domain ----

    // Stage 3 of the column sort (q3..q0 one direction) on R = (q0, q1) in, (q2, q3) out.
    template <bool ASC>
    static ALWI void a_stage3() {
        transp();  // R = (q2, q3)
        cx<0, 2, ASC>();
        cx<1, 3, ASC>();  // q3
        cx<0, 1, ASC>();
        cx<2, 3, ASC>();  // q2
        transp();         // R = (q0, q1)
        cx<0, 2, ASC>();
        cx<1, 3, ASC>();  // q1
        cx<0, 1, ASC>();
        cx<2, 3, ASC>();  // q0
        transp();         // R = (q2, q3)
    }

    template <bool ASC>
    static ALWI void a_body() {
        ld4<0, 4, 8, 12>();  // R = (g0, g1) = (q2, q3), lanes (q0, q1)
        transp();            // R = (q0, q1), lanes (q2, q3)
        cx<0, 1, true>();    // stage 0: q0, dir q1 (R bit 1)
        cx<2, 3, false>();
        cx<0, 2, true, B0>();  // stage 1: q1, q0, dir q2 (lane bit 0)
        cx<1, 3, true, B0>();
        cx<0, 1, true, B0>();
        cx<2, 3, true, B0>();
        transp();          // R = (q2, q3), lanes (q0, q1)
        cx<0, 1, true>();  // stage 2: q2, dir q3 (R bit 1)
        cx<2, 3, false>();
        transp();              // R = (q0, q1), lanes (q2, q3)
        cx<0, 2, true, B1>();  // q1, dir q3 (lane bit 1)
        cx<1, 3, true, B1>();
        cx<0, 1, true, B1>();  // q0
        cx<2, 3, true, B1>();
        a_stage3<ASC>();
        st4<0, 4, 8, 12>();
    }

    // Column sort stages 0..3 (runs of 16 down every column, direction by q4 = fr).
    __attribute__((noinline)) static void pass_a() {
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t base = gbase<2, 16, 32, 64>(i);  // par, fc, fr, t
            set_base(base);
            if (base & 32) {
                a_body<false>();
            } else {
                a_body<true>();
            }
        }
        pass_end();
    }

    // Column sort stage 4, step q4 (direction by q5 = t: the register pair).
    __attribute__((noinline)) static void pass_b4() {
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 16; ++i) {
            set_base(gbase<2, 4, 8, 16>(i));  // par, g0, g1, fc
            ld4<0, 32, 64, 96>();             // R = (fr, t) = (q4, q5)
            cx<0, 1, true>();
            cx<2, 3, false>();
            st4<0, 32, 64, 96>();
        }
        pass_end();
    }

    // Steps q3..q0 of a merge, one direction per group.
    template <bool ASC>
    static ALWI void c_body() {
        ld4<0, 4, 8, 12>();  // R = (q2, q3)
        cx<0, 2, ASC>();
        cx<1, 3, ASC>();  // q3
        cx<0, 1, ASC>();
        cx<2, 3, ASC>();  // q2
        transp();         // R = (q0, q1)
        cx<0, 2, ASC>();
        cx<1, 3, ASC>();  // q1
        cx<0, 1, ASC>();
        cx<2, 3, ASC>();  // q0
        transp();
        st4<0, 4, 8, 12>();
    }

    // Steps q3..q0: a group runs ascending iff ((base & dmask) != 0) == against.
    __attribute__((noinline)) static void pass_c(uint32_t dmask, bool against) {
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t base = gbase<2, 16, 32, 64>(i);  // par, fc, fr, t
            set_base(base);
            if (((base & dmask) != 0) != against) {
                c_body<false>();
            } else {
                c_body<true>();
            }
        }
        pass_end();
    }

    // Steps q5, q4 of a merge, one direction per group.
    template <bool ASC>
    static ALWI void m54_body() {
        ld4<0, 32, 64, 96>();  // R = (q4, q5)
        cx<0, 2, ASC>();
        cx<1, 3, ASC>();  // q5
        cx<0, 1, ASC>();
        cx<2, 3, ASC>();  // q4
        st4<0, 32, 64, 96>();
    }

    __attribute__((noinline)) static void pass_54(uint32_t dmask, bool against) {
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t base = gbase<2, 4, 8, 16>(i);  // par, g0, g1, fc
            set_base(base);
            if (((base & dmask) != 0) != against) {
                m54_body<false>();
            } else {
                m54_body<true>();
            }
        }
        pass_end();
    }

    // The in-column merge of every column (steps q5..q0: a bitonic 64-run per column sorted), one direction per group
    // (dmask), every one reversed when `against`.
    __attribute__((noinline)) static void merge_in_column(uint32_t dmask, bool against) {
        pass_54(dmask, against);
        pass_c(dmask, against);
    }

    // ---- Perf 2, hftopk_tail: the column sort split per dense tile, and the long topk's top-k reduction ----

    // Steps q3..q0 on N groups (bit b of the group index -> weight Wb), base offset OFF; a group runs ascending iff
    // ((base & dmask) != 0) == against (pass_c on a subset of the slab).
    template <uint32_t W0, uint32_t W1, uint32_t W2, uint32_t N, uint32_t OFF>
    static ALWI void pass_c_sub(uint32_t dmask, bool against) {
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < N; ++i) {
            const uint32_t base = OFF + gbase<W0, W1, W2, 0>(i);
            set_base(base);
            if (((base & dmask) != 0) != against) {
                c_body<false>();
            } else {
                c_body<true>();
            }
        }
        pass_end();
    }

    // Stages 0..4 of the column sort on dense tile T only (runs of 32 down every column of the tile: tile 0 in the
    // network order, tile 1 against it): the same compare-exchanges as pass_a + pass_b4 + pass_c(DIR_T) restricted to
    // the tile, so tile 0's run while tile 1 is still in flight.
    template <uint32_t T>
    __attribute__((noinline)) static void sort32_tile() {
        constexpr uint32_t OFF = 64 * T;
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t base = OFF + gbase<2, 16, 32, 0>(i);  // par, fc, fr
            set_base(base);
            if (base & 32) {
                a_body<false>();
            } else {
                a_body<true>();
            }
        }
        pass_end();
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 8; ++i) {
            set_base(OFF + gbase<2, 8, 16, 0>(i));  // par, g1, fc (g0 in the registers)
            ld4<0, 32, 4, 36>();                    // R = (fr, g0)
            cx<0, 1, T == 0>();                     // step q4
            cx<2, 3, T == 0>();
            st4<0, 32, 4, 36>();
        }
        pass_end();
        pass_c_sub<2, 16, 32, 8, OFF>(DIR_T, false);
    }

    // The top-32 reduction levels (k <= 32; raw keys, float / bfloat16: the sentinel is strictly the smallest word).
    // In: tile 0's columns 32-sorted in the network order, tile 1's against it. Each level keeps, per lane, the larger
    // of two runs sorted in opposite directions (a bitonic sequence holding the first 32 of both) and merges it (steps
    // q4..q0): tiles (q5) -> one 32-run per column in tile 0 (direction by par); par (column bit 0) -> 16 runs (par 0,
    // direction by fc); fc (column bit 4) -> 8 runs: columns 0, 2, .., 14 of tile 0, rows 0..31, in the network order,
    // each the first 32 of 4 source columns (2li, 2li + 1, 16 + 2li, 17 + 2li). Every level is register-to-register
    // (the reduced column bits are DEST address bits): no transposes. reduce_top32_one runs them, then the lane levels.

    // ---- Perf 2, hftopk_tail: the lane-column levels of the top-32 reduction -> ONE run per slab ----
    // The 8 surviving columns of the top-32 levels are the 8 lane columns (li) of the (tile 0, par 0, fc 0) vectors. A
    // lane column cannot be addressed, but SFPSHFT2 SUBVEC_SHFLROR1 rotates every vector right by one lane column (lane
    // li takes lane li - 1's value, per lane row group), and a per-lane run direction is a sign flip: raw keys order as
    // sign-magnitude words, so a column whose keys are negated before a descending merge comes out ascending in its
    // true keys. Level d (lane distance 1, 2, 4): the columns with li bit d clear are stored negated (ascending); every
    // vector meets its copy rotated by d, un-negated, and keeps the larger (lanes with bit d set: a descending and an
    // ascending 32-run -> a bitonic sequence holding their first 32); then the next level's ascending lanes are negated
    // and the 32-runs merged (q4..q0). After d = 4: lane column 7 (tile column 14) holds the slab's first 32.

    // Negate (sign bit) the keys of the lanes whose lane column has bit B clear (index tracking off: positions stay).
    template <uint32_t B>
    static ALWI void li_negate() {
        TTI_SFPCONFIG(0x000, 0xF, 1);  // index tracking off
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPMOV(0, p_sfpu::LTILEID, p_sfpu::LREG7, 0);  // lane column li = (tid >> 1) & 7
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_USHORT, 2u << B);
        TTI_SFPAND(0, p_sfpu::LREG6, p_sfpu::LREG7, 0);
        TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_USHORT, 0);
        TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_UPPER, 0x8000);
        li_negate_vec<0>();
        li_negate_vec<4>();
        li_negate_vec<8>();
        li_negate_vec<12>();
        li_negate_vec<32>();
        li_negate_vec<36>();
        li_negate_vec<40>();
        li_negate_vec<44>();
        TTI_SFPCONFIG(0x004, 0xF, 1);  // index tracking on
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
    template <uint32_t A>
    static ALWI void li_negate_vec() {
        TTI_SFPLOAD(p_sfpu::LREG0, I32, ADDR_MOD_7, A);
        TTI_SFPSETCC(0, p_sfpu::LREG7, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
        TTI_SFPXOR(0, p_sfpu::LREG5, p_sfpu::LREG0, 0);
        TOPK_SFPENCC_ALL_LANES_ON();
        TTI_SFPSTORE(p_sfpu::LREG0, I32, ADDR_MOD_7, A);
    }

    // One vector of level D: the larger of it and its copy rotated by D lane columns (un-negated). Index tracking OFF
    // (measured: with it on, the shuffles / ALU ops left the positions behind): the positions are rotated alongside and
    // follow the keys where the larger came from the copy (keys equal: the vector's own position, an equal key).
    // LREG0 key, LREG4 position, LREG1 / LREG5 the rotated copy, LREG2 the sign bit, LREG3 / LREG6 scratch.
    template <uint32_t D, uint32_t A>
    static ALWI void li_max_vec() {
        TTI_SFPLOAD(p_sfpu::LREG0, I32, ADDR_MOD_7, A);
        TTI_SFPLOAD(p_sfpu::LREG4, I32, ADDR_MOD_7, POS + A);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG5, 0);
#pragma GCC unroll 4
        for (uint32_t r = 0; r < D; ++r) {
            TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
            TTI_SFPNOP;
            TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG5, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
            TTI_SFPNOP;
        }
        TTI_SFPXOR(0, p_sfpu::LREG2, p_sfpu::LREG1, 0);     // the rotated column was stored negated
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG3, 0);     // the vector's own key
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, ALL);  // the larger key to LREG0
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG6, 0);
        TTI_SFPXOR(0, p_sfpu::LREG3, p_sfpu::LREG6, 0);  // 0 where the key is the vector's own
        TTI_SFPSETCC(0, p_sfpu::LREG6, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
        TTI_SFPMOV(0, p_sfpu::LREG5, p_sfpu::LREG4, 0);
        TOPK_SFPENCC_ALL_LANES_ON();
        TTI_SFPSTORE(p_sfpu::LREG0, I32, ADDR_MOD_7, A);
        TTI_SFPSTORE(p_sfpu::LREG4, I32, ADDR_MOD_7, POS + A);
    }
    template <uint32_t D>
    static ALWI void li_max() {
        TTI_SFPCONFIG(0x000, 0xF, 1);  // index tracking off
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_USHORT, 0);
        TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_UPPER, 0x8000);
        li_max_vec<D, 0>();
        li_max_vec<D, 4>();
        li_max_vec<D, 8>();
        li_max_vec<D, 12>();
        li_max_vec<D, 32>();
        li_max_vec<D, 36>();
        li_max_vec<D, 40>();
        li_max_vec<D, 44>();
        TTI_SFPCONFIG(0x004, 0xF, 1);  // index tracking on
        TTI_SFPNOP;
        TTI_SFPNOP;
    }

    // Steps q4..q0 (the network order) of the 8 (tile 0, par 0, fc 0) vectors.
    static ALWI void li_merge() {
        set_base(0);
        ld4<0, 32, 4, 36>();  // R = (fr, g0) at g1 = 0
        cx<0, 1, true>();
        cx<2, 3, true>();
        st4<0, 32, 4, 36>();
        ld4<8, 40, 12, 44>();  // g1 = 1
        cx<0, 1, true>();
        cx<2, 3, true>();
        st4<8, 40, 12, 44>();
        set_base(0);
        c_body<true>();  // fr 0
        set_base(32);
        c_body<true>();  // fr 1
    }

    // The top-32 levels + the lane-column levels: ONE descending 32-run, tile column 14 rows 0..31.
    __attribute__((noinline)) static void reduce_top32_one() {
        // q5 and the par level
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t base = gbase<2, 4, 8, 16>(i);
            set_base(base);
            ld4<0, 32, 64, 96>();
            cx<0, 2, true>();
            cx<1, 3, true>();
            if (base & DIR_PAR) {
                cx<0, 1, false>();
            } else {
                cx<0, 1, true>();
            }
            st4<0, 32, 64, 96>();
        }
        pass_end();
        pass_c_sub<2, 16, 32, 8, 0>(DIR_PAR, false);
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t base = gbase<4, 8, 16, 0>(i);
            set_base(base);
            ld4<0, 2, 32, 34>();
            cx<0, 1, true>();
            cx<2, 3, true>();
            if (base & DIR_FC) {
                cx<0, 2, false>();
            } else {
                cx<0, 2, true>();
            }
            st4<0, 2, 32, 34>();
        }
        pass_end();
        pass_c_sub<16, 32, 0, 4, 0>(DIR_FC, false);
        // fc level: the larger of fc 0 / fc 1 (no merge yet)
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 4; ++i) {
            set_base(gbase<4, 8, 0, 0>(i));
            ld4<0, 16, 32, 48>();
            cx<0, 1, true>();
            cx<2, 3, true>();
            st4<0, 16, 32, 48>();
        }
        set_base(0);
        li_negate<0>();
        li_merge();
        set_base(0);
        li_max<1>();
        li_negate<1>();
        li_merge();
        set_base(0);
        li_max<2>();
        li_negate<2>();
        li_merge();
        set_base(0);
        li_max<4>();
        li_merge();
        pass_end();
    }

    // Top-64 reduction (32 < k <= 64), same levels on whole 64-runs: tiles merged into 64-runs (direction by par), then
    // par and fc levels each followed by the in-column merge (steps q5..q0) of the surviving columns -> 8 runs of 64:
    // columns 0, 2, .., 14 of both tiles (rank q at tile q / 32, row q % 32), in the network order.
    __attribute__((noinline)) static void reduce_top64() {
        pass_54(DIR_PAR, false);
        pass_c(DIR_PAR, false);
        // par: column 2m + 1 into column 2m
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 16; ++i) {
            set_base(gbase<8, 16, 32, 64>(i));  // g1, fc, fr, t
            ld4<0, 2, 4, 6>();                  // R = (par, g0)
            cx<0, 1, true>();
            cx<2, 3, true>();
            st4<0, 2, 4, 6>();
        }
        pass_end();
        // q5, q4 then q3..q0 of par 0, direction by fc
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t base = gbase<4, 8, 16, 0>(i);  // g0, g1, fc
            set_base(base);
            if (base & DIR_FC) {
                m54_body<false>();
            } else {
                m54_body<true>();
            }
        }
        pass_end();
        pass_c_sub<16, 32, 64, 8, 0>(DIR_FC, false);
        // fc: column 16 + 2li into column 2li
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 8; ++i) {
            set_base(gbase<8, 32, 64, 0>(i));  // g1, fr, t
            ld4<0, 16, 4, 20>();               // R = (fc, g0)
            cx<0, 1, true>();
            cx<2, 3, true>();
            st4<0, 16, 4, 20>();
        }
        pass_end();
        // q5..q0 of (par 0, fc 0), the network order
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 4; ++i) {
            set_base(gbase<4, 8, 0, 0>(i));  // g0, g1
            m54_body<true>();
        }
        pass_end();
        pass_c_sub<32, 64, 0, 4, 0>(DIR_NONE, false);
    }

    // The 64-sort of every column of the slab: in the network order, or against it.
    __attribute__((noinline)) static void column_sort(bool against) {
        pass_a();
        pass_b4();
        pass_c(DIR_T, false);
        merge_in_column(DIR_NONE, against);
    }

    // Level 1 cross-column step c0 (= par in C), direction by c1 (= fc).
    template <bool ASC>
    static ALWI void c0_body() {
        ld4<0, 2, 4, 6>();  // R = (par, g0)
        cx<0, 1, ASC>();
        cx<2, 3, ASC>();
        st4<0, 2, 4, 6>();
    }

    __attribute__((noinline)) static void pass_c0() {
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t base = gbase<8, 16, 32, 64>(i);  // g1, fc, fr, t
            set_base(base);
            if (base & 16) {
                c0_body<false>();
            } else {
                c0_body<true>();
            }
        }
        pass_end();
    }

    // ---- T domain (full slab transpose; state = logical column bit at rows (rg0, rg1, g0, g1, fr)) ----
    static constexpr uint32_t FRW = 32;  // DEST weight of the state's fr position
    static constexpr uint32_t QW = 16;   // DEST weight of the loop bit q4 (T column half)

    // Level 2: (c0, c4, c3, c2, c1) -> (c2, c1, c3, c0, c4); steps c1, c0, direction by c2.
    __attribute__((noinline)) static void pass_l2() {
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 16; ++i) {
            set_base(gbase<2, 4, QW, 64>(i));  // par, g0, q4, t
            ld4<0, 8, FRW, FRW + 8>();         // R = (g1, fr) = (c2, c1), lanes (c0, c4)
            cx<0, 2, true>();                  // c1, dir c2 (R bit 0)
            cx<1, 3, false>();
            transp();              // R = (c0, c4), lanes (c2, c1)
            cx<0, 1, true, B0>();  // c0, dir c2 (lane bit 0)
            cx<2, 3, true, B0>();
            st4<0, 8, FRW, FRW + 8>();  // c0 -> g1, c4 -> fr
        }
        pass_end();
    }

    // Level 3: (c2, c1, c3, c0, c4) -> (c3, c0, c1, c2, c4); steps c2, c1, c0, direction by c3.
    __attribute__((noinline)) static void pass_l3() {
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 16; ++i) {
            set_base(gbase<2, QW, FRW, 64>(i));  // par, q4, fr, t
            ld4<0, 4, 8, 12>();                  // R = (g0, g1) = (c3, c0), lanes (c2, c1)
            transp();                            // R = (c2, c1), lanes (c3, c0)
            cx<0, 1, true, B0>();                // c2, dir c3 (lane bit 0)
            cx<2, 3, true, B0>();
            cx<0, 2, true, B0>();  // c1
            cx<1, 3, true, B0>();
            transp();          // R = (c3, c0), lanes (c2, c1)
            cx<0, 2, true>();  // c0, dir c3 (R bit 0)
            cx<1, 3, false>();
            transp();            // R = (c2, c1), lanes (c3, c0)
            st4<0, 8, 4, 12>();  // c2 -> g1, c1 -> g0
        }
        pass_end();
    }

    // Level 4: (c3, c0, c1, c2, c4) unchanged; steps c3, c2, c1, c0, direction by c4 (= fr, the group).
    template <bool ASC>
    static ALWI void l4_body() {
        ld4<0, 4, 8, 12>();  // R = (c1, c2), lanes (c3, c0)
        transp();            // R = (c3, c0)
        cx<0, 1, ASC>();     // c3
        cx<2, 3, ASC>();
        transp();         // R = (c1, c2)
        cx<0, 2, ASC>();  // c2
        cx<1, 3, ASC>();
        cx<0, 1, ASC>();  // c1
        cx<2, 3, ASC>();
        transp();         // R = (c3, c0)
        cx<0, 2, ASC>();  // c0
        cx<1, 3, ASC>();
        transp();  // R = (c1, c2), lanes (c3, c0)
        st4<0, 4, 8, 12>();
    }

    __attribute__((noinline)) static void pass_l4() {
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t base = gbase<2, QW, FRW, 64>(i);  // par, q4, fr, t
            set_base(base);
            if (base & FRW) {
                l4_body<false>();
            } else {
                l4_body<true>();
            }
        }
        pass_end();
    }

    // Level 5a: (c3, c0, c1, c2, c4) -> (c4, c2, c1, c3, c0); steps c4, c3 (the global direction).
    __attribute__((noinline)) static void pass_l5a() {
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 16; ++i) {
            set_base(gbase<2, 4, QW, 64>(i));  // par, g0, q4, t
            ld4<0, FRW, 8, FRW + 8>();         // R = (fr, g1) = (c4, c2), lanes (c3, c0)
            cx<0, 1, true>();                  // c4
            cx<2, 3, true>();
            transp();          // R = (c3, c0), lanes (c4, c2)
            cx<0, 1, true>();  // c3
            cx<2, 3, true>();
            st4<0, 8, FRW, FRW + 8>();  // c3 -> g1, c0 -> fr
        }
        pass_end();
    }

    // Level 5b: (c4, c2, c1, c3, c0) -> identity (c0, c1, c2, c3, c4); steps c2, c1, c0 (the global direction).
    __attribute__((noinline)) static void pass_l5b() {
        pass_begin();
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 16; ++i) {
            set_base(gbase<2, 8, QW, 64>(i));  // par, g1, q4, t
            ld4<0, FRW, 4, FRW + 4>();         // R = (fr, g0) = (c0, c1), lanes (c4, c2)
            transp();                          // R = (c4, c2), lanes (c0, c1)
            cx<0, 2, true>();                  // c2
            cx<1, 3, true>();
            transp();          // R = (c0, c1), lanes (c4, c2)
            cx<0, 2, true>();  // c1
            cx<1, 3, true>();
            cx<0, 1, true>();  // c0
            cx<2, 3, true>();
            transp();                   // R = (c4, c2), lanes (c0, c1)
            st4<0, FRW, 4, FRW + 4>();  // c4 -> fr, c2 -> g0
        }
        pass_end();
    }
};

// ---- the long topk's raw canonicalize (TTI, compile-time unrolled) ----
// Raw keys: x's word (int32: its sign-magnitude word), loaded / stored INT32 and ordered by SFPSWAP as sign and
// magnitude; NaN folded to rank largest (descending: |w|, above +inf; ascending: CANON_NAN), ascending flips every sign
// so the network always sorts descending; positions past the slice -> key 0xFFFFFFFF (the smallest word), position
// SENT_POS. Position word 2 p (the reader converts the slice's selected pairs to canonical pairs, raw_to_canonical).
// Element (R, C) of dense tile u holds line position p = 32 (t0 + 32 u + R) + C; tile_pos2 = 2 p of element (0, 0).
// Index tracking off (ALU writes to LREG4..7). LREG0 key, LREG2 position, LREG1 scratch; desc: LREG4 = 0x7FFFFF,
// ascending: LREG4 = -0x7F800001, LREG3 = 0x80000000; LREG5 = 0x7FFFFFFF, LREG6 = -pos2_end, LREG7 = the lane's 2 p.
namespace raw {

template <uint32_t LREG>
ALWI void loadi32(uint32_t v) {
    TT_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_USHORT, v & 0xFFFF);
    TT_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_UPPER, v >> 16);
}

template <bool DESC, bool INTK, bool PARTIAL, uint32_t VV>
ALWI void tti_vec() {
    constexpr uint32_t F = VV / 8;
    constexpr uint32_t V = VV % 8;
    constexpr uint32_t ADDR = 2 * VV;
    constexpr uint32_t OFF = 1024 * (F >> 1) + 256 * (V >> 1) + 32 * (F & 1) + 2 * (V & 1);
    TTI_SFPLOAD(p_sfpu::LREG0, I32, ADDR_MOD_7, ADDR);
    if constexpr (INTK) {
        // sign-magnitude: negative words flip their magnitude bits
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPXOR(0, p_sfpu::LREG5, p_sfpu::LREG0, 0);
        TOPK_SFPENCC_ALL_LANES_ON();
    } else if constexpr (DESC) {
        // lanes w >= -0x7FFFFF (non-negative words, negative NaNs): clear the sign
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPIADD(0, p_sfpu::LREG4, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_GTE0);
        TTI_SFPAND(0, p_sfpu::LREG5, p_sfpu::LREG0, 0);
        TOPK_SFPENCC_ALL_LANES_ON();
    } else {
        // NaN (|w| > 0x7F800000) -> CANON_NAN
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPAND(0, p_sfpu::LREG5, p_sfpu::LREG1, 0);
        TTI_SFPIADD(0, p_sfpu::LREG4, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_GTE0);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, aten_sort::CANON_NAN >> 16);
        TOPK_SFPENCC_ALL_LANES_ON();
    }
    if constexpr (!DESC) {
        TTI_SFPXOR(0, p_sfpu::LREG3, p_sfpu::LREG0, 0);  // one network order: flip every sign
    }
    TTI_SFPIADD(OFF, p_sfpu::LREG7, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
    if constexpr (PARTIAL) {
        // p2 >= pos2_end: the sentinel pair
        TTI_SFPMOV(0, p_sfpu::LREG2, p_sfpu::LREG1, 0);
        TTI_SFPIADD(0, p_sfpu::LREG6, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_GTE0);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_SHORT, 0xFFFF);  // sign-extended: 0xFFFFFFFF
        TTI_SFPMOV(0, p_sfpu::LREG5, p_sfpu::LREG2, 0);                  // SENT_POS = 0x7FFFFFFF
        TOPK_SFPENCC_ALL_LANES_ON();
    }
    TTI_SFPSTORE(p_sfpu::LREG0, I32, ADDR_MOD_7, ADDR);
    TTI_SFPSTORE(p_sfpu::LREG2, I32, ADDR_MOD_7, 128 + ADDR);
}

template <bool DESC, bool INTK, bool PARTIAL, uint32_t... VV>
ALWI void tti_tile_seq(std::integer_sequence<uint32_t, VV...>) {
    (tti_vec<DESC, INTK, PARTIAL, VV>(), ...);
}

// One dense key tile (the DEST tile the call addresses) and its position tile two tiles above.
template <bool DESC, bool INTK>
__attribute__((noinline)) void dense_tile(uint32_t tile_pos2, uint32_t pos2_end) {
    TTI_SFPCONFIG(0x000, 0xF, 1);  // index tracking off
    TTI_SFPNOP;
    TTI_SFPNOP;
    TOPK_SFPENCC_ALL_LANES_ON();
    // LREG7 = lane2 + tile_pos2, lane2 = ((tid & 0x30) << 2) + ((tid & 0xE) << 1)
    TTI_SFPMOV(0, p_sfpu::LTILEID, p_sfpu::LREG7, 0);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, 0x30);
    TTI_SFPAND(0, p_sfpu::LREG7, p_sfpu::LREG1, 0);
    TTI_SFPSHFT(2, 0, p_sfpu::LREG1, 1);
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_USHORT, 0xE);
    TTI_SFPAND(0, p_sfpu::LREG7, p_sfpu::LREG2, 0);
    TTI_SFPSHFT(1, 0, p_sfpu::LREG2, 1);
    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
    loadi32<p_sfpu::LREG7>(tile_pos2);
    TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG7, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
    loadi32<p_sfpu::LREG5>(0x7FFFFFFFu);
    loadi32<p_sfpu::LREG6>(0u - pos2_end);
    if constexpr (DESC) {
        loadi32<p_sfpu::LREG4>(0x7FFFFFu);
    } else {
        loadi32<p_sfpu::LREG4>(0u - 0x7F800001u);
        loadi32<p_sfpu::LREG3>(0x80000000u);
    }
    using Seq = std::make_integer_sequence<uint32_t, 32>;
    if (tile_pos2 + 2048 <= pos2_end) {
        tti_tile_seq<DESC, INTK, false>(Seq{});
    } else {
        tti_tile_seq<DESC, INTK, true>(Seq{});
    }
}

}  // namespace raw
#endif  // TRISC_MATH

}  // namespace aten_sort_net
