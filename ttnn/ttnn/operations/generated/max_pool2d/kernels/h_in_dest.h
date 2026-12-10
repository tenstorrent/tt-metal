// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// max_pool2d, regime flat_rows: the horizontal pass in place in DEST.
//
// In a flat_rows tile a stick is a tile ROW (its 32 channels are the columns), so the horizontal pass is a sliding
// maximum over kw consecutive rows of the V tile the vertical fold leaves in DEST:
//     H[r] = max(V[r], ..., V[r + kw - 1]),   r < U = 32 - (kw - 1).
// SFPLOAD / SFPSTORE address 4-row groups of 8 columns (an LREG is 4 row slots x 8 lanes; no one-row offset), so a
// one-row shift is not addressable. SFPTRANSP is: it exchanges LREG index and row slot, in LREG0-3 and in LREG4-7 at
// once. One block is 16 rows x 8 columns (a face's row groups G0..G3 of one column parity):
//     load G0..G3 -> LREG0-3 and G1..G4 -> LREG4-7, SFPTRANSP:  A_k = rows {k, k+4, k+8, k+12}  (LREG k)
//                                                              B_k = rows {k+4, .., k+16}      (LREG 4+k)
//     so row 4j + o of the block is slot j of X_o, X = A0..A3, B0..B3, and H_k = max(X_k, ..., X_{k+w-1}), k = 0..3,
//     is a fold of whole LREGs (fp32-compare SFPSWAP, as sfpu_max_fold.h; a swap keeps its larger operand and
//     destroys the smaller, so a value used twice is copied first with SFPMOV);
//     SFPTRANSP back (LREG j = rows 4j..4j+3 of H), store LREG0-3 over G0..G3.
// A window of w = 2..5 rows is one such pass: 8 loads, 2 transposes, 4 stores and
//     w = 2:  4 swaps + 3 copies   (21 instructions)                  w = 4:  8 swaps + 5 copies   (27)
//     w = 3:  6 swaps + 4 copies   (24)                               w = 5:  9 swaps + 5 copies   (28)
// against 4 SFPU iterations of the N-operand fold for the same 16 rows x 8 columns (w = 5 in groups of 3),
// kw operand unpacks and copies, and the pack of the V tile into a frame the operands are unpacked from. A wider window
// is passes composed (a sliding maximum of w1 rows of a sliding maximum of w2 rows is one of w1 + w2 - 1 rows):
// (kw - 1) / 4 passes of 5 and one of (kw - 1) % 4 + 1.
//
// In place: a tile is 8 blocks (2 row blocks x 2 face columns x 2 column parities), each one replay of the recorded
// body; the dest counter steps a column parity on the body's last store (ADDR_MOD_6, dest.incr = 2) and a face by
// SETRWC. The upper faces' blocks (rows 0-15) run first: they read G4 (rows 16-19, the face below: + 32 rows of DEST
// address) before the lower faces' blocks write it. The lower blocks' "G8" is the next DEST tile's first row group, a
// legal address whose values reach only rows 28-31 of the result (slot 3 of every H_k), which are no outputs of the
// pass: a pass of w leaves rows [0, rows_in - (w - 1)) valid, and the last leaves U.
//
// Exactness: SFPTRANSP, SFPMOV and SFPSWAP move operands, they compute none, so a result element is an input element
// bit for bit (the fp32 compare's -0 / +0 and denormal notes of sfpu_max_fold.h hold unchanged).
//
// Raw LLK: the library has no sliding maximum along a tile's rows and no SFPU call that addresses two row groups of
// one DEST tile (binary_max_tile and the fold of sfpu_max_fold.h take whole tiles at the same row).

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_binary_sfpu_max_min.h"
#endif

// The block body is the math thread's (HID_SFPU_THREAD: also the SFPU thread's, for a kernel that issues it there).
#if defined(TRISC_MATH) || (defined(TRISC_ISOLATE_SFPU) && defined(HID_SFPU_THREAD))
namespace ckernel::sfpu {

constexpr std::uint32_t HID_BLOCK_ROWS = 16;  // rows of a block: a face's
constexpr std::uint32_t HID_G4 = 32;          // DEST rows from a face's G0 to the same columns' G0 one face down

// Instructions of the block body of a window of w rows.
constexpr std::uint32_t hid_len(const std::uint32_t w) { return w == 2 ? 21 : w == 3 ? 24 : w == 4 ? 27 : 28; }

#define HID_LD(lreg, rows) TTI_SFPLOAD(lreg, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, rows)
#define HID_ST(lreg, rows, mod) TTI_SFPSTORE(lreg, p_sfpu::sfpmem::DEFAULT, mod, 0, rows)
// LREG c = max(LREG c, LREG d) as fp32; LREG d is left with the smaller and is free.
#define HID_MAX(c, d) TTI_SFPSWAP(0x1, c, d, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX)
#define HID_CPY(src, dst) TTI_SFPMOV(src, dst, 0)

// The block at the dest counter: rows 0-15 of 8 columns = the sliding maximum of W rows of rows 0-19. LAST_MOD is the
// address mode of the last store (ADDR_MOD_6: the dest counter steps to the other column parity).
template <std::uint32_t W, std::uint32_t LAST_MOD>
inline void hid_block_() {
    static_assert(W >= 2 && W <= 5, "one pass folds a window of 2..5 rows");
    HID_LD(0, 0);
    HID_LD(1, 4);
    HID_LD(2, 8);
    HID_LD(3, 12);
    HID_LD(4, 4);
    HID_LD(5, 8);
    HID_LD(6, 12);
    HID_LD(7, HID_G4);
    TTI_SFPTRANSP;  // LREG0-3 = A0..A3, LREG4-7 = B0..B3
    if constexpr (W == 2) {
        HID_CPY(1, 5);
        HID_CPY(2, 6);
        HID_CPY(3, 7);
        HID_MAX(0, 5);  // H0 = A0 A1
        HID_MAX(1, 6);  // H1 = A1 A2
        HID_MAX(2, 7);  // H2 = A2 A3
        HID_MAX(3, 4);  // H3 = A3 B0
    } else if constexpr (W == 3) {
        HID_CPY(2, 6);
        HID_CPY(3, 7);
        HID_MAX(1, 6);  // P = A1 A2
        HID_MAX(3, 4);  // Q = A3 B0
        HID_CPY(1, 6);
        HID_CPY(3, 4);
        HID_MAX(0, 6);  // H0 = A0 P
        HID_MAX(1, 7);  // H1 = P A3
        HID_MAX(2, 4);  // H2 = A2 Q
        HID_MAX(3, 5);  // H3 = Q B1
    } else if constexpr (W == 4) {
        HID_CPY(3, 7);
        HID_MAX(2, 7);  // S2 = A2 A3
        HID_CPY(2, 7);
        HID_MAX(1, 7);  // S1 = A1 S2
        HID_CPY(1, 7);
        HID_MAX(0, 7);  // H0 = A0 S1
        HID_CPY(4, 7);
        HID_MAX(1, 7);  // H1 = S1 B0
        HID_MAX(5, 4);  // P1 = B0 B1
        HID_CPY(5, 4);
        HID_MAX(2, 4);  // H2 = S2 P1
        HID_MAX(5, 6);  // P2 = P1 B2
        HID_MAX(3, 5);  // H3 = A3 P2
    } else {
        HID_MAX(3, 4);  // M = A3 B0 (in every H_k)
        HID_CPY(3, 4);
        HID_MAX(2, 4);  // N = A2 M
        HID_CPY(5, 4);  // B1
        HID_MAX(5, 6);  // K = B1 B2
        HID_MAX(3, 7);  // M B3
        HID_CPY(5, 6);
        HID_MAX(3, 5);  // H3 = M B3 K
        HID_CPY(2, 5);
        HID_MAX(2, 6);  // H2 = N K
        HID_MAX(1, 5);  // L = A1 N
        HID_CPY(1, 5);
        HID_MAX(1, 4);  // H1 = L B1
        HID_MAX(0, 5);  // H0 = A0 L
    }
    TTI_SFPTRANSP;  // LREG j = rows 4j..4j+3 of H
    HID_ST(0, 0, ADDR_MOD_7);
    HID_ST(1, 4, ADDR_MOD_7);
    HID_ST(2, 8, ADDR_MOD_7);
    HID_ST(3, 12, LAST_MOD);
}

#ifdef TRISC_MATH
// One pass over the DEST tile the dest section base is on: rows [0, rows) become the sliding maximum of W rows.
template <std::uint32_t W>
inline void hid_pass_(const std::uint32_t rows) {
    constexpr std::uint32_t LEN = hid_len(W);
    TTI_REPLAY(0, LEN, 0, 0, 0, 1);  // record the next LEN instructions
    hid_block_<W, ADDR_MOD_6>();
    const std::uint32_t faces = rows > HID_BLOCK_ROWS ? 4 : 2;  // the upper faces hold rows 0-15
#pragma GCC unroll 4
    for (std::uint32_t face = 0; face < faces; ++face) {
        TTI_REPLAY(0, LEN, 0, 0, 0, 0);  // the even columns of the face
        TTI_REPLAY(0, LEN, 0, 0, 0, 0);  // the odd ones
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
    _llk_math_eltwise_sfpu_done_();  // the dest counter back on the tile's first row
}

// DEST tile `tile`, rows [0, 32 - (KW - 1)), = the sliding maximum of KW of its rows, in place.
template <std::uint32_t KW>
inline void hid_sliding_max_tile_(const std::uint32_t tile) {
    static_assert(KW >= 2 && KW <= 32, "a window of 2..32 rows of a tile");
    _llk_math_eltwise_sfpu_start_<trisc::DstTileShape::Tile32x32>(tile);
    std::uint32_t rows = 32;  // valid rows of the tile
#pragma GCC unroll 8
    for (std::uint32_t pass = 0; pass < (KW - 1) / 4; ++pass) {
        rows -= 4;
        hid_pass_<5>(rows);
    }
    constexpr std::uint32_t last = (KW - 1) % 4 + 1;
    if constexpr (last > 1) {
        hid_pass_<last>(rows - (last - 1));
    }
}
#endif

}  // namespace ckernel::sfpu
#endif

// DEST tile `tile` = the sliding maximum of KW consecutive rows of itself (rows [0, 32 - (KW - 1)) of the result; the
// rows after them are not defined), exact for a float DEST. KW = 1 is the tile itself. Init: binary_max_tile_init().
// The DEST tile after `tile` must exist (its first rows are read, never written).
template <uint32_t KW>
ALWI void sliding_max_rows_tile(uint32_t tile) {
    if constexpr (KW > 1) {
        MATH((ckernel::sfpu::hid_sliding_max_tile_<KW>(tile)));
    }
}
