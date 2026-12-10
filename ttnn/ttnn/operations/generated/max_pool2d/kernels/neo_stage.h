// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// max_pool2d, regime flat_rows: the row fixes of the band rows a NEO stages itself (regime neo_staged_band).
//
// A band row that is resident on the cluster is moved into the band by the compute engine: a tilize unpack of 32
// sticks of the input shard into DEST, and a pack-untilize at the row's band stick. The shard's rows are W sticks
// apart and the band's W + guard, so the tile that holds a row's last sticks holds sticks of the next shard row after
// them. The rows are packed in ascending order, so what a tile writes past its row's guard is overwritten by the next
// rows' own packs, each of which ends with its own guard: only the guard's rows of the tile are replaced by -inf in
// DEST before the pack, and every row after the row's sticks in the last tile staged. Two fixes, both on the SFPU with
// absolute row-group addresses in the tile (ADDR_MOD_7, the dest counter on the tile's first row):
//
//   nsb_neg_inf_rows<FROM, TO>  rows [FROM, TO) of the tile = -inf (and the rows up to the next multiple of 4: TO is
//                            the guard's end, or 32). SFPSTORE writes 4-row groups of 8 columns, so the
//                            whole groups are four stores each, and a group FROM cuts is loaded, transposed
//                            (SFPTRANSP: LREG k then holds the group's row k in slot 0), its rows from FROM on set
//                            to -inf as whole LREGs, transposed back and stored.
//   nsb_shift_rows_up<N>     rows [0, N) of the tile = its rows [d, d + N). For a row near the shard's end, whose
//                            32-stick unpack from the row's first stick would read past the shard's end: the shard's
//                            last 32 sticks are unpacked instead and the row, which then lies d rows down the tile,
//                            is moved to its first rows. A shift by whole groups is a load and a store a group; a shift
//                            by d % 4 further rows is h_in_dest.h's block with copies in place of its maxima (rows 4j +
//                            o of five groups are slot j of LREG o after SFPTRANSP, so the shifted block is LREG o + d
//                            % 4 in LREG o, transposed back).
//
// Exactness: SFPLOAD / SFPSTORE / SFPMOV / SFPTRANSP move bfloat16 values held as fp32 (h_in_dest.h, sfpu_max_fold.h).
// Raw LLK: the library has no call that writes rows of a DEST tile or moves rows inside one.

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_binary_sfpu_max_min.h"

namespace ckernel::sfpu {

// DEST address, from the tile's first row, of row group q (rows 4q .. 4q + 3) of face column fc (16 columns),
// column parity par (h_in_dest.h: a face is 16 addresses, the lower faces 32 further, a parity 2).
constexpr std::uint32_t nsb_group(const std::uint32_t q, const std::uint32_t fc, const std::uint32_t par) {
    return (q >> 2) * 32 + fc * 16 + (q & 3) * 4 + par * 2;
}

template <std::uint32_t FROM, std::uint32_t TO>
inline void nsb_neg_inf_rows_(const std::uint32_t tile) {
    static_assert(FROM < TO && TO <= 32, "at least one row of the tile");
    constexpr std::uint32_t part = FROM % 4;
    _llk_math_eltwise_sfpu_start_<trisc::DstTileShape::Tile32x32>(tile);
    if constexpr (part != 0) {
#pragma GCC unroll 0
        for (std::uint32_t b = 0; b < 4; ++b) {  // the cut group: its rows from `part` on
            const std::uint32_t at = nsb_group(FROM / 4, b >> 1, b & 1);
            TT_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, at);
            TTI_SFPTRANSP;  // LREG k slot 0 = row k of the group
#pragma GCC unroll 4
            for (std::uint32_t k = part; k < 4; ++k) {
                TT_SFPLOADI(k, sfpi::SFPLOADI_MOD0_LOWER, 0x0000);
                TT_SFPLOADI(k, sfpi::SFPLOADI_MOD0_UPPER, 0xFF80);
            }
            TTI_SFPTRANSP;
            TT_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, at);
        }
    }
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0x0000);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0xFF80);
#pragma GCC unroll 0
    for (std::uint32_t q = (FROM + 3) / 4; q < (TO + 3) / 4; ++q) {
#pragma GCC unroll 4
        for (std::uint32_t b = 0; b < 4; ++b) {
            TT_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, nsb_group(q, b >> 1, b & 1));
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

template <std::uint32_t N>
inline void nsb_shift_rows_up_(const std::uint32_t tile, const std::uint32_t d) {
    static_assert(N >= 1 && N <= 32, "rows of a tile");
    const std::uint32_t groups = d / 4, rest = d % 4;  // d + N <= 32: the rows moved lie in the tile
    // A source group past the tile's last (rows the result does not hold) is read as the last one.
    auto src = [](const std::uint32_t q) __attribute__((always_inline)) { return q < 7 ? q : 7; };
    _llk_math_eltwise_sfpu_start_<trisc::DstTileShape::Tile32x32>(tile);
    if (rest == 0) {
        // Whole groups, ascending: a group is read from rows after the ones written so far.
#pragma GCC unroll 0
        for (std::uint32_t q = 0; q < (N + 3) / 4; ++q) {
#pragma GCC unroll 4
            for (std::uint32_t b = 0; b < 4; ++b) {
                TT_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, nsb_group(src(q + groups), b >> 1, b & 1));
                TT_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, nsb_group(q, b >> 1, b & 1));
            }
        }
    } else {
        // 16 rows x 8 columns a block (h_in_dest.h): LREG0-3 = source groups s .. s + 3 and LREG4-7 = s + 1 .. s + 4;
        // after SFPTRANSP, LREG o (o < 8) slot j is source row 4 (s + j) + o, so the block shifted by `rest` further
        // rows is LREG o + rest in LREG o, transposed back. The block of rows 0-15 first: it reads no row it writes,
        // and the block of rows 16-31 reads rows after 16 only.
#pragma GCC unroll 0
        for (std::uint32_t blk = 0; blk < (N + 15) / 16; ++blk) {
#pragma GCC unroll 0
            for (std::uint32_t b = 0; b < 4; ++b) {
                const std::uint32_t fc = b >> 1, par = b & 1, s = blk * 4 + groups;
#pragma GCC unroll 4
                for (std::uint32_t j = 0; j < 4; ++j) {
                    TT_SFPLOAD(j, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, nsb_group(src(s + j), fc, par));
                    TT_SFPLOAD(4 + j, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, nsb_group(src(s + j + 1), fc, par));
                }
                TTI_SFPTRANSP;
#pragma GCC unroll 4
                for (std::uint32_t o = 0; o < 4; ++o) {
                    TT_SFPMOV(o + rest, o, 0);
                }
                TTI_SFPTRANSP;
#pragma GCC unroll 4
                for (std::uint32_t j = 0; j < 4; ++j) {
                    if ((blk * 4 + j) * 4 < N) {
                        TT_SFPSTORE(j, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, nsb_group(blk * 4 + j, fc, par));
                    }
                }
            }
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

}  // namespace ckernel::sfpu
#endif

// Rows [FROM, TO) of DEST tile `tile` = -inf, and the rows after them up to the next multiple of 4. Init:
// binary_max_tile_init() (ADDR_MOD_7).
template <uint32_t FROM, uint32_t TO>
ALWI void nsb_neg_inf_rows(uint32_t tile) {
    if constexpr (FROM < TO) {
        MATH((ckernel::sfpu::nsb_neg_inf_rows_<FROM, TO>(tile)));
    }
}

// Rows [0, N) of DEST tile `tile` = its rows [d, d + N), d >= 1 and d + N <= 32.
template <uint32_t N>
ALWI void nsb_shift_rows_up(uint32_t tile, uint32_t d) {
    MATH((ckernel::sfpu::nsb_shift_rows_up_<N>(tile, d)));
}
