// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "../../../../../../kernel_helper_functions/pad_tile.hpp"

// Pushes the tile the compute adds to the last tile of every row when the last dimension is not a multiple of
// the tile width: 0 on the real columns, bfloat16 -inf on the num_datum_padded padding columns.
// first_row_only (32x32 tiles): only row 0 of faces 0 and 1 is written, for a compute that broadcasts the mask by row.
// DFB is deduced from the caller's object: on Quasar DataflowBuffer is a template over its access patterns.
template <std::uint32_t num_datum_padded, std::uint32_t tile_hw, bool first_row_only = false, typename DFB>
void push_mask_padded_tile(DFB& dfb_mask_padded) {
    // The value is the uint16 representation of bfloat16's -inf.
    constexpr std::uint16_t mask_val = 0xFF80;
    constexpr std::uint32_t num_datum_unpadded = 32 - num_datum_padded;

    dfb_mask_padded.reserve_back(1);
    const std::uint32_t ptr = dfb_mask_padded.get_write_ptr();
    if constexpr (first_row_only && tile_hw == 32 * 32) {
        constexpr std::uint32_t face_words = 16 * 16 / 2;
        volatile tt_l1_ptr std::uint32_t* word_ptr = reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(ptr);
        for (std::uint32_t c = 0; c < 32; c += 2) {
            const std::uint32_t lo = c >= num_datum_unpadded ? mask_val : 0;
            const std::uint32_t hi = c + 1 >= num_datum_unpadded ? mask_val : 0;
            word_ptr[(c / 16) * face_words + (c % 16) / 2] = lo | (hi << 16);
        }
        // Read back the last word written so the stores reach L1 before the push.
#if defined(ARCH_QUASAR)
        (void)word_ptr[face_words + 7];
#else
        (void)ckernel::load_blocking(&word_ptr[face_words + 7]);
#endif
        dfb_mask_padded.push_back(1);
        return;
    }
    volatile tt_l1_ptr std::uint16_t* zero_ptr = reinterpret_cast<volatile tt_l1_ptr std::uint16_t*>(ptr);
    for (std::uint32_t i = 0; i < tile_hw; i++) {
        zero_ptr[i] = 0;
    }
    fill_pad_tile<std::uint16_t, num_datum_unpadded, 32>(ptr, mask_val);
    dfb_mask_padded.push_back(1);
}

// Pushes a bfloat16 tile that is 1 on the real columns and 0 on the num_datum_padded padding columns, in every row:
// the mask for mask_tile, which zeroes those columns of a tile in Dest. WH/BH only.
#ifndef ARCH_QUASAR
template <std::uint32_t num_datum_padded, std::uint32_t tile_hw, typename DFB>
void push_pad_keep_tile(DFB& dfb_pad_keep) {
    static_assert(tile_hw == 32 * 32, "push_pad_keep_tile needs 32x32 tiles");
    constexpr std::uint32_t one = 0x3F80;  // bfloat16 1.0
    constexpr std::uint32_t num_unpadded = 32 - num_datum_padded;
    constexpr std::uint32_t face_words = 16 * 16 / 2;
    dfb_pad_keep.reserve_back(1);
    const std::uint32_t ptr = dfb_pad_keep.get_write_ptr();
    const Noc noc;
    noc.async_write_zeros(CoreLocalMem<std::uint32_t>(ptr), tile_hw * sizeof(std::uint16_t));
    noc.write_zeros_l1_barrier();
    // Faces 0 and 2 hold columns 0-15, faces 1 and 3 columns 16-31; each face row is 8 words of two columns.
    volatile tt_l1_ptr std::uint32_t* word_ptr = reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(ptr);
    std::uint32_t last = 0;
    for (std::uint32_t face = 0; face < 4; ++face) {
        const std::uint32_t col0 = (face % 2) * 16;
        for (std::uint32_t c = col0; c < col0 + 16 && c < num_unpadded; c += 2) {
            const std::uint32_t word = one | (c + 1 < num_unpadded ? one << 16 : 0);
            for (std::uint32_t r = 0; r < 16; ++r) {
                last = face * face_words + r * 8 + (c - col0) / 2;
                word_ptr[last] = word;
            }
        }
    }
    // Read back the last word written so the stores reach L1 before the push.
    (void)ckernel::load_blocking(&word_ptr[last]);
    dfb_pad_keep.push_back(1);
}
#endif

// Zeroes the num_datum_padded padding columns of a 32x32 input tile in L1. The compute adds -inf to those columns,
// which gives -inf from any finite value but NaN from inf or NaN, and a NaN there spreads to the whole row.
// Block-float tiles are left alone: their shared exponents can't hold inf or NaN.
template <std::uint32_t num_datum_padded, std::uint32_t tile_hw, DataFormat data_format>
void zero_padded_columns(std::uint32_t l1_tile_addr) {
    constexpr std::uint32_t datum_bytes = data_format == DataFormat::Float32 ? 4
                                          : (data_format == DataFormat::Float16_b || data_format == DataFormat::Float16)
                                              ? 2
                                              : 0;
    if constexpr (num_datum_padded > 0 && num_datum_padded < 32 && tile_hw == 32 * 32 && datum_bytes > 0) {
        constexpr std::uint32_t row_bytes = 16 * datum_bytes;  // one row of a 16x16 face
        constexpr std::uint32_t face_bytes = 16 * row_bytes;
        constexpr std::uint32_t num_unpadded = 32 - num_datum_padded;
        // Columns [col, 16) of each row of a face, in word stores (a halfword first if col is odd in 16-bit data).
        auto zero_columns = [](std::uint32_t face_addr, std::uint32_t col) {
            const std::uint32_t start = col * datum_bytes;
            for (std::uint32_t r = 0; r < 16; ++r) {
                const std::uint32_t row = face_addr + r * row_bytes;
                std::uint32_t b = start;
                if (b % 4 != 0) {
                    *reinterpret_cast<volatile tt_l1_ptr std::uint16_t*>(row + b) = 0;
                    b += 2;
                }
                for (; b < row_bytes; b += 4) {
                    *reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(row + b) = 0;
                }
            }
        };
        // Faces 0 and 1 hold columns 0-15 and 16-31 of rows 0-15, faces 2 and 3 of rows 16-31. A right face that is
        // all padding is zeroed by the NoC, which is faster than word stores.
        const Noc noc;
        for (std::uint32_t left = l1_tile_addr; left < l1_tile_addr + 4 * face_bytes; left += 2 * face_bytes) {
            if constexpr (num_unpadded <= 16) {
                noc.async_write_zeros(CoreLocalMem<std::uint32_t>(left + face_bytes), face_bytes);
                if constexpr (num_unpadded < 16) {
                    zero_columns(left, num_unpadded);
                }
            } else {
                zero_columns(left + face_bytes, num_unpadded - 16);
            }
        }
        if constexpr (num_unpadded != 16) {
#if defined(ARCH_QUASAR)
            // Make the stores visible before the tile is handed on, as a DataflowBuffer scoped_write_lock does on
            // release: fence, flush the tile from the data cache, fence. The caller's address is the uncached alias
            // that get_write_ptr() returns on a Quasar DM; the flush takes the cached one.
            std::uint32_t cached_addr = l1_tile_addr;
#if defined(COMPILE_FOR_DM)
            if (cached_addr >= MEM_L1_UNCACHED_BASE) {
                cached_addr -= MEM_L1_UNCACHED_BASE;
            }
#endif
            scoped_lock_release_cache_ops(cached_addr, 4 * face_bytes);
#else
            // Read back the last word stored (row 15, column 15 of face 2 or 3) so the stores reach L1 before the
            // tile is handed on.
            constexpr std::uint32_t last_stored_face = num_unpadded < 16 ? 2 : 3;
            (void)ckernel::load_blocking(reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(
                l1_tile_addr + (last_stored_face + 1) * face_bytes - 4));
#endif
        }
        if constexpr (num_unpadded <= 16) {
            noc.write_zeros_l1_barrier();
        }
    }
}
