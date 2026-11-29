// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Tilize compute of the ROW_MAJOR -> TILE regimes: tilize_block.
//
// cb_row_stage (rows as tile pages, reader -> compute) -> unpack-tilize -> pack -> cb_tile_block
// (tile pages, compute -> writer).
// row_major_to_tile: both CBs are UInt16 views of bf16 bytes, so unpack, MOVA2D and pack move 16-bit
// integers and every bf16 pattern comes out bit-identical (compute_kernel_hw_startup also keeps the
// Src zero flag disabled for a UInt16 operand). One kernel_lib tilize call of the core's tile-rows.
// packer_tilize: the stage is bf16 (Float16_b) and the output bfp8; the packer sets each face row's
// shared exponent. Between the MOVA2D and the pack an SFPU pass in DEST lowers every bf16 datum whose
// 7 mantissa bits are all ones by one ulp toward zero (lower_saturating_mantissas_vector): ~8 cycles per
// 32-datum vector, where the same conditioning on the reader's RISC costs ~9.4 cycles per 32-bit word,
// serial after the read barrier.
//
// RAW LLK (packer_tilize only). Bypasses compute_kernel_lib::tilize: the helper runs unpack-tilize,
// datacopy and pack as one unit per DEST section and has no hook for a DEST pass between the datacopy
// and the pack (capability gap, not ergonomics). This loop is tilize_block / fast_tilize_block of
// api/compute/tilize.h with the SFPU pass inserted after the math step of each DEST section; init,
// waits, pushes and uninit are the helper's (WaitBlock, one tile-row per section group).
// Measured, device kernel ns, A/B form with stock in the same process: q3 [1,1,32,256] bf16 RM DRAM ->
// bfp8 TILE 5,358 (helper + reader conditioning) -> 2,053 (stock 2,298); c16 1,375 -> 1,257.
// Zone (G6_STAGE_ZONES builds only): the core's tilize, its CB waits included.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_zones.hpp"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"
#endif

using namespace g6_to_layout;

namespace {

#ifdef TRISC_MATH
// One SFPU vector (32 datums) of DEST, lowered in place: every bf16 datum whose 7 mantissa bits are all
// ones becomes the next value toward zero (mantissa LSB cleared, sign and exponent untouched), the
// function the reader applied before (all_ones_mantissas XOR). The bfp8 packer rounds such a datum up
// into the next binade when it holds its group's largest exponent and requantizes the group one
// exponent higher; the host saturates the mantissa and keeps the exponent, which is exactly the
// lowered value (tech_reports/data_formats/data_formats.md, Mantissa Rounding).
// In 16-bit mode DEST holds a bf16 datum as {sign[15], mantissa[14:8], exponent[7:0]} (its U16 view,
// measured: a 0x007F mask hits the exponent). t = v | 0xFFFF80FF is -1 exactly where the mantissa is
// all ones and below -1 elsewhere, so t >= -1 selects those lanes and v -= 0x100 lowers them.
// 8 SFPU instructions per vector with the INCRWC (a branchless XOR form is 9, an fp32-image form 10;
// measured flat / +2% on q3). Bit-identical to the reader's conditioning on all 65536 bf16 patterns,
// -0, subnormals, inf and NaN payloads included.
sfpi_inline void lower_saturating_mantissas_vector() {
    sfpi::vUInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>();
    sfpi::vInt t = sfpi::as<sfpi::vInt>(v) | -32513;  // 0xFFFF80FF
    v_if(t >= -1) { v -= 0x100; }
    v_endif;
    sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>() = v;
}

// `vectors` SFPU vectors from the current DEST position.
sfpi_inline void lower_vectors(uint32_t vectors) {
#pragma GCC unroll 0
    for (uint32_t d = 0; d < vectors; ++d) {
        lower_saturating_mantissas_vector();
        sfpi::dst_reg++;
    }
}

sfpi_inline void lower_16_rows() {
#pragma GCC unroll 8
    for (uint32_t d = 0; d < 8; ++d) {
        lower_saturating_mantissas_vector();
        sfpi::dst_reg++;
    }
}

// DEST tile `dst` after the standard unpack-tilize + MOVA2D (PackMode::Tilize). Measured: DEST row
// 2r + h holds tile row r, columns 16h..16h+15 (the packer does the face reorder), so tile rows 0..R-1
// are DEST rows 0..2R-1 of the tile, and an SFPU vector spans 4 DEST rows (even or odd columns; one
// vector per 2 rows measured wrong). 2 * ceil(R / 2) vectors from the tile's first row cover them.
inline void condition_tile(uint32_t dst, uint32_t live_rows) {
    if (live_rows == 0) {
        return;
    }
    _llk_math_eltwise_sfpu_start_(dst);
    if (live_rows >= TILE_HW) {
#pragma GCC unroll 0
        for (uint32_t block = 0; block < 4; ++block) {
            lower_16_rows();
            _llk_math_eltwise_sfpu_inc_dst_face_addr_();
        }
    } else {
        lower_vectors(2 * ((live_rows + 1) / 2));
    }
    _llk_math_eltwise_sfpu_done_();
}

// DEST after a BH fast-tilize math step of `chunk` tiles (MOVA2D of 8 rows at DEST row offsets 0, 16,
// ..., 496). Measured: DEST rows 16r .. 16r + 2 * chunk - 1 hold tile-row r of the chunk (one 16-datum
// half-row of one tile each; the chunk's tiles do not sit in DEST tiles 0..chunk-1). Tile-rows
// 0..R-1 are conditioned: per 16-row block, 2 * ceil(chunk / 2) vectors cover its 2 * chunk rows.
inline void condition_fast_chunk(uint32_t chunk, uint32_t live_rows) {
    if (live_rows == 0) {
        return;
    }
    const uint32_t vectors = 2 * ((chunk + 1) / 2);
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 0
    for (uint32_t r = 0; r < live_rows; ++r) {
        lower_vectors(vectors);
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

// One tile-row of block_cols tiles, standard path (tilize_block of api/compute/tilize.h).
template <uint32_t block_cols, uint32_t icb, uint32_t ocb>
FORCE_INLINE void tilize_row_conditioned([[maybe_unused]] uint32_t live_rows) {
    UNPACK((llk_unpack_tilize_block(icb, block_cols, 0)));
    for (uint32_t t = 0; t < block_cols; ++t) {
        MATH((llk_math_wait_for_dest_available()));
        PACK((llk_packer_wait_for_math_done()));
        MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(
            0 /*dst index*/, icb)));
        MATH((condition_tile(0, live_rows)));
        PACK((llk_pack<DST_ACCUM_MODE, true, PackMode::Default>(0 /*tile index*/, ocb, t)));
        MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
        PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
    }
}

#ifdef ARCH_BLACKHOLE
// One tile-row of block_cols > 1 tiles, BH fast path (fast_tilize_block of api/compute/tilize.h).
template <uint32_t block_cols, uint32_t icb, uint32_t ocb>
FORCE_INLINE void fast_tilize_row_conditioned(
    uint32_t& prev_chunk, [[maybe_unused]] uint32_t live_rows, [[maybe_unused]] uint32_t live_cols) {
    uint32_t tiles_done = 0;
    PACK((llk_pack_fast_tilize_row_begin(ocb, 0)));
    while (tiles_done < block_cols) {
        const uint32_t remaining = block_cols - tiles_done;
        const uint32_t chunk = (remaining > 5) ? 4 : (remaining == 5) ? 2 : remaining;
        MATH((llk_math_wait_for_dest_available()));
        PACK((llk_packer_wait_for_math_done()));
        if (chunk != prev_chunk) {
            UNPACK((llk_unpack_fast_tilize_reinit_xdim(chunk)));
            PACK((llk_pack_fast_tilize_reinit_unit_dim(ocb, chunk)));
            prev_chunk = chunk;
        }
        UNPACK((llk_unpack_fast_tilize_block(icb, 0, chunk, tiles_done)));
        MATH((llk_math_fast_tilize_block_<DST_ACCUM_MODE>(0, icb, 4)));
        // A chunk wholly past the block's live tile columns is the nominal block's filler.
        MATH((condition_fast_chunk(chunk, tiles_done < live_cols ? live_rows : 0)));
        PACK((llk_pack_fast_tilize_row_chunk(0, ocb, chunk)));
        MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
        PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
        tiles_done += chunk;
    }
    PACK((llk_pack_fast_tilize_row_end()));
}
#endif

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_row_stage = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr uint32_t cb_tile_block = get_compile_time_arg_val(Geometry::next_ct_arg + 1);
    // packer_tilize stages bf16 (Float16_b); row_major_to_tile stages UInt16.
    constexpr bool bfp8_out =
        compute_kernel_lib::dfb_l1_format<cb_row_stage>() == static_cast<uint32_t>(DataFormat::Float16_b);
    constexpr uint32_t block_cols = Geometry::block_cols_tiles;

    if constexpr (!bfp8_out) {
        uint32_t tile_rows = 0;
        CoreBlocks<false> blocks;
        Block block;
        while (blocks.next(block)) {
            tile_rows += Geometry::block_rows_tiles;
        }
        if (tile_rows == 0) {
            return;
        }
        G6_ZONE("tilize_core");
        compute_kernel_hw_startup(cb_row_stage, cb_tile_block);
        compute_kernel_lib::tilize<block_cols, cb_row_stage, cb_tile_block>(tile_rows);
    } else {
        // The helper's path selection: fast tilize for a block wider than one tile (Float16_b in, bfp8
        // out, 32x32 tiles, half-sync DEST).
#ifdef ARCH_BLACKHOLE
        constexpr bool use_fast = block_cols > 1 && block_cols < 256;
#else
        constexpr bool use_fast = false;
#endif
        CoreBlocks<false> blocks;
        Block block;
        bool started = false;
        [[maybe_unused]] uint32_t prev_chunk = 0;
        G6_ZONE("tilize_core");
        while (blocks.next(block)) {
            if (!started) {
                compute_kernel_hw_startup(cb_row_stage, cb_tile_block);
                if constexpr (use_fast) {
                    fast_tilize_init(cb_row_stage, block_cols, cb_tile_block);
                    // fast_tilize_init programs the first chunk's unit dim.
                    prev_chunk = (block_cols > 5) ? 4 : (block_cols == 5) ? 2 : block_cols;
                } else {
                    tilize_init(cb_row_stage, block_cols, cb_tile_block);
                }
                MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>()));
                started = true;
            }
            for (uint32_t i = 0; i < Geometry::block_rows_tiles; ++i) {
                // Tile-rows past block.rows are the nominal block's filler: tilized, never conditioned.
                [[maybe_unused]] const uint32_t live_rows = i < block.rows ? live_rows_of(block.tile_row + i) : 0;
                cb_wait_front(cb_row_stage, block_cols);
                cb_reserve_back(cb_tile_block, block_cols);
                if constexpr (use_fast) {
#ifdef ARCH_BLACKHOLE
                    fast_tilize_row_conditioned<block_cols, cb_row_stage, cb_tile_block>(
                        prev_chunk, live_rows, block.cols);
#endif
                } else {
                    tilize_row_conditioned<block_cols, cb_row_stage, cb_tile_block>(live_rows);
                }
                cb_push_back(cb_tile_block, block_cols);
                cb_pop_front(cb_row_stage, block_cols);
            }
        }
        if (started) {
            if constexpr (use_fast) {
                fast_tilize_uninit(cb_row_stage, cb_tile_block, block_cols);
            } else {
                tilize_uninit(cb_row_stage, cb_tile_block);
            }
        }
    }
}
