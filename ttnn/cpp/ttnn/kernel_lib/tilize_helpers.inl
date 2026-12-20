// SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file tilize_helpers.inl
 * @brief Implementation of tilize helper functions
 *
 * This file contains the implementation details for the tilize() function.
 * It should only be included by tilize_helpers.hpp.
 */
#include "ttnn/cpp/ttnn/kernel_lib/dfb_helpers_compute.hpp"
#include "api/dataflow/dataflow_buffer.h"

// JIT generates chlkc_descriptors.h (not per-variable files), included via chlkc_list.h.
// The arrays are available in scope but guarded by TRISC type:
//   - unpack_src_format[] / unpack_dst_format[]   : UNPACK and MATH TRISCs (not PACK)
//   - unpack_tile_r/c_dim[]                       : UNPACK and MATH TRISCs (not PACK)
//   - pack_src_format[] / pack_dst_format[]       : PACK TRISC only
//   - pack_tile_r/c_dim[]                         : PACK TRISC only
// Note: unpack_src_format[cb] == pack_dst_format[cb] (both are L1 format, equalized by JIT).
// Note: unpack_tile_r/c_dim[cb] == pack_tile_r/c_dim[cb] (both from desc.buf_tile_r/c_dim_arr).
namespace compute_kernel_lib {

// =============================================================================
// Internal Helper Implementations
// =============================================================================

template <uint32_t input_dfb>
constexpr bool has_supported_fast_tilize_format() {
    constexpr auto format = dfb_l1_format<input_dfb>();
    return format == static_cast<uint32_t>(DataFormat::Float32) ||
           format == static_cast<uint32_t>(DataFormat::Float16_b);
}

template <uint32_t input_dfb>
constexpr bool is_fp32_input_format() {
    return dfb_l1_format<input_dfb>() == static_cast<uint32_t>(DataFormat::Float32);
}

template <uint32_t output_dfb>
constexpr bool is_fp32_output_format() {
    return dfb_l1_format<output_dfb>() == static_cast<uint32_t>(DataFormat::Float32);
}

template <uint32_t block_width_tiles, uint32_t input_dfb, uint32_t output_dfb>
constexpr bool can_use_fast_tilize() {
    return block_width_tiles < 256 && dfb_has_32x32_tiles<output_dfb>() && !get_dst_full_sync_enabled() &&
           has_supported_fast_tilize_format<input_dfb>() && !is_fp32_output_format<output_dfb>();
}

// Quasar: true when the input is tilized straight to Dest. The rule is the one the copy and reconfig paths use
// (operand_fits_unpack_to_dest in llk_operands.h: the operand width must match the Dest width), restricted to 32-bit
// register formats, which must take the unpack-to-Dest path; a 16-bit operand tilizes through SrcA. The unpack format
// table exists only on the UNPACK and MATH TRISCs. PACK gets false and runs the SrcA calls, whose pack sequence (wait
// for math, llk_pack<true>, dest section done, per chunk) is the one the Dest loop below issues.
template <uint32_t input_dfb>
constexpr bool tilizes_to_dest() {
#if defined(ARCH_QUASAR) && (defined(TRISC_UNPACK) || defined(TRISC_MATH))
    constexpr auto format = static_cast<DataFormat>(unpack_dst_format[input_dfb]);
    return operand_fits_unpack_to_dest(input_dfb) && (format == DataFormat::Float32 || format == DataFormat::Int32);
#else
    return false;
#endif
}

// =============================================================================
// Main Function Implementation
// =============================================================================

template <
    uint32_t block_width_tiles,
    uint32_t input_dfb,
    uint32_t output_dfb,
    tilize_config::InitUninitMode init_uninit_mode,
    tilize_config::WaitMode wait_mode,
    tilize_config::ReconfigureRegisterDatatypeMode reconfig_mode,
    tilize_config::Fp32Mode fp32_mode,
    tilize_config::RemapMode remap_mode,
    typename InDFB,
    typename OutDFB>
ALWI void tilize(InDFB& in_dfb, OutDFB& out_dfb, uint32_t num_blocks, std::optional<uint32_t> total_input_pages) {
    // Compile-time validation
    static_assert(block_width_tiles > 0, "block_width_tiles must be greater than 0");
    static_assert(
        input_dfb != output_dfb, "Tilize cannot be done in-place: input_dfb and output_dfb must be different");
    static_assert(input_dfb < 32, "Invalid input_dfb: must be less than 32");
    static_assert(output_dfb < 32, "Invalid output_dfb: must be less than 32");

    // Runtime parameter validation
    ASSERT(num_blocks > 0);

    // Determine if we're using fast tilize mode (automatic detection based on tile size, sync mode, and data format).
    // Fp32Mode::Lossless disables fast tilize only for fp32 inputs to preserve exact values
    // (fast tilize truncates fp32 → tf32). Has no effect on non-fp32 formats.
    constexpr bool lossless_fp32_override =
        (fp32_mode == tilize_config::Fp32Mode::Lossless) && is_fp32_input_format<input_dfb>();
    constexpr bool use_fast =
        can_use_fast_tilize<block_width_tiles, input_dfb, output_dfb>() && !lossless_fp32_override;

    // Determine if we're doing data type reconfiguration
    constexpr bool use_unpack_reconfig =
        (reconfig_mode == tilize_config::ReconfigureRegisterDatatypeMode::UnpackReconfigure) ||
        (reconfig_mode == tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure);

    constexpr bool use_pack_reconfig =
        (reconfig_mode == tilize_config::ReconfigureRegisterDatatypeMode::PackReconfigure) ||
        (reconfig_mode == tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure);

    const bool asymmetric_dfb_pages = total_input_pages.has_value();
    if (asymmetric_dfb_pages) {
        ASSERT(*total_input_pages > (num_blocks - 1) * 32);  // at least one row in the last block
        ASSERT(*total_input_pages <= num_blocks * 32);       // rows fit within num_blocks tile-rows
    }

    // Tilize input must not be a block float format (Bfp8/4/2 and _b variants).
    // Block floats have shared exponents that break row-major-to-tile reinterpretation.
    UNPACK(ASSERT(!is_block_float_format(unpack_src_format[input_dfb])));

    // Reconfigure register datatypes if requested
    if constexpr (use_unpack_reconfig) {
        // Reconfigure srcA for unpack
        reconfig_data_format_srca(input_dfb);

#ifdef ARCH_WORMHOLE
        if constexpr (use_fast) {
            // WH fast-tilize uses both SrcA and SrcB; reconfigure SrcB to match input.
            // BH/Quasar fast-tilize only uses SrcA — SrcB must not be touched so matmul
            // weights stay configured correctly.
            reconfig_data_format_srcb(input_dfb);
        }
#endif
    }

    if constexpr (use_pack_reconfig) {
        // Reconfigure output for pack
        pack_reconfig_data_format(output_dfb);
    }

    // Compile-time initialization based on InitUninitMode
    if constexpr (
        init_uninit_mode == tilize_config::InitUninitMode::InitAndUninit ||
        init_uninit_mode == tilize_config::InitUninitMode::InitOnly) {
        if constexpr (use_fast) {
#ifdef ARCH_BLACKHOLE
            if constexpr (remap_mode == tilize_config::RemapMode::AssumeConfigured) {
                fast_tilize_init_skip_remap(input_dfb, block_width_tiles, output_dfb);
            } else
#endif
            {
                fast_tilize_init(input_dfb, block_width_tiles, output_dfb);
            }
        } else {
#ifdef ARCH_QUASAR
            if constexpr (tilizes_to_dest<input_dfb>()) {
                tilize_to_dest_init(input_dfb, block_width_tiles);
            } else
#endif
            {
                tilize_init(input_dfb, block_width_tiles, output_dfb);
            }
        }
    }

    // The caller's buffers, bound by reference; tilize() never constructs a DataflowBuffer of its own
    // (on Quasar one drains when it goes out of scope).
    ASSERT(in_dfb.get_id() == input_dfb);
    ASSERT(out_dfb.get_id() == output_dfb);

    // Validate DFB capacity — race-free here because the caller's DataflowBuffer constructors already
    // ran dfb_ensure_ready(), which blocks until the producer has programmed the tile counters
    // (buf_capacity, read by get_dfb_num_pages()).
    if (asymmetric_dfb_pages) {
        uint32_t max_in = (*total_input_pages < 32) ? *total_input_pages : 32;
        UNPACK(ASSERT(get_dfb_num_pages(input_dfb) >= max_in));
    } else {
        UNPACK(ASSERT(get_dfb_num_pages(input_dfb) >= block_width_tiles));
    }
    PACK(ASSERT(get_dfb_num_pages(output_dfb) >= block_width_tiles));

    // Upfront wait (when requested)
    if constexpr (wait_mode == tilize_config::WaitMode::WaitUpfront) {
        uint32_t total_wait = asymmetric_dfb_pages ? *total_input_pages : (block_width_tiles * num_blocks);
        in_dfb.wait_front(total_wait);
    }

    // Main loop
    uint32_t pages_left = total_input_pages.value_or(0);
    uint32_t input_pages = block_width_tiles;
    for (uint32_t block = 0; block < num_blocks; ++block) {
        // Determine input pages for this block
        if (asymmetric_dfb_pages) {
            // Asymmetric: min(32, pages_left)
            input_pages = (pages_left < 32) ? pages_left : 32;
        }

        if constexpr (wait_mode == tilize_config::WaitMode::WaitBlock) {
            in_dfb.wait_front(input_pages);
        }

        out_dfb.reserve_back(block_width_tiles);

        if constexpr (use_fast) {
            fast_tilize_block(input_dfb, block_width_tiles, output_dfb);
        } else {
#ifdef ARCH_QUASAR
            if constexpr (tilizes_to_dest<input_dfb>()) {
                // One DEST section per chunk; the loan is explicit.
                constexpr uint32_t chunk_tiles = ckernel::trisc::
                    get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, ckernel::trisc::DstTileShape::Tile32x32>();
                for (uint32_t t = 0; t < block_width_tiles; t += chunk_tiles) {
                    const uint32_t chunk = (block_width_tiles - t < chunk_tiles) ? block_width_tiles - t : chunk_tiles;
                    tile_regs_acquire();
                    tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
                    tilize_to_dest_block(input_dfb, block_width_tiles, t, chunk);
                    tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < chunk; i++) {
                        pack_tile<true>(i, output_dfb, t + i);
                    }
                    tile_regs_release();
                }
            } else
#endif
            {
                tilize_block(input_dfb, block_width_tiles, output_dfb);
            }
        }

        out_dfb.push_back(block_width_tiles);
        in_dfb.pop_front(input_pages);

        if (asymmetric_dfb_pages) {
            pages_left -= input_pages;
        }
    }

    // Compile-time cleanup based on InitUninitMode
    if constexpr (
        init_uninit_mode == tilize_config::InitUninitMode::InitAndUninit ||
        init_uninit_mode == tilize_config::InitUninitMode::UninitOnly) {
        if constexpr (use_fast) {
            fast_tilize_uninit(input_dfb, output_dfb, block_width_tiles);
        } else {
            tilize_uninit(input_dfb, output_dfb);
        }
    }
}

}  // namespace compute_kernel_lib
