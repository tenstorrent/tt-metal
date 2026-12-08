// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// perf experiment batched_dest_tilize — candidate "grouped": N tiles per DEST section, and when a piece
// is narrower than half DEST, GROUP consecutive pieces (tile rows) share one DEST section.
// GROUP <= 2 keeps the out-CB reserve within OUT_DEPTH_BLOCKS (2 blocks) of the general path.
// RAW LLK: bypasses compute_kernel_lib::tilize (-> tilize_block). tilize_block hard-codes ONE tile per
// DEST acquire (math wait_for_dest_available / pack wait_for_math_done / dest_section_done per tile,
// i.e. a pack STALLWAIT(PACK)-drain + ZEROACC + semaphore round trip per tile). This kernel fills
// dst 0..N-1 with N A2D datacopies under one acquire and packs them under one section_done, so the
// per-tile handshake is paid once per N tiles. Same unpack tilize MOP, same A2D datacopy, same Tilize
// pack MOP, same CB formats -> bit-identical datapath. N = BATCH (define) capped by the half-DEST
// capacity (8 tiles 16-bit DEST, 4 tiles fp32 DEST) and by piece_tiles.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/cb_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "g6_tilize_with_zero_padding_zones.hpp"

#ifndef BATCH
#define BATCH 8
#endif
#ifndef GROUP
#define GROUP 2
#endif

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t piece_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t dest_half = DST_ACCUM_MODE ? 4 : 8;
    constexpr uint32_t n_cap = BATCH < dest_half ? BATCH : dest_half;
    constexpr uint32_t N = n_cap < piece_tiles ? n_cap : piece_tiles;
    constexpr uint32_t g_fit = n_cap / piece_tiles;  // pieces that fit one section (0 if piece wider)
    constexpr uint32_t G = g_fit < 1 ? 1 : (g_fit < GROUP ? g_fit : GROUP);

    const uint32_t num_pieces = get_arg_val<uint32_t>(0);
    {
        MaybeDeviceZoneScope("compute_startup");
        compute_kernel_hw_startup(cb_in, cb_out);
    }
    MaybeDeviceZoneScope("compute_tilize");
    // Cells where the helper selects fast_tilize (bf16 input -> non-fp32 output_dtype, e.g. bfloat8_b)
    // are a different datapath: keep the helper there, unchanged.
    if constexpr (
        compute_kernel_lib::can_use_fast_tilize<piece_tiles, cb_in, cb_out>() &&
        !compute_kernel_lib::is_fp32_input_format<cb_in>()) {
        using namespace compute_kernel_lib::tilize_config;
        compute_kernel_lib::tilize<
            piece_tiles,
            cb_in,
            cb_out,
            InitUninitMode::InitOnly,
            WaitMode::WaitBlock,
            ReconfigureRegisterDatatypeMode::NoReconfigure,
            Fp32Mode::Lossless>(num_pieces);
        return;
    }
    tilize_init(cb_in, piece_tiles, cb_out);
    if constexpr (G == 1) {
        for (uint32_t b = 0; b < num_pieces; ++b) {
            cb_wait_front(cb_in, piece_tiles);
            cb_reserve_back(cb_out, piece_tiles);
            UNPACK((llk_unpack_tilize_block(cb_in, piece_tiles, 0)));
            for (uint32_t t0 = 0; t0 < piece_tiles; t0 += N) {
                const uint32_t n = (piece_tiles - t0) < N ? (piece_tiles - t0) : N;
                MATH((llk_math_wait_for_dest_available()));
                for (uint32_t i = 0; i < n; ++i) {
                    MATH((llk_math_eltwise_unary_datacopy<
                          DataCopyType::A2D,
                          DST_ACCUM_MODE,
                          BroadcastType::NONE,
                          UnpackToDestEn>(i, cb_in)));
                }
                MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
                PACK((llk_packer_wait_for_math_done()));
                for (uint32_t i = 0; i < n; ++i) {
                    PACK((llk_pack<DST_ACCUM_MODE, true, PackMode::Default>(i, cb_out, t0 + i)));
                }
                PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
            }
            cb_push_back(cb_out, piece_tiles);
            cb_pop_front(cb_in, piece_tiles);
        }
    } else {
        for (uint32_t b = 0; b < num_pieces; b += G) {
            const uint32_t gr = (num_pieces - b) < G ? (num_pieces - b) : G;
            const uint32_t tiles = gr * piece_tiles;
            cb_reserve_back(cb_out, tiles);
            MATH((llk_math_wait_for_dest_available()));
            PACK((llk_packer_wait_for_math_done()));
            for (uint32_t g = 0; g < gr; ++g) {
                cb_wait_front(cb_in, piece_tiles);
                UNPACK((llk_unpack_tilize_block(cb_in, piece_tiles, 0)));
                for (uint32_t i = 0; i < piece_tiles; ++i) {
                    MATH((llk_math_eltwise_unary_datacopy<
                          DataCopyType::A2D,
                          DST_ACCUM_MODE,
                          BroadcastType::NONE,
                          UnpackToDestEn>(g * piece_tiles + i, cb_in)));
                }
                cb_pop_front(cb_in, piece_tiles);
            }
            MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
            for (uint32_t k = 0; k < tiles; ++k) {
                PACK((llk_pack<DST_ACCUM_MODE, true, PackMode::Default>(k, cb_out, k)));
            }
            PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
            cb_push_back(cb_out, tiles);
        }
    }
}
