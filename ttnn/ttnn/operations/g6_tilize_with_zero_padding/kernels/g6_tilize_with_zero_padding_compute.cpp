// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_tilize_with_zero_padding compute — block op `tilize_block_op`.
// One tilize block per (1 tile row x piece_tiles) piece (piece_tiles = block_width_tiles / sub_blocks,
// Refinement 1 pipeline grain); num_pieces blocks per core. Same dtype in/out: the CBs are an unsigned
// view of the element width (UInt16, or UInt32 with fp32 DEST + UnpackToDestFp32) so the standard (A2D
// datacopy) tilize moves the bits unchanged. A dtype change (output_dtype): the CBs carry the real formats
// and the packer converts. compute_kernel_hw_startup already configures unpack/pack for these two CBs and
// nothing runs after the tilize, so there is no format reconfig and no uninit (Refinement 3).
//
// RAW LLK (Perf 1, measured): bypasses compute_kernel_lib::tilize -> tilize_block, which hard-codes ONE
// tile per DEST section (per tile: math wait_for_dest_available, pack wait_for_math_done, and in
// dest_section_done a pack STALLWAIT(PACK) drain + ZEROACC + semaphore round trip). Here N =
// min(piece_tiles, half-DEST capacity: 8 tiles 16-bit DEST / 4 tiles fp32 DEST) A2D datacopies fill
// dst 0..N-1 under one acquire, then N llk_pack calls and one section_done: the handshake is paid once
// per N tiles. Same unpack tilize MOP, same A2D datacopy, same Tilize pack MOP, same CB formats ->
// bit-identical output. Measured (Blackhole p150b, DEVICE KERNEL DURATION): ws_256x1024 width-sharded
// 1936 -> 1581 ns (~68 -> ~55 cycles/tile against a ~52 cycles/tile packer floor), hs_1024x512 1218 ->
// 1143 ns, c1 bf16->fp32 -4..-7 %, DM-bound DRAM cases flat. DO NOT "fix" this back to the helper.
// Exception (different datapath, not a perf carve-out): cells where the helper selects fast_tilize
// (bf16 input -> non-fp32 output_dtype, e.g. bfloat8_b) keep the helper unchanged.
//
// wait_input = 0 (regime R-shard, Perf 1): the input CB is the resident input shard (zero-copy) and the
// program has no dataflow kernel, so nothing is waited for; the output CB is the whole output shard, so
// its reserve never blocks. TRISC firmware's end-of-kernel tensix_sync() drains the packer before the
// core reports done.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/cb_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "g6_tilize_with_zero_padding_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_rows_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_tiles_out = get_compile_time_arg_val(1);
    constexpr uint32_t piece_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t wait_input = get_compile_time_arg_val(3);
    constexpr uint32_t dest_half_tiles = DST_ACCUM_MODE ? 4 : 8;
    // Carve-out (incorrect, measured): a 32-bit INTEGER output packed from 16-bit DEST (uint16 ->
    // uint32 / int32 output_dtype) is wrong for DEST slots > 0 (1632 elements differed from stock), so
    // those cells keep one tile per DEST section. (bf16 -> fp32 from 16-bit DEST is bit-exact batched.)
    constexpr uint32_t out_fmt = compute_kernel_lib::dfb_l1_format<cb_tiles_out>();
    constexpr bool out_int32 =
        out_fmt == static_cast<uint32_t>(DataFormat::Int32) || out_fmt == static_cast<uint32_t>(DataFormat::UInt32);
    constexpr uint32_t dest_tiles = (out_int32 && !DST_ACCUM_MODE) ? 1 : dest_half_tiles;
    constexpr uint32_t batch = piece_tiles < dest_tiles ? piece_tiles : dest_tiles;

    const uint32_t num_pieces = get_arg_val<uint32_t>(0);

    {
        MaybeDeviceZoneScope("compute_startup");
        compute_kernel_hw_startup(cb_rows_in, cb_tiles_out);
    }
    // Zone = init + every block, including the input wait (occupancy, not payload).
    MaybeDeviceZoneScope("compute_tilize");

    if constexpr (
        compute_kernel_lib::can_use_fast_tilize<piece_tiles, cb_rows_in, cb_tiles_out>() &&
        !compute_kernel_lib::is_fp32_input_format<cb_rows_in>()) {
        using namespace compute_kernel_lib::tilize_config;
        compute_kernel_lib::tilize<
            piece_tiles,
            cb_rows_in,
            cb_tiles_out,
            InitUninitMode::InitOnly,
            wait_input ? WaitMode::WaitBlock : WaitMode::NoWait,
            ReconfigureRegisterDatatypeMode::NoReconfigure,
            Fp32Mode::Lossless>(num_pieces);
        return;
    }

    tilize_init(cb_rows_in, piece_tiles, cb_tiles_out);
    for (uint32_t b = 0; b < num_pieces; ++b) {
        if constexpr (wait_input) {
            cb_wait_front(cb_rows_in, piece_tiles);
        }
        cb_reserve_back(cb_tiles_out, piece_tiles);
        UNPACK((llk_unpack_tilize_block(cb_rows_in, piece_tiles, 0)));
        for (uint32_t t0 = 0; t0 < piece_tiles; t0 += batch) {
            const uint32_t n = (piece_tiles - t0) < batch ? (piece_tiles - t0) : batch;
            MATH((llk_math_wait_for_dest_available()));
            for (uint32_t i = 0; i < n; ++i) {
                MATH((llk_math_eltwise_unary_datacopy<
                      DataCopyType::A2D,
                      DST_ACCUM_MODE,
                      BroadcastType::NONE,
                      UnpackToDestEn>(i, cb_rows_in)));
            }
            MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
            PACK((llk_packer_wait_for_math_done()));
            for (uint32_t i = 0; i < n; ++i) {
                PACK((llk_pack<DST_ACCUM_MODE, true, PackMode::Default>(i, cb_tiles_out, t0 + i)));
            }
            PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
        }
        cb_push_back(cb_tiles_out, piece_tiles);
        cb_pop_front(cb_rows_in, piece_tiles);
    }
}
