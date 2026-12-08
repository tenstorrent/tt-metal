// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_tilize_with_zero_padding compute — block op `tilize_block_op`.
// One helper call over every piece this core owns: init/uninit once per kernel, one
// tilize_block per (1 tile row x piece_tiles) piece (piece_tiles = block_width_tiles / sub_blocks,
// Refinement 1 pipeline grain). Same dtype in/out: the CBs are an unsigned view of the element width
// (UInt16, or UInt32 with fp32 DEST + UnpackToDestFp32) so the standard (A2D datacopy) tilize moves
// the bits unchanged; fast_tilize is never selected for them. A dtype change (output_dtype): the CBs
// carry the real formats and the packer converts; Fp32Mode::Lossless keeps a Float32 input off the
// tf32-truncating fast path. compute_kernel_hw_startup already configures unpack/pack for these two
// CBs and nothing runs after the tilize, so the helper skips the format reconfig and the final uninit
// (NoReconfigure + InitOnly: ~160 ns off a 2-tile shard, Refinement 3).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "g6_tilize_with_zero_padding_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_rows_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_tiles_out = get_compile_time_arg_val(1);
    constexpr uint32_t piece_tiles = get_compile_time_arg_val(2);

    const uint32_t num_pieces = get_arg_val<uint32_t>(0);

    {
        MaybeDeviceZoneScope("compute_startup");
        compute_kernel_hw_startup(cb_rows_in, cb_tiles_out);
    }
    using namespace compute_kernel_lib::tilize_config;
    // Zone = init + every block, including the helper's internal cb_wait_front (occupancy, not payload).
    MaybeDeviceZoneScope("compute_tilize");
    compute_kernel_lib::tilize<
        piece_tiles,
        cb_rows_in,
        cb_tiles_out,
        InitUninitMode::InitOnly,
#if defined(RSF_NO_WAIT)
        // rshard_fewer_kernels: no producer kernel; the input shard is resident (zero-copy CB).
        WaitMode::NoWait,
#else
        WaitMode::WaitBlock,
#endif
        ReconfigureRegisterDatatypeMode::NoReconfigure,
        Fp32Mode::Lossless>(num_pieces);
}
