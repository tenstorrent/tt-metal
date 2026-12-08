// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// lean_compute_startup variant lean_a (strides_once=false): see compute_lean_common.hpp.
#include <cstdint>

#include "compute_lean_common.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "g6_tilize_with_zero_padding_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_rows_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_tiles_out = get_compile_time_arg_val(1);
    constexpr uint32_t piece_tiles = get_compile_time_arg_val(2);

    const uint32_t num_pieces = get_arg_val<uint32_t>(0);

    using namespace compute_kernel_lib::tilize_config;
    // The helper picks fast_tilize for some output_dtype conversions (Float16_b in, non-fp32 out);
    // the lean start-up only covers the standard tilize datapath, so mirror the helper's choice.
    constexpr bool helper_uses_fast =
        compute_kernel_lib::can_use_fast_tilize<piece_tiles, cb_rows_in, cb_tiles_out>() &&
        !compute_kernel_lib::is_fp32_input_format<cb_rows_in>();
    if constexpr (helper_uses_fast) {
        {
            MaybeDeviceZoneScope("compute_startup");
            compute_kernel_hw_startup(cb_rows_in, cb_tiles_out);
        }
        MaybeDeviceZoneScope("compute_tilize");
        compute_kernel_lib::tilize<
            piece_tiles,
            cb_rows_in,
            cb_tiles_out,
            InitUninitMode::InitOnly,
            WaitMode::WaitBlock,
            ReconfigureRegisterDatatypeMode::NoReconfigure,
            Fp32Mode::Lossless>(num_pieces);
        return;
    }
    {
        MaybeDeviceZoneScope("compute_startup");
        lean_tilize_startup<cb_rows_in, cb_tiles_out, piece_tiles, false>();
    }
    MaybeDeviceZoneScope("compute_tilize");
    compute_kernel_lib::tilize<
        piece_tiles,
        cb_rows_in,
        cb_tiles_out,
        InitUninitMode::Neither,
        WaitMode::WaitBlock,
        ReconfigureRegisterDatatypeMode::NoReconfigure,
        Fp32Mode::Lossless>(num_pieces);
}
