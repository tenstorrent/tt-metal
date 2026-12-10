// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Multicore Welford reduce for width dimension (Blackhole)
// Each compute core processes a subset of width tiles and outputs
// partial statistics: mean (tile 0), variance (tile 1)

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/welford.h"
#include "api/compute/transpose.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

#include "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/reduce_compute_common.hpp"

// Runtime arguments for parallel W-reduce:
// arg0: core_id
// arg1: num_cores_in_group
// arg2: NC_per_core
// arg3: my_Wt
// arg4: total_Wt
// arg5: W
// arg6: tile_width
// arg7: tile_height
// arg8: is_std
// Common arg0: fp32_dest_acc_en
// arg9: two_pass_mean_reciprocal
// arg10: two_pass_variance_reciprocal

void kernel_main() {
    const std::uint32_t core_id = get_arg(args::core_id);
    const std::uint32_t num_cores_in_group = get_arg(args::num_cores_in_group);
    const std::uint32_t NC_per_core = get_arg(args::NC_per_core);
    const std::uint32_t my_Wt = get_arg(args::my_Wt);
    const std::uint32_t total_Wt = get_arg(args::total_Wt);
    const std::uint32_t W = get_arg(args::W);
    const std::uint32_t tile_width_val = get_arg(args::tile_width);
    const std::uint32_t tile_height_val = get_arg(args::tile_height);
    const bool is_std = get_arg(args::is_std) != 0;
    const bool fp32_dest_acc_en = get_common_arg_ptr(0)[0] != 0;
    const uint32_t two_pass_mean_reciprocal = get_arg(args::two_pass_mean_reciprocal);
    const uint32_t two_pass_variance_reciprocal = get_arg(args::two_pass_variance_reciprocal);

    constexpr std::uint32_t onetile = 1;
    constexpr std::uint32_t num_front_retained_limit = 2;
    constexpr std::uint32_t tile_rows = tile_width_val;

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);

    constexpr std::uint32_t input_dst = 0;
    constexpr std::uint32_t mean_dst = 1;
    constexpr std::uint32_t var_dst = 2;
    constexpr std::uint32_t retained_input_dst = 3;

    compute_kernel_hw_startup(dfb::in, dfb::out);
    pack_reconfig_data_format(dfb::out);

    for (std::uint32_t ncht = 0; ncht < NC_per_core; ++ncht) {
        reconfig_data_format_srca(dfb::in);
        transpose_init(dfb::in);
        tile_regs_acquire();
        two_pass_stats_init_shifted();

        // Process ONLY my_Wt tiles (not all Wt tiles)
        for (std::uint32_t wt = 0; wt < my_Wt; ++wt) {
            dfb_in.wait_front(onetile);
            
            const std::uint32_t stats_input_dst =
                (wt < num_front_retained_limit) ? ((wt == 0) ? retained_input_dst : mean_dst) : input_dst;
            
            transpose_tile(dfb::in, 0, stats_input_dst);
            dfb_in.pop_front(onetile);

            if (wt == 0) {
                two_pass_stats_update_shifted_rows<TwoPassAccumulation::ShiftedSum, TwoPassAnchor::Initialise>(
                    stats_input_dst, 0, tile_rows);
            } else {
                two_pass_stats_update_shifted_rows<TwoPassAccumulation::ShiftedSum>(
                    stats_input_dst, 0, tile_rows);
            }
        }
        two_pass_stats_finish_shifted_mean(two_pass_mean_reciprocal);

        // Second pass for variance update
        constexpr std::uint32_t num_front_retained = (my_Wt < num_front_retained_limit) ? my_Wt : num_front_retained_limit;
        for (std::uint32_t wt = 0; wt < num_front_retained; ++wt) {
            const std::uint32_t stats_input_dst = (wt == 0) ? retained_input_dst : wt;
            two_pass_stats_update_rows(stats_input_dst, 0, tile_rows);
        }
        if (my_Wt > num_front_retained) {
            for (std::uint32_t wt = num_front_retained; wt < my_Wt - 1; ++wt) {
                dfb_in.wait_front(onetile);
                transpose_tile(dfb::in, 0, retained_input_dst);
                dfb_in.pop_front(onetile);
                two_pass_stats_update_rows(retained_input_dst, 0, tile_rows);
            }
            two_pass_stats_update_rows(input_dst, 0, tile_rows);
        }

        // Finalize to row
        two_pass_stats_finalize_to_row<true, false /* store_mean */>(mean_dst, two_pass_variance_reciprocal);

        // Orient variance in DEST
        transpose_dest_init<DST_ACCUM_MODE>();
        transpose_dest<DST_ACCUM_MODE>(var_dst);

        // Output: mean (tile 0), variance (tile 1)
        dfb_out.reserve_back(2);
        tile_regs_commit();

        // Pack mean from DEST
        transpose_dest_init<DST_ACCUM_MODE>();
        transpose_dest<DST_ACCUM_MODE>(mean_dst);
        tile_regs_wait();
        pack_tile(mean_dst, dfb::out);
        tile_regs_release();
        dfb_out.push_back(1);

        // Pack variance from DEST
        dfb_out.reserve_back(2);
        transpose_dest_init<DST_ACCUM_MODE>();
        transpose_dest<DST_ACCUM_MODE>(var_dst);
        tile_regs_wait();
        pack_tile(var_dst, dfb::out);
        tile_regs_release();
        dfb_out.push_back(1);
    }
}
