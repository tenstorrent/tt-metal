// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/reduce.h"
#include "api/compute/transpose.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

constexpr uint32_t ONE_TILE = 1;

template <uint32_t cb_in, uint32_t cb_out, typename DFBIn, typename DFBOut>
FORCE_INLINE void transpose(DFBIn& cb_in_obj, DFBOut& cb_out_obj) {
    cb_in_obj.wait_front(ONE_TILE);

    tile_regs_acquire();
    tile_regs_wait();

    transpose_init(cb_in);
    transpose_tile(cb_in, 0, 0);

    cb_out_obj.reserve_back(ONE_TILE);
#ifdef ARCH_QUASAR
    // Quasar bakes the pack output buffer at init: retarget it at cb_out.
    pack_init(cb_out);
#endif
    pack_tile(0, cb_out);

    tile_regs_commit();
    tile_regs_release();

    cb_out_obj.push_back(ONE_TILE);
    cb_in_obj.pop_front(ONE_TILE);
}

void kernel_main() {
    uint32_t num_blocks = get_arg(args::num_blocks);
    uint32_t input_num_blocks_h = get_arg(args::input_num_blocks_h);

    constexpr uint32_t input_cb_id = dfb::input;
    constexpr uint32_t scalar_cb_id = dfb::scalar;
    constexpr uint32_t intermed_cb_id0 = dfb::intermed0;
    constexpr uint32_t intermed_cb_id1 = dfb::intermed1;
    constexpr uint32_t intermed_cb_id2 = dfb::intermed2;
    constexpr uint32_t output_cb_id = dfb::output;

    DataflowBuffer cb_input(dfb::input);
    DataflowBuffer cb_scalar(dfb::scalar);
    DataflowBuffer cb_intermed0(dfb::intermed0);
    DataflowBuffer cb_intermed1(dfb::intermed1);
    DataflowBuffer cb_intermed2(dfb::intermed2);
    DataflowBuffer cb_output(dfb::output);

    compute_kernel_hw_startup(input_cb_id, scalar_cb_id, intermed_cb_id1);

    for (uint32_t block_h_id = 0; block_h_id < input_num_blocks_h; block_h_id++) {
        cb_scalar.wait_front(ONE_TILE);

        for (uint32_t output_idx = 0; output_idx < num_blocks; output_idx++) {
            for (uint32_t slice_idx = 0; slice_idx < TILE_WIDTH; slice_idx++) {
                reconfig_data_format_srca(intermed_cb_id2, input_cb_id);
                pack_reconfig_data_format(output_cb_id, intermed_cb_id0);
                transpose<input_cb_id, intermed_cb_id0>(cb_input, cb_intermed0);  // 32 x B
                reconfig_data_format_srca(input_cb_id, intermed_cb_id0);
                compute_kernel_lib::reduce<
                    PoolType::SUM,
                    ReduceDim::REDUCE_COL,
                    intermed_cb_id0,
                    scalar_cb_id,
                    intermed_cb_id1,
                    compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile,
                    compute_kernel_lib::ReduceDataFormatReconfigMode::NONE>(
                    cb_intermed0,
                    cb_scalar,
                    cb_intermed1,
                    compute_kernel_lib::ReduceInputBlockShape::single());  // 1 x B
            }
            // Get full tile back from writer and transpose it
            pack_reconfig_data_format(intermed_cb_id0, output_cb_id);
            transpose<intermed_cb_id2, output_cb_id>(cb_intermed2, cb_output);
        }
    }
    cb_scalar.pop_front(ONE_TILE);
}
