// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

constexpr uint32_t num_output_tiles_to_process = get_arg(args::num_output_tiles_to_process);
constexpr uint32_t reduction_dim_size = get_arg(args::reduction_dim_size);
constexpr uint32_t input_granularity = get_arg(args::input_granularity);
constexpr uint32_t compute_input_cb_id_0 = dfb::in;
constexpr uint32_t compute_input_cb_id_1 = dfb::zero;
constexpr uint32_t compute_output_cb_id = dfb::out;

void kernel_main() {
    // hardcoded constants
    constexpr uint32_t dst0 = 0;
    constexpr uint32_t one_tile = 1;
    constexpr uint32_t first_tile = 0;

    DataflowBuffer cb_compute_input_0(dfb::in);
    DataflowBuffer cb_compute_input_1(dfb::zero);
    DataflowBuffer cb_compute_output(dfb::out);

    compute_kernel_hw_startup(compute_input_cb_id_0, compute_input_cb_id_1, compute_output_cb_id);

    // For each assigned output tile, process the input tiles in a doubly nested loop.
    // The inner loop processes the number of tiles specified by input_granularity.
    // The outer loop executes reduction_dim_size / input_granularity times.
    cb_compute_input_1.wait_front(one_tile);
    for (uint32_t i = 0; i < num_output_tiles_to_process; i++) {
        add_init(compute_input_cb_id_0, compute_input_cb_id_1, true);
        reconfig_data_format(compute_input_cb_id_0, compute_input_cb_id_1);
        tile_regs_acquire();

        constexpr uint32_t num_input_tiles_iter = reduction_dim_size / input_granularity;
        for (uint32_t j = 0; j < num_input_tiles_iter; ++j) {
            cb_compute_input_0.wait_front(input_granularity);
            for (uint32_t k = 0; k < input_granularity; ++k) {
                add_tiles(compute_input_cb_id_0, compute_input_cb_id_1, k, first_tile, dst0);
            }
            cb_compute_input_0.pop_front(input_granularity);
        }

        tile_regs_commit();
        cb_compute_output.reserve_back(one_tile);
        pack_reconfig_data_format(compute_output_cb_id);
        tile_regs_wait();
        pack_tile(dst0, compute_output_cb_id);
        tile_regs_release();
        cb_compute_output.push_back(one_tile);
    }
    cb_compute_input_1.pop_front(one_tile);
}
