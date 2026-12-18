// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "ttnn/kernel/compute/moreh_common.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

namespace ckl = compute_kernel_lib;

void kernel_main() {
    const auto num_input_tiles = get_arg(args::num_input_tiles);
    const auto num_output_tiles = get_arg(args::num_output_tiles);

    DataflowBuffer dfb_in1_obj(dfb::in1);
    DataflowBuffer dfb_scalar_obj(dfb::scalar);
    DataflowBuffer dfb_input_obj(dfb::input);
    DataflowBuffer dfb_intermed0_obj(dfb::intermed0);
    DataflowBuffer dfb_out_obj(dfb::out);
    constexpr uint32_t onetile = 1;

    compute_kernel_hw_startup(dfb::input, dfb::in1, dfb::out);

    dfb_in1_obj.wait_front(onetile);
    dfb_scalar_obj.wait_front(1);  // scalar tile from the reader

    for (uint32_t i = 0; i < num_output_tiles; i++) {
#ifdef FP32_DEST_ACC_EN
        // The running sum stays in the 32-bit DEST: each input tile is copied next to it and added by the SFPU, so
        // nothing is rounded until the sum is packed, as Float32, for the multiply below.
        tile_regs_acquire();
        copy_tile_init_with_dt(dfb_input_obj);
        for (uint32_t j = 0; j < num_input_tiles; ++j) {
            dfb_input_obj.wait_front(onetile);
            copy_tile(dfb::input, 0, j == 0 ? 0 : 1);
            dfb_input_obj.pop_front(onetile);
            if (j > 0) {
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                copy_tile_init_with_dt(dfb_input_obj);
            }
        }
        tile_regs_commit();
        dfb_intermed0_obj.reserve_back(onetile);
        tile_regs_wait();
        pack_tile_with_dt(0, dfb_intermed0_obj);
        tile_regs_release();
        dfb_intermed0_obj.push_back(onetile);
#else
        bool enable_reload = false;
        for (uint32_t j = 0; j < num_input_tiles; ++j) {
            if (enable_reload) {
                ckl::add<ckl::input(dfb::input), ckl::input(dfb::intermed0), ckl::output(dfb::intermed0)>(
                    ckl::IterationShape::tiles(onetile), dfb_input_obj, dfb_intermed0_obj, dfb_intermed0_obj);
            } else {
                ckl::add<
                    ckl::input(dfb::input),
                    ckl::input(dfb::in1, ckl::WaitPolicy::None, ckl::PopPolicy::None),
                    ckl::output(dfb::intermed0)>(
                    ckl::IterationShape::tiles(onetile), dfb_input_obj, dfb_in1_obj, dfb_intermed0_obj);
            }

            enable_reload = true;
        }
#endif

        // output * (1 / number_of_elements)
        ckl::mul<
            ckl::input(dfb::intermed0),
            ckl::input(dfb::scalar, ckl::BroadcastDim::Scalar, ckl::WaitPolicy::None, ckl::PopPolicy::None),
            ckl::output(dfb::out)>(ckl::IterationShape::tiles(onetile), dfb_intermed0_obj, dfb_scalar_obj, dfb_out_obj);
    }
}
