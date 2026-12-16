// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

// reconfig_format_and_geometry.cpp over the 2.0 host API (DataflowBuffer bindings, named compile-time args).
// `startup` is never pushed: it only configures one unpacker before the conditional reconfig switches it to a
// DFB that differs in both data format and tile geometry. The payload passes through to `out` unchanged:
//   reconfig_srcb == 0: reconfig_data_format_srca(startup, in0), then copy in0 -> DEST -> out. in1 is bound but
//                       unused.
//   reconfig_srcb == 1: SrcA is set up for in0 and SrcB for startup, reconfig_data_format_srcb(startup, in1), then
//                       in0 + in1 -> out, where the host fills in0 with zeros and in1 with the payload, so the
//                       reconfigured operand is the one carrying data.
void kernel_main() {
    constexpr std::uint32_t onetile = 1;
    constexpr std::uint32_t num_tiles = get_arg(args::num_tiles);
    constexpr bool reconfig_srcb = get_arg(args::reconfig_srcb) != 0;

    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_startup(dfb::startup);
    DataflowBuffer dfb_out(dfb::out);
    const std::uint32_t in0_id = dfb_in0.get_id();
    const std::uint32_t in1_id = dfb_in1.get_id();
    const std::uint32_t startup_id = dfb_startup.get_id();
    const std::uint32_t out_id = dfb_out.get_id();

    if constexpr (reconfig_srcb) {
        compute_kernel_hw_startup(in0_id, startup_id, out_id);
        reconfig_data_format_srcb(startup_id, in1_id);
        add_init(in0_id, in1_id);
    } else {
        compute_kernel_hw_startup(startup_id, out_id);
        reconfig_data_format_srca(startup_id, in0_id);
        copy_init(in0_id);
    }

    for (std::uint32_t t = 0; t < num_tiles; ++t) {
        dfb_out.reserve_back(onetile);
        tile_regs_acquire();
        dfb_in0.wait_front(onetile);
        if constexpr (reconfig_srcb) {
            dfb_in1.wait_front(onetile);
            add_tiles(in0_id, in1_id, /*itile0=*/0, /*itile1=*/0, /*idst=*/0);
        } else {
            copy_tile(in0_id, /*in_tile_index=*/0, /*dst_tile_index=*/0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(/*ifrom_dst=*/0, out_id);
        dfb_in0.pop_front(onetile);
        if constexpr (reconfig_srcb) {
            dfb_in1.pop_front(onetile);
        }
        tile_regs_release();
        dfb_out.push_back(onetile);
    }
}
