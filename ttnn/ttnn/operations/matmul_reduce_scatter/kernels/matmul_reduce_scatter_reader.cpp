// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — reader kernel (RISCV_1) of a matmul core: the A feed. For each ring step t this core's A
//   rows of the step's owner block, mb x Kt tiles, go into cb_act: the line's sender reads them from DRAM
//   (TensorAccessor) and multicasts them along its column-part line (ttnn.Mcast channel "a"); the other cores of the
//   line receive them. The sender reads step 1's rows only once its own core's writer has landed W round a1_round
//   (flag a1_sem): DRAM to W first, so the strips (step 0's second piece waits for the whole strip) land sooner; step 1
//   needs the whole strip anyway. (The port cores have no reader: the matmul writers write their packed pieces into
//   the port's stage themselves, matmul_reduce_scatter_writer.cpp.)

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "mrs_zones.hpp"

#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t mb = get_compile_time_arg_val(1);
    constexpr uint32_t Kt = get_compile_time_arg_val(2);
    constexpr uint32_t G = get_compile_time_arg_val(3);
    constexpr uint32_t a_tile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t a1_sem = get_compile_time_arg_val(5);  // program-local: set by the writer (W round a1_round in)
    constexpr auto a_args = TensorAccessorArgs<6>();
    constexpr auto mc_a =
        McastArgs<get_named_compile_time_arg_val("a_ct_offset"), get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr uint32_t block_tiles = mb * Kt;

    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    // args 1 .. G: first A tile row of this core's rows in step t's owner block
    const auto a = TensorAccessor(a_args, a_addr, a_tile_bytes);

    Noc noc;
    for (uint32_t t = 0; t < G; ++t) {
        {
            MaybeDeviceZoneScope("A-SPACE-WAIT");
            cb_reserve_back(cb_act, block_tiles);
        }
        const uint32_t dst = get_write_ptr(cb_act);
        MaybeDeviceZoneScope("A-FEED");  // sender: DRAM read + multicast; receiver: multicast wait
        if (mc_a.can_send()) {
            if (t == 1) {
                MaybeDeviceZoneScope("A1-W-WAIT");
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(a1_sem)), 1);
            }
            {
                const uint32_t row0 = get_arg_val<uint32_t>(1 + t);
#ifndef MRS_ABLATE_DRAM
                for (uint32_t r = 0; r < mb; ++r) {
                    for (uint32_t k = 0; k < Kt; ++k) {
                        noc_async_read(
                            a.get_noc_addr((row0 + r) * Kt + k), dst + (r * Kt + k) * a_tile_bytes, a_tile_bytes);
                    }
                }
#else
                (void)row0;
#endif
                noc_async_read_barrier();
            }
            if (auto pipe = mc_a.optional_sender(noc)) {
                pipe->send(dst, dst, block_tiles * a_tile_bytes);
            }
        } else if (auto pipe = mc_a.optional_receiver(noc)) {
            pipe->receive();
        }
        cb_push_back(cb_act, block_tiles);
    }
}
