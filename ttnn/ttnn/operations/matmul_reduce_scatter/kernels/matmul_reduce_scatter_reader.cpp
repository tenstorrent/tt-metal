// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — reader kernel (RISCV_1) of a matmul core: the A feed. For each ring step t this core's A rows
//   of the step's owner block, mb x Kt tiles, go into cb_act: the line's sender reads them from DRAM (TensorAccessor)
//   and multicasts them along its column-part line (ttnn.Mcast channel "a"); the other cores of the line receive them.
//   Step 1's DRAM reads wait until this core's whole W strip is resident (the writer counts resident W rounds in the
//   w_done semaphore): W and A step 0 are what step 0 waits for, and with A step 1's reads in the same window the
//   DRAM channels are shared three ways; step 1 itself needs its A only after the first hop has landed.
//   (The port cores run no reader: the matmul cores push their pieces into the port's stage, see the writer.)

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
    constexpr uint32_t w_done_sem = get_compile_time_arg_val(5);  // W rounds resident on this core (the writer's)
    constexpr uint32_t w_rounds = get_compile_time_arg_val(6);
    constexpr auto a_args = TensorAccessorArgs<7>();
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
                MaybeDeviceZoneScope("A-DEFER-WAIT");
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(w_done_sem)), w_rounds);
            }
            {
                const uint32_t row0 = get_arg_val<uint32_t>(1 + t);
#ifndef MRS_ABL_DRAM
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
#ifndef MRS_ABL_MCAST
                pipe->send(dst, dst, block_tiles * a_tile_bytes);
#else
                pipe->send(dst, dst, a_tile_bytes);  // ablation: handshake + one tile
#endif
            }
        } else if (auto pipe = mc_a.optional_receiver(noc)) {
            pipe->receive();
        }
        cb_push_back(cb_act, block_tiles);
    }
}
