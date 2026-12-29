// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version: named compile-time args and a runtime array arg "rnds" (the per-core random table).
// Referenced only by test_stress_noc_mcast.cpp.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/endpoints.h"
#include "experimental/kernel_args.h"

#ifndef ARCH_QUASAR
#include <c_tensix_core.h>
#endif

namespace {

// Free-running tick counter of this core.
inline uint64_t read_clock() {
#ifdef ARCH_QUASAR
    return get_timestamp();
#else
    return c_tensix_core::read_wall_clock();
#endif
}

}  // namespace

void kernel_main() {
    constexpr bool mcaster = get_arg(args::mcaster);
    constexpr uint32_t tlx = get_arg(args::tlx);
    constexpr uint32_t tly = get_arg(args::tly);
    constexpr uint32_t mcast_end_x = get_arg(args::mcast_end_x);
    constexpr uint32_t mcast_end_y = get_arg(args::mcast_end_y);
    constexpr uint32_t num_dests = get_arg(args::num_dests);
    constexpr uint64_t duration = (uint64_t)get_arg(args::time_secs) * 1000 * 1000 * 1000;
    constexpr uint32_t ucast_size = get_arg(args::ucast_size);
    constexpr uint32_t mcast_size = get_arg(args::mcast_size);
    constexpr uint32_t virtual_grid_offset_x = get_arg(args::virtual_grid_offset_x);
    constexpr uint32_t virtual_grid_offset_y = get_arg(args::virtual_grid_offset_y);
    constexpr uint32_t nrands = get_arg(args::nrands);
    constexpr bool enable_rnd_delay = get_arg(args::enable_rnd_delay);
    constexpr uint32_t ucast_l1_addr = get_arg(args::ucast_l1_addr);
    constexpr uint32_t mcast_l1_addr = get_arg(args::mcast_l1_addr);

    uint64_t done_time = read_clock() + duration;
    // nrands bytes of random data, passed as nrands / 4 runtime arg words.
    const auto rnd_words = get_arg(args::rnds);
    const tt_l1_ptr uint8_t* rnds = reinterpret_cast<const tt_l1_ptr uint8_t*>(rnd_words.begin());
    uint32_t rnd_index = 0;
    auto next_rand = [&]() -> uint32_t {
        uint32_t rnd = rnds[rnd_index];
        rnd_index = (rnd_index + 1) & (nrands - 1);
        return rnd;
    };

    Noc noc;
    UnicastEndpoint local_l1;
    UnicastEndpoint ucast_dst;
    MulticastEndpoint mcast_dst;

    uint64_t stall_time = 0;
    while (read_clock() < done_time) {
        for (uint32_t count = 0; count < 1000; count++) {
            if (enable_rnd_delay) {
                // reading time here biases us to have more ~0 cycle stalls as this
                // includes the write time
                while (read_clock() < stall_time);
                stall_time = read_clock() + next_rand();
            }

            if (mcaster) {
#ifdef ARCH_QUASAR
                // Quasar needs the rectangle corners ordered start <= end on either NoC.
                constexpr bool start_at_top_left = true;
#else
                const bool start_at_top_left = noc.get_noc_id() == 0;
#endif
                noc.async_write_multicast(
                    local_l1,
                    mcast_dst,
                    mcast_size,
                    num_dests,
                    {.addr = mcast_l1_addr},
                    {.noc_x_start = start_at_top_left ? tlx : mcast_end_x,
                     .noc_y_start = start_at_top_left ? tly : mcast_end_y,
                     .noc_x_end = start_at_top_left ? mcast_end_x : tlx,
                     .noc_y_end = start_at_top_left ? mcast_end_y : tly,
                     .addr = ucast_l1_addr},
                    false);
            } else {
                uint32_t dst_x, dst_y;
                uint8_t noc_addr = next_rand();
                dst_x = (noc_addr & 0xf) + virtual_grid_offset_x;
                dst_y = (noc_addr >> 4) + virtual_grid_offset_y;
                noc.async_write(
                    local_l1,
                    ucast_dst,
                    ucast_size,
                    {.addr = ucast_l1_addr},
                    {.noc_x = dst_x, .noc_y = dst_y, .addr = ucast_l1_addr});
            }
        }
    }

    noc.async_write_barrier();
}
