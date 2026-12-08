// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Park / restore of frames, the reading side (data movement, NOC0, on every lane core): this lane's packets of its
// DRAM bank into the circular buffer kv_park_writer.cpp drains. PULL = 1 reads the host frames through the PCIe
// core, PULL = 0 reads the cache tensors. kv_park.hpp states the job, the plan and the arguments.
//
// Waits: reads (always answered) and room in the buffer, which the writer of the SAME core frees on its own.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"

#include "kv_host.hpp"
#include "kv_park.hpp"

namespace {
constexpr uint32_t NKINDS = get_named_compile_time_arg_val("kinds");
constexpr uint32_t DEPTH = get_named_compile_time_arg_val("depth");
constexpr uint32_t CAPACITY = get_named_compile_time_arg_val("capacity");  // pages of the data buffer
constexpr uint32_t PAGE = get_named_compile_time_arg_val("page_bytes");    // the largest packet
constexpr uint32_t PULL = get_named_compile_time_arg_val("pull");
constexpr uint32_t MODE = get_named_compile_time_arg_val("mode");
constexpr uint32_t FRAME_BYTES = get_named_compile_time_arg_val("frame_bytes");
constexpr uint32_t BANK_BYTES = get_named_compile_time_arg_val("bank_bytes");
constexpr uint32_t cb_plan = get_named_compile_time_arg_val("cb_plan_reader");
constexpr uint32_t cb_data = get_named_compile_time_arg_val("cb_data");
constexpr kv_park::Kind KINDS[kv_park::MAX_KINDS] = {
    {get_named_compile_time_arg_val("k0_shard_bytes"),
     get_named_compile_time_arg_val("k0_packets"),
     get_named_compile_time_arg_val("k0_slots"),
     get_named_compile_time_arg_val("k0_dev_frame"),
     get_named_compile_time_arg_val("k0_dev_slot"),
     get_named_compile_time_arg_val("k0_host_offset")},
    {get_named_compile_time_arg_val("k1_shard_bytes"),
     get_named_compile_time_arg_val("k1_packets"),
     get_named_compile_time_arg_val("k1_slots"),
     get_named_compile_time_arg_val("k1_dev_frame"),
     get_named_compile_time_arg_val("k1_dev_slot"),
     get_named_compile_time_arg_val("k1_host_offset")}};
static_assert(NKINDS >= 1 && NKINDS <= kv_park::MAX_KINDS && DEPTH >= 1 && CAPACITY > DEPTH && PAGE % 64 == 0);
constexpr bool ACTIVE = PULL ? (MODE & kv_park::MODE_NO_HOST) == 0 : (MODE & kv_park::MODE_NO_DRAM) == 0;
}  // namespace

void kernel_main() {
    constexpr auto plan_args = TensorAccessorArgs<0>();
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t lane = get_arg_val<uint32_t>(1);
    const uint32_t lanes = get_arg_val<uint32_t>(2);
    const uint32_t plan_addr = get_common_arg_val<uint32_t>(kv_park::ARG_PLAN);
    [[maybe_unused]] const uint32_t tensor[kv_park::MAX_KINDS] = {
        get_common_arg_val<uint32_t>(kv_park::ARG_TENSOR), get_common_arg_val<uint32_t>(kv_park::ARG_TENSOR + 1)};
    [[maybe_unused]] const uint32_t pcie_xy_enc = get_common_arg_val<uint32_t>(kv_park::ARG_PCIE);
    [[maybe_unused]] const uint32_t* regions =
        reinterpret_cast<const uint32_t*>(get_common_arg_addr(kv_park::ARG_REGION));

    cb_reserve_back(cb_plan, 1);
    volatile tt_l1_ptr uint32_t* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_plan));
    const auto plan_tensor = TensorAccessor(plan_args, plan_addr);
    noc_async_read(plan_tensor.get_noc_addr(0), reinterpret_cast<uint32_t>(plan), kv_park::PLAN_BYTES);
    noc_async_read_barrier();
    const uint32_t count = plan[0] < kv_park::MAX_FRAMES ? plan[0] : kv_park::MAX_FRAMES;
    volatile tt_l1_ptr uint32_t* entries = plan + kv_park::PLAN_HEADER;

    const uint32_t l1_base = get_write_ptr(cb_data);  // nothing was pushed yet: the buffer's start
    const uint32_t l1_end = l1_base + CAPACITY * PAGE;
    uint32_t l1 = l1_base;
    uint32_t issued = 0, landed = 0;
    auto land = [&]() {
        if constexpr (ACTIVE) {
            noc_async_read_barrier();
        }
        cb_push_back(cb_data, issued - landed);
        landed = issued;
    };
    kv_park::for_each_packet(
        KINDS,
        NKINDS,
        entries,
        count,
        lane,
        lanes,
        [&](uint32_t k, uint32_t d, uint32_t host, uint32_t h, uint32_t bytes) {
            if (issued - landed == DEPTH) {
                land();
            }
            cb_reserve_back(cb_data, issued - landed + 1);
            if constexpr (ACTIVE) {
                if constexpr (PULL) {
                    kv_host::read_host(
                        pcie_xy_enc, kv_park::host_address(regions, host, bank, h, FRAME_BYTES, BANK_BYTES), l1, bytes);
                } else {
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, tensor[k] + d), l1, bytes);
                }
            }
            l1 += PAGE;
            if (l1 == l1_end) {
                l1 = l1_base;
            }
            ++issued;
        });
    if (landed < issued) {
        land();
    }
    if constexpr (ACTIVE && PULL) {
        // the PCIe reads leave the routing on the read command buffer; nothing resets it before the next kernel
        noc_async_read_clear_pcie_state(NOC_INDEX, read_cmd_buf);
    }
}
