// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "ttnn/operations/experimental/deepseek/value_proj_decode/device/kernels/dataflow/common.hpp"

// Sender core, RISCV_0: opens its link and builds the packet headers while the weight cores multiply, then multicasts
// each group (one packet) to its reducer core on every other chip.
void kernel_main() {
    constexpr uint32_t cb_o_stage = get_named_compile_time_arg_val("cb_o_stage");
    constexpr uint32_t cb_headers = get_named_compile_time_arg_val("cb_headers");
    constexpr uint32_t link_cores = get_named_compile_time_arg_val("link_cores");
    constexpr uint32_t reducers = get_named_compile_time_arg_val("reducers_per_link");
    constexpr uint32_t group_bytes = get_named_compile_time_arg_val("group_bytes");
    constexpr uint32_t ring_size = get_named_compile_time_arg_val("ring_size");
    constexpr uint32_t ring_index = get_named_compile_time_arg_val("ring_index");
    constexpr uint32_t header_bytes = get_named_compile_time_arg_val("header_bytes");
    constexpr uint32_t header_slots = get_named_compile_time_arg_val("header_slots");
    constexpr auto forward_route = ccl_routing_utils::get_line_multicast_route_info_from_args<0>();
    constexpr auto backward_route =
        ccl_routing_utils::get_line_multicast_route_info_from_args<ccl_routing_utils::num_line_multicast_args>();

    const uint32_t scratch = get_arg_val<uint32_t>(0);
    const uint32_t even = get_arg_val<uint32_t>(1);
    const uint32_t odd = get_arg_val<uint32_t>(2);
    const uint32_t iter_addr = get_arg_val<uint32_t>(3);
    size_t arg = 4 + 2 * reducers;
    auto fabric =
        FabricConnectionManager::build_from_args<FabricConnectionManager::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    const auto step = value_proj_decode::next_step(iter_addr);
    const uint32_t slot = scratch + (step.half * ring_size + ring_index) * group_bytes;
    const uint32_t sem = step.half ? odd : even;

    const uint32_t headers = get_write_ptr(cb_headers);
    const auto header = [&](uint32_t direction, uint32_t s) {
        return reinterpret_cast<volatile PACKET_HEADER_TYPE*>(headers + (direction * header_slots + s) * header_bytes);
    };
    for (uint32_t s = 0; s < header_slots && s < reducers; ++s) {
        if (fabric.has_forward_connection()) {
            ccl_routing_utils::fabric_set_line_multicast_route(header(0, s), forward_route);
        }
        if (fabric.has_backward_connection()) {
            ccl_routing_utils::fabric_set_line_multicast_route(header(1, s), backward_route);
        }
    }
    if (fabric.is_logically_connected()) {
        fabric.open_finish();
    }

    noc_semaphore_wait_min(
        value_proj_decode::sem_ptr(get_semaphore(get_named_compile_time_arg_val("link_sem"))), link_cores);
    const uint32_t src = get_read_ptr(cb_o_stage);
    for (uint32_t r = 0; r < reducers; ++r) {
        const uint32_t s = r % header_slots;
        if (r >= header_slots && s == 0) {
            noc_async_writes_flushed();
        }
        const uint32_t x = get_arg_val<uint32_t>(4 + 2 * r);
        const uint32_t y = get_arg_val<uint32_t>(5 + 2 * r);
        const tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader command{
            safe_get_noc_addr(x, y, slot), safe_get_noc_addr(x, y, sem), 1, false};
        const auto send = [&](auto& connection, volatile PACKET_HEADER_TYPE* h) {
            h->to_noc_fused_unicast_write_atomic_inc(command, group_bytes);
            perform_payload_send<false, true>(connection, src + r * group_bytes, group_bytes, h);
        };
        if (fabric.has_forward_connection()) {
            send(fabric.get_forward_connection(), header(0, s));
        }
        if (fabric.has_backward_connection()) {
            send(fabric.get_backward_connection(), header(1, s));
        }
    }
    noc_async_writes_flushed();
    if (fabric.is_logically_connected()) {
        fabric.close();
    }
    noc_async_write_barrier();
}
