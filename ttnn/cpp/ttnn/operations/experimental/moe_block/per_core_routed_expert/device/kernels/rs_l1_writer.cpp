// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of moe_routed_combine_reduce_scatter's L1-streamed ring reduce-scatter (see rs_l1_schedule.hpp and
// rs_l1_reader.cpp). A partial of steps 0 .. L - 1 goes into the next slot of the receiving worker's L1 ring buffer
// (rx[direction]) on the next device in this worker's direction, once that receiver has granted the slot; the last
// packet of a chunk carries the arrival increment. The last step's sums go to the local output tensor.

#include "ttnn/operations/ccl/shared_with_host/ccl_runtime_args.hpp"
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"
#include "rs_l1_schedule.hpp"
#include <cstdint>

using namespace tt::tt_fabric::linear::experimental;
using Args = ttnn::ccl::ReduceScatterCommonArgs;

constexpr uint32_t ring_size = get_named_compile_time_arg_val("ring_size");
constexpr uint32_t cb_compute_output_id = get_named_compile_time_arg_val("cb_compute_output_id");
constexpr uint32_t cb_reader_output_id = get_named_compile_time_arg_val("cb_reader_output_id");
constexpr uint32_t tile_granularity = get_named_compile_time_arg_val("tile_granularity");
constexpr uint32_t page_size = get_named_compile_time_arg_val("page_size");
constexpr uint32_t tiles_per_packet = get_named_compile_time_arg_val("num_tiles_to_write_per_packet");
constexpr uint32_t output_batch_num_pages = get_named_compile_time_arg_val("output_batch_num_pages");
constexpr uint32_t output_channel_num_pages = get_named_compile_time_arg_val("output_channel_num_pages");
constexpr uint32_t slice_C = get_named_compile_time_arg_val("slice_C");
constexpr uint32_t rx_cb_id = get_named_compile_time_arg_val("rx_cb_id");
constexpr uint32_t rx_slots = get_named_compile_time_arg_val("rx_slots");
constexpr uint32_t skew = get_named_compile_time_arg_val("rs_skew");
constexpr uint32_t chunk_bytes = tile_granularity * page_size;
constexpr uint32_t L = ring_size / 2;

// Route args first (as the ring writer's), then the tensor accessors.
constexpr ccl_routing_utils::line_unicast_route_info_t forward_route =
    ccl_routing_utils::get_line_unicast_route_info_from_args<0>();
constexpr ccl_routing_utils::line_unicast_route_info_t backward_route =
    ccl_routing_utils::get_line_unicast_route_info_from_args<
        ccl_routing_utils::num_line_unicast_args + ccl_routing_utils::num_line_multicast_args>();

void kernel_main() {
    uint32_t arg_idx = 0;
    const uint32_t output_address = get_common_arg_val<uint32_t>(Args::output);
    const uint32_t this_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t this_y = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t opposite_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t opposite_y = get_arg_val<uint32_t>(arg_idx++);
    arg_idx++;  // use_barrier_sem (the receivers' first grants are the start barrier)
    const uint32_t direction = get_arg_val<uint32_t>(arg_idx++);
    arg_idx++;  // chunks_per_sync
    arg_idx++;  // start_pages_read_in_row
    arg_idx++;  // start_row_offset
    const uint32_t start_tiles_read = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t start_tiles_to_read = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t unit_start = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t unit_end = get_arg_val<uint32_t>(arg_idx++);
    size_t mux_arg_idx = arg_idx;
    auto mux = tt::tt_fabric::FabricMuxV2Sender</*EAGER_STAGING=*/true>::build_from_args(mux_arg_idx);

    constexpr uint32_t ct_idx =
        2 * (ccl_routing_utils::num_line_unicast_args + ccl_routing_utils::num_line_multicast_args);
    constexpr auto interm_args = TensorAccessorArgs<ct_idx>();
    constexpr auto output_args = TensorAccessorArgs<interm_args.next_compile_time_args_offset()>();
    const auto output = TensorAccessor(output_args, output_address);

    const auto& route = direction ? forward_route : backward_route;
    // Slots granted by the backward [0] / forward [1] receiver on the next device.
    const uint32_t credit_sem[2] = {
        get_common_arg_val<uint32_t>(Args::barrier), get_common_arg_val<uint32_t>(Args::ack)};
    const uint32_t arrived_sem = get_common_arg_val<uint32_t>(direction ? Args::semaphore_1 : Args::semaphore_0);
    const uint32_t rx_base = get_write_ptr(rx_cb_id) + direction * rx_slots * chunk_bytes;
    // Receiving worker of direction t on the next device: this core's twin for t == direction, else the opposite's.
    const uint32_t target_x[2] = {direction == 0 ? this_x : opposite_x, direction == 1 ? this_x : opposite_x};
    const uint32_t target_y[2] = {direction == 0 ? this_y : opposite_y, direction == 1 ? this_y : opposite_y};

    auto* data_hdr = PacketHeaderPool::allocate_header();
    auto* fused_hdr = PacketHeaderPool::allocate_header();
    ccl_routing_utils::fabric_set_line_unicast_route(data_hdr, route);
    ccl_routing_utils::fabric_set_line_unicast_route(fused_hdr, route);
    fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::PayloadSize>(
        data_hdr, static_cast<uint8_t>(route.distance_in_hops), nullptr, page_size);
    fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<
        UnicastFusedAtomicIncUpdateMask::PayloadSize | UnicastFusedAtomicIncUpdateMask::Val |
        UnicastFusedAtomicIncUpdateMask::Flush>(
        fused_hdr,
        static_cast<uint8_t>(route.distance_in_hops),
        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{0, 0, static_cast<uint32_t>(1)},
        page_size);
    mux.open();
    bool connected = false;

    uint32_t sent[2] = {0, 0};
    moe_rs_l1::for_each_chunk<ring_size, tile_granularity, skew>(
        direction, unit_start, unit_end, start_tiles_read, start_tiles_to_read, [&](const moe_rs_l1::Chunk& c) {
            if (!c.process) {
                return;
            }
            const uint32_t cb_out = c.reduce ? cb_compute_output_id : cb_reader_output_id;
            if (c.step == L) {
                cb_wait_front(cb_out, tile_granularity);
                const uint32_t b = c.unit / slice_C;
                const uint32_t ch = c.unit % slice_C;
                const uint32_t tile0 = b * output_batch_num_pages + ch * output_channel_num_pages + c.tiles_read;
                uint32_t l1 = get_read_ptr(cb_out);
                for (uint32_t j = 0; j < c.tiles; ++j) {
                    noc_async_write_page(tile0 + j, output, l1);
                    l1 += page_size;
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, tile_granularity);
                return;
            }
            const uint32_t t = moe_rs_l1::target_worker<ring_size>(c, direction);
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(credit_sem[t]), sent[t] + 1);
            const uint32_t slot = rx_base + (sent[t] % rx_slots) * chunk_bytes;
            const uint64_t sem_addr = safe_get_noc_addr(target_x[t], target_y[t], arrived_sem, 0);
            cb_wait_front(cb_out, tile_granularity);
            uint32_t l1 = get_read_ptr(cb_out);
            for (uint32_t j = 0; j < c.tiles; j += tiles_per_packet) {
                const uint32_t n = c.tiles - j < tiles_per_packet ? c.tiles - j : tiles_per_packet;
                const uint16_t bytes = static_cast<uint16_t>(n * page_size);
                const uint64_t dst = safe_get_noc_addr(target_x[t], target_y[t], slot + j * page_size, 0);
                if (j + n >= c.tiles) {
                    fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state<
                        UnicastFusedAtomicIncUpdateMask::PayloadSize | UnicastFusedAtomicIncUpdateMask::WriteDstAddr |
                        UnicastFusedAtomicIncUpdateMask::SemaphoreAddr>(
                        &mux,
                        fused_hdr,
                        l1,
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, sem_addr, static_cast<uint32_t>(1)},
                        bytes);
                } else {
                    fabric_unicast_noc_unicast_write_with_state<
                        UnicastWriteUpdateMask::DstAddr | UnicastWriteUpdateMask::PayloadSize>(
                        &mux, data_hdr, l1, tt::tt_fabric::NocUnicastCommandHeader{dst}, bytes);
                }
                if (!connected) {
                    mux.flush<true>();
                    connected = true;
                }
                noc_async_writes_flushed();
                l1 += bytes;
            }
            cb_pop_front(cb_out, tile_granularity);
            ++sent[t];
        });

    // Every grant of this call has arrived (each sender waited for one per partial it sent): take them back off.
    for (uint32_t t = 0; t < 2; ++t) {
        if (sent[t] != 0) {
            noc_semaphore_inc(get_noc_addr(credit_sem[t]), static_cast<uint32_t>(0u - sent[t]));
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    mux.close();
    noc_async_write_barrier();
}
