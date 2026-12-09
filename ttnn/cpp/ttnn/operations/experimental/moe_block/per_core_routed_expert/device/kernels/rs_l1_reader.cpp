// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of moe_routed_combine_reduce_scatter's L1-streamed ring reduce-scatter (see rs_l1_schedule.hpp). Per chunk
// it reads the local slice from the combined tensor and, when the chunk is reduced, copies the received partial(s)
// out of this worker's L1 ring buffers, then hands the freed slots back to their sender (a fabric credit over the
// mux of the direction the partial came from).
//
// Semaphores (caller-owned GlobalSemaphores, used by this op only; each counts up within a call and is brought back
// down by exactly what it received at the end, so an early increment from a neighbour's next call is kept):
//   semaphore_0 + x : partials that arrived in rx[x] (incremented by the sender with the last packet of a chunk)
//   barrier / ack   : slots granted to this worker as a sender, by the backward / forward receiver (writer side)
// The receiver grants its first slots at start, so no sender writes into a buffer before its program runs.

#include "ttnn/operations/ccl/shared_with_host/ccl_runtime_args.hpp"
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_sync_utils.hpp"
#include "cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"
#include "rs_l1_schedule.hpp"
#include <cstdint>

using namespace tt::tt_fabric::linear::experimental;
using Args = ttnn::ccl::ReduceScatterCommonArgs;

constexpr uint32_t my_chip_id = get_named_compile_time_arg_val("my_chip_id");
constexpr uint32_t ring_size = get_named_compile_time_arg_val("ring_size");
constexpr uint32_t cb_input_id = get_named_compile_time_arg_val("cb_input_id");
constexpr uint32_t cb_interm_id = get_named_compile_time_arg_val("cb_interm_id");
constexpr uint32_t cb_interm2_id = get_named_compile_time_arg_val("cb_interm2_id");
constexpr uint32_t cb_reader_output_id = get_named_compile_time_arg_val("cb_reader_output_id");
constexpr uint32_t tile_granularity = get_named_compile_time_arg_val("tile_granularity");
constexpr uint32_t page_size = get_named_compile_time_arg_val("page_size");
constexpr uint32_t input_batch_num_pages = get_named_compile_time_arg_val("input_batch_num_pages");
constexpr uint32_t input_channel_num_pages = get_named_compile_time_arg_val("input_channel_num_pages");
constexpr uint32_t input_tensor_Wt = get_named_compile_time_arg_val("input_tensor_Wt");
constexpr uint32_t slice_C = get_named_compile_time_arg_val("slice_C");
constexpr uint32_t slice_Ht = get_named_compile_time_arg_val("slice_Ht");
constexpr uint32_t slice_Wt = get_named_compile_time_arg_val("slice_Wt");
constexpr uint32_t fuse_op = get_named_compile_time_arg_val("fuse_op");
constexpr uint32_t dim = get_named_compile_time_arg_val("dim");
constexpr uint32_t rx_cb_id = get_named_compile_time_arg_val("rx_cb_id");
constexpr uint32_t rx_slots = get_named_compile_time_arg_val("rx_slots");
constexpr uint32_t skew = get_named_compile_time_arg_val("rs_skew");
constexpr uint32_t chunk_bytes = tile_granularity * page_size;
constexpr uint32_t L = ring_size / 2;

FORCE_INLINE uint32_t slice_base_tile_id(uint32_t slice_idx) {
    if constexpr (dim == 3) {
        return slice_idx * slice_Wt;
    } else if constexpr (dim == 2) {
        return slice_idx * slice_Ht * slice_Wt;
    } else {
        return slice_idx * slice_C * slice_Ht * slice_Wt;
    }
}

void kernel_main() {
    uint32_t arg_idx = 0;
    const uint32_t input_address = get_common_arg_val<uint32_t>(Args::input);
    const uint32_t direction = get_arg_val<uint32_t>(arg_idx++);
    arg_idx++;  // chunks_per_sync (unused: every chunk is its own message)
    const uint32_t start_tiles_read = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t start_tiles_to_read = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t start_pages_read_in_row = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t start_row_offset = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t unit_start = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t unit_end = get_arg_val<uint32_t>(arg_idx++);
    ReduceScatterOpReceiver combine_receiver;
    if constexpr (fuse_op) {
        combine_receiver = ReduceScatterOpReceiver(arg_idx);
    }
    const uint32_t this_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t this_y = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t opposite_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t opposite_y = get_arg_val<uint32_t>(arg_idx++);
    // Credit connections: [0] the backward mux (to device d - 1), [1] the forward mux (to d + 1).
    size_t mux_arg_idx = arg_idx;
    auto mux0 = tt::tt_fabric::FabricMuxV2Sender</*EAGER_STAGING=*/true>::build_from_args(mux_arg_idx);
    auto mux1 = tt::tt_fabric::FabricMuxV2Sender</*EAGER_STAGING=*/true>::build_from_args(mux_arg_idx);

    constexpr auto input_args = TensorAccessorArgs<0>();
    const auto input = TensorAccessor(input_args, input_address);
    constexpr auto interm_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    constexpr auto output_args = TensorAccessorArgs<interm_args.next_compile_time_args_offset()>();
    constexpr auto penult_args = TensorAccessorArgs<output_args.next_compile_time_args_offset()>();
    constexpr uint32_t route_ct = penult_args.next_compile_time_args_offset();
    constexpr ccl_routing_utils::line_unicast_route_info_t forward_route =
        ccl_routing_utils::get_line_unicast_route_info_from_args<route_ct>();
    constexpr ccl_routing_utils::line_unicast_route_info_t backward_route =
        ccl_routing_utils::get_line_unicast_route_info_from_args<route_ct + ccl_routing_utils::num_line_unicast_args>();

    const uint32_t arrived_sem[2] = {
        get_common_arg_val<uint32_t>(Args::semaphore_0), get_common_arg_val<uint32_t>(Args::semaphore_1)};
    // This worker's credit semaphore on its senders: they count a receiver's grants by the receiver's direction.
    const uint32_t credit_sem = get_common_arg_val<uint32_t>(direction ? Args::ack : Args::barrier);
    const uint32_t rx_base = get_write_ptr(rx_cb_id);

    // Partials each stream will deliver in this call (the senders send exactly these).
    uint32_t expected[2] = {0, 0};
    moe_rs_l1::for_each_chunk<ring_size, tile_granularity, skew>(
        direction, unit_start, unit_end, start_tiles_read, start_tiles_to_read, [&](const moe_rs_l1::Chunk& c) {
            if (c.reduce) {
                ++expected[moe_rs_l1::interm_stream<ring_size>(c, direction)];
                if (moe_rs_l1::interm2_stream<ring_size>(c) != moe_rs_l1::NO_STREAM) {
                    ++expected[moe_rs_l1::interm2_stream<ring_size>(c)];
                }
            }
        });

    auto* credit_hdr0 = PacketHeaderPool::allocate_header();
    auto* credit_hdr1 = PacketHeaderPool::allocate_header();
    ccl_routing_utils::fabric_set_line_unicast_route(credit_hdr0, backward_route);
    ccl_routing_utils::fabric_set_line_unicast_route(credit_hdr1, forward_route);
    fabric_unicast_noc_unicast_atomic_inc_set_state<UnicastAtomicIncUpdateMask::Flush>(
        credit_hdr0, static_cast<uint8_t>(backward_route.distance_in_hops), tt::tt_fabric::NocUnicastAtomicIncCommandHeader{0, 1});
    fabric_unicast_noc_unicast_atomic_inc_set_state<UnicastAtomicIncUpdateMask::Flush>(
        credit_hdr1, static_cast<uint8_t>(forward_route.distance_in_hops), tt::tt_fabric::NocUnicastAtomicIncCommandHeader{0, 1});
    mux0.open();
    mux1.open();

    // Grants `n` slots of stream x to its sender (the x-direction worker on the neighbour it came from).
    const uint64_t sender_credit_addr[2] = {
        safe_get_noc_addr(
            direction == 0 ? this_x : opposite_x, direction == 0 ? this_y : opposite_y, credit_sem, 0),
        safe_get_noc_addr(
            direction == 1 ? this_x : opposite_x, direction == 1 ? this_y : opposite_y, credit_sem, 0)};
    auto grant = [&](uint32_t x, uint32_t n) {
        if (x == 1) {  // rx[1] comes from device d - 1: credit goes backward
            fabric_unicast_noc_unicast_atomic_inc_with_state<
                UnicastAtomicIncUpdateMask::DstAddr | UnicastAtomicIncUpdateMask::Val>(
                &mux0, credit_hdr0, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sender_credit_addr[1], n});
            mux0.flush<true>();
        } else {
            fabric_unicast_noc_unicast_atomic_inc_with_state<
                UnicastAtomicIncUpdateMask::DstAddr | UnicastAtomicIncUpdateMask::Val>(
                &mux1, credit_hdr1, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sender_credit_addr[0], n});
            mux1.flush<true>();
        }
        noc_async_writes_flushed();
    };
    for (uint32_t x = 0; x < 2; ++x) {
        if (expected[x] != 0) {
            grant(x, expected[x] < rx_slots ? expected[x] : rx_slots);
        }
    }

    uint32_t consumed[2] = {0, 0};
    // Copies the next partial of stream x into cb (already reserved); returns after issuing the read.
    auto take = [&](uint32_t x, uint32_t cb, uint32_t tiles) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrived_sem[x]), consumed[x] + 1);
        const uint32_t slot = rx_base + (x * rx_slots + consumed[x] % rx_slots) * chunk_bytes;
        noc_async_read(get_noc_addr(slot), get_write_ptr(cb), tiles * page_size);
    };
    // After the copy has landed: hand the slot back unless the sender will never need it again.
    auto release = [&](uint32_t x) {
        if (consumed[x] + rx_slots < expected[x]) {
            grant(x, 1);
        }
        ++consumed[x];
    };

    moe_rs_l1::for_each_chunk<ring_size, tile_granularity, skew>(
        direction, unit_start, unit_end, start_tiles_read, start_tiles_to_read, [&](const moe_rs_l1::Chunk& c) {
            if (!c.process) {
                return;
            }
            const uint32_t b = c.unit / slice_C;
            const uint32_t ch = c.unit % slice_C;
            if constexpr (fuse_op) {
                // The combine signals each batch in L + 1 parts, part i holding the slices step i reads.
                combine_receiver.wait_for_matmul_batch(b * (L + 1) + c.step);
            }
            const uint32_t slice_idx = direction ? (my_chip_id + L + ring_size - c.step) % ring_size
                                                 : (my_chip_id + L + c.step) % ring_size;
            const uint32_t cb_in = c.reduce ? cb_input_id : cb_reader_output_id;
            cb_reserve_back(cb_in, tile_granularity);
            uint32_t l1 = get_write_ptr(cb_in);
            const uint32_t tile_start =
                slice_base_tile_id(slice_idx) + b * input_batch_num_pages + ch * input_channel_num_pages;
            const uint32_t pos = start_pages_read_in_row + (c.tiles_read - start_tiles_read);
            uint32_t col = pos % slice_Wt;
            uint32_t row_offset = start_row_offset + (pos / slice_Wt) * input_tensor_Wt;
            for (uint32_t j = 0; j < c.tiles; ++j) {
                noc_async_read_page(tile_start + row_offset + col, input, l1);
                l1 += page_size;
                if (++col == slice_Wt) {
                    col = 0;
                    row_offset += input_tensor_Wt;
                }
            }
            uint32_t x1 = moe_rs_l1::NO_STREAM, x2 = moe_rs_l1::NO_STREAM;
            if (c.reduce) {
                x1 = moe_rs_l1::interm_stream<ring_size>(c, direction);
                x2 = moe_rs_l1::interm2_stream<ring_size>(c);
                cb_reserve_back(cb_interm_id, tile_granularity);
                take(x1, cb_interm_id, c.tiles);
                if (x2 != moe_rs_l1::NO_STREAM) {
                    cb_reserve_back(cb_interm2_id, tile_granularity);
                    take(x2, cb_interm2_id, c.tiles);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_in, tile_granularity);
            if (c.reduce) {
                cb_push_back(cb_interm_id, tile_granularity);
                release(x1);
                if (x2 != moe_rs_l1::NO_STREAM) {
                    cb_push_back(cb_interm2_id, tile_granularity);
                    release(x2);
                }
            }
        });

    // Every partial of this call has arrived: take the arrivals back off the counters (atomically, so a neighbour's
    // next call is not lost; it cannot send before this worker grants it slots again, but stay uniform).
    for (uint32_t x = 0; x < 2; ++x) {
        if (expected[x] != 0) {
            noc_semaphore_inc(get_noc_addr(arrived_sem[x]), static_cast<uint32_t>(0u - expected[x]));
        }
    }
    noc_async_atomic_barrier();
    mux0.close();
    mux1.close();
    noc_async_write_barrier();
}
