// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
// NOTE: A Metal 2.0 fork of this kernel lives beside it, as
// writer_send_metal2.cpp. Ops ported to Metal 2.0 bind the fork; this file serves
// the consumers still on the legacy API. Until the last of them migrates and
// this file is retired, changes here likely belong in the fork too.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "cpp/ttnn/operations/data_movement/common/kernels/common.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/ccl_helpers_dataflow.hpp"

using tt::data_movement::common::round_up;
using tt::data_movement::common::tt_memmove;
using namespace dataflow_kernel_lib::ccl;

void kernel_main() {
    constexpr uint32_t sender_cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t packet_cb_id = get_compile_time_arg_val(1);
    constexpr uint32_t alignment = get_compile_time_arg_val(2);
    constexpr auto dst_buffer_args = TensorAccessorArgs<3>();

    // The fabric-connection block (built by ttnn::ccl::dataflow::build_ccl_fabric_rt_args) comes
    // FIRST: consume it with a cursor from 0 (the FabricStreamSender ctor advances the cursor past
    // it), then read the op's own args from the cursor — no hardcoded offset on either side. The
    // block's leading has_forward flag also encodes the send direction, so peek arg 0.
    size_t arg_idx = 0;
    const bool dst_is_forward = get_arg_val<uint32_t>(arg_idx);
    FabricStreamSender<> sender(arg_idx, dst_is_forward, alignment);

    const uint32_t receiver_base_address = get_arg_val<uint32_t>(arg_idx++);
    const auto page_idx_start = get_arg_val<uint32_t>(arg_idx++);
    const auto page_idx_end = get_arg_val<uint32_t>(arg_idx++);
    const uint8_t dst_num_hops = get_arg_val<uint32_t>(arg_idx++);
    const auto page_size_bytes = get_arg_val<uint32_t>(arg_idx++);
    const auto payload_size_bytes = get_arg_val<uint32_t>(arg_idx++);
    const auto max_pages_per_packet = get_arg_val<uint32_t>(arg_idx++);
    const auto page_segments = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t receive_semaphore_addr = get_arg_val<uint32_t>(arg_idx++);

    const uint32_t aligned_page_size_bytes = round_up(page_size_bytes, alignment);

    Noc noc;
    CircularBuffer sender_cb(sender_cb_id);
    CircularBuffer packet_cb(packet_cb_id);

    // Each page of the intermediate buffer is one packet.
    const auto dst_buffer = TensorAccessor(dst_buffer_args, receiver_base_address);

    // working memory to hold coalesced packet
    packet_cb.reserve_back(1);
    const uint32_t packet_base_addr = packet_cb.get_write_ptr();
    packet_cb.push_back(1);

    // initial packet size
    uint32_t curr_pages_per_packet = std::min(max_pages_per_packet, page_idx_end - page_idx_start);
    uint32_t packet_idx = page_idx_start / max_pages_per_packet;

    // Wait for the receiver's "ready", then reset BEFORE our own outgoing inc so a
    // program-cache hit re-arms the semaphore cleanly (cache-reuse footgun).
    // Device 2.0 migration: legacy primitive retained: receive_semaphore_addr is a GlobalSemaphore address.
    auto local_semaphore_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(receive_semaphore_addr);
    noc_semaphore_wait_min(local_semaphore_ptr, 1);
    noc_semaphore_set(local_semaphore_ptr, 0);

    // open(route) binds the stream's route once; arm_* yield the only objects that can issue and
    // reuse that route, so an unrouted send cannot be written.
    auto stream = sender.open(unicast_route(dst_num_hops));
    auto writer = stream.arm_unicast_write(payload_size_bytes);  // invariant payload size per page write
    auto done = stream.arm_inc(1);                               // invariant inc value for the "done" signal

    for (uint32_t page_idx = page_idx_start, packet_page_idx = 0; page_idx < page_idx_end; ++page_idx) {
        sender_cb.wait_front(1);
        const uint32_t src_page_base_addr = sender_cb.get_read_ptr();
        for (uint32_t page_segment_idx = 0; page_segment_idx < page_segments; ++page_segment_idx) {
            const uint32_t page_offset = page_segment_idx * payload_size_bytes;
            const uint32_t src_addr = src_page_base_addr + page_offset;
            const uint32_t transfer_size_bytes = std::min(page_size_bytes - page_offset, payload_size_bytes);

            // copy page to packet buffer with offset
            const uint32_t packet_addr = packet_base_addr + packet_page_idx * aligned_page_size_bytes;
            tt_memmove<false, false, false, 0>(noc, packet_addr, src_addr, transfer_size_bytes);
            ++packet_page_idx;
            if (packet_page_idx >= curr_pages_per_packet) {
                // op owns the coalescing (page->packet, packet_idx); the helper owns the fabric write.
                writer.write_page(packet_base_addr, packet_idx, dst_buffer);
                // Preserves upstream #50813: the payload must have left packet_base_addr before the
                // next tt_memmove reuses the single-slot packet_cb. write_page() issues a
                // flush+NON-blocking send, so the source read is still in flight on return.
                // flush() == noc_async_writes_flushed, exactly what the pre-migration
                // perform_payload_send<blocking, flush> did per packet; drain() (write + atomic
                // BARRIER, i.e. wait for destination acks) here cost ~9% per packet on BH.
                stream.flush();

                // reset counters
                packet_page_idx = 0;
                curr_pages_per_packet = std::min(max_pages_per_packet, page_idx_end - page_idx - 1);

                ++packet_idx;
            }
        }
        sender_cb.pop_front(1);
    }

    // signal the receiver "done"
    const uint64_t receive_sem_noc_addr = get_noc_addr(receive_semaphore_addr);
    done.inc(receive_sem_noc_addr);

    stream.close();  // drains the trailing inc, then closes (the dtor would also close — idempotent)
}
