// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch TX(d, l) reader (NCRISC; the BRISC writer, port_sender.cpp, owns the fabric connection). The
// choice is the TX core's TRISC's (port_slot_chooser_trisc.cpp): it queues commands in L1, which this kernel carries
// out in order:
//   0 read: NoC-read a producer's published staging slot into the next free ring buffer; once the read has landed,
//     free the slot on its producer, stamp the buffer (sequence_stamps) and hand it to the writer with its
//     destination;
//   1 END: hand over an END(c) buffer for one neighbour worker, behind every read before it;
//   2 done: every class closed and credited back.

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "dispatch_active.hpp"
#include "dispatch_common.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_semaphore.hpp"

#include <cstdint>

using dataflow_kernel_lib::addr_to_l1_ptr;

constexpr auto coordinate_args_base = get_named_compile_time_arg_val("coordinate_args_base");
constexpr auto sequence_stamps = get_named_compile_time_arg_val("sequence_stamps");
constexpr uint32_t links_per_direction = get_named_compile_time_arg_val("links_per_direction");
constexpr uint32_t workers_per_link = get_named_compile_time_arg_val("workers_per_link");
constexpr uint32_t planner_count = get_named_compile_time_arg_val("planner_count");
constexpr uint32_t rows_per_packet = get_named_compile_time_arg_val("rows_per_packet");
constexpr uint32_t row_bytes = get_named_compile_time_arg_val("row_bytes");
constexpr uint32_t cb_ctrl = get_named_compile_time_arg_val("cb_ctrl");
constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t cb_send = get_named_compile_time_arg_val("cb_send");
constexpr uint32_t reader_queue_cb = get_named_compile_time_arg_val("reader_queue_cb");
constexpr uint32_t active_from = get_named_compile_time_arg_val("active_from");  // (dispatch_active.hpp)
constexpr uint32_t chunk_start_cb = get_named_compile_time_arg_val("chunk_start_cb");
constexpr uint32_t sem_go = get_named_compile_time_arg_val("sem_go");
constexpr uint32_t sem_filled = get_named_compile_time_arg_val("sem_filled");
constexpr uint32_t sem_drained = get_named_compile_time_arg_val("sem_drained");
constexpr uint32_t reader_done_semaphore = get_named_compile_time_arg_val("reader_done_semaphore");
constexpr uint32_t packet_slot_bytes = slot_bytes(rows_per_packet, row_bytes);
constexpr uint32_t row_data_offset = slot_rows_offset(rows_per_packet);
static_assert(kRing <= 15, "reads use transaction id 1 + buffer (ids 1..15)");

struct PortReader {
    const uint32_t port_direction = get_arg_val<uint32_t>(PortReaderRuntimeArgs::direction);
    const uint32_t link_index = get_arg_val<uint32_t>(PortReaderRuntimeArgs::link_index);
    uint32_t producer_x[planner_count + 4 * workers_per_link];
    uint32_t producer_y[planner_count + 4 * workers_per_link];  // producers: planners (common args), then my W(f, l, k)
                                                                // (absent: 0)
    const uint32_t ctrl = get_write_ptr(cb_ctrl);
    volatile tt_l1_ptr WorkerControl* worker_control = reinterpret_cast<volatile tt_l1_ptr WorkerControl*>(ctrl);
    const uint32_t queue_address = align64(get_write_ptr(reader_queue_cb));
    volatile tt_l1_ptr uint32_t* queue_header = addr_to_l1_ptr(queue_address);
    volatile tt_l1_ptr uint32_t* drained_count = addr_to_l1_ptr(get_semaphore(sem_drained));
    volatile tt_l1_ptr uint32_t* filled_count = addr_to_l1_ptr(get_semaphore(sem_filled));
    const uint32_t stage_base = align64(get_write_ptr(cb_stage));
    const uint32_t send_l1 = align64(get_write_ptr(cb_send));
    uint32_t buffer_address(uint32_t slot) { return send_l1 + slot * packet_slot_bytes; }
    volatile tt_l1_ptr SendDescriptor* descriptors =
        reinterpret_cast<volatile tt_l1_ptr SendDescriptor*>(desc_l1(send_l1, packet_slot_bytes));

    uint32_t pending_sequence_stamp[kRing];
    uint32_t pending_producer[kRing];
    uint32_t pending_hop_class[kRing];
    // sequence_stamps: stamp a buffer whose contents are final (header word 3 and its last 16 B)
    void stamp(uint32_t slot, uint32_t entries, bool end) {
        if constexpr (sequence_stamps) {
            addr_to_l1_ptr(buffer_address(slot))[kHeaderSequenceStamp] = pending_sequence_stamp[slot];
            addr_to_l1_ptr(buffer_address(slot) + seq_trailer(rows_per_packet, row_bytes, entries, end))[0] =
                pending_sequence_stamp[slot];
        }
    }
    // The reader can have several reads in flight. Only the contiguous prefix of completed reads goes to the
    // sender.
    uint32_t filled = 0;  // buffers handed to the writer
    uint32_t issued = 0;  // buffers chosen (reads issued): filled..issued-1 are in flight
    uint32_t commands_consumed = 0;
    uint32_t commands_produced = 0;
    bool queue_finished = false;
    // Cache producer coordinates and release the chooser with an empty command queue.
    void initialize() {
        for (uint32_t producer = 0; producer < planner_count; ++producer) {
            producer_x[producer] =
                get_common_arg_val<uint32_t>(coordinate_args_base + CoreCoordinateArgs::words * producer);
            producer_y[producer] =
                get_common_arg_val<uint32_t>(coordinate_args_base + CoreCoordinateArgs::words * producer + 1);
        }
        for (uint32_t producer = planner_count; producer < planner_count + 4 * workers_per_link; ++producer) {
            producer_x[producer] = get_arg_val<uint32_t>(
                PortReaderRuntimeArgs::worker_coordinates + CoreCoordinateArgs::words * (producer - planner_count) +
                CoreCoordinateArgs::x);
            producer_y[producer] = get_arg_val<uint32_t>(
                PortReaderRuntimeArgs::worker_coordinates + CoreCoordinateArgs::words * (producer - planner_count) +
                CoreCoordinateArgs::y);
        }
        queue_header[kReaderCommandsProduced] = 0;
        queue_header[kReaderCommandsConsumed] = 0;
        queue_header[kReaderInactive] = 0;
        cb_reserve_back(reader_queue_cb, 1);
        cb_push_back(reader_queue_cb, 1);
    }
    // Return each producer slot after its read lands, then publish the filled buffer to the sender in ring order.
    void publish_completed_reads() {
        while (filled != issued) {
            const uint32_t slot = filled % kRing;
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + slot)) {
                break;
            }
            const uint32_t producer = pending_producer[slot];
            const uint32_t hop_class = pending_hop_class[slot];
            auto* freed_slot_count =
                hop_class == 0 ? &worker_control->freed_origin_slots[port_direction * links_per_direction + link_index]
                               : &worker_control->freed_forward_slots[port_direction][hop_class];
            noc_semaphore_inc(
                get_noc_addr(producer_x[producer], producer_y[producer], reinterpret_cast<uint32_t>(freed_slot_count)),
                1);
            const uint32_t entries = addr_to_l1_ptr(buffer_address(slot))[kHeaderEntryCount];
            stamp(slot, entries, false);
            descriptors[slot].payload_bytes = row_data_offset + entries * row_bytes;
            *filled_count = ++filled;
        }
    }
    // Stop at the first command that needs space or an outstanding read. Its queue position is retained.
    void consume_commands() {
        while (true) {
            if (commands_consumed == commands_produced) {
                commands_produced = queue_header[kReaderCommandsProduced];
                local_semaphore::fence();
                if (commands_consumed == commands_produced) {
                    break;
                }
            }
            const auto* command =
                reinterpret_cast<volatile tt_l1_ptr ReaderCommand*>(queue_header + kReaderQueueHeaderWords) +
                (commands_consumed % kReaderQueueCapacity);
            const auto type = command->kind;
            if (type == ReaderCommandKind::ReadPacket) {
                if (issued - *drained_count >= kRing) {
                    break;
                }
                const uint32_t slot = issued % kRing;
                const uint32_t producer = command->producer;
                const uint32_t hop_class = command->hop_class;
                descriptors[slot].destination_worker = command->destination_worker;
                descriptors[slot].hop_class = hop_class;
                descriptors[slot].landing_address = command->landing_address;
                pending_sequence_stamp[slot] = command->sequence_stamp;
                pending_producer[slot] = producer;
                pending_hop_class[slot] = hop_class;
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_set_trid(1 + slot);
                noc_async_read(
                    get_noc_addr(producer_x[producer], producer_y[producer], stage_base + command->staging_offset),
                    buffer_address(slot),
                    packet_slot_bytes);
                ++issued;
            } else if (type == ReaderCommandKind::EndClass) {
                if (filled != issued || filled - *drained_count >= kRing) {
                    break;  // (behind every read: the buffers in flight go first)
                }
                const uint32_t slot = filled % kRing;
                auto* h = addr_to_l1_ptr(buffer_address(slot));
                h[kHeaderEntryCount] = 0;
                h[kHeaderHopClass] = command->hop_class;
                h[kHeaderEndFlag] = 1;
                descriptors[slot].destination_worker = command->destination_worker;
                descriptors[slot].hop_class = command->hop_class;
                descriptors[slot].landing_address = command->landing_address;
                pending_sequence_stamp[slot] = command->sequence_stamp;
                stamp(slot, 0, true);
                descriptors[slot].payload_bytes = kEndPacketBytes;
                *filled_count = ++filled;
                issued = filled;
            } else {
                queue_finished = true;
            }
            queue_header[kReaderCommandsConsumed] = ++commands_consumed;
        }
    }
};

void kernel_main() {
    if (dispatch_inactive<active_from, chunk_start_cb>(1)) {  // release the slot chooser to return
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(align64(get_write_ptr(reader_queue_cb)))[kReaderInactive] = 1;
        cb_reserve_back(reader_queue_cb, 1);
        cb_push_back(reader_queue_cb, 1);
        return;
    }
    // the writer releases this kernel once the chip barrier is passed (the control block is zeroed)
    auto* go = addr_to_l1_ptr(get_semaphore(sem_go));
    while (*go == 0) {
    }
    PortReader reader;
    reader.initialize();
    while (!reader.queue_finished || reader.filled != reader.issued) {
        reader.publish_completed_reads();
        reader.consume_commands();
    }
    noc_async_read_set_trid(0);  // (the read command buffer's id outlives the kernel: leave it at the default)
    noc_async_atomic_barrier();  // the last frees have landed on their producers
    *addr_to_l1_ptr(get_semaphore(reader_done_semaphore)) = 1;
}
