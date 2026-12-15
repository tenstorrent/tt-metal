// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch TX(d, l)'s choice on the TX core's TRISC: a queue of commands in L1 for the reader (NCRISC,
// port_reader.cpp), which only moves data. The UNPACK TRISC runs it; MATH and PACK exit. Every decision reads small L1
// words only (published counts, done counts, landing credits):
//   - take a published staging slot (producers 0..P-1 class 0, my workers W(f, l, k) the rest), deepest class first,
//     whose class has a free landing slot on one of the neighbour's K workers; its landing slot is reserved here, in
//     command order, which is the order the reader hands the buffers to the writer;
//   - close class c (an END(c) for each neighbour worker) once every producer is done with c and every slot it
//     published is taken; classes close in order;
//   - done once every class is closed and every packet has been credited back by the neighbour.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "dispatch_common.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_semaphore.hpp"

inline uint32_t unpack_buffer_address(uint32_t buffer) {
    return UNPACK(get_tile_l1_byte_address(get_operand_id(buffer), 0)) MATH(0) PACK(0);
}

constexpr uint32_t links_per_direction = get_named_compile_time_arg_val("links_per_direction");
constexpr uint32_t workers_per_link = get_named_compile_time_arg_val("workers_per_link");
constexpr uint32_t planner_count = get_named_compile_time_arg_val("planner_count");
constexpr uint32_t hop_class_count = get_named_compile_time_arg_val("hop_class_count");
constexpr uint32_t rows_per_packet = get_named_compile_time_arg_val("rows_per_packet");
constexpr uint32_t pool = get_named_compile_time_arg_val("pool");
constexpr uint32_t stage = get_named_compile_time_arg_val("stage");
constexpr uint32_t row_bytes = get_named_compile_time_arg_val("row_bytes");
constexpr uint32_t cb_ctrl = get_named_compile_time_arg_val("cb_ctrl");
constexpr uint32_t cb_pool = get_named_compile_time_arg_val("cb_pool");
constexpr uint32_t reader_queue_cb = get_named_compile_time_arg_val("reader_queue_cb");
constexpr uint32_t origin_stage_depth = get_named_compile_time_arg_val("origin_stage_depth");
constexpr uint32_t scratch_cb = get_named_compile_time_arg_val("scratch_cb");
constexpr uint32_t packet_slot_bytes = slot_bytes(rows_per_packet, row_bytes);

struct SlotChooser {
    const uint32_t port_direction = get_arg_val<uint32_t>(PortReaderRuntimeArgs::direction);
    const uint32_t link_index = get_arg_val<uint32_t>(PortReaderRuntimeArgs::link_index);
    const uint32_t n_workers = get_arg_val<uint32_t>(PortReaderRuntimeArgs::worker_count(workers_per_link));

    const uint32_t queue_address = align64(unpack_buffer_address(reader_queue_cb));
    const uint32_t ctrl = unpack_buffer_address(cb_ctrl);
    const uint32_t pool_base = align64(unpack_buffer_address(cb_pool));
    volatile SenderControl* sender_control = reinterpret_cast<volatile SenderControl*>(ctrl);
    volatile uint32_t* queue_header = reinterpret_cast<volatile uint32_t*>(queue_address);

    // (in an L1 CB, not the TRISC's 4 KB local memory, which the stack shares: dispatch_common.hpp
    // slot_chooser_scratch_words)
    uint32_t* scratch = reinterpret_cast<uint32_t*>(unpack_buffer_address(scratch_cb));
    uint32_t (*sent)[hop_class_count] = reinterpret_cast<uint32_t (*)[hop_class_count]>(scratch);
    uint32_t (*pulled)[hop_class_count] =
        reinterpret_cast<uint32_t (*)[hop_class_count]>(scratch + workers_per_link * hop_class_count);
    uint32_t* packets_pulled_by_class =
        scratch + (workers_per_link + planner_count + 4 * workers_per_link) * hop_class_count;
    uint32_t* next_worker = packets_pulled_by_class + hop_class_count;
    uint32_t* cursor = next_worker + hop_class_count;
    // Reset this launch's per-worker and per-producer counters in shared L1 scratch.
    void clear_counters() {
        for (uint32_t hop_class = 0; hop_class < hop_class_count; ++hop_class) {
            packets_pulled_by_class[hop_class] = 0;
            next_worker[hop_class] = 0;
            cursor[hop_class] = 0;
            for (uint32_t worker = 0; worker < workers_per_link; ++worker) {
                sent[worker][hop_class] = 0;
            }
            for (uint32_t producer = 0; producer < planner_count + 4 * workers_per_link; ++producer) {
                pulled[producer][hop_class] = 0;
            }
        }
    }
    uint32_t commands_produced = 0;
    uint32_t total_pulled = 0;
    bool queue_has_space() { return commands_produced - queue_header[kReaderCommandsConsumed] < kReaderQueueCapacity; }
    // Reserve the next landing slot and publish its command after all command fields are visible.
    void emit(ReaderCommandKind type, uint32_t producer, uint32_t hop_class, uint32_t worker, uint32_t staging_offset) {
        auto* command = reinterpret_cast<volatile ReaderCommand*>(queue_header + kReaderQueueHeaderWords) +
                        (commands_produced % kReaderQueueCapacity);
        command->kind = type;
        command->producer = producer;
        command->hop_class = hop_class;
        command->destination_worker = worker;
        command->staging_offset = staging_offset;
        command->landing_address =
            pool_base + pool_offset(hop_class, sent[worker][hop_class] % pool, pool, packet_slot_bytes);
        ++sent[worker][hop_class];
        command->sequence_stamp = kSeqMagic | sent[worker][hop_class];
        local_semaphore::fence();
        queue_header[kReaderCommandsProduced] = ++commands_produced;
    }
    // Pick a worker with a free landing slot, continuing round-robin from the last choice.
    int32_t pick_worker(uint32_t hop_class) {
        uint32_t worker = next_worker[hop_class];
        for (uint32_t n = 0; n < workers_per_link; ++n) {
            if (sent[worker][hop_class] - sender_control->returned_credits[worker][hop_class] < pool) {
                next_worker[hop_class] = worker + 1 == workers_per_link ? 0 : worker + 1;
                return static_cast<int32_t>(worker);
            }
            worker = worker + 1 == workers_per_link ? 0 : worker + 1;
        }
        return -1;
    }
    // Queue one published packet if both a producer and a destination slot are available.
    bool try_class(uint32_t hop_class) {
        if (sender_control->published_by_class[hop_class] == packets_pulled_by_class[hop_class]) {
            return false;
        }
        const uint32_t first_producer = hop_class == 0 ? 0 : planner_count;
        const uint32_t count = hop_class == 0 ? planner_count : 4 * workers_per_link;
        uint32_t j = cursor[hop_class];
        for (uint32_t n = 0; n < count; ++n) {
            const uint32_t producer = first_producer + j;
            if (sender_control->published_by_producer[producer][hop_class] != pulled[producer][hop_class]) {
                const int32_t worker = pick_worker(hop_class);
                if (worker < 0) {
                    return false;
                }
                const uint32_t staging_offset = hop_class == 0
                                                    ? origin_slot_off(
                                                          port_direction * links_per_direction + link_index,
                                                          pulled[producer][hop_class] % origin_stage_depth,
                                                          hop_class_count,
                                                          stage,
                                                          origin_stage_depth,
                                                          packet_slot_bytes)
                                                    : stage_offset(
                                                          port_direction,
                                                          hop_class,
                                                          pulled[producer][hop_class] % stage_depth(hop_class, stage),
                                                          hop_class_count,
                                                          stage,
                                                          packet_slot_bytes);
                ++pulled[producer][hop_class];
                ++packets_pulled_by_class[hop_class];
                ++total_pulled;
                cursor[hop_class] =
                    sender_control->published_by_producer[producer][hop_class] != pulled[producer][hop_class]
                        ? j
                        : (j + 1 == count ? 0 : j + 1);
                emit(ReaderCommandKind::ReadPacket, producer, hop_class, static_cast<uint32_t>(worker), staging_offset);
                return true;
            }
            j = j + 1 == count ? 0 : j + 1;
        }
        return false;
    }
    uint32_t last_class = hop_class_count - 1;
    // Try the last productive class first, then scan from the deepest class.
    bool schedule_packet() {
        if (sender_control->total_published == total_pulled) {
            return false;
        }
        if (try_class(last_class)) {
            return true;
        }
        for (uint32_t ci = 0; ci < hop_class_count; ++ci) {
            const uint32_t hop_class = hop_class_count - 1 - ci;  // deepest first
            if (try_class(hop_class)) {
                last_class = hop_class;
                return true;
            }
        }
        return false;
    }
    uint32_t closed = 0;
    uint32_t end_sent = 0;
    // END commands follow all data from the class. Resume here when the queue or a landing pool fills.
    void close_ready_classes() {
        while (closed < hop_class_count) {
            const uint32_t hop_class = closed;
            const uint32_t producers = hop_class == 0 ? planner_count : n_workers;
            if (sender_control->finished_producers[hop_class] < producers ||
                sender_control->published_by_class[hop_class] != packets_pulled_by_class[hop_class]) {
                break;
            }
            while (end_sent < workers_per_link && queue_has_space() &&
                   sent[end_sent][hop_class] - sender_control->returned_credits[end_sent][hop_class] < pool) {
                emit(ReaderCommandKind::EndClass, 0, hop_class, end_sent, 0);
                ++end_sent;
            }
            if (end_sent < workers_per_link) {
                break;
            }
            end_sent = 0;
            ++closed;
        }
    }
    // Every issued packet, including END, must have released its landing slot before the chooser queues Finish.
    bool all_credits_returned() const {
        for (uint32_t worker = 0; worker < workers_per_link; ++worker) {
            for (uint32_t hop_class = 0; hop_class < hop_class_count; ++hop_class) {
                if (sender_control->returned_credits[worker][hop_class] != sent[worker][hop_class]) {
                    return false;
                }
            }
        }
        return true;
    }
    void run() {
        while (true) {
            bool moved = false;
            while (queue_has_space() && schedule_packet()) {
                moved = true;
            }
            if (moved) {
                continue;
            }
            close_ready_classes();
            if (closed == hop_class_count && queue_has_space() && all_credits_returned()) {
                auto* command = reinterpret_cast<volatile ReaderCommand*>(queue_header + kReaderQueueHeaderWords) +
                                (commands_produced % kReaderQueueCapacity);
                command->kind = ReaderCommandKind::Finish;
                local_semaphore::fence();
                queue_header[kReaderCommandsProduced] = ++commands_produced;
                break;
            }
        }
    }
};
void kernel_main() {
    // Only UNPACK owns the reader-command queue.
    constexpr bool chooses_slots = UNPACK(true) MATH(false) PACK(false);
    if constexpr (!chooses_slots) {
        return;
    }
    cb_wait_front(reader_queue_cb, 1);  // the reader's release: after the chip barrier, the queue zeroed
    if (reinterpret_cast<volatile uint32_t*>(align64(unpack_buffer_address(reader_queue_cb)))[kReaderInactive]) {
        return;  // the chunk starts before active_from
    }
    SlotChooser chooser;
    chooser.clear_counters();
    chooser.run();
}
