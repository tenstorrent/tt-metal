// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch TX(d, l) writer (BRISC): the only core on this (direction, link) with a fabric connection (direct
// EDM, no mux). In order:
//   0. chip barrier (every core of the op zeroes its control block first; see dispatch_common.hpp);
//   1. fence with the neighbour's TX facing back;
//   2. slice exchange: this chip's plan-table slot o -> owner o's inbox slot `me`, for the owners this link's share
//      of this direction reaches first;
//   3. the loop, which never waits except for an EDM slot:
//      - forward the credits my workers W(d, l, *) owe the neighbour (they freed landing slots of its packets);
//      - send each buffer the reader (port_reader.cpp) hands over as one fused write + increment into its neighbour
//        worker's landing slot;
//      - stop once the reader is done (every class closed and credited back), my workers are done and every credit
//        they owe is forwarded.

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/sparse_kv_dispatch/common/kernels/sparse_kv_plan_constants.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"
#include "dispatch_active.hpp"
#include "dispatch_common.hpp"

#include <cstdint>

using dataflow_kernel_lib::addr_to_l1_ptr;

constexpr auto mesh_columns = get_named_compile_time_arg_val("mesh_columns");
constexpr auto mesh_rows = get_named_compile_time_arg_val("mesh_rows");
constexpr auto sequence_parallel_axis = get_named_compile_time_arg_val("sequence_parallel_axis");
constexpr auto sequence_stamps = get_named_compile_time_arg_val("sequence_stamps");
constexpr auto skip_exchange = get_named_compile_time_arg_val("skip_exchange");
constexpr uint32_t chip_count = get_named_compile_time_arg_val("chip_count");
constexpr uint32_t links_per_direction = get_named_compile_time_arg_val("links_per_direction");
constexpr uint32_t workers_per_link = get_named_compile_time_arg_val("workers_per_link");
constexpr uint32_t hop_class_count = get_named_compile_time_arg_val("hop_class_count");
constexpr uint32_t rows_per_packet = get_named_compile_time_arg_val("rows_per_packet");
constexpr uint32_t row_bytes = get_named_compile_time_arg_val("row_bytes");
constexpr uint32_t stripe = get_named_compile_time_arg_val("stripe");
constexpr uint32_t inbox_slot_bytes = get_named_compile_time_arg_val("inbox_slot_bytes");
constexpr uint32_t max_payload = get_named_compile_time_arg_val("max_payload") & ~63u;
constexpr uint32_t owner_blocks_max = get_named_compile_time_arg_val("owner_blocks_max");
constexpr uint32_t cb_ctrl = get_named_compile_time_arg_val("cb_ctrl");
constexpr uint32_t cb_send = get_named_compile_time_arg_val("cb_send");
constexpr uint32_t active_from = get_named_compile_time_arg_val("active_from");  // (dispatch_active.hpp)
constexpr uint32_t chunk_start_cb = get_named_compile_time_arg_val("chunk_start_cb");
constexpr uint32_t sem_go =
    get_named_compile_time_arg_val("sem_go");  // the reader's release, ring counters, its done flag
constexpr uint32_t sem_filled = get_named_compile_time_arg_val("sem_filled");
constexpr uint32_t sem_drained = get_named_compile_time_arg_val("sem_drained");
constexpr uint32_t reader_done_semaphore = get_named_compile_time_arg_val("reader_done_semaphore");
constexpr auto table_args = TensorAccessorArgs<0>();
constexpr auto inbox_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr uint32_t packet_slot_bytes = slot_bytes(rows_per_packet, row_bytes);
constexpr uint32_t words_per_block = stripe / 32;
constexpr uint32_t bitmap_off = kPlanTableBitmapOff;
constexpr auto destinations = kernel_compile_time_args.data() + inbox_args.next_compile_time_args_offset();
static_assert(workers_per_link <= kMaxWorkersPerLink && hop_class_count <= kMaxClasses);

struct PortSenderRuntimeArgs {
    enum : uint32_t {
        barrier_x,
        barrier_y,
        link,
        chip,
        direction,
        neighbor_chip,
        neighbor_mesh,
        neighbor_x,
        neighbor_y,
        inbox_x,
        inbox_y,
        worker_coordinates
    };
    static constexpr uint32_t fabric_connection = worker_coordinates + workers_per_link * CoreCoordinateArgs::words;
};

// Every port joins the chip barrier.
void initialize_port() {
    const uint32_t go_addr = get_common_arg_val<uint32_t>(
        DispatchRuntimeArgs::arrived_semaphore);  // arrived_semaphore: the barrier's release
    const uint32_t barrier_addr =
        get_common_arg_val<uint32_t>(DispatchRuntimeArgs::barrier_semaphore);  // barrier_semaphore on the barrier core
    const uint32_t barrier_core_x =
        get_arg_val<uint32_t>(PortSenderRuntimeArgs::barrier_x);  // the chip barrier core (planner 0's)
    const uint32_t barrier_core_y = get_arg_val<uint32_t>(PortSenderRuntimeArgs::barrier_y);
    const uint32_t ctrl = get_write_ptr(cb_ctrl);
    Noc noc;
    noc.async_write_zeros(CoreLocalMem<uint32_t>(ctrl), kControlBufferBytes);
    noc.write_zeros_l1_barrier();
    // chip barrier: count in, wait for the release, take it back to zero (persistent word)
    noc_semaphore_inc(get_noc_addr(barrier_core_x, barrier_core_y, barrier_addr), 1);
    noc_async_atomic_barrier();
    auto* go = addr_to_l1_ptr(go_addr);
    noc_semaphore_wait_min(go, 1);
    noc_semaphore_set(go, 0);
}

struct PortSender {
    tt::tt_fabric::WorkerToFabricEdmSender& connection;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* inbox_header;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* control_header;
    uint32_t send_l1;
    const uint32_t ctrl = get_write_ptr(cb_ctrl);
    volatile tt_l1_ptr SenderControl* sender_control = reinterpret_cast<volatile tt_l1_ptr SenderControl*>(ctrl);
    volatile tt_l1_ptr WorkerControl* worker_control = reinterpret_cast<volatile tt_l1_ptr WorkerControl*>(ctrl);
    const uint32_t link_index = get_arg_val<uint32_t>(PortSenderRuntimeArgs::link);
    const uint32_t local_chip_index = get_arg_val<uint32_t>(PortSenderRuntimeArgs::chip);
    const uint32_t fabric_direction = get_arg_val<uint32_t>(PortSenderRuntimeArgs::direction);
    const uint32_t neighbor_chip_id = get_arg_val<uint32_t>(PortSenderRuntimeArgs::neighbor_chip);
    const uint32_t neighbor_mesh_id = get_arg_val<uint32_t>(PortSenderRuntimeArgs::neighbor_mesh);
    const uint32_t neighbor_sender_x =
        get_arg_val<uint32_t>(PortSenderRuntimeArgs::neighbor_x);  // the neighbour's TX facing back: fence and credits
    const uint32_t neighbor_sender_y = get_arg_val<uint32_t>(PortSenderRuntimeArgs::neighbor_y);
    uint32_t neighbor_worker_x[workers_per_link];
    uint32_t neighbor_worker_y[workers_per_link];  // the neighbour's workers W(d ^ 1, l, k)
    // Complete the reciprocal fence before reusing the neighbor's packet and credit state.
    void fence_neighbor() {
        const uint32_t fence_addr = get_common_arg_val<uint32_t>(DispatchRuntimeArgs::fence_semaphore);
        tt::tt_fabric::mesh::experimental::fabric_unicast_noc_unicast_atomic_inc(
            &connection,
            control_header,
            neighbor_chip_id,
            neighbor_mesh_id,
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
                get_noc_addr(neighbor_sender_x, neighbor_sender_y, fence_addr), 1, true});
        noc_async_writes_flushed();
        auto* fence = addr_to_l1_ptr(fence_addr);
        noc_semaphore_wait_min(fence, 1);
        noc_semaphore_inc(get_noc_addr(fence_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }

    // Each link sends its share of owner slices and signals the destination on the final fragment.
    void exchange_plan_slices() {
        const uint32_t inbox_addr = get_common_arg_val<uint32_t>(DispatchRuntimeArgs::inbox);
        const uint32_t inbox_sem_addr = get_common_arg_val<uint32_t>(DispatchRuntimeArgs::inbox_semaphore);
        const uint32_t table_addr = get_common_arg_val<uint32_t>(DispatchRuntimeArgs::plan_table);
        const uint32_t inbox_semaphore_core_x = get_arg_val<uint32_t>(
            PortSenderRuntimeArgs::inbox_x);  // planner 0's core (inbox word), the same on every chip
        const uint32_t inbox_semaphore_core_y = get_arg_val<uint32_t>(PortSenderRuntimeArgs::inbox_y);
        const auto table = TensorAccessor(table_args, table_addr, inbox_slot_bytes);
        const auto inbox = TensorAccessor(inbox_args, inbox_addr, inbox_slot_bytes);
        noc_async_read(table.get_noc_addr(0), send_l1, 64);
        noc_async_read_barrier();
        const uint32_t active_blocks = addr_to_l1_ptr(send_l1)[kPlanTableWordActiveBlocks];
        // (slot 0's chunk start too: the planners' hot split reads it)
        const uint32_t has_split = addr_to_l1_ptr(send_l1)[kPlanTableWordHasSplit];
        const uint32_t split_block = addr_to_l1_ptr(send_l1)[kPlanTableWordSplitBlock];
        auto owned_by = [&](uint32_t owner) {
            const uint32_t b = active_blocks > owner ? (active_blocks - owner + chip_count - 1) / chip_count : 0u;
            return b < owner_blocks_max ? b : owner_blocks_max;
        };
        uint32_t owners_on_direction = 0;
        for (uint32_t owner = 0; owner < chip_count; ++owner) {  // Map this table slot's owner to its physical chip.
            const uint32_t owner_chip_index =
                sequence_parallel_axis == 0 ? owner : (owner % mesh_rows) * mesh_columns + owner / mesh_rows;
            if (owner_chip_index == local_chip_index) {
                continue;
            }
            if (static_cast<uint32_t>(tt::tt_fabric::get_next_hop_router_direction(
                    destinations[2 * owner_chip_index + 1], destinations[2 * owner_chip_index])) != fabric_direction) {
                continue;
            }
            if (owners_on_direction++ % links_per_direction != link_index) {
                continue;
            }
            const uint32_t bytes = align64((bitmap_off + owned_by(owner) * words_per_block) * sizeof(uint32_t));
            const uint64_t inbox_dst = tt::tt_fabric::linear::addrgen_detail::get_noc_address(inbox, local_chip_index);
            const uint64_t remote_inbox_sem =
                get_noc_addr(inbox_semaphore_core_x, inbox_semaphore_core_y, inbox_sem_addr);
            for (uint32_t off = 0; off < bytes;) {
                const uint32_t n =
                    bytes - off < max_payload ? bytes - off : max_payload;  // (the send CB holds max_payload)
                noc_async_read(table.get_noc_addr(owner) + off, send_l1, n);
                noc_async_read_barrier();
                if (off == 0) {
                    auto* h = addr_to_l1_ptr(send_l1);
                    h[kPlanTableWordActiveBlocks] = active_blocks;
                    h[kPlanTableWordHasSplit] = has_split;
                    h[kPlanTableWordSplitBlock] = split_block;
                }
                if (off + n == bytes) {
                    tt::tt_fabric::mesh::experimental::fabric_unicast_noc_fused_unicast_with_atomic_inc(
                        &connection,
                        inbox_header,
                        destinations[2 * owner_chip_index],
                        destinations[2 * owner_chip_index + 1],
                        send_l1,
                        n,
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                            inbox_dst + off, remote_inbox_sem, 1, true});
                } else {
                    tt::tt_fabric::mesh::experimental::fabric_unicast_noc_unicast_write(
                        &connection,
                        inbox_header,
                        destinations[2 * owner_chip_index],
                        destinations[2 * owner_chip_index + 1],
                        send_l1,
                        n,
                        tt::tt_fabric::NocUnicastCommandHeader{inbox_dst + off});
                }
                noc_async_writes_flushed();
                off += n;
            }
        }
    }
    volatile tt_l1_ptr uint32_t* filled_w = addr_to_l1_ptr(get_semaphore(sem_filled));
    volatile tt_l1_ptr uint32_t* drained_w = addr_to_l1_ptr(get_semaphore(sem_drained));
    volatile tt_l1_ptr uint32_t* reader_done = addr_to_l1_ptr(get_semaphore(reader_done_semaphore));
    volatile tt_l1_ptr SendDescriptor* descriptors =
        reinterpret_cast<volatile tt_l1_ptr SendDescriptor*>(desc_l1(send_l1, packet_slot_bytes));
    const uint64_t neighbor_credit_base = get_noc_addr(
        neighbor_sender_x, neighbor_sender_y, reinterpret_cast<uint32_t>(&sender_control->returned_credits));
    const uint32_t credit_snapshot_address = cred_l1(send_l1, packet_slot_bytes);
    volatile tt_l1_ptr uint32_t* credit_snapshot = addr_to_l1_ptr(credit_snapshot_address);
    // headers rotate over 4 (at most 2 sends are in flight: the writer flushes before a third), whatever the ring
    // depth: the packet header pool is small
    static constexpr uint32_t kPacketHeaderCount = 4;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* packet_headers[kPacketHeaderCount];
    using UnicastFusedAtomicIncUpdateMask = tt::tt_fabric::common::experimental::UnicastFusedAtomicIncUpdateMask;
    static constexpr auto kPatch = static_cast<UnicastFusedAtomicIncUpdateMask>(
        static_cast<uint32_t>(UnicastFusedAtomicIncUpdateMask::WriteDstAddr) |
        static_cast<uint32_t>(UnicastFusedAtomicIncUpdateMask::SemaphoreAddr) |
        static_cast<uint32_t>(UnicastFusedAtomicIncUpdateMask::PayloadSize));
    uint32_t total_forwarded_credits = 0;
    // Prepare the reusable packet headers and give the reader permission to fill the send ring.
    void initialize_send_ring() {
        for (uint32_t worker_index = 0; worker_index < workers_per_link; ++worker_index) {
            neighbor_worker_x[worker_index] = get_arg_val<uint32_t>(
                PortSenderRuntimeArgs::worker_coordinates + CoreCoordinateArgs::words * worker_index +
                CoreCoordinateArgs::x);
            neighbor_worker_y[worker_index] = get_arg_val<uint32_t>(
                PortSenderRuntimeArgs::worker_coordinates + CoreCoordinateArgs::words * worker_index +
                CoreCoordinateArgs::y);
        }
        *addr_to_l1_ptr(get_semaphore(sem_go)) = 1;  // (the chip barrier is passed)
        for (uint32_t i = 0; i < kMaxWorkersPerLink * kMaxClasses; ++i) {
            credit_snapshot[i] = 0;
        }
        for (uint32_t i = 0; i < kPacketHeaderCount; ++i) {
            packet_headers[i] = PacketHeaderPool::allocate_header();
        }
        // the route and every field are set once a header; a packet only patches its destination, arrival word and size
        for (uint32_t i = 0; i < kPacketHeaderCount; ++i) {
            tt::tt_fabric::mesh::experimental::fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<
                UnicastFusedAtomicIncUpdateMask::All>(
                packet_headers[i],
                neighbor_chip_id,
                neighbor_mesh_id,
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{0, 0, 1, !sequence_stamps},
                packet_slot_bytes);
        }
    }

    // Credits go back as one snapshot: every (worker, class) count of freed slots (cumulative, so a later snapshot
    // replaces an earlier one) in one packet, when at least `min_new` were freed since the last one (1 when idle).
    void forward_credits(uint32_t min_new) {
        // signed: the total word lags the per-class words (incremented after them), so a snapshot can already hold
        // more than the total says; that must not read as a wrapped, huge "fresh" and resend a stale snapshot
        const int32_t fresh = static_cast<int32_t>(sender_control->total_owed_credits - total_forwarded_credits);
        if (fresh < static_cast<int32_t>(min_new)) {
            return;
        }
        noc_async_writes_flushed();  // the previous snapshot has left
        uint32_t total = 0;
        for (uint32_t worker_index = 0; worker_index < workers_per_link; ++worker_index) {
            for (uint32_t hop_class = 0; hop_class < hop_class_count; ++hop_class) {
                const uint32_t credits = sender_control->owed_credits[worker_index][hop_class];
                credit_snapshot[worker_index * kMaxClasses + hop_class] = credits;
                total += credits;
            }
        }
        total_forwarded_credits = total;
        tt::tt_fabric::mesh::experimental::fabric_unicast_noc_unicast_write(
            &connection,
            control_header,
            neighbor_chip_id,
            neighbor_mesh_id,
            credit_snapshot_address,
            kCreditBytes,
            tt::tt_fabric::NocUnicastCommandHeader{neighbor_credit_base});
    }

    // credits go back in snapshots of at least kCreditMin while sending, and all of them once idle (an idle writer
    // must never sit on credits its neighbour may be waiting for)
    static constexpr uint32_t kCreditMin = 32;
    // The reader may reuse a ring slot only after its send has flushed and the drained count has advanced.
    uint32_t issued = 0;
    uint32_t drained = 0;
    void release_sent_buffers() {  // every send so far has left L1: hand the buffers back
        noc_async_writes_flushed();
        if (issued != drained) {
            drained = issued;
            *drained_w = drained;
        }
    }

    // Only the destination, payload size, and arrival counter vary between packets on this port.
    void send_next_packet() {
        const uint32_t i = issued % kRing;
        const uint32_t worker_index = descriptors[i].destination_worker;
        const uint32_t hop_class = descriptors[i].hop_class;
        const uint32_t dst = descriptors[i].landing_address;
        const uint32_t payload = descriptors[i].payload_bytes;
        tt::tt_fabric::mesh::experimental::fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state<kPatch>(
            &connection,
            packet_headers[issued % kPacketHeaderCount],
            send_l1 + i * packet_slot_bytes,
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                get_noc_addr(neighbor_worker_x[worker_index], neighbor_worker_y[worker_index], dst),
                get_noc_addr(
                    neighbor_worker_x[worker_index],
                    neighbor_worker_y[worker_index],
                    reinterpret_cast<uint32_t>(&worker_control->arrived_packets[hop_class])),
                1,
                true},
            static_cast<uint16_t>(payload));
        ++issued;
        // buffers go back once their sends have left L1 (at most 2 sends unflushed: 4 headers rotate)
        if (issued - drained >= 2) {
            release_sent_buffers();
        }
    }

    // The port can close once the neighbor has been sent the last credit for every worker and class.
    bool all_credits_forwarded() const {
        for (uint32_t worker_index = 0; worker_index < workers_per_link; ++worker_index) {
            for (uint32_t hop_class = 0; hop_class < hop_class_count; ++hop_class) {
                if (sender_control->owed_credits[worker_index][hop_class] !=
                    credit_snapshot[worker_index * kMaxClasses + hop_class]) {
                    return false;
                }
            }
        }
        return true;
    }

    // Drain reader descriptors in order. When idle, return even a single credit so the neighbor can resume.
    void run() {
        while (true) {
            forward_credits(kCreditMin);
            if (*filled_w != issued) {
                send_next_packet();
                continue;
            }
            release_sent_buffers();
            forward_credits(1);
            // (both RISCs of each of my K worker cores signal done)
            if (*reader_done && sender_control->finished_workers == 2 * workers_per_link && *filled_w == issued) {
                forward_credits(1);
                if (all_credits_forwarded()) {
                    break;
                }
            }
        }
        noc_async_atomic_barrier();
        noc_async_writes_flushed();
    }
};

void kernel_main() {
    if (dispatch_inactive<active_from, chunk_start_cb>(0)) {
        return;
    }
    initialize_port();
    size_t fabric_arg = PortSenderRuntimeArgs::fabric_connection;
    auto connection = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fabric_arg);
    connection.open();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* inbox_header = PacketHeaderPool::allocate_header();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* control_header = PacketHeaderPool::allocate_header();
    cb_reserve_back(cb_send, 1);
    const uint32_t send_l1 = align64(get_write_ptr(cb_send));
    PortSender sender{connection, inbox_header, control_header, send_l1};
    sender.fence_neighbor();
    if constexpr (!skip_exchange) {
        sender.exchange_plan_slices();
    }
    sender.initialize_send_ring();
    sender.run();
    connection.close();
}
