// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch worker core: W(f, l, k) on both DM RISCs (BRISC the even classes, NCRISC the odd) and planner
// pi of this chip's own rows (worker_origin.hpp).
// Forwarding: take the packets the neighbour in direction f sends this worker on link l (they move in f ^ 1) out of
// the per-class landing pools in the order the TRISCs planned them (worker_routing_trisc.cpp), and for each row:
//   - write it to its compact page if this chip needs it (DRAM: its owner's run base + its rank, the rank table);
//   - copy it, with its onward entry, into the open staging slot of each out port, class c + 1, in this core's L1.
// A landing slot is taken only if every copy fits its (port, class + 1) staging (the open slot plus the full ones the
// copies make, next to those still waiting for TX, at most stage_depth); else that class is skipped this round, never
// waited on: classes are served independently, deepest first. After a slot: one write barrier,
// then the filled staging slots are published to their TX and the landing slot's credit is owed to TX(f, l), which
// forwards it to the neighbour. END(c) at a pool head: publish the class-c + 1 partial slots, then tell every TX of
// this link that this producer is done with class c + 1.
// Own rows, between forwarded slots: BRISC first reads the slices' headers, summaries and lines (planner 0 also the
// chip barrier's release and the slice exchange) for the TRISCs; then each DM RISC places its rings' rows into this
// core's class-0 staging (DRAM reads), publishes them, and sends done(0) once its rings are drained.
// Done once END(c) came for every class, the own rows are placed and TX has pulled every published slot.

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "api/debug/assert.h"
#include "dispatch_common.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_semaphore.hpp"
#include "worker_origin.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/sparse_kv_dispatch/common/kernels/sparse_kv_plan_constants.hpp"

#include <algorithm>
#include <cstdint>

using dataflow_kernel_lib::addr_to_l1_ptr;

constexpr uint32_t kOwnRowsBusy = 12;  // own-row entries a pass after forwarded slots moved (else 32)
// NoC write transaction ids of a forwarded slot: its onward copies (into this core's staging) and its landing writes
constexpr uint32_t kCopyTrid = 1, kLandingTrid = 2;
// NoC read transaction ids: a forwarded slot's rank pages, and port q's origin rows (kOriginTrid + q)
constexpr uint32_t kRankTrid = 1, kOriginTrid = 2;

// zero a landing slot's stamps: header word 3, END's trailer word (in a data packet an entry word, which could look
// like a stamp to a later END), and the stamp word of rows 0..n-1
FORCE_INLINE void clear_sequence_stamps(uint32_t slot_l1, uint32_t row_data_offset, uint32_t row_bytes, uint32_t n) {
    addr_to_l1_ptr(slot_l1)[kHeaderSequenceStamp] = 0;
    addr_to_l1_ptr(slot_l1 + kEndPacketBytes - kStampTrailerBytes)[0] = 0;
    for (uint32_t i = 1; i <= n; ++i) {
        addr_to_l1_ptr(slot_l1 + row_data_offset + i * row_bytes - kStampTrailerBytes)[0] = 0;
    }
}

constexpr auto coordinate_args_base = get_named_compile_time_arg_val("coordinate_args_base");
constexpr auto core_count = get_named_compile_time_arg_val("core_count");
constexpr auto has_batch_index = get_named_compile_time_arg_val("has_batch_index");
constexpr auto inbox_cb = get_named_compile_time_arg_val("inbox_cb");
constexpr auto inbox_slot_bytes = get_named_compile_time_arg_val("inbox_slot_bytes");
constexpr auto link_count = get_named_compile_time_arg_val("link_count");
constexpr auto mesh_columns = get_named_compile_time_arg_val("mesh_columns");
constexpr auto mesh_rows = get_named_compile_time_arg_val("mesh_rows");
constexpr auto origin_offset = get_named_compile_time_arg_val("origin_offset");
constexpr auto origin_stage_depth = get_named_compile_time_arg_val("origin_stage_depth");
constexpr auto output_rows = get_named_compile_time_arg_val("output_rows");
constexpr auto owner_blocks_max = get_named_compile_time_arg_val("owner_blocks");
constexpr auto pages_per_slot = get_named_compile_time_arg_val("pages_per_slot");
constexpr auto part = get_named_compile_time_arg_val("part");
// REST (a small part on the critical path, latency-bound): a forwarded slot's landing (rank pages, DRAM writes) and its
// credit wait until this RISC has nothing to forward, so the onward copies and the END(c) -> done(c + 1) chain are not
// behind each slot's DRAM round trip. The pool still frees in order (credits are cumulative): landed[c] trails
// processed[c]. KVD_DEFER_LANDING=0 restores the in-line landing.
#ifndef KVD_DEFER_LANDING
#define KVD_DEFER_LANDING 1
#endif
constexpr bool kDeferLanding = KVD_DEFER_LANDING && part == kRestRows;
constexpr auto planner_units = get_named_compile_time_arg_val("planner_units");
constexpr auto rank_cb = get_named_compile_time_arg_val("rank_cb");
constexpr auto rank_page_words = get_named_compile_time_arg_val("rank_page_words");
constexpr auto record_cb = get_named_compile_time_arg_val("record_cb");
constexpr auto replay_mode = get_named_compile_time_arg_val("replay_mode");
constexpr auto row_cb = get_named_compile_time_arg_val("row_cb");
constexpr auto sequence_parallel_axis = get_named_compile_time_arg_val("sequence_parallel_axis");
constexpr auto sequence_stamps = get_named_compile_time_arg_val("sequence_stamps");
constexpr auto skip_exchange = get_named_compile_time_arg_val("skip_exchange");
constexpr auto slot_count = get_named_compile_time_arg_val("slot_count");
constexpr auto start_semaphore = get_named_compile_time_arg_val("start_semaphore");
constexpr auto worker_plan_cb = get_named_compile_time_arg_val("worker_plan_cb");
constexpr auto worker_plan_slots = get_named_compile_time_arg_val("worker_plan_slots");
constexpr uint32_t chip_count = get_named_compile_time_arg_val("chip_count");
constexpr uint32_t planner_count = get_named_compile_time_arg_val("planner_count");
constexpr uint32_t hop_class_count = get_named_compile_time_arg_val("hop_class_count");
constexpr uint32_t rows_per_packet = get_named_compile_time_arg_val("rows_per_packet");
constexpr uint32_t pool = get_named_compile_time_arg_val("pool");
constexpr uint32_t stage = get_named_compile_time_arg_val("stage");
constexpr uint32_t row_bytes = get_named_compile_time_arg_val("row_bytes");
constexpr uint32_t stripe = get_named_compile_time_arg_val("stripe");
constexpr uint32_t cb_ctrl = get_named_compile_time_arg_val("cb_ctrl");
constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t cb_pool = get_named_compile_time_arg_val("cb_pool");
constexpr uint32_t idle_flush =
    get_named_compile_time_arg_val("idle_flush");  // idle spins before partial slots are published
constexpr uint32_t class_parity = get_named_compile_time_arg_val("class_parity");  // the class parity this RISC serves
constexpr uint32_t worker_go_semaphore =
    get_named_compile_time_arg_val("worker_go_semaphore");  // BRISC releases NCRISC after the chip barrier
constexpr auto output_args = TensorAccessorArgs<0>();
// the landing: sparse_kv_plan's rank table (page 0 the owners' run bases, page 1 + b block b's word ranks and
// bitmap words); a row lands at run_base[owner] + its rank within its owner's run (the plan's compact indices)
constexpr auto rank_args = TensorAccessorArgs<output_args.next_compile_time_args_offset()>();
constexpr auto input_args = TensorAccessorArgs<rank_args.next_compile_time_args_offset()>();
constexpr auto inbox_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
constexpr auto table_args = TensorAccessorArgs<inbox_args.next_compile_time_args_offset()>();
constexpr auto batch_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
constexpr auto rec_args = TensorAccessorArgs<
    replay_mode ? batch_args.next_compile_time_args_offset() : table_args.next_compile_time_args_offset()>();
constexpr uint32_t rank_page_bytes = rank_page_words * 4;
constexpr uint32_t packet_slot_bytes = slot_bytes(rows_per_packet, row_bytes);
constexpr uint32_t row_data_offset = slot_rows_offset(rows_per_packet);

// Every core of the op joins the startup barrier.
void initialize_worker() {
    const uint32_t go_addr = get_common_arg_val<uint32_t>(DispatchRuntimeArgs::arrived_semaphore);
    const uint32_t barrier_addr = get_common_arg_val<uint32_t>(DispatchRuntimeArgs::barrier_semaphore);
    const uint32_t barrier_core_x = get_arg_val<uint32_t>(WorkerRuntimeArgs::barrier_x);
    const uint32_t barrier_core_y = get_arg_val<uint32_t>(WorkerRuntimeArgs::barrier_y);
    const uint32_t ctrl = get_write_ptr(cb_ctrl);
    auto* wgo = addr_to_l1_ptr(get_semaphore(worker_go_semaphore));
    if constexpr (class_parity == 0) {  // one barrier member a core
        Noc noc;
        noc.async_write_zeros(CoreLocalMem<uint32_t>(ctrl), kControlBufferBytes);
        noc.write_zeros_l1_barrier();
        if constexpr (sequence_stamps) {  // no stale stamp in the landing pool (before the barrier: nothing lands
                                          // before every chip passed it)
            const uint32_t pb = align64(get_write_ptr(cb_pool));
            for (uint32_t c = 0; c < hop_class_count; ++c) {
                for (uint32_t s = 0; s < pool; ++s) {
                    clear_sequence_stamps(
                        pb + pool_offset(c, s, pool, packet_slot_bytes), row_data_offset, row_bytes, rows_per_packet);
                }
            }
        }
        noc_semaphore_inc(get_noc_addr(barrier_core_x, barrier_core_y, barrier_addr), 1);
        noc_async_atomic_barrier();
        if (get_arg_val<uint32_t>(WorkerRuntimeArgs::planner_index) == 0) {  // planner 0 (this core): every core
                                                                             // is in: release all
            auto* count_in = addr_to_l1_ptr(barrier_addr);
            noc_semaphore_wait_min(count_in, core_count);
            noc_semaphore_set(count_in, 0);
            for (uint32_t i = 0; i < core_count; ++i) {
                noc_semaphore_inc(
                    get_noc_addr(
                        get_common_arg_val<uint32_t>(
                            coordinate_args_base + CoreCoordinateArgs::words * (planner_count + i)),
                        get_common_arg_val<uint32_t>(
                            coordinate_args_base + CoreCoordinateArgs::words * (planner_count + i) + 1),
                        go_addr),
                    1);
            }
            noc_async_atomic_barrier();
        }
        auto* go = addr_to_l1_ptr(go_addr);
        noc_semaphore_wait_min(go, 1);
        noc_semaphore_set(go, 0);
        {  // the TRISCs' release: no plan of an earlier call may read as this call's
            const uint32_t pl0 = align64(get_write_ptr(worker_plan_cb));
            for (uint32_t i = 0; i < worker_plan_slots; ++i) {
                reinterpret_cast<volatile tt_l1_ptr PacketPlanHeader*>(pl0 + i * plan_slot_bytes(rows_per_packet))
                    ->packet_sequence = 0;
            }
            {  // the origin params and rings (worker_origin.hpp): not ready, empty
                auto* ob = addr_to_l1_ptr(pl0 + origin_offset);
                reinterpret_cast<volatile tt_l1_ptr OriginRoutingParameters*>(ob)->ready = 0;
                for (uint32_t r = 0; r < kOriginRings; ++r) {
                    for (uint32_t w = 0; w < kOriginRingHeader / 4; ++w) {
                        ob[(kOriginParamsBytes + r * kOriginRingBytes) / 4 + w] = 0;
                    }
                }
            }
            cb_reserve_back(worker_plan_cb, 1);
            cb_push_back(worker_plan_cb, 1);
        }
        *wgo = 1;
    } else {
        while (*wgo == 0) {
        }
    }
}

struct WorkerBuffers {
    const uint32_t ctrl = get_write_ptr(cb_ctrl);
    volatile tt_l1_ptr SenderControl* sender_control = reinterpret_cast<volatile tt_l1_ptr SenderControl*>(ctrl);
    volatile tt_l1_ptr WorkerControl* worker_control = reinterpret_cast<volatile tt_l1_ptr WorkerControl*>(ctrl);
    const uint32_t local_chip_index = get_arg_val<uint32_t>(WorkerRuntimeArgs::chip_index);
    const uint32_t stage_base = align64(get_write_ptr(cb_stage));
    // (the plan CB's base: its write pointer moved one page with the release, which BRISC pushed)
    const uint32_t plan_base = align64(get_write_ptr(worker_plan_cb)) - (class_parity == 0 ? 64 : 0);
    const uint32_t local_chip_mask = 1u << local_chip_index;
    // this RISC's region of the rank CB: the run bases, then one rank page a row of a landing slot
    const uint32_t rank_l1 =
        align64(get_write_ptr(rank_cb)) +
        class_parity * (1 + (rows_per_packet > kCopyBatchRows ? rows_per_packet : kCopyBatchRows)) * rank_page_bytes;
    const volatile tt_l1_ptr uint32_t* run_bases = addr_to_l1_ptr(rank_l1);
    decltype(TensorAccessor(output_args, 0u, 0u)) output{
        output_args, get_common_arg_val<uint32_t>(DispatchRuntimeArgs::output), row_bytes};
    decltype(TensorAccessor(rank_args, 0u, 0u)) rank_table{
        rank_args, get_common_arg_val<uint32_t>(DispatchRuntimeArgs::rank_table), rank_page_bytes};
    // Read rank-table page zero before translating any row into a compact output page.
    void load_run_bases() const {
        noc_async_read(rank_table.get_noc_addr(0), rank_l1, rank_page_bytes);
        noc_async_read_barrier();
    }

    // publish n slots of producer p, class c to TX at (x, y): its slot word, class word, then the total
    void publish_to(uint32_t x, uint32_t y, uint32_t p, uint32_t c, uint32_t n) const {
        noc_semaphore_inc(
            get_noc_addr(x, y, reinterpret_cast<uint32_t>(&sender_control->published_by_producer[p][c])), n);
        noc_semaphore_inc(get_noc_addr(x, y, reinterpret_cast<uint32_t>(&sender_control->published_by_class[c])), n);
        noc_semaphore_inc(get_noc_addr(x, y, reinterpret_cast<uint32_t>(&sender_control->total_published)), n);
    }
};

struct ForwardedPackets {
    const WorkerBuffers& buffers;
    const uint32_t incoming_direction = get_arg_val<uint32_t>(WorkerRuntimeArgs::incoming_direction);
    const uint32_t worker_index = get_arg_val<uint32_t>(WorkerRuntimeArgs::worker_index);
    const uint32_t producer_index =
        get_arg_val<uint32_t>(WorkerRuntimeArgs::producer_index);  // this worker's producer index on the TX cores
    const uint32_t active_direction_mask =
        get_arg_val<uint32_t>(WorkerRuntimeArgs::active_directions);  // bit td: TX(td, l) exists
    uint32_t sender_x[kMeshDirections];
    uint32_t sender_y[kMeshDirections];
    const uint32_t pool_base = align64(get_write_ptr(cb_pool));
    uint32_t processed[hop_class_count]{};
    uint32_t published_slots[kMeshDirections][hop_class_count]{};
    uint32_t open_entry_count[kMeshDirections][hop_class_count]{};
    bool received_end[hop_class_count]{};
    uint32_t landed[hop_class_count]{};  // slots freed (landed, stamps cleared, credit owed), in pool order
    void load_sender_coordinates() {
        for (uint32_t outgoing_direction = 0; outgoing_direction < kMeshDirections; ++outgoing_direction) {
            sender_x[outgoing_direction] = get_arg_val<uint32_t>(
                WorkerRuntimeArgs::sender_coordinates + CoreCoordinateArgs::words * outgoing_direction +
                CoreCoordinateArgs::x);
            sender_y[outgoing_direction] = get_arg_val<uint32_t>(
                WorkerRuntimeArgs::sender_coordinates + CoreCoordinateArgs::words * outgoing_direction +
                CoreCoordinateArgs::y);
        }
    }

    static bool serves_class(uint32_t hop_class) { return hop_class % kDataMovementRiscs == class_parity; }
    uint32_t open_slot(uint32_t outgoing_direction, uint32_t c) {
        return buffers.stage_base + stage_offset(
                                        outgoing_direction,
                                        incoming_direction,
                                        c,
                                        published_slots[outgoing_direction][c] % stage_depth(c, stage),
                                        hop_class_count,
                                        stage,
                                        packet_slot_bytes);
    }

    void publish_signal(uint32_t outgoing_direction, uint32_t c, uint32_t n) {
        buffers.publish_to(sender_x[outgoing_direction], sender_y[outgoing_direction], producer_index, c, n);
    }

    // close the open slot of (td, c) (its rows and entries must already be visible)
    void close_slot(uint32_t outgoing_direction, uint32_t c) {
        auto* h = addr_to_l1_ptr(open_slot(outgoing_direction, c));
        h[kHeaderEntryCount] = open_entry_count[outgoing_direction][c];
        h[kHeaderHopClass] = c;
        h[kHeaderEndFlag] = 0;
        open_entry_count[outgoing_direction][c] = 0;
        ++published_slots[outgoing_direction][c];
    }

    void publish_partials(uint32_t c_only) {  // c_only = G: every class
        for (uint32_t outgoing_direction = 0; outgoing_direction < kMeshDirections; ++outgoing_direction) {
            for (uint32_t c = 1; c < hop_class_count; ++c) {
                if (serves_class(c - 1) && (c_only == hop_class_count || c == c_only) &&
                    open_entry_count[outgoing_direction][c] != 0) {
                    close_slot(outgoing_direction, c);
                    publish_signal(outgoing_direction, c, 1);
                }
            }
        }
    }

    // Count one freed landing slot. The sender forwards the cumulative count to the upstream port.
    void owe_credit(uint32_t c) {
        noc_semaphore_inc(
            get_noc_addr(
                sender_x[incoming_direction],
                sender_y[incoming_direction],
                reinterpret_cast<uint32_t>(&buffers.sender_control->owed_credits[worker_index][c])),
            1);
        noc_semaphore_inc(
            get_noc_addr(
                sender_x[incoming_direction],
                sender_y[incoming_direction],
                reinterpret_cast<uint32_t>(&buffers.sender_control->total_owed_credits)),
            1);
    }

    // Check every outgoing direction before consuming the packet so all of its onward copies fit.
    bool has_staging_space(uint32_t c, const volatile tt_l1_ptr PacketPlanHeader* packet_plan) const {
        // capacity: copies a port gets from this slot (the TRISC's plan)
        bool fits = true;
        for (uint32_t outgoing_direction = 0; outgoing_direction < kMeshDirections && fits; ++outgoing_direction) {
            const uint32_t need = packet_plan->rows_per_direction[outgoing_direction];
            if (need == 0) {
                continue;
            }
            if (c + 1 >= hop_class_count) {
                fits = false;  // (cannot happen: G bounds every generation + 1; the host sizes it from the span
                               // tables)
                break;
            }
            const uint32_t waiting = published_slots[outgoing_direction][c + 1] -
                                     buffers.worker_control->freed_forward_slots[outgoing_direction][c + 1];
            const uint32_t total = open_entry_count[outgoing_direction][c + 1] + need;
            const uint32_t slots_needed = waiting + total / rows_per_packet + (total % rows_per_packet ? 1 : 0);
            fits = slots_needed <= stage_depth(c + 1, stage);
        }
        return fits;
    }

    // Try one ready packet from each assigned class, deepest first. Return true if any packet was consumed.
    bool forward_ready_packets() {
        bool progress = false;
        for (uint32_t cj = 0; cj < hop_class_count; ++cj) {
            const uint32_t c = hop_class_count - 1 - cj;
            if (!serves_class(c)) {
                continue;
            }
            auto* packet_plan = reinterpret_cast<volatile tt_l1_ptr PacketPlanHeader*>(
                buffers.plan_base + pool_offset(c, processed[c] % pool, pool, 1) * plan_slot_bytes(rows_per_packet));
            if (packet_plan->packet_sequence !=
                processed[c] + 1) {  // (the TRISC has seen the packet land and planned it)
                continue;
            }
            local_semaphore::fence();
            const uint32_t slot_l1 = pool_base + pool_offset(c, processed[c] % pool, pool, packet_slot_bytes);
            auto* h = addr_to_l1_ptr(slot_l1);
            if (h[kHeaderEndFlag]) {
                if (c + 1 < hop_class_count) {
                    publish_partials(c + 1);  // (rows already visible: every slot ends with a barrier)
                    noc_async_atomic_barrier();
                    for (uint32_t outgoing_direction = 0; outgoing_direction < kMeshDirections; ++outgoing_direction) {
                        if (active_direction_mask >> outgoing_direction & 1) {
                            noc_semaphore_inc(
                                get_noc_addr(
                                    sender_x[outgoing_direction],
                                    sender_y[outgoing_direction],
                                    reinterpret_cast<uint32_t>(&buffers.sender_control->finished_producers[c + 1])),
                                1);
                        }
                    }
                }
                received_end[c] = true;
                ++processed[c];
                if constexpr (!kDeferLanding) {
                    free_slot(c, slot_l1, 0);
                }
                progress = true;
                continue;
            }
            const uint32_t n = h[kHeaderEntryCount];
            ASSERT(n <= rows_per_packet);  // (producers close a slot at B entries; the arrays below hold B)
            auto* ents = addr_to_l1_ptr(slot_l1 + kSlotHeaderBytes);
            if (!has_staging_space(c, packet_plan)) {
                continue;  // skip this class this round; never wait on it
            }
            uint32_t e_w0[rows_per_packet];
            uint32_t e_m[rows_per_packet];
            if constexpr (!kDeferLanding) {  // (a deferred landing reads them again from the held slot)
                for (uint32_t i = 0; i < n; ++i) {
                    e_w0[i] = ents[2 * i];
                    e_m[i] = ents[2 * i + 1];
                }
            }
            // the rank pages of the rows this chip needs: issued now, waited for after the onward copies (below), so
            // the DRAM round trip overlaps them
            // (one read a block: a slot's rows mostly come from a few blocks; landing_pages[i]: row i's page in the CB)
            uint32_t landing_pages[rows_per_packet];
            if constexpr (!kDeferLanding) {
                issue_rank_reads(e_w0, e_m, n, landing_pages);
            }
            // the rows
            noc_async_write_set_trid(kCopyTrid);  // (the copies: waited for below by their own id)
            uint32_t to_publish[4] = {0, 0, 0, 0};
            const uint32_t cc = c + 1;
            for (uint32_t i = 0; i < n; ++i) {  // (the TRISC's plan: the NoC writes and the onward entries only)
                const auto& row_route = reinterpret_cast<volatile tt_l1_ptr RowRoute*>(packet_plan + 1)[i];
                const uint32_t directions = row_route.directions;
                const uint32_t m = ents[2 * i + 1];
                const uint32_t src = slot_l1 + row_data_offset + i * row_bytes;
                const uint32_t outgoing_count = directions & kDirectionMask;
                for (uint32_t o = 0; o < outgoing_count; ++o) {
                    const uint32_t outgoing_direction = (directions >> direction_shift(o)) & kDirectionMask;
                    const uint32_t dst = open_slot(outgoing_direction, cc);
                    const uint32_t j = open_entry_count[outgoing_direction][cc];
                    auto* de = addr_to_l1_ptr(dst + kSlotHeaderBytes);
                    de[2 * j] = row_route.routing_entries[o];
                    de[2 * j + 1] = m;
                    noc_async_write(src, get_noc_addr(dst + row_data_offset + j * row_bytes), row_bytes);
                    if (++open_entry_count[outgoing_direction][cc] == rows_per_packet) {
                        close_slot(outgoing_direction, cc);
                        ++to_publish[outgoing_direction];
                    }
                }
            }
            if constexpr (kDeferLanding) {
                // the onward slots go to TX now; the landing waits (land_one), the slot stays held until then
                noc_async_write_barrier_with_trid(kCopyTrid);
                noc_async_write_set_trid(0);
                publish_full(to_publish, c + 1);
                ++processed[c];
                progress = true;
                continue;
            }
            write_landings(slot_l1, e_w0, e_m, n, landing_pages);
            // The onward copies must land before their slots are published; the landing writes need only have left
            // this slot (it is freed next): their DRAM acks are waited for once, at the end, not once a packet.
            noc_async_write_barrier_with_trid(kCopyTrid);
            noc_async_write_flushed_with_trid(kLandingTrid);
            noc_async_write_set_trid(0);
            publish_full(to_publish, c + 1);
            ++processed[c];
            free_slot(c, slot_l1, n);  // (after the write barrier: every copy out of the slot is done)
            progress = true;
        }
        return progress;
    }

    void publish_full(const uint32_t* to_publish, uint32_t c) {
        for (uint32_t outgoing_direction = 0; outgoing_direction < kMeshDirections; ++outgoing_direction) {
            if (to_publish[outgoing_direction]) {
                publish_signal(outgoing_direction, c, to_publish[outgoing_direction]);
            }
        }
    }

    // the rank pages of the rows this chip needs (read id kRankTrid; one read a block: a slot's rows mostly come from a
    // few blocks); landing_pages[i]: row i's page in the CB (1-based: page 0 holds the run bases)
    void issue_rank_reads(const uint32_t* e_w0, const uint32_t* e_m, uint32_t n, uint32_t* landing_pages) const {
        noc_async_read_set_trid(kRankTrid);  // (waited for by id: not behind this RISC's origin row reads)
        uint32_t last_blk = ~0u;
        uint32_t pages = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (e_m[i] & buffers.local_chip_mask) {
                const uint32_t blk = entry_row(e_w0[i]) / stripe;
                if (blk != last_blk) {
                    noc_async_read(
                        buffers.rank_table.get_noc_addr(1 + blk),
                        buffers.rank_l1 + (1 + pages) * rank_page_bytes,
                        rank_page_bytes);
                    last_blk = blk;
                    ++pages;
                }
                landing_pages[i] = pages;
            }
        }
        noc_async_read_set_trid(0);
    }

    // wait for the rank pages, then write this chip's rows of the slot to their compact pages (write id kLandingTrid,
    // left set: the caller flushes it)
    void write_landings(
        uint32_t slot_l1, const uint32_t* e_w0, const uint32_t* e_m, uint32_t n, const uint32_t* landing_pages) const {
        noc_async_read_barrier_with_trid(kRankTrid);
        noc_async_write_set_trid(kLandingTrid);
        for (uint32_t i = 0; i < n; ++i) {
            if (e_m[i] & buffers.local_chip_mask) {
                const uint32_t g = entry_row(e_w0[i]);
                const auto* rp = addr_to_l1_ptr(buffers.rank_l1 + landing_pages[i] * rank_page_bytes);
                const uint32_t w = (g % stripe) / 32;
                const uint32_t rank = rp[w] + __builtin_popcount(rp[stripe / 32 + w] & ((1u << (g % 32)) - 1u));
                const uint32_t page = buffers.run_bases[(g / stripe) % chip_count] + rank;
                if (page < output_rows) {
                    noc_async_write(
                        slot_l1 + row_data_offset + i * row_bytes, buffers.output.get_noc_addr(page), row_bytes);
                }
            }
        }
    }

    // free class c's oldest held slot (n rows; 0 for an END): its stamps, then its credit (in pool order)
    void free_slot(uint32_t c, uint32_t slot_l1, uint32_t n) {
        ASSERT(landed[c] < processed[c]);
        if constexpr (sequence_stamps) {
            clear_sequence_stamps(slot_l1, row_data_offset, row_bytes, n);
        }
        ++landed[c];
        owe_credit(c);
    }

    // kDeferLanding: land and free one forwarded slot, the oldest of a class whose whole pool is held (its upstream
    // waits for it) or, if only_full is false, of the deepest class holding one; true if one was freed
    bool land_one(bool only_full) {
        if constexpr (!kDeferLanding) {
            return false;
        }
        for (uint32_t k = 0; k < 2 * hop_class_count; ++k) {
            const uint32_t c = hop_class_count - 1 - k % hop_class_count;
            const uint32_t held = processed[c] - landed[c];
            if (!serves_class(c) || held == 0 || (k < hop_class_count ? held < pool : only_full)) {
                continue;
            }
            const uint32_t slot_l1 = pool_base + pool_offset(c, landed[c] % pool, pool, packet_slot_bytes);
            const auto* h = addr_to_l1_ptr(slot_l1);
            uint32_t n = 0;
            if (!h[kHeaderEndFlag]) {
                n = h[kHeaderEntryCount];
                ASSERT(n <= rows_per_packet);
                const auto* ents = addr_to_l1_ptr(slot_l1 + kSlotHeaderBytes);
                uint32_t e_w0[rows_per_packet];
                uint32_t e_m[rows_per_packet];
                uint32_t landing_pages[rows_per_packet];
                for (uint32_t i = 0; i < n; ++i) {
                    e_w0[i] = ents[2 * i];
                    e_m[i] = ents[2 * i + 1];
                }
                issue_rank_reads(e_w0, e_m, n, landing_pages);
                write_landings(slot_l1, e_w0, e_m, n, landing_pages);
                noc_async_write_flushed_with_trid(kLandingTrid);
                noc_async_write_set_trid(0);
            }
            free_slot(c, slot_l1, n);
            return true;
        }
        return false;
    }

    // Each assigned class must have received END and every outgoing staging slot must be back from its sender.
    bool drained() const {
        for (uint32_t c = 0; c < hop_class_count; ++c) {
            if (serves_class(c) && (!received_end[c] || landed[c] != processed[c])) {
                return false;
            }
        }
        for (uint32_t outgoing_direction = 0; outgoing_direction < kMeshDirections; ++outgoing_direction) {
            for (uint32_t c = 1; c < hop_class_count; ++c) {
                if (!serves_class(c - 1)) {
                    continue;
                }
                if (open_entry_count[outgoing_direction][c] != 0 ||
                    published_slots[outgoing_direction][c] !=
                        buffers.worker_control->freed_forward_slots[outgoing_direction][c]) {
                    return false;
                }
            }
        }
        return true;
    }

    void notify_sender_finished() {
        noc_async_atomic_barrier();  // every credit owed is in TX(incoming_direction, l)'s word before it hears this
                                     // worker is done
        noc_semaphore_inc(
            get_noc_addr(
                sender_x[incoming_direction],
                sender_y[incoming_direction],
                reinterpret_cast<uint32_t>(&buffers.sender_control->finished_workers)),
            1);
        noc_async_atomic_barrier();
    }
};

struct OriginRows {
    const WorkerBuffers& buffers;
    static constexpr uint32_t kPortCount = kMeshDirections * kMaxLinks;
    const uint32_t planner_index = get_arg_val<uint32_t>(WorkerRuntimeArgs::planner_index);
    const uint32_t active_port_mask =
        get_arg_val<uint32_t>(WorkerRuntimeArgs::active_ports);  // bit q = d * L + l: TX(d, l) exists
    uint32_t port_sender_x[kPortCount];
    uint32_t port_sender_y[kPortCount];  // the TX core of each port
    void load_sender_coordinates() {
        for (uint32_t q = 0; q < kPortCount; ++q) {
            port_sender_x[q] = get_arg_val<uint32_t>(
                WorkerRuntimeArgs::port_coordinates + CoreCoordinateArgs::words * q + CoreCoordinateArgs::x);
            port_sender_y[q] = get_arg_val<uint32_t>(
                WorkerRuntimeArgs::port_coordinates + CoreCoordinateArgs::words * q + CoreCoordinateArgs::y);
        }
    }
    const uint32_t origin_base = buffers.plan_base + origin_offset;
    volatile tt_l1_ptr OriginRoutingParameters* routing_params =
        reinterpret_cast<volatile tt_l1_ptr OriginRoutingParameters*>(origin_base);
    decltype(TensorAccessor(input_args, 0u, 0u)) input{
        input_args, get_common_arg_val<uint32_t>(DispatchRuntimeArgs::input), row_bytes};
    uint32_t slot_base = 0;
    uint32_t local_owner = 0;  // (this chip's owner index: from the params)
    uint32_t published_slots[kPortCount]{};
    // slots closed (full; their header written): published once their row reads (read id kOriginTrid + q) landed
    uint32_t closed_slots[kPortCount]{};
    uint32_t open_slot_rows[kPortCount]{};
    uint32_t open_slot_address(uint32_t q) {
        return buffers.stage_base + origin_slot_off(
                                        q,
                                        closed_slots[q] % origin_stage_depth,
                                        hop_class_count,
                                        stage,
                                        origin_stage_depth,
                                        packet_slot_bytes);
    }

    void close_open_slot(uint32_t q) {  // close q's open slot (published once its reads landed)
        auto* h = addr_to_l1_ptr(open_slot_address(q));
        h[kHeaderEntryCount] = open_slot_rows[q];
        h[kHeaderHopClass] = 0;
        h[kHeaderEndFlag] = 0;
        open_slot_rows[q] = 0;
        ++closed_slots[q];
    }
    void publish_closed_slots(uint32_t q) {  // (their reads must have landed)
        if (closed_slots[q] != published_slots[q]) {
            buffers.publish_to(
                port_sender_x[q], port_sender_y[q], planner_index, 0, closed_slots[q] - published_slots[q]);
            published_slots[q] = closed_slots[q];
        }
    }
    // publish the closed slots of every port whose row reads have all landed
    void publish_landed_slots() {
        for (uint32_t q = 0; q < kPortCount; ++q) {
            if (closed_slots[q] != published_slots[q] &&
                ncrisc_noc_read_with_transaction_id_flushed(noc_index, kOriginTrid + q)) {
                publish_closed_slots(q);
            }
        }
    }

    // a row for port q into its open class-0 slot (entry words e1, e2; local row `local`); false: no free slot
    bool place(uint32_t q, uint32_t e1, uint32_t e2, uint32_t local) {
        if (open_slot_rows[q] == 0 &&
            closed_slots[q] - buffers.worker_control->freed_origin_slots[q] >= origin_stage_depth) {
            return false;  // (head of line: this port's slots wait for TX)
        }
        const uint32_t dst = open_slot_address(q);
        auto* de = addr_to_l1_ptr(dst + kSlotHeaderBytes);
        de[2 * open_slot_rows[q]] = e1;
        de[2 * open_slot_rows[q] + 1] = e2;
        noc_async_read_set_trid(kOriginTrid + q);
        noc_async_read(
            input.get_noc_addr(slot_base + local), dst + row_data_offset + open_slot_rows[q] * row_bytes, row_bytes);
        noc_async_read_set_trid(0);
        if (++open_slot_rows[q] == rows_per_packet) {
            close_open_slot(q);  // (published by publish_landed_slots once its reads land)
        }
        return true;
    }

    // local copies (BRISC): kCopyBatchRows rows through the row CB, DRAM -> L1 -> DRAM over the NoC
    const uint32_t row_buffer_address = align64(get_write_ptr(row_cb));
    uint32_t copy_rows[kCopyBatchRows];
    uint32_t copies = 0;
    // Use the rank pages to place the batched local rows, then flush the writes before reusing their L1 buffer.
    void flush_copies() {
        uint32_t c_pg[kCopyBatchRows];
        uint32_t last_lb = ~0u;
        uint32_t pages = 0;
        for (uint32_t i = 0; i < copies; ++i) {
            noc_async_read(input.get_noc_addr(slot_base + copy_rows[i]), row_buffer_address + i * row_bytes, row_bytes);
            // (local row lb * stripe + r is global row (local_owner + lb * N) * stripe + r; one rank page read a block)
            if (copy_rows[i] / stripe != last_lb) {
                last_lb = copy_rows[i] / stripe;
                ++pages;
                noc_async_read(
                    buffers.rank_table.get_noc_addr(1 + local_owner + last_lb * chip_count),
                    buffers.rank_l1 + pages * rank_page_bytes,
                    rank_page_bytes);
            }
            c_pg[i] = pages;
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < copies; ++i) {
            const auto* rp = addr_to_l1_ptr(buffers.rank_l1 + c_pg[i] * rank_page_bytes);
            const uint32_t r = copy_rows[i] % stripe;
            const uint32_t w = r / 32;
            const uint32_t page = buffers.run_bases[local_owner] + rp[w] +
                                  __builtin_popcount(rp[stripe / 32 + w] & ((1u << (r % 32)) - 1u));
            if (page < output_rows) {  // (a buffer too small for the plan loses rows, never writes past itself)
                noc_async_write(row_buffer_address + i * row_bytes, buffers.output.get_noc_addr(page), row_bytes);
            }
        }
        noc_async_writes_flushed();  // (the buffers are reused next)
        copies = 0;
    }

    void copy(uint32_t local) {
        copy_rows[copies++] = local;
        if (copies == kCopyBatchRows) {
            flush_copies();
        }
    }

    // Return false when the outgoing port is full so the caller retries this entry before advancing the ring.
    bool place_entry(const volatile tt_l1_ptr OriginEntry& entry) {
        const uint32_t flags = entry.port_and_flags;
        // A recording visits both streams. Live routing and replay already select the requested part.
        if constexpr (replay_mode == kRecordRoutes && part != kAllRows) {
            if (((flags & kOriginRest) != 0) != (part == kRestRows)) {
                return true;
            }
        }
        if (flags & kOriginKindCopy) {
            copy(entry.local_row);
            return true;
        }
        return place(flags & kOriginPortMask, entry.routing_word, entry.destination_mask, entry.local_row);
    }

    bool origin_ready = false;
    bool origin_done = false;
    bool invalid_batch_index =
        false;  // (core 0's BRISC, which writes the record's header: this call's batch user is out of range)
    uint32_t consumed[kRoutingTriscs]{};
    // record / replay of this RISC's stream (worker_origin.hpp): recorder 2 pi + class_parity
    decltype(TensorAccessor(rec_args, 0u, 0u)) rec{
        rec_args, replay_mode ? get_common_arg_val<uint32_t>(DispatchRuntimeArgs::replay_buffer) : 0, kReplayPageBytes};
    const uint32_t rec_l1 = replay_mode ? align64(get_write_ptr(record_cb)) : 0;
    const uint32_t rbatch = rec_l1 + kReplayPageBytes +
                            class_parity * kRecordBatchEntries * sizeof(OriginEntry);  // this RISC's batch of entries
    // (a recording's REST entries: their own batch, filled from its end; the stream runs down from the recorder's
    // end, so a replay of one part reads only that part's entries)
    const uint32_t rbatch_r =
        rec_l1 + kReplayPageBytes + (kDataMovementRiscs + class_parity) * kRecordBatchEntries * sizeof(OriginEntry);
    const uint32_t rr = kDataMovementRiscs * planner_index + class_parity;
    static constexpr uint32_t recorder_entry_capacity =
        recorder_capacity(owner_blocks_max * stripe, kDataMovementRiscs* planner_count);
    const uint32_t rbase = kReplayEntriesPerPage + rr * recorder_entry_capacity;
    uint64_t record_entry_address(uint32_t e) {
        return rec.get_noc_addr(e / kReplayEntriesPerPage) + (e % kReplayEntriesPerPage) * sizeof(OriginEntry);
    }

    void transfer_record_entries(
        bool write, uint32_t e, uint32_t l1, uint32_t n) {  // n entries at entry e <-> L1, by page
        while (n != 0) {
            const uint32_t k = std::min(n, kReplayEntriesPerPage - e % kReplayEntriesPerPage);
            if (write) {
                noc_async_write(l1, record_entry_address(e), k * sizeof(OriginEntry));
            } else {
                noc_async_read(record_entry_address(e), l1, k * sizeof(OriginEntry));
            }
            e += k;
            l1 += k * sizeof(OriginEntry);
            n -= k;
        }
    }

    uint32_t rec_n = 0;
    uint32_t rec_inb = 0;
    uint32_t rec_rn = 0;
    uint32_t rec_rinb = 0;  // prefix (ALL: non-REST) and REST streams
    bool rec_over = false;
    void record_entry(const volatile tt_l1_ptr OriginEntry* e) {  // (a consumed ring entry)
        if (rec_n + rec_rn >= recorder_entry_capacity) {
            rec_over = true;
            return;
        }
        const bool rest = (e->port_and_flags & kOriginRest) != 0;
        auto* b = reinterpret_cast<volatile tt_l1_ptr OriginEntry*>(
            rest ? rbatch_r + (kRecordBatchEntries - 1 - rec_rinb) * sizeof(OriginEntry)
                 : rbatch + rec_inb * sizeof(OriginEntry));
        b->port_and_flags = e->port_and_flags;
        b->routing_word = e->routing_word;
        b->destination_mask = e->destination_mask;
        b->local_row = e->local_row;
        if (rest) {
            ++rec_rn;
            if (++rec_rinb == kRecordBatchEntries) {
                transfer_record_entries(true, rbase + recorder_entry_capacity - rec_rn, rbatch_r, rec_rinb);
                noc_async_write_barrier();
                rec_rinb = 0;
            }
            return;
        }
        ++rec_n;
        if (++rec_inb == kRecordBatchEntries) {
            transfer_record_entries(true, rbase + rec_n - rec_inb, rbatch, rec_inb);
            noc_async_write_barrier();  // (the batch is reused)
            rec_inb = 0;
        }
    }

    bool use_replay = false;
    uint32_t replay_index = 0;
    uint32_t replay_count = 0;
    uint32_t batch_begin = 0;
    uint32_t batch_end = 0;
    // the record's prefix and REST stream lengths; a replay takes the prefix (PREFIX, ALL), then REST (REST, ALL)
    uint32_t replay_prefix_entries = 0;
    uint32_t replay_rest_entries = 0;
    uint32_t batch_skew = 0;
    uint32_t replay_entry_index(uint32_t i) {  // replay position i -> entry index
        return i < replay_prefix_entries
                   ? rbase + i
                   : rbase + recorder_entry_capacity - replay_rest_entries + (i - replay_prefix_entries);
    }

    // one round of this RISC's rings: rows while their ports have a free class-0 slot (a full port stops its ring
    // until TX frees one: never wait here, forwarding comes first); true if anything moved
    bool place_ready_rows(uint32_t budget) {
        if (origin_done) {
            return false;
        }
        publish_landed_slots();
        if (!origin_ready) {
            if (routing_params->ready == 0) {
                return false;
            }
            local_semaphore::fence();
            slot_base = routing_params->cache_slot_base;
            local_owner = routing_params->owner_index;
            if constexpr (replay_mode == kReplayRoutes) {
                use_replay = routing_params->replay != 0;
                if (use_replay) {
                    const auto* summary =
                        reinterpret_cast<volatile tt_l1_ptr RecorderSummary*>(rec_l1 + recorder_summary_offset(rr));
                    replay_prefix_entries = part == kRestRows ? 0 : summary->prefix_entries;
                    replay_rest_entries = summary->rest_entries;
                    replay_count = replay_prefix_entries + (part == kPrefixRows ? 0 : replay_rest_entries);
                }
            }
            origin_ready = true;
        }
        bool moved = false;
        bool input_drained = true;
        if (use_replay) {  // the recorded stream instead of the rings (the TRISCs route nothing)
            while (budget != 0 && replay_index != replay_count) {
                if (replay_index == batch_end) {
                    // a DRAM read lands at the same offset within 64 B as its source: the REST stream starts at any
                    // entry, so read from the 64 B-aligned entry below and skip the first `skew` entries
                    const uint32_t first = replay_entry_index(replay_index);
                    const uint32_t skew = first % (64 / sizeof(OriginEntry));
                    const uint32_t stream_end =
                        replay_index < replay_prefix_entries ? replay_prefix_entries : replay_count;
                    const uint32_t batch_size = std::min(stream_end - replay_index, kRecordBatchEntries - skew);
                    transfer_record_entries(false, first - skew, rbatch, batch_size + skew);
                    noc_async_read_barrier();
                    batch_skew = skew;
                    batch_begin = replay_index;
                    batch_end = replay_index + batch_size;
                }
                const auto* e = reinterpret_cast<volatile tt_l1_ptr OriginEntry*>(
                    rbatch + (batch_skew + replay_index - batch_begin) * sizeof(OriginEntry));
                if (!place_entry(*e)) {
                    break;
                }
                ++replay_index;
                --budget;
                moved = true;
            }
            input_drained = replay_index == replay_count;
        } else {
            for (uint32_t t = 0; t < kRoutingTriscs; ++t) {
                auto* rh = addr_to_l1_ptr(origin_base + origin_ring_offset(t, class_parity));
                const bool fin = rh[kOriginFin] != 0;
                local_semaphore::fence();
                const uint32_t prod = rh[kOriginProduced];
                local_semaphore::fence();
                while (consumed[t] != prod && budget != 0) {
                    const auto* e =
                        reinterpret_cast<volatile tt_l1_ptr OriginEntry*>(rh + kOriginRingHeader / sizeof(uint32_t)) +
                        consumed[t] % kOriginRingN;
                    if (!place_entry(*e)) {
                        break;
                    }
                    if constexpr (replay_mode == kRecordRoutes) {
                        record_entry(e);
                    }
                    ++consumed[t];
                    --budget;
                    moved = true;
                }
                rh[kOriginConsumed] = consumed[t];
                input_drained = input_drained && fin && consumed[t] == prod;
            }
        }
        if (input_drained) {  // every row of this RISC's ports placed: the partial slots, then done(0) to those ports
            finish_origin_rows();
            moved = true;
        }
        return moved;
    }

    // Publish the final partial slots before signaling that this producer has finished class zero.
    void finish_origin_rows() {
        flush_copies();
        noc_async_read_barrier();
        for (uint32_t q = 0; q < kPortCount; ++q) {
            if ((active_port_mask >> q & 1) && origin_risc(q, planner_index) == class_parity &&
                open_slot_rows[q] != 0) {
                close_open_slot(q);
            }
            publish_closed_slots(q);
        }
        noc_async_atomic_barrier();  // every publish is in before done(0)
        for (uint32_t q = 0; q < kPortCount; ++q) {
            if ((active_port_mask >> q & 1) && origin_risc(q, planner_index) == class_parity) {
                noc_semaphore_inc(
                    get_noc_addr(
                        port_sender_x[q],
                        port_sender_y[q],
                        reinterpret_cast<uint32_t>(&buffers.sender_control->finished_producers[0])),
                    1);
            }
        }
        noc_async_atomic_barrier();
        if constexpr (replay_mode == kRecordRoutes) {  // the rest of the stream, its count, and (core 0's BRISC)
                                                       // the header
            if (rec_inb != 0) {
                transfer_record_entries(true, rbase + rec_n - rec_inb, rbatch, rec_inb);
                noc_async_write_barrier();
            }
            if (rec_rinb != 0) {
                transfer_record_entries(
                    true,
                    rbase + recorder_entry_capacity - rec_rn,
                    rbatch_r + (kRecordBatchEntries - rec_rinb) * sizeof(OriginEntry),
                    rec_rinb);
                noc_async_write_barrier();
            }
            auto* h = addr_to_l1_ptr(rbatch);
            for (uint32_t w = 0; w < sizeof(RecorderSummary) / sizeof(uint32_t); ++w) {
                h[w] = 0;
            }
            auto* summary = reinterpret_cast<volatile tt_l1_ptr RecorderSummary*>(rbatch);
            summary->prefix_entries =
                rec_over ? kRecorderOverflow
                         : rec_n;  // (word 0: the prefix stream, ~0 overflowed; word 1: the REST stream)
            summary->rest_entries = rec_over ? 0u : rec_rn;
            noc_async_write(rbatch, rec.get_noc_addr(0) + recorder_summary_offset(rr), sizeof(RecorderSummary));
            noc_async_write_barrier();
            if (planner_index == 0 && class_parity == 0) {
                auto* header = reinterpret_cast<volatile tt_l1_ptr ReplayHeader*>(rbatch);
                header->recorder_count = kDataMovementRiscs * planner_count;
                header->link_count = link_count;
                header->active_port_mask = active_port_mask;
                header->format_tag =
                    invalid_batch_index ? 0u : kRecMagicPT;  // (a batch user out of range routed nothing: no record)
                header->generation = get_common_arg_val<uint32_t>(DispatchRuntimeArgs::replay_generation);
                noc_async_write(rbatch, rec.get_noc_addr(0), sizeof(ReplayHeader));
                noc_async_write_barrier();
            }
        } else if constexpr (replay_mode == kReplayRoutes) {  // this recorder's line, word 2: 1 replayed, 2 routed
                                                              // (the record
                                                              // kept: a later call may replay it)
            const auto* line = addr_to_l1_ptr(rec_l1 + recorder_summary_offset(rr));
            auto* h = addr_to_l1_ptr(rbatch);
            for (uint32_t w = 0; w < sizeof(RecorderSummary) / sizeof(uint32_t); ++w) {
                h[w] = line[w];
            }
            reinterpret_cast<volatile tt_l1_ptr RecorderSummary*>(h)->status = use_replay ? kReplayed : kRoutedAgain;
            noc_async_write(rbatch, rec.get_noc_addr(0) + recorder_summary_offset(rr), sizeof(RecorderSummary));
            noc_async_write_barrier();
        }
        origin_done = true;
    }

    bool all_slots_pulled() {  // every published class-0 slot of this RISC's ports pulled by TX
        for (uint32_t q = 0; q < kPortCount; ++q) {
            if ((active_port_mask >> q & 1) && origin_risc(q, planner_index) == class_parity &&
                buffers.worker_control->freed_origin_slots[q] != published_slots[q]) {
                return false;
            }
        }
        return true;
    }

    template <typename Inbox>
    void exchange_plan_slices(const Inbox& inbox, uint32_t owner_index, uint32_t inbox_scratch) {
        auto* go = addr_to_l1_ptr(get_semaphore(start_semaphore));
        if (planner_index == 0) {
            if constexpr (!skip_exchange) {
                const auto table = TensorAccessor(
                    table_args, get_common_arg_val<uint32_t>(DispatchRuntimeArgs::plan_table), inbox_slot_bytes);
                noc_async_read(table.get_noc_addr(0), inbox_scratch, 64);  // slot 0's header holds this call's extent
                noc_async_read_barrier();
                const auto* h0 = addr_to_l1_ptr(inbox_scratch);
                const uint32_t active = h0[kPlanTableWordActiveBlocks];
                const uint32_t has_split = h0[kPlanTableWordHasSplit];
                const uint32_t split_block = h0[kPlanTableWordSplitBlock];
                noc_async_read(table.get_noc_addr(owner_index), inbox_scratch, inbox_slot_bytes);
                noc_async_read_barrier();
                auto* h = addr_to_l1_ptr(inbox_scratch);
                h[kPlanTableWordActiveBlocks] = active;
                h[kPlanTableWordHasSplit] = has_split;
                h[kPlanTableWordSplitBlock] = split_block;
                noc_async_write(inbox_scratch, inbox.get_noc_addr(buffers.local_chip_index), inbox_slot_bytes);
                noc_async_write_barrier();
                const uint32_t inbox_sem_addr = get_common_arg_val<uint32_t>(DispatchRuntimeArgs::inbox_semaphore);
                noc_semaphore_wait_min(addr_to_l1_ptr(inbox_sem_addr), chip_count - 1);
                noc_semaphore_inc(get_noc_addr(inbox_sem_addr), 0u - (chip_count - 1));
            }
            for (uint32_t p = 0; p < planner_count; ++p) {
                noc_semaphore_inc(
                    get_noc_addr(
                        get_common_arg_val<uint32_t>(coordinate_args_base + CoreCoordinateArgs::words * p),
                        get_common_arg_val<uint32_t>(coordinate_args_base + CoreCoordinateArgs::words * p + 1),
                        reinterpret_cast<uint32_t>(go)),
                    1);
            }
            noc_async_atomic_barrier();
        }
        noc_semaphore_wait_min(go, 1);
        noc_semaphore_set(go, 0);
    }

    // Replay requires the current generation and port layout, with both entry streams inside each recorder's
    // capacity.
    bool record_matches_plan() const {
        const auto* header = reinterpret_cast<volatile tt_l1_ptr ReplayHeader*>(rec_l1);
        noc_async_read(rec.get_noc_addr(0), rec_l1, kReplayPageBytes);
        noc_async_read_barrier();
        bool ok = !invalid_batch_index && header->format_tag == kRecMagicPT &&
                  header->recorder_count == kDataMovementRiscs * planner_count && header->link_count == link_count &&
                  header->active_port_mask == active_port_mask &&
                  header->generation == get_common_arg_val<uint32_t>(DispatchRuntimeArgs::replay_generation);
        for (uint32_t r = 0; ok && r < kDataMovementRiscs * planner_count; ++r) {  // (prefix ~0: overflowed)
            const auto* summary =
                reinterpret_cast<volatile tt_l1_ptr RecorderSummary*>(rec_l1 + recorder_summary_offset(r));
            ok = summary->prefix_entries <= recorder_entry_capacity &&
                 summary->rest_entries <= recorder_entry_capacity - summary->prefix_entries;
        }
        return ok;
    }

    static constexpr uint32_t kBitmapLineBytes = 64;
    static constexpr uint32_t kWalkerCount = kRoutingTriscs * planner_count;

    // Bitmap lines follow the per-chip headers in L1. Requester masks follow the per-chip summaries.
    struct BitmapScratch {
        uint32_t headers;
        uint32_t summaries;
        uint32_t lines() const { return headers + chip_count * kBitmapLineBytes; }
        uint32_t requester_masks() const { return summaries + chip_count * kPlanTableSummaryWords * sizeof(uint32_t); }
    };

    struct RoutingAssignment {
        Deal deal;
        uint32_t unit_count;
        bool use_summary;
    };

    // Load every chip's header and summary into L1. Both arrays are ready to read on return.
    template <typename Inbox>
    void read_plan_headers(const Inbox& inbox, const BitmapScratch& scratch) const {
        constexpr uint32_t summary_bytes = kPlanTableSummaryWords * sizeof(uint32_t);
        static_assert(
            sizeof(WorkerControl) + kBitmapLineBytes - 1 +
                (kPlanTableMaxDevices * kPlanTableSummaryWords + kMaxRequesterMaskWords) * sizeof(uint32_t) <=
            kControlBufferBytes);
        for (uint32_t chip = 0; chip < chip_count; ++chip) {
            const uint64_t page = inbox.get_noc_addr(chip);
            noc_async_read(page, scratch.headers + chip * kBitmapLineBytes, kBitmapLineBytes);
            noc_async_read(
                page + kPlanTableSummaryOff * sizeof(uint32_t),
                scratch.summaries + chip * summary_bytes,
                summary_bytes);
        }
        noc_async_read_barrier();
    }

    // Count this owner's blocks in [0, block). Consecutive blocks belong to successive chips.
    static uint32_t blocks_owned_before(uint32_t block, uint32_t owner) {
        return block > owner ? (block - owner + chip_count - 1) / chip_count : 0;
    }

    // Divide the selected bitmap groups among the walkers. Store each local TRISC's line range and return
    // the same assignment to the worker that stages those lines.
    RoutingAssignment assign_routing_units(uint32_t owner_index, const BitmapScratch& scratch) {
        constexpr uint32_t words_per_block = stripe / kPlanTableRowsPerWord;
        uint32_t max_owned_blocks = 0;
        bool use_summary = true;
        for (uint32_t chip = 0; chip < chip_count; ++chip) {
            const auto* header = addr_to_l1_ptr(scratch.headers + chip * kBitmapLineBytes);
            const uint32_t owned =
                invalid_batch_index
                    ? 0
                    : std::min(owner_blocks_max, blocks_owned_before(header[kPlanTableWordActiveBlocks], owner_index));
            routing_params->owned_words_by_chip[chip] = owned * words_per_block;
            max_owned_blocks = std::max(max_owned_blocks, owned);
            if (owned && header[kPlanTableWordHasSummary] != kPlanTableSummaryMagic) {
                use_summary = false;
            }
        }
        constexpr uint32_t kMaxHotSplit = 8;
        constexpr uint32_t first_bitmap_word = kPlanTableBitmapOff;
        const uint32_t bitmap_word_end = first_bitmap_word + max_owned_blocks * words_per_block;
        const uint32_t first_group = first_bitmap_word / kBitmapWordsPerGroup;
        const uint32_t group_end = (bitmap_word_end + kBitmapWordsPerGroup - 1) / kBitmapWordsPerGroup;
        uint32_t first_hot_group = group_end;
        bool hot_straddles = false;
        const auto* local_header = addr_to_l1_ptr(scratch.headers + buffers.local_chip_index * kBitmapLineBytes);
        const uint32_t has_split = local_header[kPlanTableWordHasSplit];
        const uint32_t split_block = local_header[kPlanTableWordSplitBlock];
        if (has_split != 0) {
            const uint32_t split_word =
                first_bitmap_word + blocks_owned_before(split_block, owner_index) * words_per_block;
            const uint32_t split_group = split_word / kBitmapWordsPerGroup;
            first_hot_group = std::min(split_group, group_end);
            hot_straddles = split_word % kBitmapWordsPerGroup != 0 && split_group < group_end;
        }
        uint32_t cold_split = 0;
        uint32_t hot_split = kMaxHotSplit;
        {
            const uint32_t cold = first_hot_group - first_group;
            cold_split = cold * 4 <= 2 * kWalkerCount ? 4 : (cold * 2 <= 2 * kWalkerCount ? 2 : 1);
        }
        {  // (the core's line sets: 3 walkers' share at most planner_units)
            const uint32_t candidate_units =
                (first_hot_group - first_group) * cold_split + (group_end - first_hot_group) * hot_split;
            if (kRoutingTriscs * ((candidate_units + kWalkerCount - 1) / kWalkerCount) > planner_units) {
                cold_split = 1;
                hot_split = 1;
            }
        }
        const uint32_t cold_units = (first_hot_group - first_group) * cold_split;
        const uint32_t total_units = cold_units + (group_end - first_hot_group) * hot_split;
        const uint32_t first_work_unit = part == kRestRows && replay_mode != kRecordRoutes ? cold_units : 0;
        const uint32_t end = part == kPrefixRows && replay_mode != kRecordRoutes
                                 ? cold_units + (hot_straddles ? hot_split : 0)
                                 : total_units;
        const uint32_t unit_count = end - first_work_unit;
        const Deal deal{first_work_unit, cold_units, cold_split, hot_split, first_group, first_hot_group};
        uint32_t assigned_units = 0;
        for (uint32_t trisc = 0; trisc < kRoutingTriscs; ++trisc) {
            const uint32_t walker = kRoutingTriscs * planner_index + trisc;
            const uint32_t walker_units = unit_count > walker ? (unit_count - 1 - walker) / kWalkerCount + 1 : 0;
            routing_params->first_line_by_trisc[trisc] = assigned_units;
            routing_params->units_by_trisc[trisc] = walker_units;
            assigned_units += walker_units;
        }
        use_summary = use_summary && assigned_units * kBitmapWordsPerGroup <= kMaxRequesterMaskWords;
        routing_params->first_work_unit = first_work_unit;
        routing_params->cold_unit_count = cold_units;
        routing_params->cold_split = cold_split;
        routing_params->hot_split = hot_split;
        routing_params->first_group = first_group;
        routing_params->first_hot_group = first_hot_group;
        routing_params->first_bitmap_word = first_bitmap_word;
        routing_params->bitmap_word_end = bitmap_word_end;
        routing_params->use_summary = use_summary ? 1 : 0;
        routing_params->has_split = has_split;
        routing_params->split_block = split_block;
        routing_params->active_port_mask = active_port_mask;
        return {deal, unit_count, use_summary};
    }

    // Visit each TRISC's first unit on the first pass and its remaining units on the second.
    // The line index always refers to the unit's position in the complete L1 layout.
    template <typename Visit>
    void visit_bitmap_lines(uint32_t unit_count, bool first_pass, Visit visit) const {
        uint32_t line = 0;
        for (uint32_t trisc = 0; trisc < kRoutingTriscs; ++trisc) {
            const uint32_t walker = kRoutingTriscs * planner_index + trisc;
            for (uint32_t unit = walker; unit < unit_count; unit += kWalkerCount, ++line) {
                const bool first_unit_for_trisc = unit == walker;
                if (first_unit_for_trisc == first_pass) {
                    visit(line, unit);
                }
            }
        }
    }

    // Queue a read of the aligned line containing the group. The caller waits after issuing the batch.
    static void read_bitmap_line(uint64_t page, uint32_t group, uint32_t destination) {
        const uint32_t byte_offset = group * kBitmapWordsPerGroup * sizeof(uint32_t);
        noc_async_read(page + (byte_offset & ~(kBitmapLineBytes - 1)), destination, kBitmapLineBytes);
    }

    static_assert(kPlanTableBitmapOff % kBitmapWordsPerGroup == 0);
    static_assert(kBitmapWordsPerGroup < kPlanTableRowsPerWord);
    // Write one chip mask per bitmap word. Return their union so the caller reads each requesting chip once.
    uint32_t build_requester_masks(
        uint32_t group, const tt_l1_ptr uint32_t* summaries, volatile tt_l1_ptr uint32_t* requester_masks) const {
        const uint32_t first_owner_word = group * kBitmapWordsPerGroup - kPlanTableBitmapOff;
        const uint32_t summary_word = first_owner_word / 32;
        const uint32_t summary_bit = first_owner_word % 32;
        uint32_t requesters[kBitmapWordsPerGroup]{};
        for (uint32_t chip = 0; chip < chip_count; ++chip) {
            const uint32_t owned_words = routing_params->owned_words_by_chip[chip];
            if (owned_words <= first_owner_word) {
                continue;
            }
            const uint32_t valid_words = std::min(owned_words - first_owner_word, kBitmapWordsPerGroup);
            const uint32_t valid = (1u << valid_words) - 1;
            const uint32_t bits = (summaries[chip * kPlanTableSummaryWords + summary_word] >> summary_bit) & valid;
            for (uint32_t word = 0; word < kBitmapWordsPerGroup; ++word) {
                requesters[word] |= ((bits >> word) & 1) << chip;
            }
        }
        uint32_t chips_to_read = 0;
        for (uint32_t word = 0; word < kBitmapWordsPerGroup; ++word) {
            requester_masks[word] = requesters[word];
            chips_to_read |= requesters[word];
        }
        return chips_to_read;
    }

    // Release the TRISCs once their first lines arrive. Publish the remaining lines after the second read barrier.
    template <typename Inbox>
    void stage_bitmap_lines(const Inbox& inbox, const BitmapScratch& scratch, const RoutingAssignment& assignment) {
        const uint32_t lines = scratch.lines();
        const uint32_t requester_masks_address = scratch.requester_masks();
        routing_params->bitmap_lines_address = lines;
        routing_params->requester_masks_address = requester_masks_address;
        routing_params->lines_ready = 0;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            if (assignment.use_summary) {
                uint64_t page[chip_count];
                for (uint32_t chip = 0; chip < chip_count; ++chip) {
                    page[chip] = inbox.get_noc_addr(chip);
                }
                const tt_l1_ptr uint32_t* summaries = reinterpret_cast<const tt_l1_ptr uint32_t*>(scratch.summaries);
                auto* requester_masks = addr_to_l1_ptr(requester_masks_address);
                visit_bitmap_lines(assignment.unit_count, pass == 0, [&](uint32_t line, uint32_t unit) {
                    const uint32_t group = assignment.deal.group(unit);
                    uint32_t chips_to_read =
                        build_requester_masks(group, summaries, requester_masks + line * kBitmapWordsPerGroup);
                    for (; chips_to_read != 0; chips_to_read &= chips_to_read - 1) {
                        const uint32_t chip = __builtin_ctz(chips_to_read);
                        read_bitmap_line(page[chip], group, lines + (line * chip_count + chip) * kBitmapLineBytes);
                    }
                });
            } else {
                for (uint32_t chip = 0; chip < chip_count; ++chip) {
                    const uint64_t page = inbox.get_noc_addr(chip);
                    visit_bitmap_lines(assignment.unit_count, pass == 0, [&](uint32_t line, uint32_t unit) {
                        const uint32_t group = assignment.deal.group(unit);
                        const uint32_t first_owner_word = group * kBitmapWordsPerGroup - kPlanTableBitmapOff;
                        if (routing_params->owned_words_by_chip[chip] > first_owner_word) {
                            read_bitmap_line(page, group, lines + (line * chip_count + chip) * kBitmapLineBytes);
                        }
                    });
                }
            }
            noc_async_read_barrier();
            if (pass == 0) {
                routing_params->lines_ready = 1;
                local_semaphore::fence();
                routing_params->ready = 1;  // (the TRISCs start on their first unit while the rest is read)
            }
        }
        local_semaphore::fence();
        routing_params->lines_ready = ~0u;
    }

    // Set up this core's origin routes before forwarding starts. A matching record lets the data movement RISCs
    // replay entries directly. Otherwise the TRISCs route from the staged bitmap lines.
    void prepare_routing() {
        const auto inbox =
            TensorAccessor(inbox_args, get_common_arg_val<uint32_t>(DispatchRuntimeArgs::inbox), inbox_slot_bytes);
        const uint32_t num_layers = get_common_arg_val<uint32_t>(DispatchRuntimeArgs::layers_per_slot);
        const uint32_t layer_idx = get_common_arg_val<uint32_t>(DispatchRuntimeArgs::layer_index);
        uint32_t slot = get_common_arg_val<uint32_t>(DispatchRuntimeArgs::batch_index);
        if constexpr (has_batch_index) {
            const auto batch =
                TensorAccessor(batch_args, get_common_arg_val<uint32_t>(DispatchRuntimeArgs::batch_index_tensor));
            noc_async_read(batch.get_noc_addr(0), row_buffer_address, sizeof(uint32_t));
            noc_async_read_barrier();
            const uint32_t user = *addr_to_l1_ptr(row_buffer_address);
            invalid_batch_index = user >= slot_count / num_layers;
            slot = invalid_batch_index ? 0 : user * num_layers + layer_idx;
        }
        const uint32_t owner_index =
            sequence_parallel_axis == 0
                ? buffers.local_chip_index
                : (buffers.local_chip_index % mesh_columns) * mesh_rows + buffers.local_chip_index / mesh_columns;
        const uint32_t inbox_scratch = align64(get_write_ptr(inbox_cb));
        exchange_plan_slices(inbox, owner_index, inbox_scratch);
        routing_params->owner_index = owner_index;
        routing_params->cache_slot_base = slot * pages_per_slot;
        if constexpr (replay_mode == kReplayRoutes) {
            if (record_matches_plan()) {
                routing_params->replay = 1;
                local_semaphore::fence();
                routing_params->ready = 1;
                return;
            }
        }

        const BitmapScratch scratch{inbox_scratch, align64(buffers.ctrl + sizeof(WorkerControl))};
        read_plan_headers(inbox, scratch);
        const auto assignment = assign_routing_units(owner_index, scratch);
        routing_params->replay = 0;
        stage_bitmap_lines(inbox, scratch, assignment);
    }
};

void kernel_main() {
    initialize_worker();
    WorkerBuffers buffers;
    buffers.load_run_bases();
    ForwardedPackets forwarded{buffers};
    forwarded.load_sender_coordinates();
    OriginRows origin{buffers};
    origin.load_sender_coordinates();
    if constexpr (class_parity == 0) {
        origin.prepare_routing();
    }

    uint32_t idle = 0;
    while (true) {
        bool forwarded_packet = forwarded.forward_ready_packets();
        forwarded_packet = forwarded.land_one(forwarded_packet) || forwarded_packet;
        const bool placed_rows = origin.place_ready_rows(forwarded_packet ? kOwnRowsBusy : 32);
        if (forwarded_packet || placed_rows) {
            idle = 0;
            continue;
        }
        if (++idle == idle_flush) {
            forwarded.publish_partials(hop_class_count);
        }
        if (forwarded.drained() && origin.origin_done && origin.all_slots_pulled()) {
            break;
        }
    }
    noc_async_write_barrier();  // every landing write has been acked (forwarding only flushes them)
    forwarded.notify_sender_finished();
}
