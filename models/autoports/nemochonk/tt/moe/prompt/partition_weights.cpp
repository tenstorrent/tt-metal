// SPDX-License-Identifier: Apache-2.0
#include "route_rows.hpp"
#ifdef NEMO_GATE_READERS
#include "projection_io.hpp"
#endif

#include "partition_probe.hpp"
#include "events.hpp"
#ifdef NEMO_PEER_READS
#if !defined(NEMO_DUAL_EXPERT) || defined(NEMO_PLANE_ISSUE) || defined(NEMO_READER_STORE) || NEMO_ROW_GATHER == 4
#error "Peer reads need a dedicated dual-plane reader"
#endif
#include "peer_reads.hpp"
#ifdef NEMO_PEER_PLANES
#include "peer_planes.hpp"
#endif
#ifdef NEMO_PEER_LOW
#include "plane_transfer.hpp"
#endif
#ifdef NEMO_TRIPLE_QUEUE
#include "triple_queue.hpp"
#endif
#endif
#ifdef NEMO_PLANE_ISSUE
#if !defined(NEMO_DUAL_EXPERT) || defined(NEMO_READER_STORE) || NEMO_ROW_GATHER == 4
#error "Independent plane issue needs the dedicated split expert reader"
#endif
#include "plane_dma.hpp"
#endif
#ifdef NEMO_SLOT_REUSE
#include "slot_order.hpp"
#include "sum_panels.hpp"
#endif
#include "assignment.hpp"
#if defined(NEMO_WIDE_PLAN) || NEMO_SHORT_ROUTE >= 3
#include "lane_plan.hpp"
#endif
#ifdef NEMO_READER_STORE
#include "reader_store.hpp"
#endif
#if NEMO_ROW_GATHER == 4
#include "local_column.hpp"
#endif
#ifdef NEMO_SUM_READER
#include "sum_panels.hpp"
#include "weighted_io.hpp"
#endif
void kernel_main() {
    constexpr uint32_t packet = MOE_PACKET_TILES * 1088;
    static_assert(96 % MOE_PACKET_TILES == 0 && packet <= 16384);
#if defined(NEMO_MOE_LARGE) || defined(NEMO_SHORT_LIST)
    constexpr uint32_t stride = 34;
#else
    constexpr uint32_t stride = (MOE_GROUP + 17) / 16 * 16;
#endif
    const auto bank = get_arg_val<uint32_t>(0);
    const auto lane = get_arg_val<uint32_t>(1);
#ifdef NEMO_EXPERT_VC_LOG
    const auto at_entry = NOC_CMD_BUF_READ_REG(noc_index, read_cmd_buf, NOC_CTRL);
#endif
#ifdef MOE_PAYLOAD
    read_projection();
#ifdef NEMO_GATE_READERS
    if (lane < NEMO_GATE_READERS) {
        projection::run();
    } else
#endif
    {
        route_rows();
    }
    if (lane == 3) {
#ifdef NEMO_SUM_READER
        static_assert(get_compile_time_arg_val(0) == 24 && get_compile_time_arg_val(2) == 4096);
        static_assert(NEMO_GATE_READERS == 2 && MOE_LANES == 3 && sum_panels::rows == 128);
        constexpr auto a = TensorAccessorArgs<5>();
        static_assert(a.is_dram && !a.is_sharded && NUM_DRAM_BANKS == 8);
        const auto products = TensorAccessor(a, get_arg_val<uint32_t>(17), 2048);
        weighted::read_products(bank, products);
#endif
        return;
    }
#endif
#if NEMO_SHORT_ROUTE >= 3
    static_assert(NEMO_SHORT_LIST == 2 && NEMO_COMPACT_DMA == 1 && NEMO_PLANE_ISSUE == 2);
    static_assert(get_compile_time_arg_val(2) == 128 && MOE_LANES == 3);
    const auto phase = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    noc_semaphore_wait_min(phase, 1);  // local projection complete
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), 1);
    // The local first selector has retired its CB22 row before this
    // RISC reaches the preview. On a split gate the other RISC sets
    // phase one only after its own first selection. The second selector
    // uses CB0 or the upper CB22 row, disjoint from this 32-byte read.
    const auto planner = get_arg_val<uint32_t>(12);
    const auto address = get_write_ptr(20) + 2 * (lane * lane_plan::words + lane_plan::preview);
    noc_async_read_one_packet(get_noc_addr(planner >> 16, planner & 65535, address), get_write_ptr(22), 32);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(22));
    const uint32_t preloaded = ids[0];
    constexpr uint32_t banks = assignment::banks;
#else
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
    invalidate_l1_cache();
    auto records = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(20));
    const uint32_t count = records[0];
    constexpr uint32_t banks = assignment::banks;
    const uint32_t first = (bank % banks) * MOE_LANES + lane;
    const uint32_t groups = assignment::size(first, count);
#endif
#if defined(NEMO_EXPERT_VC) || defined(NEMO_WEIGHT_STALLS) || defined(NEMO_EXPERT_VC_LOG)
    static_assert(noc_mode == DM_DEDICATED_NOC);
    auto read_control = []() { return NOC_CMD_BUF_READ_REG(noc_index, read_cmd_buf, NOC_CTRL); };
    const auto incoming = read_control();
#endif
#ifdef NEMO_EXPERT_VC
    // Only the expert payload is affected. This read buffer is private
    // to this data mover. The ordinary dedicated read path updates
    // addresses and lengths but reuses the previously programmed VC.
    static_assert(!MOE_READ_MODE && !MOE_COLUMN_READS && banks == 1);
    const auto channel = get_arg_val<uint32_t>(16);
    noc_async_read_one_packet_set_state<true>(get_noc_addr_from_bank_id<true>(bank, 0), packet, channel);
#endif
#if MOE_READ_MODE >= 2
    static_assert(banks == 1);
    // State is private to this RISC. No other reads after the projection.
    constexpr uint32_t shift = (MOE_READ_MODE >> 1) - 1;
    const uint32_t vc = (bank + lane + (get_compile_time_arg_val(0) == 24 ? 0 : shift)) % 4;
    noc_async_read_one_packet_set_state<true>(get_noc_addr_from_bank_id<true>(bank, 0), packet, vc);
#endif
#ifdef NEMO_DUAL_EXPERT
    constexpr uint32_t chunk = 2 * MOE_PACKET_TILES;
    static_assert(96 % chunk == 0 && chunk * 576 <= 16384);
#ifdef NEMO_SLOT_REUSE
    static_assert(MOE_BALANCE == 0 && NEMO_SLOT_BALANCE == 0 && banks == 1 && stride == slot_order::stride);
    const auto order = slot_order::offsets<sum_panels::extra>(records);
    uint32_t last[2] = {512, 512};
#elif defined(NEMO_LANE_REUSE)
    static_assert(NEMO_LANE_PLAN == 3 && banks == 1 && stride == 34);
    const auto order = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(31));
#ifdef NEMO_TRIPLE_QUEUE
    uint32_t last[3] = {512, 512, 512};
#else
    uint32_t last[2] = {512, 512};
#endif
#ifdef NEMO_WEIGHT_STALLS
    uint32_t hits = 0;
#endif
#endif
    static_assert(!MOE_READ_MODE && !MOE_COLUMN_READS && !MOE_PAIRS && MOE_GROUP == 32);
#ifdef NEMO_READER_STORE
    auto store_group = [&](uint32_t g) {
        const auto index = assignment::index(first, g);
#ifdef NEMO_SLOT_REUSE
        const auto entry = records + order[index];
#else
        const auto entry = records + (index + 1) * stride;
#endif
        reader_store::store(entry, bank, g);
    };
#endif
    events::Stalls waits;
    waits.start();
#ifdef NEMO_PEER_READS
    const auto peers = peer_reads::assigned();
#ifdef NEMO_PEER_LOW
    static_assert(NEMO_DUAL_EXPERT && MOE_PACKET_TILES == 4);
    const bool writer_low = peer_reads::writer_low(bank, lane);
#endif
#ifdef NEMO_WEIGHT_LEAD
    static_assert(peer_reads::tagged && (NEMO_WEIGHT_LEAD == 1 || NEMO_WEIGHT_LEAD == 2));
    static_assert(NEMO_LANE_REUSE == 96 && banks == 1);
    // Delay peer reads by one group relative to weights. The previous
    // group's weights are already published before waiting on its input.
    // Both queues have two slots. Reserving weight g+1 therefore depends
    // only on group g-1, whose activation was released last iteration.
    auto assist_prior = [&](uint32_t i) {
        if (peers > 1 && i) {
            peer_reads::assist(peers, i - 1, waits);
        }
    };
#endif
    if constexpr (peer_reads::tagged) {
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
        noc_async_read_set_trid(0);
    }
#endif
#ifdef NEMO_PLANE_ISSUE
    plane_dma::start();
#ifdef NEMO_HANDOFF_BANKS
    static_assert(NEMO_SHORT_ROUTE == 5 && NEMO_COMPACT_DMA == 1 && NEMO_PLANE_ISSUE == 2);
    const bool handoff = (NEMO_HANDOFF_BANKS >> bank) & 1;
#endif
#endif
#if NEMO_SHORT_ROUTE >= 3
#ifdef NEMO_WEIGHT_STALLS
    auto trace = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(29) + 128);
    trace[0] = events::Stalls::read();
#endif
    for (uint32_t i = 0; i < preloaded; ++i) {
        const uint32_t id = ids[i + 1];
        const auto src = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(2 + id / 64));
        plane_dma::submit(i, src + (id % 64) * 96 * 896, true, waits);
    }
    // Every high is ready. Leave the last low outstanding just like
    // the main loop. There are enough slots for the entire prefix, so
    // the producer cannot need a consumer before the list is complete.
#ifdef NEMO_WEIGHT_STALLS
    trace[1] = events::Stalls::read();
#endif
    noc_semaphore_wait(phase, 2);
    invalidate_l1_cache();
    auto records = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(20));
    const uint32_t groups = assignment::size(lane, records[0]);
#ifdef NEMO_WEIGHT_STALLS
    trace[2] = events::Stalls::read();
    trace[3] = preloaded;
    uint32_t mismatch = preloaded > groups;
    for (uint32_t j = 0; j < preloaded; ++j) {
        mismatch |= ids[j + 1] != records[(j + 1) * stride];
    }
    trace[4] = mismatch;
    waits.charge(3);
#endif
    for (uint32_t i = preloaded; i < groups; ++i) {
#else
    for (uint32_t i = 0; i < groups; ++i) {
#endif
#ifdef NEMO_LANE_PLAN
        static_assert(!MOE_BALANCE && !MOE_PAIRS && MOE_LANES == 3);
        const uint32_t g = i;
#else
        const uint32_t g = assignment::index(first, i);
#endif
#if defined(NEMO_SLOT_REUSE) || defined(NEMO_LANE_REUSE)
        const uint32_t id = records[order[g]];
#ifdef NEMO_TRIPLE_QUEUE
        const bool fetch = last[i % 3] != id;
        last[i % 3] = id;
#else
        const bool fetch = last[i & 1] != id;
        last[i & 1] = id;
#endif
#if defined(NEMO_LANE_REUSE) && defined(NEMO_WEIGHT_STALLS)
        hits += !fetch;
#endif
#else
#ifdef NEMO_WIDE_PLAN
        const uint32_t id = records[(g + lane_plan::header) * stride];
#else
        const uint32_t id = records[(g + 1) * stride];
#endif
#ifdef NEMO_SHORT_REUSE
        static_assert(NEMO_SHORT_ROUTE == 5 && NEMO_COMPACT_DMA == 1 && NEMO_LANE_PLAN == 3);
        // A hit has the exact same expert in the same high and low
        // slots. Retire and publish both planes through normal credits.
        const bool fetch = i < 5 || records[(i - 5 + 1) * stride] != id;
#else
        constexpr bool fetch = true;
#endif
#endif
        const uint64_t src =
            get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(2 + id / 64)) + (id % 64) * 96 * 896;
        // CB1 aliases the first 72 BF16 pages during projection. Three
        // compact slots cover them without padding. Two slots need
        // 128 pages each, of which only 96 are fetched and unpacked.
#ifdef NEMO_PEER_PLANES
        peer_planes::submit(i, src, fetch, peers, waits);
#elif defined(NEMO_TRIPLE_QUEUE)
        triple_queue::submit(i, src, fetch, peers, waits);
#elif defined(NEMO_PLANE_ISSUE)
#ifdef NEMO_HANDOFF_BANKS
        if (handoff && i >= 5) {
            if (i == 5) {
                // Five pushes wrap both CBs to their bases. The next producer
                // has the same initial pointer and shares the credit counter.
                plane_dma::finish(5, waits);
                asm volatile("fence" ::: "memory");
                noc_semaphore_set(phase, 3);
            }
            constexpr uint32_t kept = 3 - NEMO_HANDOFF_CB;
            cb_reserve_back(kept, 96);
            waits.charge(0);
            if (fetch) {
                plane_dma::issue<kept>(src);
            }
            waits.charge(1);
            noc_async_read_barrier();
            cb_push_back(kept, 96);
            waits.charge(2);
            continue;
        }
#endif
        plane_dma::submit(i, src, fetch, waits);
#else
        cb_reserve_back(1, 128);
#ifdef NEMO_PEER_LOW
        if (!writer_low) {
            cb_reserve_back(2, 96);
        }
#else
        cb_reserve_back(2, 96);
#endif
        waits.charge(0);
        if (fetch) {
            for (uint32_t t = 0; t < 96; t += chunk) {
                noc_async_read_one_packet(src + t * 576, get_write_ptr(1) + t * 576, chunk * 576);
            }
#if NEMO_WEIGHT_LEAD == 1
        }
        // Issue only the high plane before the activation. The ordinary
        // barrier below still drains both planes before CB publication.
        waits.charge(1);
        assist_prior(i);
        if (fetch) {
#endif
#ifdef NEMO_PEER_LOW
            if (!writer_low) {
                plane_dma::issue<2>(src);
            }
#else
            for (uint32_t t = 0; t < 96; t += chunk) {
                noc_async_read_one_packet(src + 96 * 576 + t * 320, get_write_ptr(2) + t * 320, chunk * 320);
            }
#endif
        }
        waits.charge(1);
#if NEMO_WEIGHT_LEAD == 2
        assist_prior(i);
#elif defined(NEMO_PEER_READS) && !defined(NEMO_WEIGHT_LEAD)
        if (peers > 1) {
            peer_reads::assist(peers, g, waits);
        }
#endif
#if NEMO_ROW_GATHER == 4
        local_column::fill(records, lane, i, groups);
#endif
#if NEMO_READER_STORE == 1 || NEMO_READER_STORE == 2
        // All weights through i-1 are already published. Drain a prior
        // result while both incoming planes are still in flight.
        if (i >= reader_store::lag) {
            store_group(i - reader_store::lag);
        }
#endif
        noc_async_read_barrier();
#if NEMO_PEER_READS == 1
        if (peers > 1) {
            noc_semaphore_set(peer_reads::complete(), g + 1);
        }
#endif
        cb_push_back(1, 128);
#ifdef NEMO_PEER_LOW
        if (!writer_low) {
            cb_push_back(2, 96);
        }
#else
        cb_push_back(2, 96);
#endif
#if NEMO_READER_STORE == 3
        if (i) {
            store_group(i - 1);
        }
#endif
        waits.charge(2);
#endif
    }
#ifdef NEMO_PEER_PLANES
    peer_planes::finish(groups, peers, waits);
#elif defined(NEMO_TRIPLE_QUEUE)
    triple_queue::finish(groups, peers, waits);
#endif
#ifdef NEMO_WEIGHT_LEAD
    // No tail weight reservation is needed to serve the final request.
    assist_prior(groups);
    noc_async_read_barrier();
#endif
#ifdef NEMO_PLANE_ISSUE
#ifdef NEMO_HANDOFF_BANKS
    if (!handoff || groups <= 5) {
        plane_dma::finish(groups, waits);
    }
#else
    plane_dma::finish(groups, waits);
#endif
#endif
#ifdef NEMO_READER_STORE
    for (uint32_t i = groups > reader_store::lag ? groups - reader_store::lag : 0; i < groups; ++i) {
        store_group(i);
    }
#endif
#else
    // CB1 has two 96-tile groups. Publish each K stripe as soon as
    // it is complete so the unpacker can release space incrementally.
    constexpr uint32_t k = get_compile_time_arg_val(0);
    constexpr bool stream_columns = MOE_COLUMN_READS & (k == 24 ? 1 : 2);
    constexpr bool tagged = stream_columns && (MOE_COLUMN_READS & 4);
    constexpr uint32_t tiles = stream_columns ? k : 96;
    constexpr uint32_t bytes = tiles * 1088;
    static_assert(bytes % packet == 0);
    const uint32_t start = get_write_ptr(1);
#ifdef NEMO_SLOT_REUSE
    static_assert(MOE_BALANCE == 5 && tiles == 96 && banks == 1 && stride == slot_order::stride);
    const auto order = slot_order::offsets<sum_panels::extra>(records);
    uint32_t last[2] = {512, 512};
#endif
    uint32_t pending = 0;
    if constexpr (tagged) {
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    }
    events::Stalls waits;
    waits.start();
    for (uint32_t i = 0; i < groups; ++i) {
        const uint32_t g = assignment::index(first, i);
        for (uint32_t b = 0; b < banks; ++b) {
            const uint32_t source = assignment::source(bank, b);
#ifdef NEMO_SLOT_REUSE
            const uint32_t id = records[order[g]];
            const bool load_stripe = last[i & 1] != id;
            last[i & 1] = id;
#else
            const uint32_t id = records[(g + 1) * stride];
            constexpr bool load_stripe = true;
#endif
            uint64_t src =
                get_noc_addr_from_bank_id<true>(source, get_arg_val<uint32_t>(2 + id / 64)) + (id % 64) * 96 * 1088;
            for (uint32_t j = 0; j < 96 / tiles; ++j) {
                // In tagged mode the previous stripe still owns the CB
                // write pointer until its transaction completes.
                cb_reserve_back(1, pending ? 2 * tiles : tiles);
                waits.charge(0);
                const uint32_t dst = get_write_ptr(1) + (pending ? bytes : 0);
                const uint32_t next = tagged && dst == start + 192 * 1088 ? start : dst;
                const uint32_t tag = pending == 1 ? 2 : 1;
                if constexpr (tagged) {
                    noc_async_read_set_trid(tag);
                }
                if (load_stripe && (!(NEMO_TIMING_MASK & (1 | (k == 24 ? 512 : 1024))) || i < 2)) {
                    for (uint32_t off = 0; off < bytes; off += packet) {
#if MOE_READ_MODE >= 2
                        noc_async_read_one_packet_with_state<true, true>(
                            static_cast<uint32_t>(src) + j * bytes + off, next + off, vc);
#else
                        noc_async_read_one_packet(src + j * bytes + off, next + off, packet);
#endif
                    }
                }
                waits.charge(1);
                if constexpr (tagged) {
                    if (pending) {
                        noc_async_read_barrier_with_trid(pending);
                        cb_push_back(1, tiles);
                    }
                    pending = tag;
                } else {
#if NEMO_ROW_GATHER == 4
                    local_column::fill(records, lane, i, groups);
#endif
                    noc_async_read_barrier();
                    cb_push_back(1, tiles);
                }
                waits.charge(2);
            }
        }
    }
    if constexpr (tagged) {
        noc_async_read_set_trid(0);
        noc_async_read_barrier();
        if (pending) {
            cb_push_back(1, tiles);
        }
    }
#endif
#if defined(NEMO_WEIGHT_STALLS) || defined(NEMO_EXPERT_VC_LOG)
    const auto active = read_control();
#endif
#ifdef NEMO_EXPERT_VC
    // The final read barrier has drained every expert request. Restore
    // the command field for later programs that also use dedicated NoC.
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CTRL, incoming);
#endif
#ifdef NEMO_EXPERT_VC_LOG
    static_assert(banks == 1 && MOE_LANES == 3);
    const auto line = (get_compile_time_arg_val(0) == 24 ? 0 : 24) + bank * 3 + lane;
    auto audit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(29));
    audit[0] = 0x51500000 + line;
    audit[1] = at_entry;
    audit[2] = incoming;
    audit[3] = active;
    audit[4] = read_control();
#ifdef NEMO_EXPERT_VC
    audit[5] = channel;
#else
    audit[5] = 4;
#endif
    audit[6] = get_compile_time_arg_val(0);
    audit[7] = noc_index;
    const auto dst = get_noc_addr_from_bank_id<true>(0, NEMO_EXPERT_VC_LOG);
    noc_async_write_one_packet(get_write_ptr(29), dst + 32 * line, 32);
    noc_async_write_barrier();
#elif defined(NEMO_WEIGHT_STALLS)
    auto audit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(29) + 128);
    audit[20] = incoming;
    audit[21] = active;
    audit[22] = read_control();
#ifdef NEMO_EXPERT_VC
    audit[23] = channel;
#else
    audit[23] = 4;
#endif
    // The activation mover reports separately at offset zero. Neither
    // RISC may overwrite the other's counters, even on the final group.
    static_assert(banks == 1 && MOE_LANES == 3);
    waits.finish(groups, 128);
#ifdef NEMO_LANE_REUSE
    audit[31] = hits;
#endif
    auto dst = get_noc_addr_from_bank_id<true>(0, NEMO_WEIGHT_STALLS);
    const auto line = (get_compile_time_arg_val(0) == 24 ? 64 : 88) + bank * 3 + lane;
    noc_async_write_one_packet(get_write_ptr(29) + 128, dst + 128 * line, 128);
    noc_async_write_barrier();
#endif
}
