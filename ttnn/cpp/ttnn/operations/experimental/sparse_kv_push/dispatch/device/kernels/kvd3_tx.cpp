// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch TX(d, l) writer (BRISC): the only core on this (direction, link) with a fabric connection (direct
// EDM, no mux). In order:
//   0. chip barrier (every core of the op zeroes its control block first; see kvd3_common.hpp);
//   1. fence with the neighbour's TX facing back;
//   2. slice exchange: this chip's plan-table slot o -> owner o's inbox slot `me`, for the owners this link's share
//      of this direction reaches first;
//   3. the loop, which never waits except for an EDM slot:
//      - forward the credits my workers W(d, l, *) owe the neighbour (they freed landing slots of its packets);
//      - send each buffer the reader (kvd3_txr.cpp) hands over as one fused write + increment into its neighbour
//        worker's landing slot;
//      - stop once the reader is done (every class closed and credited back), my workers are done and every credit
//        they owe is forwarded.

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/common/kernels/sparse_push_constants.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"
#include "kvd3_common.hpp"
#include "kvd_stats.hpp"

#ifndef KVD_SKIP_XCHG
#define KVD_SKIP_XCHG 0
#endif

#include <cstdint>

using namespace kvd;
using namespace kvd3;
namespace fabric_mesh = tt::tt_fabric::mesh::experimental;

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t L = get_compile_time_arg_val(1);
    constexpr uint32_t K = get_compile_time_arg_val(2);
    constexpr uint32_t G = get_compile_time_arg_val(3);
    constexpr uint32_t B = get_compile_time_arg_val(4);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t stripe = get_compile_time_arg_val(6);
    constexpr uint32_t inbox_slot_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t max_payload = get_compile_time_arg_val(8) & ~63u;
    constexpr uint32_t owner_blocks_max = get_compile_time_arg_val(9);
    constexpr uint32_t cb_ctrl = get_compile_time_arg_val(10);
    constexpr uint32_t cb_send = get_compile_time_arg_val(11);
    constexpr uint32_t sem_go = get_compile_time_arg_val(12);  // the reader's release, ring counters, its done flag
    constexpr uint32_t sem_filled = get_compile_time_arg_val(13);
    constexpr uint32_t sem_drained = get_compile_time_arg_val(14);
    constexpr uint32_t sem_rdone = get_compile_time_arg_val(15);
    constexpr auto table_args = TensorAccessorArgs<16>();
    constexpr auto inbox_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr uint32_t sbytes = slot_bytes(B, row_bytes);
    constexpr uint32_t words_per_block = stripe / 32;
    constexpr uint32_t bitmap_off = ::sparse_push::plan_table::kBitmapOff;
    constexpr uint32_t dest_chip_ids[N] = DEST_CHIP_ID;
    constexpr uint32_t dest_mesh_ids[N] = DEST_MESH_ID;
    static_assert(K <= kMaxK && G <= kMaxClasses);

#ifdef KVD_STATS
    uint32_t kt[10] = {0};
    uint32_t kh[64] = {0};  // sends per 25 us (33750 cycles) since the kernel start
    uint32_t kpay = 0;      // payload bytes sent
#endif
    KVD_T(kt, 0);
    const uint32_t inbox_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t fence_addr = get_common_arg_val<uint32_t>(7);
    const uint32_t go_addr = get_common_arg_val<uint32_t>(8);       // arrived_semaphore: the barrier's release
    const uint32_t barrier_addr = get_common_arg_val<uint32_t>(9);  // credit_semaphore on the barrier core
    const uint32_t inbox_sem_addr = get_common_arg_val<uint32_t>(10);
    const uint32_t table_addr = get_common_arg_val<uint32_t>(11);

    uint32_t a = 0;
    const uint32_t present = get_arg_val<uint32_t>(a++);
    const uint32_t bar_x = get_arg_val<uint32_t>(a++);  // the chip barrier core (planner 0's)
    const uint32_t bar_y = get_arg_val<uint32_t>(a++);
    const uint32_t ctrl = get_write_ptr(cb_ctrl);
    auto* cw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl);
    zero_ctrl(ctrl);
    // chip barrier: count in, wait for the release, take it back to zero (persistent word)
    noc_semaphore_inc(get_noc_addr(bar_x, bar_y, barrier_addr), 1);
    noc_async_atomic_barrier();
    auto* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_addr);
    noc_semaphore_wait_min(go, 1);
    noc_semaphore_set(go, 0);
    KVD_T(kt, 1);
    if (!present) {
        return;
    }
    const uint32_t d = get_arg_val<uint32_t>(a++);
    const uint32_t l = get_arg_val<uint32_t>(a++);
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t eth_dir = get_arg_val<uint32_t>(a++);
    const uint32_t nb_chip = get_arg_val<uint32_t>(a++);
    const uint32_t nb_mesh = get_arg_val<uint32_t>(a++);
    const uint32_t nbtx_x = get_arg_val<uint32_t>(a++);  // the neighbour's TX facing back: fence and credits
    const uint32_t nbtx_y = get_arg_val<uint32_t>(a++);
    const uint32_t sync_x = get_arg_val<uint32_t>(a++);  // planner 0's core (inbox word), the same on every chip
    const uint32_t sync_y = get_arg_val<uint32_t>(a++);
    uint32_t nbw_x[K], nbw_y[K];  // the neighbour's workers W(d ^ 1, l, k)
    for (uint32_t k = 0; k < K; ++k) {
        nbw_x[k] = get_arg_val<uint32_t>(a++);
        nbw_y[k] = get_arg_val<uint32_t>(a++);
    }
    size_t fabric_arg = a;

    const auto table = TensorAccessor(table_args, table_addr, inbox_slot_bytes);
    const auto inbox = TensorAccessor(inbox_args, inbox_addr, inbox_slot_bytes);
    (void)table;  // (KVD_SKIP_XCHG: no slice exchange)
    (void)inbox;
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fabric_arg);
    conn.open();
    KVD_T(kt, 2);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::allocate_header();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* chdr = PacketHeaderPool::allocate_header();
    cb_reserve_back(cb_send, 1);
    const uint32_t send_l1 = align64(get_write_ptr(cb_send));

    // ---- 1. fence
    fabric_mesh::fabric_unicast_noc_unicast_atomic_inc(
        &conn,
        chdr,
        nb_chip,
        nb_mesh,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{get_noc_addr(nbtx_x, nbtx_y, fence_addr), 1, true});
    noc_async_writes_flushed();
    auto* fence = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fence_addr);
    noc_semaphore_wait_min(fence, 1);
    noc_semaphore_inc(get_noc_addr(fence_addr), 0u - 1u);
    noc_async_atomic_barrier();
    KVD_T(kt, 3);

    // ---- 2. slice exchange (split over the links); KVD_SKIP_XCHG: the inbox already holds
    // this plan's slices (an earlier call on the same plan build sent them)
#if !KVD_SKIP_XCHG
    {
        noc_async_read(table.get_noc_addr(0), send_l1, 64);
        noc_async_read_barrier();
        const uint32_t active_blocks =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(send_l1)[::sparse_push::plan_table::kWordActiveBlocks];
        // (slot 0's chunk start too: the planners' hot split reads it)
        const uint32_t has_split =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(send_l1)[::sparse_push::plan_table::kWordHasSplit];
        const uint32_t split_block =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(send_l1)[::sparse_push::plan_table::kWordSplitBlock];
        auto owned_by = [&](uint32_t o) {
            const uint32_t b = active_blocks > o ? (active_blocks - o + N - 1) / N : 0u;
            return b < owner_blocks_max ? b : owner_blocks_max;
        };
        uint32_t nth = 0;
        for (uint32_t o = 0; o < N; ++o) {  // (table slot o: owner o, on chip owner_chip(o))
            const uint32_t pc = owner_chip(o);
            if (pc == me) {
                continue;
            }
            if (static_cast<uint32_t>(
                    tt::tt_fabric::get_next_hop_router_direction(dest_mesh_ids[pc], dest_chip_ids[pc])) != eth_dir) {
                continue;
            }
            if (nth++ % L != l) {
                continue;
            }
            const uint32_t bytes = ((bitmap_off + owned_by(o) * words_per_block) * 4 + 63) & ~63u;
            const uint64_t inbox_dst = tt::tt_fabric::linear::addrgen_detail::get_noc_address(inbox, me);
            const uint64_t remote_inbox_sem = get_noc_addr(sync_x, sync_y, inbox_sem_addr);
            for (uint32_t off = 0; off < bytes;) {
                const uint32_t n =
                    bytes - off < max_payload ? bytes - off : max_payload;  // (the send CB holds max_payload)
                noc_async_read(table.get_noc_addr(o) + off, send_l1, n);
                noc_async_read_barrier();
                if (off == 0) {
                    auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(send_l1);
                    h[::sparse_push::plan_table::kWordActiveBlocks] = active_blocks;
                    h[::sparse_push::plan_table::kWordHasSplit] = has_split;
                    h[::sparse_push::plan_table::kWordSplitBlock] = split_block;
                }
                if (off + n == bytes) {
                    fabric_mesh::fabric_unicast_noc_fused_unicast_with_atomic_inc(
                        &conn,
                        hdr,
                        dest_chip_ids[pc],
                        dest_mesh_ids[pc],
                        send_l1,
                        n,
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                            inbox_dst + off, remote_inbox_sem, 1, true});
                } else {
                    fabric_mesh::fabric_unicast_noc_unicast_write(
                        &conn,
                        hdr,
                        dest_chip_ids[pc],
                        dest_mesh_ids[pc],
                        send_l1,
                        n,
                        tt::tt_fabric::NocUnicastCommandHeader{inbox_dst + off});
                }
                noc_async_writes_flushed();
                off += n;
            }
        }
    }
#endif

    // ---- 3. send what the reader (kvd3_txr.cpp, NCRISC) hands over, in ring order; forward my workers' credits
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_go)) = 1;  // (the chip barrier is passed)
    auto* filled_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_filled));
    auto* drained_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_drained));
    auto* rdone = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rdone));
    auto* desc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(desc_l1(send_l1, sbytes));
    const uint64_t nb_credit_base = get_noc_addr(nbtx_x, nbtx_y, ctrl);
    const uint32_t cred = cred_l1(send_l1, sbytes);
    auto* credw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cred);
    for (uint32_t i = 0; i < kMaxK * kMaxClasses; ++i) {
        credw[i] = 0;
    }
    // headers rotate over 4 (at most 2 sends are in flight: the writer flushes before a third), whatever the ring
    // depth: the packet header pool is small
    constexpr uint32_t kHdrs = 4;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* rhdr[kHdrs];
    for (uint32_t i = 0; i < kHdrs; ++i) {
        rhdr[i] = PacketHeaderPool::allocate_header();
    }
    namespace fx = tt::tt_fabric::common::experimental;
    // the route and every field are set once a header; a packet only patches its destination, arrival word and size
    for (uint32_t i = 0; i < kHdrs; ++i) {
        fabric_mesh::fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<
            fx::UnicastFusedAtomicIncUpdateMask::All>(
            rhdr[i],
            nb_chip,
            nb_mesh,
#ifdef KVD_SEQ
            // (the worker waits for the slot's stamp instead)
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{0, 0, 1, false},
#else
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{0, 0, 1, true},
#endif
            sbytes);
    }
    constexpr auto kPatch = static_cast<fx::UnicastFusedAtomicIncUpdateMask>(
        static_cast<uint32_t>(fx::UnicastFusedAtomicIncUpdateMask::WriteDstAddr) |
        static_cast<uint32_t>(fx::UnicastFusedAtomicIncUpdateMask::SemaphoreAddr) |
        static_cast<uint32_t>(fx::UnicastFusedAtomicIncUpdateMask::PayloadSize));
    uint32_t fwd[K][G];
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t c = 0; c < G; ++c) {
            fwd[k][c] = 0;
        }
    }
    uint32_t fwd_total = 0;
    // Credits go back as one snapshot: every (worker, class) count of freed slots (cumulative, so a later snapshot
    // replaces an earlier one) in one packet, when at least `min_new` were freed since the last one (1 when idle).
    auto forward_credits = [&](uint32_t min_new) {
        // signed: the total word lags the per-class words (incremented after them), so a snapshot can already hold
        // more than the total says; that must not read as a wrapped, huge "fresh" and resend a stale snapshot
        const int32_t fresh = static_cast<int32_t>(cw[kTxOwedTotal] - fwd_total);
        if (fresh < static_cast<int32_t>(min_new) || fresh <= 0) {
            return false;
        }
        noc_async_writes_flushed();  // the previous snapshot has left
        uint32_t total = 0;
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t c = 0; c < G; ++c) {
                fwd[k][c] = cw[tx_owed(k, c)];
                credw[tx_credit(k, c)] = fwd[k][c];
                total += fwd[k][c];
            }
        }
        fwd_total = total;
        fabric_mesh::fabric_unicast_noc_unicast_write(
            &conn,
            chdr,
            nb_chip,
            nb_mesh,
            cred,
            kCreditBytes,
            tt::tt_fabric::NocUnicastCommandHeader{nb_credit_base + tx_credit(0, 0) * 4});
        return true;
    };
    // credits go back in snapshots of at least kCreditMin while sending, and all of them once idle (an idle writer
    // must never sit on credits its neighbour may be waiting for)
    constexpr uint32_t kCreditMin = 32;
    uint32_t issued = 0, drained = 0, n_sent = 0;
    auto flush = [&]() {  // every send so far has left L1: hand the buffers back
        noc_async_writes_flushed();
        if (issued != drained) {
            drained = issued;
            *drained_w = drained;
        }
    };
    KVD_T(kt, 4);
#ifdef KVD_COUNT_END
    bool gd_sent = false;
    // this chip is done: tell every other chip whose route starts here (direction eth_dir, this link's share), in the
    // high half of its inbox semaphore
    auto send_done = [&]() {
        uint32_t nth = 0;
        for (uint32_t pc = 0; pc < N; ++pc) {
            if (pc == me ||
                static_cast<uint32_t>(tt::tt_fabric::get_next_hop_router_direction(
                    dest_mesh_ids[pc], dest_chip_ids[pc])) != eth_dir) {
                continue;
            }
            if (nth++ % L != l) {
                continue;
            }
            noc_async_writes_flushed();  // (the credit header is shared)
            fabric_mesh::fabric_unicast_noc_unicast_atomic_inc(
                &conn,
                chdr,
                dest_chip_ids[pc],
                dest_mesh_ids[pc],
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
                    get_noc_addr(sync_x, sync_y, inbox_sem_addr), 1u << kDoneShift, true});
        }
        noc_async_writes_flushed();
    };
#endif
    while (true) {
#ifdef KVD_COUNT_END
        if (!gd_sent && cw[kSendDone] != 0) {
            gd_sent = true;
            send_done();
        }
#endif
        forward_credits(kCreditMin);
        if (*filled_w != issued) {
            KVD_T1(kt, 5);
#ifdef KVD_STATS
            {
                const uint32_t b = (KVD_NOW() - kt[0]) / 33750;
                ++kh[b < 64 ? b : 63];
                kpay += desc[issued % kRing * 4 + 3];
            }
#endif
            const uint32_t i = issued % kRing;
            const uint32_t k = desc[i * 4 + 0], c = desc[i * 4 + 1], dst = desc[i * 4 + 2], payload = desc[i * 4 + 3];
            fabric_mesh::fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state<kPatch>(
                &conn,
                rhdr[n_sent % kHdrs],
                send_l1 + i * sbytes,
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    get_noc_addr(nbw_x[k], nbw_y[k], dst),
                    get_noc_addr(nbw_x[k], nbw_y[k], ctrl + w_arrived(c) * 4),
                    1,
                    true},
                static_cast<uint16_t>(payload));
            ++issued;
            ++n_sent;
            // buffers go back once their sends have left L1 (at most 2 sends unflushed: 4 headers rotate)
            if (issued - drained >= 2) {
                flush();
            }
            continue;
        }
        flush();
        forward_credits(1);
        // (both RISCs of each of my K worker cores signal done)
        if (*rdone && cw[kTxWorkersDone] == 2 * K && *filled_w == issued) {
            forward_credits(1);
            bool all = true;
            for (uint32_t k = 0; k < K && all; ++k) {
                for (uint32_t c = 0; c < G; ++c) {
                    if (cw[tx_owed(k, c)] != fwd[k][c]) {
                        all = false;
                        break;
                    }
                }
            }
            if (all) {
                break;
            }
        }
    }
    KVD_T(kt, 6);
    noc_async_atomic_barrier();
    noc_async_writes_flushed();
    conn.close();
#ifdef KVD_STATS
    KVD_T(kt, 7);
    DPRINT(
        "KVT {} {} {} {} {} {} {} {} {} {} {}\n", d, l, n_sent, kt[0], kt[1], kt[2], kt[3], kt[4], kt[5], kt[6], kt[7]);
    DPRINT("KVP {} {} {} {}\n", d, l, n_sent, kpay);
    for (uint32_t r = 0; r < 64; r += 16) {
        DPRINT(
            "KVH {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}\n",
            d,
            l,
            r,
            kh[r],
            kh[r + 1],
            kh[r + 2],
            kh[r + 3],
            kh[r + 4],
            kh[r + 5],
            kh[r + 6],
            kh[r + 7],
            kh[r + 8],
            kh[r + 9],
            kh[r + 10],
            kh[r + 11],
            kh[r + 12],
            kh[r + 13],
            kh[r + 14],
            kh[r + 15]);
    }
#endif
}
