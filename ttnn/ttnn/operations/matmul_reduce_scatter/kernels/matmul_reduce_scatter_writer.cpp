// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// matmul_reduce_scatter writer (BRISC, NoC1). Role by the MRS_ROLE define:
//   0 matmul core: lane core 0 first posts the handoff CB's base address into every worker's slot-base mailbox
//     (a program semaphore, 0 at launch); then per piece: wait for the finished slot, +1 on the consuming worker's
//     ready[lane][parity] counter, wait until that worker has read it (`done`), pop the slot.
//   1 port (direction, link): owns one fabric connection to the downstream chip. Ready fence (one header-only inc to
//     the peer's opposite port, wait for ours), then every packet of every item into its landing slot in the
//     downstream chip's scratch, a fused write + arrival increment on every E-th packet of an item and on its last.
//   2 final (lane, link): writes the summed own-block tiles to the output pages.
// Raw fabric / NoC: kernel_lib/ccl wraps linear/api.h unicast writes but has no 2D / 1D route switch through
// one connection and no fused write + increment to a per-stream counter (blackhole-ccl-kernels.md §12, unmeasured);
// no helper covers a remote-L1 handoff or per-tile output-page writes.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "mrs_common.hpp"

#if MRS_ROLE == 1
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#endif

#if MRS_ROLE == 0
// Handoff with MRS_HS slots: up to MRS_HS finished pieces wait for their consumers at once. Piece k sits in slot
// k % MRS_HS (the CB holds exactly MRS_HS x P tiles). Each consumer group (port E, port W, final) has its own done
// counter on this core, so done signals of different consumers never conflate; the oldest piece is popped once its
// group's counter covers it.
void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t P = get_compile_time_arg_val(2);
    constexpr uint32_t lane = get_compile_time_arg_val(4);
    constexpr uint32_t HS = MRS_HS;
    constexpr uint32_t sem_base = MRS_SEM_BASE0 + lane;

    uint32_t cx[3], cy[3];
    for (uint32_t i = 0; i < 3; ++i) {
        cx[i] = get_arg_val<uint32_t>(2 * i);
        cy[i] = get_arg_val<uint32_t>(2 * i + 1);
    }
    const uint32_t nbase = get_arg_val<uint32_t>(6);
    if (nbase > 0) {
        const uint32_t base = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < nbase; ++i) {
            const uint32_t x = get_arg_val<uint32_t>(7 + 2 * i), y = get_arg_val<uint32_t>(8 + 2 * i);
            noc_inline_dw_write(get_noc_addr(x, y, get_semaphore(sem_base)), base);
        }
        noc_async_write_barrier();
    }
    const uint32_t npieces = get_common_arg_val<uint32_t>(0);
#ifdef MRS_L1ARR
    // L1 arrivals: the upstream port writes piece k's arrival into this core's zone slot (stream st, its ordinal) and
    // increments this core's counter msem[st]; landing = wait for the count, then credit the zone CB to the compute.
    // A final piece (group FINAL) is written to the output pages from its handoff slot here (no final worker).
    constexpr uint32_t cb_arr[2] = {get_compile_time_arg_val(5), get_compile_time_arg_val(6)};
    constexpr uint32_t mt = get_compile_time_arg_val(7);
    constexpr uint32_t nt = get_compile_time_arg_val(8);
    constexpr auto o_args = TensorAccessorArgs<9>();
    constexpr uint32_t TB = mrs::TB;
    const uint32_t ia = 7 + 2 * nbase;
    const uint32_t gi = get_arg_val<uint32_t>(ia), gj = get_arg_val<uint32_t>(ia + 1);
    const uint32_t o_addr = get_arg_val<uint32_t>(ia + 2);
    const uint32_t roff = get_arg_val<uint32_t>(ia + 3), coff = get_arg_val<uint32_t>(ia + 4);
    const uint32_t out_cols = get_arg_val<uint32_t>(ia + 5);
    const uint32_t msem[2] = {get_arg_val<uint32_t>(ia + 6), get_arg_val<uint32_t>(ia + 7)};
    const auto O = TensorAccessor(o_args, o_addr, TB);
    const uint32_t slot0 = get_read_ptr(cb_out);  // piece k sits at slot0 + (k % HS) * P tiles
    uint32_t landed[2] = {0, 0};
#endif
    volatile tt_l1_ptr uint32_t* done[3];
    for (uint32_t g = 0; g < 3; ++g) {
        done[g] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(MRS_SEM_DONE0 + g));
    }
    auto grp_of = [&](uint32_t k) { return get_common_arg_val<uint32_t>(2 + 2 * k) >> 30; };
    uint32_t cnt[3] = {0, 0, 0};       // pieces published per group
    uint32_t popped_g[3] = {0, 0, 0};  // pieces popped per group
    uint32_t popped = 0;
    auto pop_oldest = [&](bool block) {
        const uint32_t g = grp_of(popped);
        if (block) {
            noc_semaphore_wait_min(done[g], popped_g[g] + 1);
        } else {
            invalidate_l1_cache();
            if (*done[g] < popped_g[g] + 1) {
                return false;
            }
        }
        popped_g[g]++;
        cb_pop_front(cb_out, P);
        popped++;
        return true;
    };
    MaybeDeviceZoneScope("mm-wr-handoff");
    for (uint32_t k = 0; k < npieces; ++k) {
        if (k - popped == HS) {
            pop_oldest(true);  // every slot is waiting for a consumer: free the oldest before piece k can be packed
        }
#ifdef MRS_L1ARR
        const uint32_t mask = get_common_arg_val<uint32_t>(1 + 2 * npieces + k);
        for (uint32_t st = 0; st < 2; ++st) {
            if ((mask >> st) & 1) {
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(msem[st]), landed[st] + 1);
                cb_reserve_back(cb_arr[st], P);
                cb_push_back(cb_arr[st], P);
                landed[st]++;
            }
        }
#endif
        cb_wait_front(cb_out, (k - popped + 1) * P);
        const uint32_t grp = grp_of(k);
#ifdef MRS_L1ARR
        if (grp == 2) {
            const mrs::Piece p =
                mrs::piece_from(get_common_arg_val<uint32_t>(1 + 2 * k), get_common_arg_val<uint32_t>(2 + 2 * k));
            const uint32_t hv = mrs::clamp_extent(p.h, gi * mt, mt);
            const uint32_t wv = mrs::clamp_extent(p.w, gj * nt, nt);
            const uint32_t slot = slot0 + (k % HS) * P * TB;
            for (uint32_t a = 0; a < hv; ++a) {
                const uint32_t row = p.r0 + gi * mt + a - roff;
                const uint32_t col0 = p.c0 + gj * nt - coff;
                for (uint32_t b = 0; b < wv; ++b) {
                    noc_async_write(slot + (a * nt + b) * TB, O.get_noc_addr(row * out_cols + col0 + b), TB);
                }
            }
            noc_async_write_barrier();
            cnt[grp]++;
            *done[grp] = *done[grp] + 1;  // this core is its own final consumer
            while (popped <= k && pop_oldest(false)) {
            }
            continue;
        }
#endif
        const uint32_t par = cnt[grp] % HS;
        cnt[grp]++;
        noc_semaphore_inc(get_noc_addr(cx[grp], cy[grp], get_semaphore(MRS_SEM_READY0 + lane * HS + par)), 1);
        while (popped <= k && pop_oldest(false)) {
        }
    }
    while (popped < npieces) {
        pop_oldest(true);
    }
#ifdef MRS_L1ARR
    for (uint32_t st = 0; st < 2; ++st) {  // re-arm the arrival counters (global semaphores)
        if (landed[st] > 0) {
            noc_semaphore_inc(get_noc_addr(msem[st]), 0u - landed[st]);
        }
    }
#endif
    noc_async_atomic_barrier();
}

#elif MRS_ROLE == 1 && defined(MRS_L1ARR)
using namespace tt::tt_fabric;

// L1 arrivals: the port only forwards. Per item (lane, piece k, downstream stream st, ordinal o), per matmul core of
// this link's share: the core's summed span (rows 0..hv-1 of its P-tile slot, row stride nt) in packets of <= PK
// tiles, each written to the same core on the downstream chip at its zone slot o (zone address = this core's own copy
// of the zone CB: the zones sit at one address everywhere); the core's last packet is a fused write + increment of its
// arrival counter (a header-only increment when the core holds no valid tile of the piece).
void kernel_main() {
    constexpr uint32_t cb_send = get_compile_time_arg_val(3);
    constexpr uint32_t PK = get_compile_time_arg_val(4);
    constexpr uint32_t L = get_compile_time_arg_val(5);
    constexpr uint32_t TB = mrs::TB;

    size_t a = 0;
    const uint32_t active = get_arg_val<uint32_t>(a++);
    if (!active) {
        return;
    }
    const uint32_t ready_sem = get_arg_val<uint32_t>(a++);
    const uint32_t peer_x = get_arg_val<uint32_t>(a++);
    const uint32_t peer_y = get_arg_val<uint32_t>(a++);
    const uint32_t dst_mesh = get_arg_val<uint32_t>(a++);
    const uint32_t route = get_arg_val<uint32_t>(a++);
    const uint32_t msem[2] = {get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1)};
    a += 2;
    const uint32_t link = get_arg_val<uint32_t>(a++);
    const uint32_t n_items = get_arg_val<uint32_t>(a++);
    const size_t items_idx = a;
    a += n_items;
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    mrs::LaneGeo lanes[mrs::MAX_LANES];
    mrs::parse_lanes(lanes);
    const uint32_t zbase[2] = {get_write_ptr(MRS_CB_ARR0), get_write_ptr(MRS_CB_ARR1)};

    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::allocate_header();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* sig = PacketHeaderPool::allocate_header();
    const ccl_routing_utils::line_unicast_route_info_t rinfo{
        .dst_mesh_id = static_cast<uint16_t>(dst_mesh), .dst_chip_id = static_cast<uint16_t>(route)};
    ccl_routing_utils::fabric_set_line_unicast_route(hdr, rinfo);
    ccl_routing_utils::fabric_set_line_unicast_route(sig, rinfo);

    {
        MaybeDeviceZoneScope("port-ready");
        conn.open();
        sig->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(peer_x, peer_y, ready_sem), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address((uint32_t)sig, sizeof(PACKET_HEADER_TYPE));
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_sem), 0u - 1u);
        noc_async_atomic_barrier();
    }

    MaybeDeviceZoneScope("port-send");
    for (uint32_t it = 0; it < n_items; ++it) {
        const uint32_t word = get_arg_val<uint32_t>(items_idx + it);
        const mrs::LaneGeo& g = lanes[word & 1];
        const mrs::Piece p = g.piece((word >> 1) & 0x7FF);
        const uint32_t st = (word >> 12) & 1;
        const uint32_t base_dst = zbase[st] + (word >> 13) * g.P * TB;
        mrs::walk_share(
            g,
            p,
            link,
            L,
            [&](uint32_t, uint32_t) {},
            [&](uint32_t, uint32_t, uint32_t, uint32_t) {},
            [&](uint32_t gi, uint32_t gj) {
                const uint32_t hv = mrs::clamp_extent(p.h, gi * g.mt, g.mt);
                const uint32_t wv = mrs::clamp_extent(p.w, gj * g.nt, g.nt);
                const uint32_t span = (hv > 0 && wv > 0) ? (hv - 1) * g.nt + wv : 0;
                const uint32_t cx = g.core_x(gi, gj), cy = g.core_y(gi, gj);
                const uint64_t sem_noc = get_noc_addr(cx, cy, msem[st]);
                if (span == 0) {
                    sig->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{sem_noc, 1, true});
                    conn.wait_for_empty_write_slot();
                    conn.send_payload_flush_blocking_from_address((uint32_t)sig, sizeof(PACKET_HEADER_TYPE));
                    return;
                }
                for (uint32_t off = 0; off < span; off += PK) {
                    const uint32_t t = (span - off) < PK ? (span - off) : PK;
                    cb_wait_front(cb_send, PK);
                    const uint32_t src = get_read_ptr(cb_send);
                    const uint64_t dst = get_noc_addr(cx, cy, base_dst + off * TB);
                    if (off + t >= span) {
                        hdr->to_noc_fused_unicast_write_atomic_inc(
                            NocUnicastAtomicIncFusedCommandHeader{dst, sem_noc, 1, true}, t * TB);
                    } else {
                        hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, t * TB);
                    }
                    conn.wait_for_empty_write_slot();
                    conn.send_payload_without_header_non_blocking_from_address(src, t * TB);
                    conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
                    noc_async_writes_flushed();
                    cb_pop_front(cb_send, PK);
                }
            });
    }
    conn.close();
}

#elif MRS_ROLE == 1
using namespace tt::tt_fabric;

void kernel_main() {
    constexpr uint32_t cb_arr_a = get_compile_time_arg_val(1);
    constexpr uint32_t cb_send = get_compile_time_arg_val(3);
    constexpr uint32_t PK = get_compile_time_arg_val(4);
    constexpr uint32_t E = get_compile_time_arg_val(6);
    constexpr uint32_t NB = get_compile_time_arg_val(7);
    constexpr uint32_t ABATCH = get_compile_time_arg_val(8);  // cb_arr_a holds 2 x ABATCH packets
    constexpr auto s_args = TensorAccessorArgs<16>();
    constexpr uint32_t TB = mrs::TB;

    size_t a = 0;
    const uint32_t active = get_arg_val<uint32_t>(a++);
    if (!active) {
        return;
    }
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ready_sem = get_arg_val<uint32_t>(a++);
    const uint32_t peer_x = get_arg_val<uint32_t>(a++);
    const uint32_t peer_y = get_arg_val<uint32_t>(a++);
    const uint32_t dst_mesh = get_arg_val<uint32_t>(a++);
    const uint32_t route = get_arg_val<uint32_t>(a++);
    uint32_t dx[3], dy[3], dsem[3], dbase[3];
    for (uint32_t i = 0; i < 3; ++i) {
        dx[i] = get_arg_val<uint32_t>(a++);
        dy[i] = get_arg_val<uint32_t>(a++);
        dsem[i] = get_arg_val<uint32_t>(a++);
        dbase[i] = get_arg_val<uint32_t>(a++);
    }
    const uint32_t arr_base = get_arg_val<uint32_t>(a++);  // this port's inbound relay stream (landing slots)
    const uint32_t arr_sem = get_arg_val<uint32_t>(a++);
    const uint32_t n_items = get_arg_val<uint32_t>(a++);
    const size_t items_idx = a;
    a += n_items;
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    const auto S = TensorAccessor(s_args, s_addr, TB);

    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::allocate_header();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* sig = PacketHeaderPool::allocate_header();
    const ccl_routing_utils::line_unicast_route_info_t rinfo{
        .dst_mesh_id = static_cast<uint16_t>(dst_mesh), .dst_chip_id = static_cast<uint16_t>(route)};
    ccl_routing_utils::fabric_set_line_unicast_route(hdr, rinfo);
    ccl_routing_utils::fabric_set_line_unicast_route(sig, rinfo);

    {
        MaybeDeviceZoneScope("port-ready");
        conn.open();
        sig->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(peer_x, peer_y, ready_sem), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address((uint32_t)sig, sizeof(PACKET_HEADER_TYPE));
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_sem), 0u - 1u);
        noc_async_atomic_barrier();
    }

    uint32_t ctr[3] = {0, 0, 0};
    uint32_t a_slot = 0, a_incs = 0, a_pkts = 0;
    MaybeDeviceZoneScope("port-send");
    for (uint32_t it = 0; it < n_items; ++it) {
        const uint32_t word = get_arg_val<uint32_t>(items_idx + it);
        const uint32_t ds = word & 3;
        const bool relay = (word >> 2) & 1;
        const uint32_t n = word >> 4;
        const uint32_t npk = (n + PK - 1) / PK;
        const uint64_t ctr_noc = get_noc_addr(dx[ds], dy[ds], dsem[ds]);
        // relay arrivals (DRAM scratch -> cb_arr_a), a group of up to ABATCH packets ahead of the compute, as the
        // final writer does: the reader (NCRISC / NoC0) only gathers the own tiles
        uint32_t next_issue = 0, pushed = 0, pending = 0;
        auto issue_group = [&]() {
            if (!relay || next_issue >= npk) {
                return;
            }
            uint32_t bs = ABATCH - a_pkts % ABATCH;
            bs = (npk - next_issue) < bs ? (npk - next_issue) : bs;
            cb_reserve_back(cb_arr_a, bs * PK);
            const uint32_t wp = get_write_ptr(cb_arr_a);
            for (uint32_t q = 0; q < bs; ++q) {
                const uint32_t jj = next_issue + q;
                const uint32_t t = (n - jj * PK) < PK ? (n - jj * PK) : PK;
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arr_sem), a_incs + (jj + 1 + E - 1) / E);
                noc_async_read(S.get_noc_addr(mrs::slot_page(arr_base + a_slot, PK, NB)), wp + q * PK * TB, t * TB);
                a_slot++;
            }
            next_issue += bs;
            a_pkts += bs;
            pending = bs;
        };
        auto push_pending = [&]() {
            if (pending == 0) {
                return;
            }
            noc_async_read_barrier();
            cb_push_back(cb_arr_a, pending * PK);
            pushed += pending;
            pending = 0;
        };
        issue_group();
        push_pending();
        issue_group();
        for (uint32_t j = 0; j < npk; ++j) {
            const uint32_t t = (n - j * PK) < PK ? (n - j * PK) : PK;
            if (relay && j >= pushed) {
                push_pending();
                issue_group();
            }
            {
                cb_wait_front(cb_send, PK);
            }
            const uint32_t src = get_read_ptr(cb_send);
            const uint64_t dst = S.get_noc_addr(mrs::slot_page(dbase[ds] + ctr[ds], PK, NB));
            ctr[ds]++;
            const bool inc = ((j + 1) % E) == 0 || j + 1 == npk;
            if (inc) {
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, ctr_noc, 1, true}, t * TB);
            } else {
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, t * TB);
            }
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address(src, t * TB);
            conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
            noc_async_writes_flushed();
            cb_pop_front(cb_send, PK);
        }
        if (relay) {
            a_incs += (npk + E - 1) / E;
        }
    }
    if (a_incs > 0) {  // re-arm the arrival counter (global semaphore)
        noc_semaphore_inc(get_noc_addr(arr_sem), 0u - a_incs);
        noc_async_atomic_barrier();
    }
    conn.close();
}

#else  // final
// Perf 1: the final's arrival reads (DRAM scratch -> cb_arr_a / cb_arr_b) run here on BRISC / NoC1,
// a group of up to ABATCH packets ahead of the compute, instead of on the reader (NCRISC / NoC0) beside the own-tile
// gather. Ablation evidence: the final is reader-bound and the arrival DRAM reads are its extra cost.
void kernel_main() {
    constexpr uint32_t cb_arr_a = get_compile_time_arg_val(1);
    constexpr uint32_t cb_arr_b = get_compile_time_arg_val(2);
    constexpr uint32_t cb_send = get_compile_time_arg_val(3);
    constexpr uint32_t PK = get_compile_time_arg_val(4);
    constexpr uint32_t L = get_compile_time_arg_val(5);
    constexpr uint32_t E = get_compile_time_arg_val(6);
    constexpr uint32_t NB = get_compile_time_arg_val(7);
    constexpr uint32_t ABATCH = get_compile_time_arg_val(8);  // the CBs hold 2 x ABATCH packets
    constexpr auto o_args = TensorAccessorArgs<16>();
    constexpr auto s_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr uint32_t TB = mrs::TB;
    constexpr uint32_t cb_arr[2] = {cb_arr_a, cb_arr_b};

    const uint32_t n_items = get_arg_val<uint32_t>(0);
    if (n_items == 0) {
        return;
    }
    const uint32_t o_addr = get_arg_val<uint32_t>(1);
    const uint32_t roff = get_arg_val<uint32_t>(2);
    const uint32_t coff = get_arg_val<uint32_t>(3);
    const uint32_t out_cols = get_arg_val<uint32_t>(4);
    const uint32_t link = get_arg_val<uint32_t>(5);
    const uint32_t s_addr = get_arg_val<uint32_t>(6);
    const uint32_t base[2] = {get_arg_val<uint32_t>(7), get_arg_val<uint32_t>(8)};
    const uint32_t arr_mask = get_arg_val<uint32_t>(9) & 3;
    const uint32_t sem_arr[2] = {get_arg_val<uint32_t>(10), get_arg_val<uint32_t>(11)};
    constexpr uint32_t ITEMS = 12;
    const auto O = TensorAccessor(o_args, o_addr, TB);
    const auto S = TensorAccessor(s_args, s_addr, TB);
    mrs::LaneGeo lanes[mrs::MAX_LANES];
    mrs::parse_lanes(lanes);
    MaybeDeviceZoneScope("final-write");

    uint32_t slot_ctr[2] = {0, 0}, incs[2] = {0, 0}, pkts = 0;
    for (uint32_t it = 0; it < n_items; ++it) {
        const uint32_t w0 = get_arg_val<uint32_t>(ITEMS + 2 * it);
        const uint32_t n = get_arg_val<uint32_t>(ITEMS + 2 * it + 1);
        const mrs::LaneGeo& g = lanes[w0 & 1];
        const mrs::Piece p = g.piece((w0 >> 1) & 0x7FF);
        const uint32_t npk = (n + PK - 1) / PK;
        uint32_t next_issue = 0, pushed = 0, pending = 0;
        // issue the next group of arrival packets (aligned to ABATCH in the CBs, so a reservation never wraps)
        auto issue_group = [&]() {
            if (arr_mask == 0 || next_issue >= npk) {
                return;
            }
            uint32_t bs = ABATCH - pkts % ABATCH;
            bs = (npk - next_issue) < bs ? (npk - next_issue) : bs;
            for (uint32_t st = 0; st < 2; ++st) {
                if (!((arr_mask >> st) & 1)) {
                    continue;
                }
                cb_reserve_back(cb_arr[st], bs * PK);
                const uint32_t wp = get_write_ptr(cb_arr[st]);
                for (uint32_t q = 0; q < bs; ++q) {
                    const uint32_t jj = next_issue + q;
                    const uint32_t t = (n - jj * PK) < PK ? (n - jj * PK) : PK;
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr[st]), incs[st] + (jj + 1 + E - 1) / E);
                    const uint32_t page = mrs::slot_page(base[st] + slot_ctr[st], PK, NB);
                    noc_async_read(S.get_noc_addr(page), wp + q * PK * TB, t * TB);
                    slot_ctr[st]++;
                }
            }
            next_issue += bs;
            pkts += bs;
            pending = bs;
        };
        auto push_pending = [&]() {
            if (pending == 0) {
                return;
            }
            noc_async_read_barrier();
            for (uint32_t st = 0; st < 2; ++st) {
                if ((arr_mask >> st) & 1) {
                    cb_push_back(cb_arr[st], pending * PK);
                }
            }
            pushed += pending;
            pending = 0;
        };
        issue_group();
        push_pending();
        issue_group();
        uint32_t pos = 0, rp = 0;
        mrs::walk_share(
            g,
            p,
            link,
            L,
            [&](uint32_t, uint32_t) {},
            [&](uint32_t gi, uint32_t gj, uint32_t a, uint32_t wv) {
                const uint32_t row = p.r0 + gi * g.mt + a - roff;
                const uint32_t col0 = p.c0 + gj * g.nt - coff;
                for (uint32_t b = 0; b < wv; ++b) {
                    const uint32_t in_pkt = pos % PK;
                    if (in_pkt == 0) {
                        if (arr_mask != 0 && pos / PK >= pushed) {
                            push_pending();
                            issue_group();
                        }
                        cb_wait_front(cb_send, PK);
                        rp = get_read_ptr(cb_send);
                    }
                    noc_async_write(rp + in_pkt * TB, O.get_noc_addr(row * out_cols + col0 + b), TB);
                    ++pos;
                    if (pos % PK == 0 || pos == n) {
                        noc_async_writes_flushed();  // the tiles have left L1; the barrier is once per item
                        cb_pop_front(cb_send, PK);
                    }
                }
            },
            [&](uint32_t, uint32_t) {});
        noc_async_write_barrier();
        for (uint32_t st = 0; st < 2; ++st) {
            if ((arr_mask >> st) & 1) {
                incs[st] += (npk + E - 1) / E;
            }
        }
    }
    // re-arm the arrival counters (global semaphores): every increment this call has been waited for
    for (uint32_t st = 0; st < 2; ++st) {
        if (incs[st] > 0) {
            noc_semaphore_inc(get_noc_addr(sem_arr[st]), 0u - incs[st]);
        }
    }
    noc_async_atomic_barrier();
}
#endif
