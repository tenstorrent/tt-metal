// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// LAB (12-08, not for main): the SP dispatch's sender-core pieces inside the MoE head (a copy of
// models/demos/deepseek_v3_d_p/tt/moe_block/sp_dispatch_kernels/spd_common.hpp, the standalone op's).
// SP dispatch: the pieces its sender cores share. Each sender core runs two kernels, as
// sparse_dispatch_2d's ports do: a reader (NCRISC, NoC 0) that walks the kernel's Cursor and reads each row from the
// local xbuf into a ring of NSLOT row slots, and a sender (BRISC, NoC 1) that sends each slot's row over the core's
// fabric connection and frees the slot once its writes have left the L1. The ring's two counters are program
// semaphores (0 at every launch): `produced` (the reader's, raised G slots at a time after their reads landed) and
// `consumed` (the sender's, raised after a flush). Item metadata (3 words a slot): xbuf page, route index (0 / 1: the
// kernel's two multicast ranges), fin (0: a row; else the kernel's fin item + 1; kDoneItem: the end).
//  - route(): a multicast route `range` hops along the core's direction, anchored at this chip
//  - send_fin(): a 16 B write + an atomic inc of a counter word on every chip of the route, flushed after every
//    earlier write of the connection along it (all of this core's packets to that chip have landed)
// Headers live in the kernel's scratch, routed once per slot (the fabric's pool has a few a RISC).
// LAB profiling (device profiler): each reader records SPD-RITEMS (items), SPD-RFULL (cycles waiting for a free slot),
// SPD-RBLOCK (cycles the cursor was blocked: TP segments not landed); each sender SPD-SITEMS, SPD-SEMPTY (cycles with
// nothing published), SPD-SSLOT (cycles waiting for a fabric slot) - once, at the end.
#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

namespace spd {

using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
constexpr uint32_t kHeaderBytes = (sizeof(PACKET_HEADER_TYPE) + 15) / 16 * 16;
constexpr uint32_t kDoneItem = 0xFFFFFFFFu;

FORCE_INLINE void route(Header h, uint16_t me, uint16_t mesh, uint32_t dir, uint32_t range) {
    tt::tt_fabric::fabric_set_mcast_route(
        h,
        me,
        mesh,
        dir == eth_chan_directions::EAST ? range : 0,
        dir == eth_chan_directions::WEST ? range : 0,
        dir == eth_chan_directions::NORTH ? range : 0,
        dir == eth_chan_directions::SOUTH ? range : 0);
}

FORCE_INLINE void send_fin(
    tt::tt_fabric::WorkerToFabricEdmSender& conn, Header h, uint32_t src, uint64_t scratch_noc, uint64_t counter_noc) {
    h->to_noc_fused_unicast_write_atomic_inc(
        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{scratch_noc, counter_noc, 1, true}, 16);
    conn.wait_for_empty_write_slot();
    conn.send_current_slot_non_blocking(src, 16, reinterpret_cast<uint32_t>(h));
}

enum Status : uint32_t { kGot = 0, kBlocked = 1, kDone = 2 };

struct Item {
    uint32_t slot;   // the xbuf page (a row item)
    uint32_t route;  // its route index
    uint32_t fin;    // 0: a row; else the kernel's fin item + 1
};

// The scratch of a sender core: rows (NSLOT x ROWB) | metadata (NSLOT x 16 B) | headers (NSLOT x (NPK x 2 + NFIN)) |
// 16 B fin source | the kernel's own (64 B aligned)
template <uint32_t NSLOT, uint32_t ROWB, uint32_t NPK, uint32_t NFIN>
struct Ring {
    static constexpr uint32_t kHeadersASlot = NPK * 2 + NFIN;
    uint32_t rows, meta, headers, fin_src, own;
    explicit Ring(uint32_t scratch) :
        rows(scratch),
        meta(scratch + NSLOT * ROWB),
        headers(meta + NSLOT * 16),
        fin_src(headers + NSLOT * kHeadersASlot * kHeaderBytes),
        own((fin_src + 16 + 63) & ~63u) {}
    uint32_t row(uint32_t s) const { return rows + s * ROWB; }
    volatile tt_l1_ptr uint32_t* item(uint32_t s) const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta + s * 16);
    }
    Header row_header(uint32_t s, uint32_t k, uint32_t ri) const {
        return reinterpret_cast<Header>(headers + (s * kHeadersASlot + k * 2 + ri) * kHeaderBytes);
    }
    Header fin_header(uint32_t s, uint32_t f) const {
        return reinterpret_cast<Header>(headers + (s * kHeadersASlot + NPK * 2 + f) * kHeaderBytes);
    }
    // (the sender, once: every slot's headers routed - r0 / r1 the two ranges, rf the fins')
    void route_all(uint16_t me, uint16_t mesh, uint32_t dir, uint32_t r0, uint32_t r1, uint32_t rf) const {
        for (uint32_t s = 0; s < NSLOT; ++s) {
            for (uint32_t k = 0; k < NPK; ++k) {
                route(row_header(s, k, 0), me, mesh, dir, r0);
                route(row_header(s, k, 1), me, mesh, dir, r1);
            }
            for (uint32_t f = 0; f < NFIN; ++f) {
                route(fin_header(s, f), me, mesh, dir, rf);
            }
        }
    }
};

// The reader: the cursor's items into the ring; rows read over this RISC's NoC, published G at a time once landed.
// Cursor: Status next(Item&) (kBlocked: nothing until wait()), void wait().
template <uint32_t NSLOT, uint32_t ROWB, uint32_t NPK, uint32_t NFIN, uint32_t G, typename Acc, typename Cursor>
void produce(const Ring<NSLOT, ROWB, NPK, NFIN>& ring, const Acc& xbuf, Cursor& cursor, uint32_t sem_prod, uint32_t sem_cons) {
    volatile tt_l1_ptr uint32_t* prod = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_prod);
    volatile tt_l1_ptr uint32_t* cons = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_cons);
    uint32_t produced = 0, pending = 0;
    uint64_t full_cycles = 0, block_cycles = 0;
    auto publish = [&]() {
        if (pending) {
            noc_async_read_barrier();
            produced += pending;
            pending = 0;
            *prod = produced;
        }
    };
    auto take_slot = [&]() -> uint32_t {  // (a free slot: the sender has consumed it)
        const uint32_t n = produced + pending;
        invalidate_l1_cache();
        if (n - *cons >= NSLOT) {
            publish();  // (the sender may be waiting on these)
            const uint64_t t0 = get_timestamp();
            do {
                invalidate_l1_cache();
            } while (n - *cons >= NSLOT);
            full_cycles += get_timestamp() - t0;
        }
        return n % NSLOT;
    };
    while (true) {
        Item it;
        const Status st = cursor.next(it);
        if (st == kBlocked) {
            publish();
            const uint64_t t0 = get_timestamp();
            cursor.wait();
            block_cycles += get_timestamp() - t0;
            continue;
        }
        const uint32_t s = take_slot();
        volatile tt_l1_ptr uint32_t* m = ring.item(s);
        if (st == kDone) {
            m[2] = kDoneItem;
            ++pending;
            publish();
            DeviceTimestampedData("SPD-RITEMS", produced);
            DeviceTimestampedData("SPD-RFULL", full_cycles);
            DeviceTimestampedData("SPD-RBLOCK", block_cycles);
            return;
        }
        m[0] = it.slot;
        m[1] = it.route;
        m[2] = it.fin;
        if (!it.fin) {
            noc_async_read(xbuf.get_noc_addr(it.slot), ring.row(s), ROWB);
        }
        if (++pending == G) {
            publish();
        }
    }
}

// The sender: every published slot's row (NPK packets into the same xbuf page on every chip of its route) or fin item
// (SendFin: void(slot, fin)); a slot freed G at a time after noc_async_writes_flushed. Returns at the done item.
// Poll: void() - called between items and while idle, after the published writes are flushed (the head's SP ports
// hand their connection over to the routing exchange there - sp_dispatch_port.cpp).
template <
    uint32_t PB,
    uint32_t NSLOT,
    uint32_t ROWB,
    uint32_t NPK,
    uint32_t NFIN,
    uint32_t G,
    typename Acc,
    typename SendFin,
    typename Poll>
void consume(
    tt::tt_fabric::WorkerToFabricEdmSender& conn,
    const Ring<NSLOT, ROWB, NPK, NFIN>& ring,
    const Acc& xbuf,
    uint32_t sem_prod,
    uint32_t sem_cons,
    SendFin send_fin_item,
    Poll poll) {
    volatile tt_l1_ptr uint32_t* prod = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_prod);
    volatile tt_l1_ptr uint32_t* cons = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_cons);
    uint32_t consumed = 0, unflushed = 0;
    uint64_t empty_cycles = 0, slot_cycles = 0;
    auto release = [&]() {
        if (unflushed) {
            noc_async_writes_flushed();
            *cons = consumed;
            unflushed = 0;
        }
    };
    while (true) {
        invalidate_l1_cache();
        const uint32_t avail = *prod - consumed;
        if (avail == 0) {
            release();  // (nothing to send: hand back what has left the L1)
            const uint64_t t0 = get_timestamp();
            do {
                poll();
                invalidate_l1_cache();
            } while (*prod == consumed);
            empty_cycles += get_timestamp() - t0;
            continue;
        }
        for (uint32_t i = 0; i < avail; ++i) {
            poll();
            const uint32_t s = consumed % NSLOT;
            volatile tt_l1_ptr uint32_t* m = ring.item(s);
            const uint32_t fin = m[2];
            if (fin == kDoneItem) {
                ++consumed;
                ++unflushed;
                release();
                DeviceTimestampedData("SPD-SITEMS", consumed);
                DeviceTimestampedData("SPD-SEMPTY", empty_cycles);
                DeviceTimestampedData("SPD-SSLOT", slot_cycles);
                return;
            }
            if (fin) {
                send_fin_item(s, fin - 1);
            } else {
                const uint32_t page = m[0], ri = m[1];
                const uint64_t dst = xbuf.get_noc_addr(page, 0, tt::tt_fabric::edm_to_local_chip_noc);
                for (uint32_t k = 0; k < NPK; ++k) {
                    const uint32_t bytes = ROWB - k * PB < PB ? ROWB - k * PB : PB;
                    Header hd = ring.row_header(s, k, ri);
                    hd->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst + k * PB}, bytes);
                    const uint64_t t0 = get_timestamp();
                    conn.wait_for_empty_write_slot();
                    slot_cycles += get_timestamp() - t0;
                    conn.send_current_slot_non_blocking(ring.row(s) + k * PB, bytes, reinterpret_cast<uint32_t>(hd));
                }
            }
            ++consumed;
            if (++unflushed == G) {
                release();
            }
        }
    }
}

}  // namespace spd
