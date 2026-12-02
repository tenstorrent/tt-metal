// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The selective fetch's port core (select_common.hpp), one a fabric direction and link, its own fabric connection.
// Its destinations: every chip d != me whose unicast route starts in this port's direction (the root direction
// decoded from the header the fabric's route tables filled, as engine_port.cpp), d % L == this port's link.
//   phase 2: this chip's request for owner d (scratch page N + d) -> d's scratch page me, fused +1 on d's request
//            counter;
//   phase 3: d's request for this chip (scratch page d, arrived) -> the rows it names, ascending, from entry seg(d)'s
//            record buffers (rows < h: A, else B), rank j to d's history buffer page me R + j: blocks of nb K ranks,
//            one packet a DRAM bank class (K rows contiguous in one bank of d's buffer), the last packet to d
//            carrying the pages sent as a fused increment of d's data counter.
#include "select_common.hpp"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
using namespace tt::tt_fabric;

constexpr uint32_t NBMAX = 8;  // DRAM bank classes a block (one header each: the pool holds 8 a RISC)

FORCE_INLINE uint8_t root_bits(volatile tt_l1_ptr PACKET_HEADER_TYPE* h) {
    tt_l1_ptr routing_l1_info_t* rt = reinterpret_cast<tt_l1_ptr routing_l1_info_t*>(ROUTING_TABLE_BASE);
    const uint8_t ay = h->route_buffer[rt->my_mesh_coord_y];
    const uint8_t a = ay != 0 ? ay : h->route_buffer[rt->mesh_y_size + rt->my_mesh_coord_x];
    return a & Routing2DCodec::ACTION_ETH_MASK;
}

void kernel_main() {
    // [pos, out, scr, me, page, hx, hy, requests, data, go, peer chip, mesh id, link, chip id x N, conn..]
    size_t a = 0;
    (void)get_arg_val<uint32_t>(a++);  // (pos: the workers')
    const uint32_t out = get_arg_val<uint32_t>(a++);
    const uint32_t scr = get_arg_val<uint32_t>(a++);
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t page = get_arg_val<uint32_t>(a++);
    const uint32_t hx = get_arg_val<uint32_t>(a++);
    const uint32_t hy = get_arg_val<uint32_t>(a++);
    const uint32_t sem_req = get_arg_val<uint32_t>(a++);
    const uint32_t sem_data = get_arg_val<uint32_t>(a++);
    const uint32_t sem_go = get_arg_val<uint32_t>(a++);
    const uint16_t peer = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t link = get_arg_val<uint32_t>(a++);
    const uint32_t chips = a;
    a += N;
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
#if !(defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0))
#error "the selective fetch needs a 2D fabric (agent rule 4)"
#endif
    const uint32_t gen = get_common_arg_val<uint32_t>(V_GEN);
    const uint32_t R = rows_r();
    const uint32_t DG = diag_bits();  // (8: no DRAM reads, 16: only the last packet a destination; timing only)
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr[NBMAX];
    uint32_t hdst[NBMAX];
    for (uint32_t i = 0; i < NBMAX; ++i) {
        hdr[i] = PacketHeaderPool::allocate_header();
        hdst[i] = 0xFFFFFFFFu;
    }
    auto chip = [&](uint32_t d) { return static_cast<uint16_t>(get_arg_val<uint32_t>(chips + d)); };
    (void)fabric_set_unicast_route(hdr[0], peer, mesh_id);
    const uint8_t dir = root_bits(hdr[0]);
    uint64_t mine = 0;
    for (uint32_t d = 0; d < N; ++d) {
        if (d == me || (d % L) != link) {
            continue;
        }
        (void)fabric_set_unicast_route(hdr[0], chip(d), mesh_id);
        if (root_bits(hdr[0]) == dir) {
            mine |= (uint64_t)1 << d;
        }
    }
    hdst[0] = 0xFFFFFFFFu;
    auto route = [&](uint32_t i, uint32_t d) {
        if (hdst[i] != d) {
            (void)fabric_set_unicast_route(hdr[i], chip(d), mesh_id);
            hdst[i] = d;
        }
    };
    const uint32_t base_l1 = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t bml1 = base_l1;          // a request page (RB)
    const uint32_t list = base_l1 + RB;     // a request's rows (RB x 8 words)
    const uint32_t buf = list + (RB * 32);  // 2 x SL record slots (two halves)
    const auto S = TensorAccessor(t_args, scr, RB);
    const auto O = TensorAccessor(t_args, out, page);
    const uint32_t nb0 = banks_of(O, page);
    // (more banks than NBMAX: one row a packet, still correct)
    const uint32_t nb = nb0 <= NBMAX ? nb0 : 1;
    uint32_t K = nb0 <= NBMAX ? PAYLOAD / page : 1;
    if (nb * K > SL) {
        K = SL / nb;
    }
    const uint32_t nbk = nb * K;
    conn.open();

    // ---- phase 2: the requests
    (void)wait_phase(sem_go, gen, 2);
    for (uint32_t d = 0; d < N; ++d) {
        if (!((mine >> d) & 1u)) {
            continue;
        }
        noc_async_read(S.get_noc_addr(N + d), bml1, RB);
        noc_async_read_barrier();
        route(0, d);
        const uint64_t dst = tt::tt_fabric::linear::addrgen_detail::get_noc_address(S, me);
        const uint64_t ctr = get_noc_addr(hx, hy, sem_req);
        hdr[0]->to_noc_fused_unicast_write_atomic_inc(NocUnicastAtomicIncFusedCommandHeader{dst, ctr, 1, true}, RB);
        conn.wait_for_empty_write_slot();
        conn.send_current_slot_non_blocking(bml1, RB, reinterpret_cast<uint32_t>(hdr[0]));
        noc_async_writes_flushed();  // (the page and the header are free again)
    }

    // ---- phase 3: every requester's rows. Per destination: its request's rows listed (ascending), then blocks of
    // nb K ranks double-buffered: the reads of block k + 1 run while block k's packets go out (the engine's pattern)
    (void)wait_phase(sem_go, gen, 3);
    const uint64_t dctr = get_noc_addr(hx, hy, sem_data);
    volatile tt_l1_ptr uint32_t* bm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bml1);
    volatile tt_l1_ptr uint32_t* rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(list);
    const bool pow2 = (nb0 & (nb0 - 1)) == 0;
    const uint32_t sh = pow2 ? static_cast<uint32_t>(__builtin_ctz(nb0)) : 0;
    uint64_t ba[64], bb[64];  // (page b of the record buffers: bank b's base; page l = bank l % nb0, slot l / nb0)
    for (uint32_t d = 0; d < N; ++d) {
        if (!((mine >> d) & 1u)) {
            continue;
        }
        const uint32_t e = seg_of(d);
        if (e == 0xFu) {
            continue;
        }
        noc_async_read(S.get_noc_addr(d), bml1, RB);
        noc_async_read_barrier();
        invalidate_l1_cache();
        uint32_t total = 0;
        for (uint32_t wi = 0; wi < RW; ++wi) {
            uint32_t x = bm[wi];
            while (x) {
                rows[total++] = (wi * 32) + ctz32(x);
                x &= x - 1;
            }
        }
        if (total == 0) {
            continue;
        }
        const auto A = TensorAccessor(t_args, get_common_arg_val<uint32_t>(V_ENT + (3 * e)), page);
        const auto B = TensorAccessor(t_args, get_common_arg_val<uint32_t>(V_ENT + (3 * e) + 1), page);
        const uint32_t h = get_common_arg_val<uint32_t>(V_ENT + (3 * e) + 2);
        const uint32_t nbb = nb0 <= 64 ? nb0 : 1;
        for (uint32_t b = 0; b < nbb; ++b) {
            ba[b] = A.get_noc_addr(b);
            bb[b] = B.get_noc_addr(b);
        }
        auto src = [&](uint32_t l) -> uint64_t {
            if (nb0 > 64) {
                return l < h ? A.get_noc_addr(l) : B.get_noc_addr(l);
            }
            const uint32_t bk = pow2 ? (l & (nb0 - 1)) : (l % nb0);
            const uint32_t sl = pow2 ? (l >> sh) : (l / nb0);
            return (l < h ? ba[bk] : bb[bk]) + (static_cast<uint64_t>(sl) * page);
        };
        const uint32_t dst0 = me * R;
        const uint32_t nblk = (total + nbk - 1) / nbk;
        auto fill = [&](uint32_t half, uint32_t blk) {
            if (DG & 8u) {
                return;
            }
            const uint32_t j0 = blk * nbk;
            const uint32_t cnt = total - j0 < nbk ? total - j0 : nbk;
            const uint32_t hb = buf + (half * SL * page);
            const uint32_t kst = K * page;
            uint32_t cls = 0, koff = 0;  // (slot (i % nb) K + i / nb, counted: no division on these cores)
            for (uint32_t i = 0; i < cnt; ++i) {
                noc_async_read(src(rows[j0 + i]), hb + (cls * kst) + koff, page);
                if (++cls == nb) {
                    cls = 0;
                    koff += page;
                }
            }
        };
        fill(0, 0);
        uint32_t half = 0;
        for (uint32_t blk = 0; blk < nblk; ++blk) {
            const uint32_t j0 = blk * nbk;
            const uint32_t cnt = total - j0 < nbk ? total - j0 : nbk;
            noc_async_read_barrier();
            noc_async_writes_flushed();  // (the other half's packets have left L1: its slots and headers are free)
            const bool last = blk + 1 == nblk;
            const uint32_t ncls = cnt < nb ? cnt : nb;
            const uint32_t hb = buf + (half * SL * page);
            for (uint32_t c = 0; c < ncls; ++c) {
                const uint32_t nr = (cnt - c + nb - 1) / nb;
                const uint64_t dst = tt::tt_fabric::linear::addrgen_detail::get_noc_address(O, dst0 + j0 + c);
                route(c, d);
                if ((DG & 16u) && !(last && c + 1 == ncls)) {
                    continue;
                }
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hp = hdr[c];
                if (last && c + 1 == ncls) {
                    hp->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{dst, dctr, total, true}, nr * page);
                } else {
                    hp->to_noc_unicast_write(NocUnicastCommandHeader{dst}, nr * page);
                }
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(hb + (c * K * page), nr * page, reinterpret_cast<uint32_t>(hp));
            }
            if (blk + 1 < nblk) {
                fill(half ^ 1, blk + 1);
            }
            half ^= 1;
        }
        noc_async_writes_flushed();
    }
    conn.close();
}
