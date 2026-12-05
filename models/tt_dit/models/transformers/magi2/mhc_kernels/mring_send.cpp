// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a70 s23 MoE ring (moe_ring.py), sender: one core per (link l, direction d) of the SP ring. Two streams over one fabric
// connection:
//   X: the token half of direction d (forward: rows 0 .. RF - 1 of every head of a shard, backward: RF .. R - 1) of
//      hop j = 0 .. S - 2 (own shard at j = 0, from x_local; then the half that arrived for hop j, from x_all, once
//      READY_X >= j), to the same x_all page of the next device; arrival slot X(d, j, l) there.
//   A: the accumulator parts of direction d (ring_rs_sched.hpp, RC_MRING: hop k, part pp; ring buffer pages of 32
//      row-major token rows written by the combine cores, once all RC_NC of them counted the part in this sender's
//      done word), to the same ring buffer page of the next device; at the last hop (k = S - 1) the next device is the
//      owner and the page (8 bf16 tiles, packed as tiles by the combine) goes to its output [1, HL, R, d] TILE.
//      Arrival slot A(d, k, pp, l) there.
// Link l takes the item's pages q with q % L == l. Batches of up to BANK bytes; each batch is taken from the A stream
// when it has a ready part (latency: it feeds the next device's combine), else from the X stream (which runs ahead).
// The slot increment follows an item's last batch on the same route (after its data).
// MR_ROLE 0: one RISC does both, two banks (the next batch is read while the current one is sent). MR_ROLE 1 / 2
// (split, a70 s23): the reader RISC (1) chooses the batches and reads them into CB 0 (MR_SLOTS slots of BANK bytes)
// with a descriptor in CB 3; the writer RISC (2) sends them over the fabric and frees the slots.
// Common runtime args: 0 x_local, 1 x_all, 2 buf, 3 out, 4 gate noc x, 5 gate noc y, 6 slot base, 7 done base, 8 r.
// Runtime args: 0 link l, 1 direction d, then (roles 0, 2) the fabric connection.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "ring_rs_sched.hpp"
#ifndef MR_ROLE
#define MR_ROLE 0
#endif
#if MR_ROLE != 1
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

using namespace tt::tt_fabric::linear::experimental;
#endif

namespace {
struct Batch {
    uint32_t stream;  // 0 X, 1 A, 2 end (split descriptor)
    uint32_t item;    // X: hop j; A: index in the direction's parts (k RC + pp)
    uint32_t j0, nb;  // this link's pages j0 .. j0 + nb - 1 of the item
    uint32_t last;    // the item's last batch: the slot increment follows
};
}  // namespace

void kernel_main() {
    constexpr auto xl_args = TensorAccessorArgs<0>();
    constexpr auto xa_args = TensorAccessorArgs<xl_args.next_compile_time_args_offset()>();
    constexpr auto buf_args = TensorAccessorArgs<xa_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<buf_args.next_compile_time_args_offset()>();
    constexpr uint32_t S = RC_S, L = RC_LW, HL = RC_HL, RC = RC_C, DT = RC_DT;
    constexpr uint32_t PR = MR_PR, R = MR_R, RF = MR_RF, CH = MR_CH, BANK = MR_BANK;
    constexpr uint32_t ROW = DT * 32 * 2;
    constexpr uint32_t XP = PR * ROW;  // x page: PR rows
    constexpr uint32_t AP = 32 * ROW;  // accumulator page: a token tile's 32 rows (16 KB)
    constexpr uint32_t QS = R / PR, QF = RF / PR, NP = S * R / PR;
    constexpr uint32_t XK = BANK / XP, AK = BANK / AP;  // pages per batch
#ifndef RC_MLAST
#define RC_MLAST 0
#endif
    // items per stream (RC_MLAST: the last step's sums stay on the device, S - 1 steps are sent)
    constexpr uint32_t NX = S - 1, NA = (S - (RC_MLAST ? 1 : 0)) * RC;
    constexpr uint32_t XW = 2 * S * L;  // the A slots follow the X slots
    constexpr uint32_t TB = 32 * 32 * 2;  // a bf16 tile (last hop: the page holds DT tiles)
    static_assert(XK >= 1 && AK >= 1 && AP % CH == 0, "bank sizes");
    constexpr uint32_t CB_DATA = 0, CB_HDR = 1, CB_DESC = 3;

    size_t arg = 0;
    const uint32_t l = get_arg_val<uint32_t>(arg++);
    const uint32_t d = get_arg_val<uint32_t>(arg++);
    const auto xl = TensorAccessor(xl_args, get_common_arg_val<uint32_t>(0), ROW);
    const auto xa = TensorAccessor(xa_args, get_common_arg_val<uint32_t>(1), XP);
    const auto buf = TensorAccessor(buf_args, get_common_arg_val<uint32_t>(2), AP);
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(3), TB);
    const uint32_t gate_x = get_common_arg_val<uint32_t>(4), gate_y = get_common_arg_val<uint32_t>(5);
    const uint32_t slot_base = get_common_arg_val<uint32_t>(6);
    volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(7));
    const uint32_t r = get_common_arg_val<uint32_t>(8);
    volatile tt_l1_ptr uint32_t* ready_x = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(MR_READY_X));
    (void)xl;
    (void)done;
    (void)ready_x;
    (void)gate_x;
    (void)gate_y;
    (void)slot_base;

    // this direction's token half: pages q0 .. q0 + QH - 1 of every head
    const uint32_t QH = d == 0 ? QF : QS - QF;
    const uint32_t q0 = d == 0 ? 0 : QF;
    const uint32_t x_pages = HL * QH > l ? (HL * QH - l + L - 1) / L : 0;  // this link's pages of an X item
    auto x_shard = [&](uint32_t j) { return d == 0 ? (r + S - j) % S : (r + j) % S; };
    auto a_item = [&](uint32_t ia) {  // the schedule item of the direction's part ia
        const uint32_t k = ia / RC, pp = ia % RC;
        return ring_rs::item<S, RC, RC_TS, HL>(r, k * 2 * RC + d * RC + pp);
    };
    auto x_page = [&](uint32_t j) {  // page j of this link: h QS + qq
        const uint32_t q = l + j * L;
        const uint32_t h = q / QH;
        return h * QS + q0 + (q - h * QH);
    };
    Noc noc;

#if MR_ROLE != 2
    // stream cursors (advanced when a batch is chosen)
    uint32_t xi = 0, xj = 0, ai = 0, aj = 0, an = 0;
    bool a_open = false;
    auto choose = [&](Batch& b) -> bool {
        if (ai < NA) {
            if (!a_open) {
                invalidate_l1_cache();
                if (done[ai] >= RC_ITEM_NC(ai / RC)) {  // (every core that has tiles of the part: RC_NC, joined more)
                    done[ai] = 0;
                    a_open = true;
                    aj = 0;
                    const ring_rs::Item it = a_item(ai);
                    an = it.m > l ? (it.m - l + L - 1) / L : 0;
                }
            }
            if (a_open) {
                const uint32_t nb = an - aj < AK ? an - aj : AK;
                b = {1, ai, aj, nb, (aj + nb >= an) ? 1u : 0u};
                aj += nb;
                if (b.last) {
                    ++ai;
                    a_open = false;
                }
                return true;
            }
        }
        if (xi < NX) {
            if (xi > 0 && xj == 0) {
                invalidate_l1_cache();
                if (*ready_x < xi) {
                    return false;
                }
            }
            const uint32_t nb = x_pages - xj < XK ? x_pages - xj : XK;
            b = {0, xi, xj, nb, (xj + nb >= x_pages) ? 1u : 0u};
            xj += nb;
            if (b.last) {
                ++xi;
                xj = 0;
            }
            return true;
        }
        return false;
    };
    auto issue_read = [&](const Batch& b, uint32_t dst0) {
        if (b.stream == 0) {
            const uint32_t s = x_shard(b.item);
            for (uint32_t i = 0; i < b.nb; ++i) {
                const uint32_t hq = x_page(b.j0 + i);
                const uint32_t h = hq / QS, qq = hq - h * QS;
                if (b.item == 0) {  // own rows: x_local [HL R, d] row-major
                    for (uint32_t k = 0; k < PR; ++k) {
                        noc.async_read(xl, CoreLocalMem<uint32_t>(dst0 + i * XP + k * ROW), ROW,
                                       {.page_id = h * R + qq * PR + k}, {});
                    }
                } else {
                    noc.async_read(xa, CoreLocalMem<uint32_t>(dst0 + i * XP), XP, {.page_id = h * NP + s * QS + qq}, {});
                }
            }
        } else {
            const ring_rs::Item it = a_item(b.item);
            for (uint32_t i = 0; i < b.nb; ++i) {
                const uint32_t tt = ring_rs::token_tile<IX_T, RC_TS>(it, l + (b.j0 + i) * L);
                noc.async_read(buf, CoreLocalMem<uint32_t>(dst0 + i * AP), AP, {.page_id = tt}, {});
            }
        }
    };
#endif

#if MR_ROLE != 1
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    constexpr uint32_t HDR_STRIDE = (PACKET_HEADER_MAX_SIZE + 31) & ~31u;
    constexpr uint32_t HDRS = MR_HDRS;  // headers per bank (most packets of one batch)
    CircularBuffer cbh(CB_HDR);
    cbh.reserve_back(1);
    const uint32_t hdr_l1 = cbh.get_write_ptr();  // 2 HDRS + 1 headers
    auto hdr_of = [&](uint32_t slot) {
        return reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(hdr_l1 + slot * HDR_STRIDE);
    };
    volatile PACKET_HEADER_TYPE* hdr_inc = hdr_of(2 * HDRS);
    fabric.open_finish();
    auto& link = fabric.has_forward_connection() ? fabric.get_forward_connection() : fabric.get_backward_connection();
    auto send = [&](const Batch& b, uint32_t src0, uint32_t hs) {
        if (b.stream == 0) {
            const uint32_t s = x_shard(b.item);
            for (uint32_t i = 0; i < b.nb; ++i) {
                const uint32_t hq = x_page(b.j0 + i);
                const uint32_t h = hq / QS, qq = hq - h * QS;
                const uint64_t dst = tt::tt_fabric::linear::addrgen_detail::get_noc_address(xa, h * NP + s * QS + qq, 0);
                fabric_unicast_noc_unicast_write(&link, hdr_of(hs++), src0 + i * XP, XP,
                                                 tt::tt_fabric::NocUnicastCommandHeader{dst}, 1);
            }
        } else {
            const ring_rs::Item it = a_item(b.item);
            const bool final_hop = it.k == S - 1;
            for (uint32_t i = 0; i < b.nb; ++i) {
                const uint32_t m = l + (b.j0 + i) * L;
                const uint32_t src = src0 + i * AP;
                if (final_hop) {  // to the owner's output tiles: tile-row lt, DT tiles
                    const uint32_t lt = ring_rs::local_tile<RC_TS>(it, m);
                    for (uint32_t c = 0; c < DT; ++c) {
                        const uint64_t dst = tt::tt_fabric::linear::addrgen_detail::get_noc_address(out, lt * DT + c, 0);
                        fabric_unicast_noc_unicast_write(&link, hdr_of(hs++), src + c * TB, TB,
                                                         tt::tt_fabric::NocUnicastCommandHeader{dst}, 1);
                    }
                } else {
                    const uint32_t tt = ring_rs::token_tile<IX_T, RC_TS>(it, m);
                    for (uint32_t c = 0; c < AP / CH; ++c) {
                        const uint64_t dst = tt::tt_fabric::linear::addrgen_detail::get_noc_address(buf, tt, c * CH);
                        fabric_unicast_noc_unicast_write(&link, hdr_of(hs++), src + c * CH, CH,
                                                         tt::tt_fabric::NocUnicastCommandHeader{dst}, 1);
                    }
                }
            }
        }
    };
    auto send_inc = [&](const Batch& b) {
        uint32_t sl;
        if (b.stream == 0) {
            sl = (d * S + b.item) * L + l;
        } else {
            sl = XW + (d * S * RC + b.item) * L + l;  // (d, k, pp): ((d S + k) RC + pp) L + l
        }
        const uint64_t slot_noc = safe_get_noc_addr(gate_x, gate_y, slot_base + 4 * sl, 0);
        fabric_unicast_noc_unicast_atomic_inc(&link, hdr_inc, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{slot_noc, 1},
                                              1);
        noc.async_writes_flushed();  // (hdr_inc is reused)
    };
#endif

#if MR_ROLE == 0
    CircularBuffer cbs(CB_DATA);
    cbs.reserve_back(1);
    const uint32_t l1 = cbs.get_write_ptr();  // 2 banks of BANK bytes
    Batch cur, nxt;
    bool have = false;
    uint32_t bank = 0;
    while (true) {
        if (!have) {
            if (ai >= NA && xi >= NX) {
                break;
            }
            have = choose(cur);
            if (!have) {
                continue;
            }
            issue_read(cur, l1 + bank * BANK);
        }
        noc.async_read_barrier();
        noc.async_writes_flushed();  // the other bank's packets left L1 before it is refilled
        const bool hn = choose(nxt);
        if (hn) {
            issue_read(nxt, l1 + (bank ^ 1) * BANK);
        }
        send(cur, l1 + bank * BANK, bank * HDRS);
        if (cur.last) {
            send_inc(cur);
        }
        have = hn;
        cur = nxt;
        bank ^= 1;
    }
    noc.async_writes_flushed();
    noc.async_read_barrier();
    fabric.close();
#elif MR_ROLE == 1
    // reader RISC: batches into CB 0 slots, descriptors into CB 3; an end descriptor last
    CircularBuffer cbs(CB_DATA), cbd(CB_DESC);
    Batch b;
    while (ai < NA || xi < NX) {
        if (!choose(b)) {
            continue;
        }
        cbs.reserve_back(1);
        issue_read(b, cbs.get_write_ptr());
        cbd.reserve_back(1);
        volatile tt_l1_ptr uint32_t* dp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbd.get_write_ptr());
        dp[0] = b.stream;
        dp[1] = b.item;
        dp[2] = b.j0;
        dp[3] = b.nb;
        dp[4] = b.last;
        noc.async_read_barrier();
        cbs.push_back(1);
        cbd.push_back(1);
    }
    cbd.reserve_back(1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbd.get_write_ptr())[0] = 2;
    cbd.push_back(1);
#else
    // writer RISC: send each batch, free its slot once its packets left L1
    CircularBuffer cbs(CB_DATA), cbd(CB_DESC);
    while (true) {
        cbd.wait_front(1);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* dp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbd.get_read_ptr());
        const Batch b = {dp[0], dp[1], dp[2], dp[3], dp[4]};
        cbd.pop_front(1);
        if (b.stream == 2) {
            break;
        }
        cbs.wait_front(1);
        send(b, cbs.get_read_ptr(), 0);
        noc.async_writes_flushed();
        if (b.last) {
            send_inc(b);
        }
        cbs.pop_front(1);
    }
    noc.async_writes_flushed();
    fabric.close();
#endif
}
