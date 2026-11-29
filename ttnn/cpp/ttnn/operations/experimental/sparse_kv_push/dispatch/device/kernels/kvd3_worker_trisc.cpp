// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch worker, CPU part on the TRISCs (kvd3_common.hpp plan layout):
//   - for each landed slot of its classes (class c on TRISC c % 3), wait for the packet (arrival count, KVD_SEQ
//     stamps), decode its entries, route them (straight on, turn: span), and write the slot's plan: the rows a port
//     gets, and per row its onward ports with their entry words and the gather page;
//   - between decodes, route this chip's own rows of walker 3 pi + t (kvd3_origin.hpp) into the rings.
// The worker (BRISC / NCRISC) moves the rows (NoC reads and writes), opens and publishes the onward slots and returns
// credits. No NoC here; only small L1 words.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "kvd3_common.hpp"
#include "kvd3_origin.hpp"
#ifndef KVD_RPUB
#define KVD_RPUB 4  // routed rows between ring publishes inside a round (0: at the round's end only)
#endif

using namespace kvd;
using namespace kvd3;

namespace {
constexpr uint8_t kXRing[] = {KVD_XRING};
constexpr uint8_t kYRing[] = {KVD_YRING};
inline void fence_rw() { asm volatile("fence" ::: "memory"); }
}  // namespace

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t R = get_compile_time_arg_val(1);
    constexpr uint32_t C = get_compile_time_arg_val(2);
    constexpr bool WX = get_compile_time_arg_val(3) != 0;
    constexpr bool WY = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t G = get_compile_time_arg_val(5);
    constexpr uint32_t B = get_compile_time_arg_val(6);
    constexpr uint32_t pool = get_compile_time_arg_val(7);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t stripe = get_compile_time_arg_val(9);
    constexpr uint32_t owner_slot_rows = get_compile_time_arg_val(10);
    constexpr uint32_t cb_ctrl = get_compile_time_arg_val(11);
    constexpr uint32_t cb_pool = get_compile_time_arg_val(12);
    constexpr uint32_t cb_plan = get_compile_time_arg_val(13);
    constexpr uint32_t sbytes = slot_bytes(B, row_bytes);
#if defined(TRISC_UNPACK)
    constexpr uint32_t t = 0;
#elif defined(TRISC_MATH)
    constexpr uint32_t t = 1;
#else
    constexpr uint32_t t = 2;
#endif

    // the worker's runtime args: present, barrier core (2), f, l, k, me, ...
    if (get_arg_val<uint32_t>(0) == 0) {
        return;  // (another chip's worker core: no release comes)
    }
    const uint32_t f = get_arg_val<uint32_t>(3);
    const uint32_t me = get_arg_val<uint32_t>(6);

    // the worker's release (after the chip barrier, the plans' packet numbers zeroed); MATH and PACK wait in
    // get_tile_address's mailbox until UNPACK has passed it
    UNPACK((cb_wait_front(cb_plan, 1)));
    const uint32_t plan_base = align64(get_tile_address(cb_plan, 0));
    const uint32_t ctrl = get_tile_address(cb_ctrl, 0);
    const uint32_t pool_base = align64(get_tile_address(cb_pool, 0));
    auto* cw = reinterpret_cast<volatile uint32_t*>(ctrl);

    const Routing<R, C, WX, WY> rt{kXRing, kYRing};
    const uint32_t my_r = me / C, my_c = me % C;
    const uint32_t mv = f ^ 1;  // the packets here move in f ^ 1
    const bool mv_x = mv < 2;
    const uint32_t me_bit = 1u << me;

    // ---- origin routing (kvd3_origin.hpp): walker 3 pi + t's units, a row at a time between decodes
    constexpr uint32_t P3 = 3 * KVD3_PT_P;
    constexpr uint32_t L = KVD3_PT_L;
    constexpr uint32_t kGW = 2;
    constexpr uint32_t wpb = stripe / 32;
    const uint32_t pi = get_arg_val<uint32_t>(kWArgPi);
    const uint32_t walker = 3 * pi + t;
    const uint32_t or_base = plan_base + KVD3_ORIGIN_OFF;
    auto* op = reinterpret_cast<volatile uint32_t*>(or_base);
    volatile uint32_t* rh[2] = {
        reinterpret_cast<volatile uint32_t*>(or_base + or_ring_off(t, 0)),
        reinterpret_cast<volatile uint32_t*>(or_base + or_ring_off(t, 1))};
    uint32_t prod[2] = {0, 0};
    bool r_ready = false, r_done = false, in_unit = false, in_word = false;
    Deal deal{};
    uint32_t r_j = 0, r_cnt = 0, r_jj0 = 0, r_v = 0, r_aw = 0, r_aw0 = 0, r_aw1 = 0, r_pm = 0, r_any = 0, r_nz = 0;
    uint32_t r_lb = 0, r_w = 0, n_units = 0, a_lo = 0, a_hi = 0, use_sum = 0, mo = 0, pports = 0, lines = 0, wm = 0;
    uint32_t has_split = 0, split_block = 0;
    uint32_t words[32], nz_of[32];
    auto room = [&](uint32_t r) { return kOrRingN - (prod[r] - rh[r][kOrConsumed]); };
    auto put = [&](uint32_t r, uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3) {
        auto* e = rh[r] + kOrRingHdr / 4 + (prod[r] % kOrRingN) * 4;
        e[0] = e0;
        e[1] = e1;
        e[2] = e2;
        e[3] = e3;
        ++prod[r];
    };
    // the rows this call routes: its part's; a recording routes every part's, a REST row's entries tagged kOrRest
    auto block_rest = [&](uint32_t gblock) { return has_split != 0 && gblock >= split_block; };
    auto block_in_part = [&](uint32_t gblock) {
        if constexpr (KVD_PART == 0 || KVD_REPLAY == 1) {
            return true;
        }
        return block_rest(gblock) == (KVD_PART == 2);
    };
    // up to `budget` rows; true if anything happened
    auto route_step = [&](uint32_t budget) -> bool {
        if (r_done) {
            return false;
        }
        if (!r_ready) {
            if (op[kOpReady] == 0) {
                return false;
            }
            fence_rw();
            deal = Deal{op[kOpVFirst], op[kOpNCold], op[kOpColdSplit], op[kOpHotSplit], op[kOpGLo], op[kOpGHot]};
            n_units = op[kOpNUnits];
            a_lo = op[kOpALo];
            a_hi = op[kOpAHi];
            use_sum = op[kOpUseSum];
            mo = op[kOpMeO];
            pports = op[kOpPortsPresent];
            lines = op[kOpLines];
            wm = op[kOpWm];
            has_split = op[kOpHasSplit];
            split_block = op[kOpSplitBlock];
            r_jj0 = op[kOpJjBase + t];
            r_cnt = op[kOpJjCount + t];
            r_ready = true;
        }
        const uint32_t p0 = prod[0], p1 = prod[1];
        bool moved = false;
        while (budget != 0) {
            if (!in_word) {
                if (!in_unit) {
                    if (r_j == r_cnt) {
                        fence_rw();
                        rh[0][kOrProduced] = prod[0];
                        rh[1][kOrProduced] = prod[1];
                        fence_rw();
                        rh[0][kOrFin] = 1;
                        rh[1][kOrFin] = 1;
                        r_done = true;
                        return true;
                    }
                    if (op[kOpLinesRank] <= r_j) {
                        break;  // (this unit's lines are still being read)
                    }
                    fence_rw();
                    r_v = walker + r_j * P3;
                    const uint32_t g = deal.group(r_v);
                    r_pm = deal.rows(r_v);
                    r_aw0 = g * kGW > a_lo ? g * kGW : a_lo;
                    r_aw1 = g * kGW + kGW < a_hi ? g * kGW + kGW : a_hi;
                    r_aw = r_aw0;
                    in_unit = true;
                }
                if (r_aw == r_aw1) {
                    in_unit = false;
                    ++r_j;
                    continue;
                }
                const uint32_t u = r_aw - a_lo;
                r_lb = u / wpb;
                r_w = u % wpb;
                r_any = 0;
                r_nz = 0;
                if (block_in_part(mo + r_lb * N)) {
                    const uint32_t jj = r_jj0 + r_j;
                    const volatile uint32_t* p =
                        reinterpret_cast<volatile uint32_t*>(lines + jj * N * 64) + (r_aw % 16);
                    const uint32_t smask =
                        use_sum ? reinterpret_cast<volatile uint32_t*>(wm)[jj * kGW + (r_aw - r_aw0)] : ~0u;
                    if (smask != ~0u) {
                        for (uint32_t m = smask; m != 0; m &= m - 1) {
                            const uint32_t i = __builtin_ctz(m);
                            const uint32_t v = p[i * 16];
                            words[r_nz] = v;
                            nz_of[r_nz++] = i;
                            r_any |= v;
                        }
                    } else {
                        for (uint32_t i = 0; i < N; ++i) {
                            const uint32_t v = op[kOpOwnedWords + i] > u ? p[i * 16] : 0;
                            if (v != 0) {
                                words[r_nz] = v;
                                nz_of[r_nz++] = i;
                                r_any |= v;
                            }
                        }
                    }
                    r_any &= r_pm;
                }
                in_word = true;
            }
            if (r_any == 0) {
                in_word = false;
                ++r_aw;
                continue;
            }
            constexpr uint32_t kRoomRow = 5;
            if (room(0) < kRoomRow || room(1) < kRoomRow) {
                break;  // (the DM RISCs are behind: decode meanwhile)
            }
            const uint32_t k = __builtin_ctz(r_any);
            r_any &= r_any - 1;
            --budget;
            moved = true;
            uint32_t mask = 0;
            for (uint32_t z = 0; z < r_nz; ++z) {
                mask |= ((words[z] >> k) & 1) << nz_of[z];
            }
            const uint32_t in_block = r_w * 32 + k;
            const uint32_t row = (mo + r_lb * N) * stripe + in_block;
            const uint32_t local = r_lb * stripe + in_block;
            const uint32_t tag = KVD_REPLAY == 1 && block_rest(mo + r_lb * N) ? kOrRest : 0;
            if (mask & me_bit) {
                put(0, kOrKindCopy | tag, 0, 0, local);
            }
#if KVD_RPUB > 0
            if ((budget % KVD_RPUB) == 0) {  // the rows so far to the DM RISCs now, not at the round's end
                fence_rw();
                rh[0][kOrProduced] = prod[0];
                rh[1][kOrProduced] = prod[1];
            }
#endif
            const uint32_t m = mask & ~me_bit;
            if (m == 0) {
                continue;
            }
            const RowTree<R, C, WX, WY> tree(m);
            const uint32_t order = tree.order(rt, my_r, my_c, row);
            const uint32_t tie = hbit(row, kTieBit);
            for (uint32_t d = 0; d < 4; ++d) {
                const uint32_t q = d * L + lane_of(row, L);  // (a row's link by its hash, not the walker's)
                if (!(pports >> q & 1)) {
                    continue;
                }
                const uint32_t hops = tree.own_hops(rt, my_r, my_c, order, d, tie);
                if (hops != 0) {
                    put(or_risc(q, pi), q | tag, entry_word0(row, hops, 0, order), m, local);
                }
            }
        }
        if (prod[0] != p0 || prod[1] != p1) {
            fence_rw();
            rh[0][kOrProduced] = prod[0];
            rh[1][kOrProduced] = prod[1];
        }
        return moved;
    };
    uint32_t done[G];
    bool ended[G];
    uint32_t left = 0;
    for (uint32_t c = 0; c < G; ++c) {
        done[c] = 0;
        ended[c] = c % 3 != t || c >= KVD_GEFF_V;
        left += ended[c] ? 0 : 1;
    }
#ifdef KVD_COUNT_END
    while (cw[kStop] == 0 || !r_done) {  // (no END: the global stop)
#else
    while (left != 0 || !r_done) {
#endif
        bool did = false;
        for (uint32_t c = 0; c < G; ++c) {
            if (ended[c] || cw[w_arrived(c)] == done[c]) {
                continue;
            }
            did = true;
            const uint32_t s = done[c] % pool;
            const uint32_t slot_l1 = pool_base + pool_offset(c, s, pool, sbytes);
            auto* h = reinterpret_cast<volatile uint32_t*>(slot_l1);
#ifdef KVD_SEQ
            {
                const uint32_t want = kSeqMagic | (done[c] + 1);
                while (h[kHdrSeq] != want) {
                }
                auto* tr = reinterpret_cast<volatile uint32_t*>(
                    slot_l1 + seq_trailer(B, row_bytes, h[kHdrEntries], h[kHdrEnd] != 0));
                while (tr[0] != want) {
                }
            }
#endif
            fence_rw();
            auto* pl =
                reinterpret_cast<volatile uint32_t*>(plan_base + pool_offset(c, s, pool, 1) * plan_slot_bytes(B));
            if (h[kHdrEnd]) {
                pl[1] = 1;
                pl[2] = 0;
                ended[c] = true;
                --left;
            } else {
                const uint32_t n = h[kHdrEntries];
                auto* ents = reinterpret_cast<volatile uint32_t*>(slot_l1 + kSlotHeaderBytes);
                uint32_t need[4] = {0, 0, 0, 0};
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t w0 = ents[2 * i], m = ents[2 * i + 1];
                    const uint32_t g = entry_row(w0), hops = entry_hops(w0), gen = entry_gen(w0),
                                   order = entry_order(w0);
                    auto* pr = pl + kPlanHdrWords + i * kPlanRowWords;
                    uint32_t meta = 0, no = 0;
                    // out no to port td with `oh` hops left
                    auto out = [&](uint32_t td, uint32_t oh) {
                        pr[1 + no] = entry_word0(g, oh, gen + 1, order);
                        meta |= td << (2 + 2 * no);
                        ++no;
                        ++need[td];
                    };
                    if (hops > 1) {
                        out(mv, hops - 1);
                    }
                    if (mv_x == (order == 0)) {
                        const uint32_t sp = rt.turn(!mv_x, my_r, my_c, m, hbit(g, kTieBit));
                        const uint32_t tp = mv_x ? 2u : 0u;
                        if (span_fwd(sp)) {
                            out(tp, span_fwd(sp));
                        }
                        if (span_bwd(sp)) {
                            out(tp + 1, span_bwd(sp));
                        }
                    }
                    if (m & me_bit) {
                        meta |= 1u << 8;
                        pr[4] = out_page(g, N, stripe, owner_slot_rows);
                    }
                    pr[0] = meta | no;
                }
                pl[1] = 0;
                pl[2] = n;
                for (uint32_t td = 0; td < 4; ++td) {
                    pl[4 + td] = need[td];
                }
            }
            fence_rw();
            pl[0] = done[c] + 1;  // (the plan is the worker's now)
            ++done[c];
        }
        route_step(did ? 2 : 32);  // (decoding first: the forwarded traffic)
    }
}
