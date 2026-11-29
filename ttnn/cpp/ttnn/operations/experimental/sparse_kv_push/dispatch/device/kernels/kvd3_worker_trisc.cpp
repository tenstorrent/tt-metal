// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch v3 worker, CPU part on the TRISCs (KVD3=WTRISC=1; kvd3_common.hpp plan layout): for each landed
// slot of its classes (class c on TRISC c % 3), wait for the packet (arrival count, KVD_SEQ stamps), decode its
// entries, route them (straight on, turn: span), and write the slot's plan: the rows a port gets, and per row its
// onward ports with their entry words and the gather page. The worker (BRISC / NCRISC) moves the rows (NoC writes),
// opens and publishes the onward slots and returns credits. No NoC here; only small L1 words.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "kvd3_common.hpp"
#include "kvd3_origin.hpp"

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
#ifdef KVD3_LEAF
    // an onward copy to direction d with `hops` left is a leaf when the next chip needs the row and sends it nowhere:
    // one hop left (no straight copy there) and no turn there (it turns only moving along the row's first axis)
    auto leaf_at = [&](uint32_t d, uint32_t hops, uint32_t order, uint32_t m, uint32_t g) -> bool {
        if (hops != 1) {
            return false;
        }
        const uint32_t nr = d < 2 ? my_r : (d == 2 ? (my_r + 1) % R : (my_r + R - 1) % R);
        const uint32_t nc = d >= 2 ? my_c : (d == 0 ? (my_c + 1) % C : (my_c + C - 1) % C);
        if (!(m >> (nr * C + nc) & 1)) {
            return false;
        }
        const bool dx = d < 2;
        return dx != (order == 0) || rt.turn(!dx, nr, nc, m, hbit(g, kTieBit)) == 0;
    };
#endif

#ifdef KVD3_PTRISC
    // ---- origin routing (KVD3=PTRISC=1, kvd3_origin.hpp): walker 3 pi + t's units, a row at a time between decodes
#ifdef KVD_ABL_RT_ONE
    constexpr uint32_t P3 = KVD3_PT_P;
#else
    constexpr uint32_t P3 = 3 * KVD3_PT_P;
#endif
    constexpr uint32_t L = KVD3_PT_L;
    constexpr uint32_t kGW = 2;
    constexpr uint32_t wpb = stripe / 32;
    const uint32_t pi = get_arg_val<uint32_t>(25);
#ifdef KVD_ABL_RT_ONE
    const uint32_t walker = pi;  // (TRISC 2's units: the others have none, kOpJjCount 0)
#else
    const uint32_t walker = 3 * pi + t;
#endif
    const uint32_t lane = (walker / KVD3_PT_LANES3) % L;
    (void)lane;
#if defined(KVD3_LEAF) && KVD3_LEAF == 1
    const uint32_t leaf_l = get_arg_val<uint32_t>(4);  // (this worker core's link)
#endif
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
    uint32_t r_pass = 0;  // (KVD_ABL=DEEP_FIRST: 0 the deep rows, 1 the rest)
    (void)r_pass;
    auto room = [&](uint32_t r) { return kOrRingN - (prod[r] - rh[r][kOrConsumed]); };
    const uint32_t ts0 = stats_clock();
    uint32_t cy_dec = 0, cy_rt = 0, n_full = 0;  // (KVD_STATS: in ring (t, 0)'s header words 8..12)
    (void)cy_dec;
    auto put = [&](uint32_t r, uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3) {
        auto* e = rh[r] + kOrRingHdr / 4 + (prod[r] % kOrRingN) * 4;
        e[0] = e0;
        e[1] = e1;
        e[2] = e2;
        e[3] = e3;
        ++prod[r];
    };
    auto block_in_part = [&](uint32_t gblock) {
        if constexpr (KVD_PART == 0) {
            return true;
        }
        const bool in_prefix = has_split == 0 || gblock < split_block;
        return in_prefix == (KVD_PART == 1);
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
            rh[0][12] = stats_clock() - ts0;
        }
        const uint32_t p0 = prod[0], p1 = prod[1];
        bool moved = false;
        while (budget != 0) {
            if (!in_word) {
                if (!in_unit) {
                    if (r_j == r_cnt) {
#ifdef KVD_ABL_DEEP_FIRST
                        if (r_pass == 0) {  // (the deep rows went out first: now the rest)
                            r_pass = 1;
                            r_j = 0;
                            continue;
                        }
#endif
                        fence_rw();
                        rh[0][kOrProduced] = prod[0];
                        rh[1][kOrProduced] = prod[1];
                        fence_rw();
                        rh[0][kOrFin] = 1;
                        rh[1][kOrFin] = 1;
                        r_done = true;
                        rh[0][11] = stats_clock() - ts0;
                        return true;
                    }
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
#ifdef KVD_ABL_SYNTH
            constexpr uint32_t kRoomRow = 4 * KVD_ABL_SYNTH + 1;
#else
            constexpr uint32_t kRoomRow = 5;
#endif
            if (room(0) < kRoomRow || room(1) < kRoomRow) {
                ++n_full;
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
#ifdef KVD_ABL_SYNTH
            // (test only) synthetic streaming: each row KVD_ABL_SYNTH times to every direct neighbour (1 hop, the
            // neighbour alone in the mask): class-0 traffic only, no forwarding, no local copies
            for (uint32_t rep = 0; rep < KVD_ABL_SYNTH; ++rep) {
                for (uint32_t d = 0; d < 4; ++d) {
                    const uint32_t q = d * L + lane_of(row + rep, L);
                    if (!(pports >> q & 1)) {
                        continue;
                    }
                    const uint32_t nr = d < 2 ? my_r : (d == 2 ? (my_r + 1) % R : (my_r + R - 1) % R);
                    const uint32_t nc = d >= 2 ? my_c : (d == 0 ? (my_c + 1) % C : (my_c + C - 1) % C);
                    put(or_risc(q, pi), q, entry_word0(row, 1, 0, 0), 1u << (nr * C + nc), local);
                }
            }
            (void)mask;
            continue;
#endif
#ifdef KVD_ABL_DEEP_FIRST
            // two passes over this walker's units: rows whose tree reaches KVD_ABL_DEEP_FIRST hops or more first (the
            // deep classes start sooner), then the others and the copies; a replay keeps this order
            bool deep_row = false;
            const uint32_t mm = mask & ~me_bit;
            if (mm != 0) {
                const RowTree<R, C, WX, WY> tr(mm);
                const uint32_t ord = tr.order(rt, my_r, my_c, row), ti = hbit(row, kTieBit);
                uint32_t depth = 0;
                const uint32_t f = ord == 0 ? rt.xspan(my_c, tr.cols_mask, ti) : rt.yspan(my_r, tr.rows_mask, ti);
                for (int32_t s = -static_cast<int32_t>(span_bwd(f)); s <= static_cast<int32_t>(span_fwd(f)); ++s) {
                    const uint32_t a = static_cast<uint32_t>(s < 0 ? -s : s);
                    uint32_t sp;
                    if (ord == 0) {
                        const uint32_t c =
                            static_cast<uint32_t>((static_cast<int32_t>(my_c + C) + s) % static_cast<int32_t>(C));
                        sp = rt.yspan(my_r, tr.col_bits[c], ti);
                    } else {
                        const uint32_t r =
                            static_cast<uint32_t>((static_cast<int32_t>(my_r + R) + s) % static_cast<int32_t>(R));
                        sp = rt.xspan(my_c, tr.row_bits[r], ti);
                    }
                    const uint32_t dd = a + (span_fwd(sp) > span_bwd(sp) ? span_fwd(sp) : span_bwd(sp));
                    depth = dd > depth ? dd : depth;
                }
                deep_row = depth >= KVD_ABL_DEEP_FIRST;
            }
            if (deep_row != (r_pass == 0)) {
                continue;  // (the other pass's row)
            }
            if (mask & me_bit) {  // (in the pass that takes this row)
#else
            if (mask & me_bit) {
#endif
#if defined(KVD_ABL_W_SPLIT_ROLE)
                put(1 - KVD_ABL_W_SPLIT_ROLE, kOrKindCopy, 0, 0, local);  // (the copies on the own-row RISC)
#elif defined(KVD_ABL_OR_COPY_NC)
                put(1, kOrKindCopy, 0, 0, local);  // (the local copies on NCRISC)
#else
                put(0, kOrKindCopy, 0, 0, local);
#endif
            }
            const uint32_t m = mask & ~me_bit;
            if (m == 0) {
                continue;
            }
            const RowTree<R, C, WX, WY> tree(m);
            const uint32_t order = tree.order(rt, my_r, my_c, row);
            const uint32_t tie = hbit(row, kTieBit);
            for (uint32_t d = 0; d < 4; ++d) {
#ifdef KVD_ABL_ROW_LANE
                const uint32_t q = d * L + lane_of(row, L);  // (a row's link by its hash, not the walker's)
#else
                const uint32_t q = d * L + lane;
#endif
                if (!(pports >> q & 1)) {
                    continue;
                }
                const uint32_t hops = tree.own_hops(rt, my_r, my_c, order, d, tie);
#if defined(KVD3_LEAF) && KVD3_LEAF == 1
                // (a first-hop leaf: the worker's leaf slots of direction d, sent on this core's own link)
                if (hops != 0 && (pports >> (d * L + leaf_l) & 1) && leaf_at(d, hops, order, m, row)) {
                    put(or_risc(q, pi), q | kOrKindLeaf, out_page(row, N, stripe, owner_slot_rows), 0, local);
                    continue;
                }
#endif
                if (hops != 0) {
                    put(or_risc(q, pi), q, entry_word0(row, hops, 0, order), m, local);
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
#endif
#ifndef KVD3_PTRISC
    constexpr bool r_done = true;
#endif
    uint32_t done[G];
    bool ended[G];
    uint32_t left = 0;
    for (uint32_t c = 0; c < G; ++c) {
        done[c] = 0;
#ifdef KVD_ABL_RT_ONE
        ended[c] = t == 2 || c % 2 != t;  // (TRISCs 0 and 1 decode, by class parity)
#else
        ended[c] = c % 3 != t;
#endif
        left += ended[c] ? 0 : 1;
    }
    while (left != 0 || !r_done) {
        bool did = false;
        for (uint32_t c = 0; c < G; ++c) {
            if (ended[c] || cw[w_arrived(c)] == done[c]) {
                continue;
            }
            did = true;
#if defined(KVD_STATS) && defined(KVD3_PTRISC)
            const uint32_t td0 = stats_clock();
#endif
#ifdef KVD_LAT
            const uint32_t t_seen = stats_clock();
#endif
            const uint32_t s = done[c] % pool_depth(c, pool);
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
#ifdef KVD3_LEAF
                uint32_t need_l[4] = {0, 0, 0, 0};
#endif
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t w0 = ents[2 * i], m = ents[2 * i + 1];
                    const uint32_t g = entry_row(w0), hops = entry_hops(w0), gen = entry_gen(w0),
                                   order = entry_order(w0);
                    auto* pr = pl + kPlanHdrWords + i * kPlanRowWords;
                    uint32_t meta = 0, no = 0;
                    // out no to port td with `oh` hops left (a leaf: its output page, no entry)
                    auto out = [&](uint32_t td, uint32_t oh) {
#ifdef KVD3_LEAF
                        if (leaf_at(td, oh, order, m, g)) {
                            pr[1 + no] = out_page(g, N, stripe, owner_slot_rows);
                            meta |= (td << (2 + 2 * no)) | (1u << (9 + no));
                            ++no;
                            ++need_l[td];
                            return;
                        }
#endif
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
#ifdef KVD3_LEAF
                    pl[kPlanLeafNeed + td] = need_l[td];
#endif
                }
            }
#ifdef KVD_LAT
            pl[8] = t_seen;
            pl[9] = stats_clock();
#endif
            fence_rw();
            pl[0] = done[c] + 1;  // (the plan is the worker's now)
            ++done[c];
#if defined(KVD_STATS) && defined(KVD3_PTRISC)
            cy_dec += stats_clock() - td0;
            rh[0][8] = cy_dec;
#endif
        }
#ifdef KVD3_PTRISC
        {
            const uint32_t tr = stats_clock();
#ifdef KVD_ABL_RT_BUSY
            route_step(did ? KVD_ABL_RT_BUSY : 32);  // (rows routed a decoding round)
#else
            route_step(did ? 2 : 32);  // (decoding first: the forwarded traffic)
#endif
            cy_rt += stats_clock() - tr;
            rh[0][9] = cy_rt;
            rh[0][10] = n_full;
        }
#else
        (void)did;
#endif
    }
}
