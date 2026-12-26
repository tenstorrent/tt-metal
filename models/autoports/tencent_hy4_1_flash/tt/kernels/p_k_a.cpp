// Prefill sliding-window attention, NCRISC (NoC 0): everything that arrives. See p_k.hpp.
//
// Multicasts, and why no two are under way in one router (the rule: p_mc.hpp): a head's weights go along a grid row from its
// first group, a group's rows along a grid column (groups 11 and 12: a grid row) from its first head, all to higher coordinates, so that
// none wraps round the grid through other groups' cores. Trees that share a router share a receiver there, and that core is ready for the
// second train only when the first one's count, its last packet, has reached it. A sender waits for all acknowledgements before it goes on.
#include "p_k.hpp"
#include "p_mc.hpp"
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(A_B);
    W32(B + STAMP_A)[0] = get_timestamp_32b();
    noc_async_read(page(get_common_arg_val<uint32_t>(A_CHUNK), 64, 0), B + P_CHUNK, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < 4; ++i) W32(B + CHUNK)[i] = W32(B + P_CHUNK)[i];
    W32(B + CHUNK)[4] = 1;
    const Chunk ch = chunk(B, [] { invalidate_l1_cache(); });
    const uint32_t start = ch.start;
    const uint32_t W = get_common_arg_val<uint32_t>(A_W), W0 = get_common_arg_val<uint32_t>(A_WPAGE), LAT = get_common_arg_val<uint32_t>(A_LAT), KR = get_common_arg_val<uint32_t>(A_KR);
    const uint32_t ROPE = get_common_arg_val<uint32_t>(A_ROPE), QA = get_common_arg_val<uint32_t>(A_QA), GT = get_common_arg_val<uint32_t>(A_G);
    const Me me(get_arg_val<uint32_t>(0), start);
    auto stamp = [&](uint32_t i) { W32(B + STAMP_A)[i] = get_timestamp_32b(); };
    // 1. constants, rope rows of my k rows, a row of the ring; then the weights for the first pass
    for (uint32_t i = me.owns_q() ? 0 : me.n_k() ? 4 : 6; i < 7; ++i) {  // no core has rows of both kinds
        if (i == 4 && me.owns_q()) i = 6;
        noc_async_read(page(get_common_arg_val<uint32_t>(A_CONST), T32, get_common_arg_val<uint32_t>(A_CPAGE) + i), B + P_NW + i * T32, i == 6 ? 64 : T32);
    }
    for (uint32_t i = 0; i < me.n_k(); ++i) noc_async_read(page(ROPE, KRPAGE, me.k_row(i)), B + P_ROPE + i * KRPAGE, KRPAGE);
    if (me.prior() >= 0) {
        const uint32_t row = (start / 32 - me.P + me.prior()) & 31;
        noc_async_read(page(get_common_arg_val<uint32_t>(A_RING), LPAGE, get_common_arg_val<uint32_t>(A_RINGPAGE) + ch.ring * 32 + row), B + P_PRIOR, LPAGE);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < 16; ++i) W32(B + SINK)[i] = W32(B + P_NW + 6 * T32)[i];
    W32(B + L_IN)[0] = 1;
    stamp(1);
    uint32_t nw = 0, ng = 0, wr = 0, gr = 0, kv = 0;
    const uint32_t gi = me.gi(), g0 = me.g - gi;
    const uint32_t wlead = core_of(g0, me.j), box = umin(g0 + G, 11);  // the head's leader and the end of its cores in grid row j
    const bool lead_w = gi == 0, lead_g = me.j == 0;
    const uint32_t glead = core_of(me.g, 0);
    // the head's weights: its first core reads and multicasts, the two groups below the grid's row j read for themselves. Returns when
    // all of the head's cores were ready and the tiles are here.
    auto weights = [&](uint32_t first, uint32_t n, uint32_t dst) {
        ++nw;
        if (!lead_w) {
            noc_semaphore_inc(at(wlead, B + C_WR), 1);
            if (me.g >= 11) {
                wait_ge(B + F_W, nw);
                for (uint32_t i = 0; i < n; ++i) noc_async_read(page(W, WPAGE, first + i), dst + i * WPAGE, WPAGE);
                noc_async_read_barrier();
            } else {
                wait_ge(B + F_W, nw);
            }
            return;
        }
        for (uint32_t i = 0; i < umin(4, n); ++i) noc_async_read(page(W, WPAGE, first + i), dst + i * WPAGE, WPAGE);
        wr += G - 1;
        wait_ge(B + C_WR, wr);
        W32(B + F_SRC)[0] = nw;
        for (uint32_t g = 11; g < g0 + G; ++g) noc_async_write(B + F_SRC, at(core_of(g, me.j), B + F_W), 4);
        const uint32_t a = xy(core_of(g0 + 1, me.j)), b = xy(core_of(box - 1, me.j)), dests = box - g0 - 1;
        const uint64_t mc = get_noc_multicast_addr(a & 0xffff, a >> 16, b & 0xffff, b >> 16, 0);
        for (uint32_t i = 0; i < n; i += 4) {
            noc_async_read_barrier();
            const uint32_t m = umin(4, n - i);
            for (uint32_t k = i + 4; k < umin(i + 8, n); ++k) noc_async_read(page(W, WPAGE, first + k), dst + k * WPAGE, WPAGE);
            noc_async_write_barrier();  // the four pages before
            multicast(dst + i * WPAGE, mc | (dst + i * WPAGE), m * WPAGE, dests, false);  // closed: reads follow
        }
        noc_async_write_barrier();
        noc_async_write_multicast(B + F_SRC, mc | (B + F_W), 4, dests);
        noc_async_write_barrier();
    };
    // `len` bytes that the group's first core has read to `dst` (the same address on all 8), once all are ready for it
    auto spread = [&](uint32_t dst, uint32_t len) {
        ++ng;
        if (!lead_g) {
            noc_semaphore_inc(at(glead, B + C_GR), 1);
            wait_ge(B + F_G, ng);
            return;
        }
        noc_async_read_barrier();
        gr += 7;
        wait_ge(B + C_GR, gr);
        const uint32_t a = xy(core_of(me.g, 1)), b = xy(core_of(me.g, 7));
        const uint64_t mc = get_noc_multicast_addr(a & 0xffff, a >> 16, b & 0xffff, b >> 16, 0);
        W32(B + F_SRC)[0] = ng;
        (void)W32(B + F_SRC)[0];
        multicast(dst, mc | dst, len, 7, true);
        noc_async_write_multicast(B + F_SRC, mc | (B + F_G), 4, 7);
        noc_async_write_barrier();
    };
    for (uint32_t p = 0; p < PASSES; ++p) {
        const bool last2 = PASSES == 2 && p == 1;
        auto homes = [&]() {  // two passes: the first pass's values from DRAM to their place
            wait_ge(B + F_BAR, 3);
            if (me.y < 8) {
                for (uint32_t r = 0; r < me.rows(); ++r) noc_async_read(page(get_common_arg_val<uint32_t>(A_O), OPAGE, value_page(me.row0() + r, me.y)), B + P_HOME + r * OPAGE, OPAGE);
            }
        };
        if (!me.works(p)) {
            if (last2) {
                wait_ge(B + F_BAR, 2);
                noc_semaphore_inc(at(109, B + C_BAR), 1);
                homes();
                noc_async_read_barrier();
            }
            continue;
        }
        const uint32_t w = W0 + me.head(p) * HEAD_PAGES;
        const Span a = me.att(), k = me.kv();
        wait_ge(B + L_OUT, p);  // the values of the pass before are gone
        weights(w, p ? PK_LATE : WQ_PAGES, B + P_WQ);
        if (p == 0) stamp(3);
        wait_ge(B + F_BAR, 1);
        if (p == 0) stamp(2);
        push(H_W);
        for (uint32_t i = 0; i < a.n(); ++i) {
            cb_reserve_back(H_QA, 1);
            const uint32_t s = B + P_QA + (i & 1) * QPAGE;
            noc_async_read(page(ROPE, KRPAGE, a.a + i), B + P_QROPE + (i & 1) * KRPAGE, KRPAGE);
            if (lead_g) noc_async_read(page(QA, QPAGE, a.a + i), s, QPAGE);
            spread(s, QPAGE);
            noc_async_read_barrier();
            push(H_QA);
        }
        cb_reserve_back(H_W, 1);  // q is done
        if (p == 0) stamp(4);
        weights(w + WQ_PAGES, WKV_PAGES, B + P_WKV);
        if (p == 0) stamp(8);
        push(H_W);
        for (uint32_t i = 0; i < k.n(); ++i) {
            cb_reserve_back(H_LAT, 1);
            const uint32_t s = B + P_LAT + (i & 1) * 16 * T16;
            if (lead_g) noc_async_read(page(LAT, LPAGE, k.a + i), s, 16 * T16);
            spread(s, 16 * T16);
            push(H_LAT);
        }
        // rotated keys, where the latents were
        cb_reserve_back(H_LAT, 2);
        wait_ge(B + L_PROD, p + 1);
        cb_reserve_back(H_W, 1);  // K and V of my rows are done
        wait_ge(B + F_BAR, 2);  // all gates are in DRAM
        if (last2) noc_semaphore_inc(at(109, B + C_BAR), 1);
        if (p == 0) stamp(5);
        if (a.n()) {
            const uint32_t v0 = me.first(gi), nv = a.b + me.P - v0;
            if (lead_g) for (uint32_t i = 0; i < nv; ++i) noc_async_read(page(KR, KRPAGE, v0 + i), B + P_KR + i * KRPAGE, KRPAGE);
            spread(B + P_KR, nv * KRPAGE);
            push(H_KR);
            kv += nv;
            wait_ge(B + C_KV, kv);
            push(H_KV);
        }
        if (p == 0) stamp(6);
        for (uint32_t i = 0; i < a.n(); ++i) {
            cb_reserve_back(H_G, 1);
            noc_async_read(page(GT, OPAGE, gate_page(a.a + i, me.head(p))), B + P_GATE + (i & 1) * OPAGE, OPAGE);
            noc_async_read_barrier();
            push(H_G);
            if (PASSES == 2 && p == 0 && i == umin(1, a.n() - 1)) weights(w + 8 * HEAD_PAGES + PK_LATE, WQ_PAGES - PK_LATE, B + P_WQ + PK_LATE * WPAGE);  // of the next pass
            if (last2 && i == umin(1, a.n() - 1)) homes();
        }
        if (last2 && !a.n()) homes();
        noc_async_read_barrier();
    }
    noc_async_full_barrier();
    W32(B + L_A)[0] = 1;
    stamp(7);
}
