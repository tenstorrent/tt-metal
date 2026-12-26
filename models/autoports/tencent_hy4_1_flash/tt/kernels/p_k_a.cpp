// Prefill sliding-window attention, NCRISC (NoC 0): everything that arrives. See p_k.hpp.
#include "p_k.hpp"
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
    // 1. constants, rope rows of my k rows; my raw tiles to the owners of their rows
    for (uint32_t i = me.owns_q() ? 0 : me.n_k() ? 4 : 6; i < 7; ++i) {  // no core has rows of both kinds
        if (i == 4 && me.owns_q()) i = 6;
        noc_async_read(page(get_common_arg_val<uint32_t>(A_CONST), T32, get_common_arg_val<uint32_t>(A_CPAGE) + i), B + P_NW + i * T32, i == 6 ? 64 : T32);
    }
    for (uint32_t i = 0; i < me.n_k(); ++i) noc_async_read(page(ROPE, KRPAGE, me.k_row(i)), B + P_ROPE + i * KRPAGE, KRPAGE);
    if (me.prior() >= 0) {
        const uint32_t row = (start / 32 - me.P + me.prior()) & 31;
        noc_async_read(page(get_common_arg_val<uint32_t>(A_RING), LPAGE, get_common_arg_val<uint32_t>(A_RINGPAGE) + ch.ring * 32 + row), B + P_PRIOR, LPAGE);
    }
    for (uint32_t r = 0; r < me.rows(); ++r) {
        const uint32_t oq = r * 11 + me.x, ok = (6 + (r & 3)) * 11 + me.x;
        uint32_t nq = 0, nk = 0;
        for (uint32_t c = 0; c < PK_COLS; ++c) {
            const uint32_t t = W32(B + TILECOLS)[c], src = B + P_IN + (r * PK_COLS + c) * T32;
            if (t >> 8 == 1) noc_async_write(src, at(oq, B + P_QRAW + (t & 255) * T32), T32), ++nq;
            if (t >> 8 == 2) noc_async_write(src, at(ok, B + P_KRAW + ((r >> 2) * 18 + (t & 255)) * T32), T32), ++nk;
        }
        noc_async_write_barrier();  // counts may overtake data
        if (nq) noc_semaphore_inc(at(oq, B + C_RAWQ), nq);
        if (nk) noc_semaphore_inc(at(ok, B + C_RAWK + (r >> 2) * 16), nk);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < 16; ++i) W32(B + SINK)[i] = W32(B + P_NW + 6 * T32)[i];
    if (me.owns_q()) wait_ge(B + C_RAWQ, 32), push(H_TASK);
    for (uint32_t i = 0; i < me.n_k(); ++i) wait_ge(B + C_RAWK + i * 16, 18), push(H_TASK);
    if (me.prior() >= 0) push(H_TASK);
    stamp(1);
    uint32_t bars = 1, nw = 0, ng = 0, wr = 0, gr = 0, kv = 0, outs = 0;
    wait_ge(B + F_BAR, bars);
    stamp(2);
    const uint32_t gi = me.gi(), g0 = me.g - gi;
    const uint32_t wlead = core_of(g0, me.j), box = umin(g0 + G, 11);  // the head's leader and the end of its cores in grid row j
    const bool lead_w = gi == 0, lead_g = me.j == 7;
    const uint32_t glead = core_of(me.g, 7);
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
            noc_async_write_multicast(dst + i * WPAGE, mc | (dst + i * WPAGE), m * WPAGE, dests);
        }
        noc_async_write_multicast(B + F_SRC, mc | (B + F_W), 4, dests);
        noc_async_writes_flushed();
    };
    // `len` bytes that the group's last core has read to `dst` (the same address on all 8), once all are ready for it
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
        const uint32_t a = xy(core_of(me.g, 0)), b = xy(core_of(me.g, 6));
        const uint64_t mc = get_noc_multicast_addr(a & 0xffff, a >> 16, b & 0xffff, b >> 16, 0);
        noc_async_write_multicast(dst, mc | dst, len, 7);
        W32(B + F_SRC)[0] = ng;
        noc_async_write_multicast(B + F_SRC, mc | (B + F_G), 4, 7);
        noc_async_writes_flushed();
    };
    for (uint32_t p = 0; p < PASSES; ++p) {
        const bool last2 = PASSES == 2 && p == 1;
        auto homes = [&]() {  // two passes: the first pass's values from DRAM to their place
            ++bars;
            wait_ge(B + F_BAR, bars);
            if (me.y < 8) {
                for (uint32_t r = 0; r < me.rows(); ++r) noc_async_read(page(get_common_arg_val<uint32_t>(A_O), OPAGE, (me.row0() + r) * 8 + me.y), B + P_HOME + r * OPAGE, OPAGE);
            }
        };
        if (!me.works(p)) {
            if (last2) {
                noc_semaphore_inc(at(109, B + C_BAR), 1);
                homes();
                noc_async_read_barrier();
            }
            continue;
        }
        const uint32_t w = W0 + me.head(p) * HEAD_PAGES;
        const Span a = me.att(), k = me.kv();
        wait_ge(B + L_OUT, p);  // region C is free
        weights(w, WQ_PAGES, B + P_WQ);
        push(H_W);
        if (p == 0) stamp(3);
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
            noc_async_read(page(GT, OPAGE, (a.a + i) * 16 + me.head(p)), B + P_GATE + (i & 1) * OPAGE, OPAGE);
            noc_async_read_barrier();
            push(H_G);
            if (last2 && i == umin(1, a.n() - 1)) homes();
        }
        if (last2 && !a.n()) homes();
        noc_async_read_barrier();
    }
    noc_async_full_barrier();
    W32(B + L_A)[0] = 1;
    stamp(7);
}
