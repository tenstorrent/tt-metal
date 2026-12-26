// Prefill sliding-window attention, BRISC (NoC 1): everything that leaves. See p_k.hpp.
#include "p_k.hpp"
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(A_B), start = get_common_arg_val<uint32_t>(A_START), base = get_common_arg_val<uint32_t>(A_SEQ) << 12;
    const uint32_t LAT = get_common_arg_val<uint32_t>(A_LAT), KR = get_common_arg_val<uint32_t>(A_KR), QA = get_common_arg_val<uint32_t>(A_QA), GT = get_common_arg_val<uint32_t>(A_G);
    const Me me(get_arg_val<uint32_t>(0), start);
    const bool master = me.core() == 109;
    auto stamp = [&](uint32_t i) { W32(B + STAMP_B)[i] = get_timestamp_32b(); };
    stamp(0);
    uint32_t bars = 0;
    // the master opens barrier `bars` when all 110 cores have counted
    auto gather = [&](bool end = false) {
        ++bars;
        if (master) {
            wait_ge(B + C_BAR, base + 110 * bars);
            if (end) W32(B + C_BAR)[0] = base + 4096;
            W32(B + F_SRC2)[0] = base + bars;
            const uint32_t a = xy(109), b = xy(0);  // NoC 1 runs from the high coordinates to the low ones
            noc_async_write_multicast_loopback_src(B + F_SRC2, get_noc_multicast_addr(a & 0xffff, a >> 16, b & 0xffff, b >> 16, B + F_BAR), 4, 110);
            noc_async_writes_flushed();
        }
    };
    auto enter = [&]() { noc_semaphore_inc(at(109, B + C_BAR), 1); };
    // 1. normalised rows and gates to DRAM
    if (me.owns_q()) {
        cb_wait_front(H_DONE, 1);
        noc_async_write(B + P_QN, page(QA, QPAGE, me.row0() + me.y), QPAGE);
        cb_pop_front(H_DONE, 1);
    }
    for (uint32_t i = 0; i < me.n_k(); ++i) {
        pop(H_DONE);
        const uint32_t v = me.k_row(i) + me.P, s = B + P_LN + i * (LPAGE + KRPAGE);
        noc_async_write(s, page(LAT, LPAGE, v), LPAGE);
        noc_async_write(s + LPAGE, page(KR, KRPAGE, v), KRPAGE);
    }
    if (me.prior() >= 0) {
        pop(H_DONE);
        noc_async_write(B + P_PRIOR, page(LAT, LPAGE, me.prior()), LPAGE);
        noc_async_write(B + P_PRIOR + LPAGE, page(KR, KRPAGE, me.prior()), KRPAGE);
    }
    stamp(1);
    uint32_t n = 0;
    for (uint32_t r = 0; r < me.rows(); ++r) {
        for (uint32_t c = 0; c < PK_COLS; ++c) {
            const uint32_t t = W32(B + TILECOLS)[c];
            if (t >> 8) continue;
            cb_wait_front(H_GATE, 1);
            noc_async_write(B + P_GN + (n++ % GSLOTS) * T16, page(GT, OPAGE, (me.row0() + r) * 16 + (t >> 3), (t & 7) * T16), T16);
            noc_async_writes_flushed();
            cb_pop_front(H_GATE, 1);
        }
    }
    noc_async_write_barrier();
    enter();
    gather();
    wait_ge(B + F_BAR, base + 1);
    stamp(2);
    for (uint32_t p = 0; p < PASSES; ++p) {
        const bool last2 = PASSES == 2 && p == 1;
        if (!me.works(p)) {
            if (last2) gather();
            continue;
        }
        const Span a = me.att(), k = me.kv();
        const uint32_t g0 = me.g - me.gi();
        for (uint32_t i = 0; i < k.n(); ++i) {
            const uint32_t v = k.a + i, s = B + P_PROD + (i % PRODS) * PROW;
            cb_wait_front(H_PROD, 1);
            for (uint32_t pass = 0; pass < 2; ++pass) {
                for (uint32_t c = 0; c < G; ++c) {
                    const Span q = span(c, ATT, R);
                    const uint32_t f = me.first(c);
                    if (!q.n() || v < f || v >= q.b + me.P) continue;
                    const uint32_t to = core_of(g0 + c, me.j);
                    if (pass) {
                        noc_semaphore_inc(at(to, B + C_KV), 1);
                    } else {
                        noc_async_write(s, at(to, B + P_K + (v - f) * KROW), KROW);
                        noc_async_write(s + KROW, at(to, B + P_V + (v - f) * VROW), VROW);
                    }
                }
                if (!pass) noc_async_write_barrier();  // counts may overtake data
            }
            cb_pop_front(H_PROD, 1);
        }
        W32(B + L_PROD)[0] = base + p + 1;
        if (p == 0) stamp(3);
        if (last2) {
            gather();
            wait_ge(B + F_BAR, base + 2);
        }
        for (uint32_t i = 0; i < a.n(); ++i) {
            const uint32_t r = a.a + i, h = me.head(p), s = B + P_OUT + (i & 1) * OPAGE;
            cb_wait_front(H_OUT, 1);
            if (p + 1 < PASSES) {
                noc_async_write(s, page(get_common_arg_val<uint32_t>(A_O), OPAGE, r * 8 + h), OPAGE);
            } else {  // o_proj's input: head h on grid row h % 10, block h / 10 of [rows of the column][8 tiles]
                const uint32_t x = r / PER, block = h / 10 * span(x, PER, R).n() + r % PER;
                noc_async_write(s, at(h % 10 * 11 + x, B + P_HOME + block * OPAGE), OPAGE);
            }
            noc_async_writes_flushed();
            cb_pop_front(H_OUT, 1);
        }
        noc_async_write_barrier();
        W32(B + L_OUT)[0] = base + p + 1;
        if (p == 0) stamp(4);
    }
    stamp(5);
    // the ring: the last 1024 positions. A cut last tile row shares its page with the row 1024 positions before it.
    wait_ge(B + L_A, base + 1);
    const uint32_t len = get_common_arg_val<uint32_t>(A_END) - start, nr = (len + 31) / 32, cut = len & 31;
    const uint32_t oldest = nr > 32 ? nr - 32 : 0, u = me.core();
    int32_t r = u < 32 ? (int32_t)(oldest + u) : u == 32 && cut && nr > 32 ? (int32_t)oldest - 1 : -1;
    if (r >= (int32_t)nr) r = -1;
    if (r >= 0) {
        const uint32_t L = B + P_E, ring = get_common_arg_val<uint32_t>(A_RING), pg = get_common_arg_val<uint32_t>(A_RINGPAGE) + ((start / 32 + r) & 31);
        noc_async_read(page(LAT, LPAGE, me.P + r), L, LPAGE);
        noc_async_read_barrier();
        uint32_t lo = 0, hi = 32;
        if (cut && r == (int32_t)nr - 1) hi = cut;
        if (u == 32) lo = cut;
        if (lo == 0 && hi == 32) {
            noc_async_write(L, page(ring, LPAGE, pg), LPAGE);
        } else {
            for (uint32_t t = 0; t < 20; ++t) {
                for (uint32_t y = lo; y < hi; ++y) {
                    for (uint32_t f = 0; f < 2; ++f) {
                        const uint32_t o = t * T16 + ((y >> 4) * 2 + f) * 512 + (y & 15) * 32;
                        noc_async_write(L + o, page(ring, LPAGE, pg, o), 32);
                    }
                }
            }
        }
        noc_async_write_barrier();
    }
    enter();
    gather(true);
    wait_ge(B + F_BAR, base + PASSES + 1);
    noc_async_full_barrier();
    stamp(6);
}
