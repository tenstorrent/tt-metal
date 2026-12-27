// Worker core, first data movement: index phase, then tasks: takes tickets, asks the readers for weights, gathers inputs.
#include "p_x.hpp"

uint16_t cnt[NE], pos[NE];

void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), me = get_arg_val<uint32_t>(0);
    constexpr uint32_t XRM = 0, N = PT / PNI, PER = NE / PNI;
    volatile uint32_t* st = W32(B + STAMPS);
    st[0] = get_timestamp_32b();
    if (me < PNI) {
        const volatile uint16_t* ids = W16(B + IDS);
        const volatile uint32_t* w = W32(B + WTS);
        for (uint32_t e = 0; e < NE; ++e) cnt[e] = 0;
        for (uint32_t i = 0; i < N * TOPK; ++i) cnt[ids[i]]++;
        uint32_t sum = 0;
        volatile uint16_t* oo = W16(B + OWNOUT);
        for (uint32_t e = 0; e < NE; ++e) {
            pos[e] = sum;
            const uint32_t k = ((e % PNI) * PER + e / PNI) * 2;
            oo[k] = sum;
            oo[k + 1] = cnt[e];
            sum += cnt[e];
        }
        volatile uint32_t* ent = W32(B + ENT);
        for (uint32_t t = 0, i = 0; t < N; ++t)
            for (uint32_t j = 0; j < TOPK; ++j, ++i) {
                const uint32_t p = pos[ids[i]]++;
                ent[2 * p] = me * N + t;
                ent[2 * p + 1] = w[i];
            }
        (void)ent[2 * N * TOPK - 1];
        for (uint32_t j = 0; j < PNI; ++j) noc_async_write(B + OWNOUT + j * PER * 4, at(B, WK + j, B + OWNIN + me * PER * 4), PER * 4);
        noc_async_write_barrier();
        for (uint32_t j = 0; j < PNI; ++j) noc_semaphore_inc(at(B, WK + j, B + C_ROWS), 1);
        noc_async_atomic_barrier();
        wait_eq(B + C_ROWS, PNI);
        const volatile uint32_t* in = W32(B + OWNIN);
        volatile uint32_t* row = W32(B + OWNROW);
        volatile uint16_t* tot = W16(B + TOTOUT);
        for (uint32_t r = 0; r < PER; ++r) {
            uint32_t s = 0;
            for (uint32_t i = 0; i < PNI; ++i) {
                const uint32_t v = in[i * PER + r];
                row[r * PNI + i] = v;
                s += v >> 16;
            }
            tot[r] = s;
        }
        (void)tot[PER - 1];
        noc_async_write(B + TOTOUT, at(B, WK, B + TOTIN + me * PER * 2), PER * 2);
        noc_async_write_barrier();
        noc_semaphore_inc(at(B, WK, B + C_SCHED), 1);
        noc_async_atomic_barrier();
    }
    st[1] = get_timestamp_32b();
    volatile uint32_t* list = W32(B + LIST);
    if (me == 0) {
        wait_eq(B + C_SCHED, PNI);
        constexpr uint32_t MAXU = PCAP / 16;
        const volatile uint16_t* tot = W16(B + TOTIN);
        uint16_t n[MAXU + 2];
        for (uint32_t u = 0; u < MAXU + 2; ++u) n[u] = 0;
        // parts of an expert: its units of 16 tokens spread evenly over ceil(units / MAXU) tasks
        auto parts = [&](auto&& f) {
            for (uint32_t e = 0; e < NE; ++e) {
                const uint32_t c = tot[(e % PNI) * PER + e / PNI], U = (c + 15) >> 4;
                if (U == 0) continue;
                if (U <= MAXU) { f(e, 0, U); continue; }
                const uint32_t p = (U + MAXU - 1) / MAXU, q = U / p, r = U - p * q;
                for (uint32_t i = 0, a = 0; i < p; ++i) { const uint32_t b = a + q + (i < r); f(e, a, b); a = b; }
            }
        };
        parts([&](uint32_t, uint32_t a, uint32_t b) { n[b - a]++; });
        uint32_t s = 0;
        for (uint32_t u = MAXU + 1; u-- > 0;) { const uint32_t c = n[u]; n[u] = s; s += c; }
#ifdef MIX
        // large and small tasks in turns (largest, smallest, second largest, ..), the MIX - 1 smallest at the end: a task's reads are the same
        // whatever its size, so sorted by size alone the workers would limit the stage first and the DRAM at the end
        const uint32_t mixed = s > MIX - 1 ? s - (MIX - 1) : 0;
        auto place = [&](uint32_t p) { return p >= mixed ? p : 2 * p < mixed ? 2 * p : 2 * (mixed - 1 - p) + 1; };
#else
        auto place = [](uint32_t p) { return p; };
#endif
        parts([&](uint32_t e, uint32_t a, uint32_t b) { list[4 + place(n[b - a]++)] = e | a << 9 | b << 18; });
        list[0] = s;
        (void)list[3 + s];
        const uint32_t x0 = get_common_arg_val<uint32_t>(1), y0 = get_common_arg_val<uint32_t>(2), x1 = get_common_arg_val<uint32_t>(3), y1 = get_common_arg_val<uint32_t>(4);
        noc_async_write_multicast(B + LIST, get_noc_multicast_addr(x0, y0, x1, y1, B + LIST), 16 + 4 * s, NHOME - 1);
        noc_async_write_barrier();
        noc_async_write_multicast(B + C_ONE, get_noc_multicast_addr(x0, y0, x1, y1, B + C_LIST), 4, NHOME - 1);
        noc_async_write_barrier();
    } else {
        wait_eq(B + C_LIST, 1);
    }
    invalidate_l1_cache();
    const uint32_t ntask = list[0];
    st[2] = get_timestamp_32b();

    uint32_t task[HDRS], tick[HDRS], taken = 0, q = 0, g = 0, r = 0, stage = 0, gather = 0, sum = 0, sq = 0;
    bool fin = false;
    auto mail = [&](uint32_t bank, uint32_t reader, uint32_t expert, uint32_t slot, uint32_t flag) {
        const uint32_t s = B + STAGE + 16 * stage;
        stage = (stage + 1) & 7;
        W32(s)[0] = expert; W32(s)[1] = B + PRING + slot * EXPERT; W32(s)[2] = slot | flag << 8; W32(s)[3] = flag;
        (void)W32(s)[3];
        noc_async_write(s, at(B, RD + bank * 4 + reader, B + MAIL + me * 16), 16);
        noc_async_writes_flushed();
    };
    for (;;) {
        invalidate_l1_cache();
        const uint32_t freed = *W32(B + C_FREED);
        if (!fin && q == taken * 8) {
            fetch_add(at(B, RD, B + C_TASK), B + C_RET);
            noc_async_atomic_barrier();
            fetch_add_end();
            invalidate_l1_cache();
            const uint32_t t = *W32(B + C_RET);
            if (t >= ntask) {
                fin = true;
#ifdef P_BAD_SUM  // tests only: does check_tasks see it?
                if (me == 1) sq += 2;
#endif
                noc_semaphore_inc(at(B, RD, B + C_SUM), sum);
                noc_semaphore_inc(at(B, RD, B + C_SQ), sq);
                noc_async_atomic_barrier();
                noc_semaphore_inc(at(B, RD, B + C_ENDS), 1);
                volatile uint32_t* h = hdr(B, taken);
                h[1] = 0; (void)h[1]; h[0] = taken + 1;
            } else {
                tick[taken % HDRS] = t;
                sum += t, sq += t * t;
                st[33 + taken % 31] = t;  // for tests/p_dump.py: the tickets, how many, slices asked for
                st[15] = taken + 1;
                task[taken++ % HDRS] = list[4 + t];
            }
        }
        if (q < taken * 8 && q - freed < PSLOTS) {
            // the first bank follows from the task, not from the worker: the slices' bf16 sums depend on their order
            mail((q + tick[(q >> 3) % HDRS]) & 7, tick[(q >> 3) % HDRS] & 3, task[(q >> 3) % HDRS] & 0x1ff, q % PSLOTS, q + 1);
            st[14] = ++q;
            continue;
        }
        if (g < taken) {
            volatile uint32_t* h = hdr(B, g);
            const uint32_t v = task[g % HDRS], e = v & 0x1ff, u0 = v >> 9 & 0x1ff, u1 = v >> 18 & 0x1ff;
            if (r == 0 && h[0] != g + 1) {  // tokens and weights of the task
                noc_async_read(at(B, WK + e % PNI, B + OWNROW + (e / PNI) * PNI * 4), B + SCR, PNI * 4);
                noc_async_read_barrier();
                invalidate_l1_cache();
                uint32_t a = 0, from = B + SCR + PNI * 4, n = 0, lo = u0 * 16, hi = u1 * 16;
                uint32_t src[PNI], num[PNI], m = 0;
                for (uint32_t i = 0; i < PNI; ++i) {
                    const uint32_t x = W32(B + SCR)[i], off = x & 0xffff, c = x >> 16;
                    const uint32_t b0 = a > lo ? a : lo, b1 = a + c < hi ? a + c : hi;
                    if (c && b0 < b1) {
                        const uint32_t addr = B + ENT + (off + b0 - a) * 8, skew = addr & 15, len = (b1 - b0) * 8 + skew;
                        noc_async_read(at(B, WK + i, addr - skew), from, len);
                        src[m] = from + skew;
                        num[m++] = b1 - b0;
                        from += (len + 15) & ~15u;
                    }
                    a += c;
                }
                noc_async_read_barrier();
                invalidate_l1_cache();
                volatile uint16_t* tok = W16((uint32_t)h + H_T);
                volatile uint32_t* wt = W32((uint32_t)h + H_W);
                for (uint32_t i = 0; i < m; ++i)
                    for (uint32_t j = 0; j < num[i]; ++j, ++n) {
                        tok[n] = W32(src[i])[2 * j];
                        wt[n] = W32(src[i])[2 * j + 1];
                    }
                h[1] = u1 - u0;
                h[2] = n;
                for (uint32_t j = n; j < (u1 - u0) * 16; ++j) wt[j] = 0;
                (void)wt[PCAP - 1];
                h[0] = g + 1;
                continue;
            }
            if (cb_pages_reservable_at_back(XRM, 48)) {
                const uint32_t n = h[2], m = n - r < 32 ? n - r : 32, to = get_write_ptr(XRM);
                const uint32_t t0 = get_timestamp_32b();
                volatile uint16_t* tok = W16((uint32_t)h + H_T);
                for (uint32_t i = 0; i < m; ++i) {
                    const uint32_t t = tok[r + i];
                    noc_async_read(at(B, t % NHOME, B + PXH + (t / NHOME) * ROWB), to + i * ROWB, ROWB);
                }
                noc_async_read_barrier();
                gather += get_timestamp_32b() - t0;
                cb_push_back(XRM, 48);
                r += 32;
                if (r >= n) r = 0, ++g;
            }
            continue;
        }
        if (fin && freed == q) break;
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    st[3] = get_timestamp_32b();
    st[4] = taken;
    st[5] = gather;
    st[6] = ntask;
}
