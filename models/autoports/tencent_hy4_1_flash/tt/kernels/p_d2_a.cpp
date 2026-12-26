// Prefill sparse attention, stage 2a, NCRISC (NoC 0): everything read from DRAM. See p_d2.hpp.
#include "p_d2.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B);
    Clock clock(B, 0);  // 0 inputs and weights, 1 keys, 2 nothing to do, 5 waiting for scores, 6 looking at scores, 7 cuts, 8 telling the team
    W32(B + STAMP_A)[0] = get_timestamp_32b();
    noc_async_read(page(carg(A_CHUNK), T32, 0), B + CHUNK, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    W32(B + C_CHUNK)[0] = 1;
    const Me me(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), chunk(B, 0), chunk(B, 1), carg(A_ROW0));
    const uint32_t row = carg(A_ROW0) + me.r;
    if (!me.on() || !me.scored()) return;
    noc_async_read(page(carg(A_HW), T32, row), B + P_HW, T32);
    if (me.heads()) {
        for (uint32_t i = 0; i < 32; ++i) noc_async_read(page(carg(A_QA), T16, row * 32 + i), B + P_QN + i * T16, T16);
        noc_async_read(page(carg(A_ROPE), KRPAGE, row), B + P_ROPE, KRPAGE);
    }
    // all cores read this one page, so no more of it than there is
    noc_async_read(page(carg(A_PT), PTPAGE, chunk(B, 2)), B + P_PT, umin((((me.end + 255) >> 8) * 2 + 63) & ~63u, PTPAGE));
    // tile h: ones in row h. Written here while the inputs are on their way
    uint32_t* o = reinterpret_cast<uint32_t*>(B + P_ONES);
    for (uint32_t i = 0; i < 16 * T16 / 4; i += 4) o[i] = o[i + 1] = o[i + 2] = o[i + 3] = 0;
    for (uint32_t h = 0; h < 16; ++h)
        for (uint32_t i = 0; i < 8; ++i) o[h * 520 + i] = o[h * 520 + 128 + i] = 0x3F803F80;  // a tile and a row on: 512 + 8 words
    (void)*reinterpret_cast<volatile uint32_t*>(B + P_ONES + 15 * 2080 + 512 + 28);
    noc_async_read_barrier();
    invalidate_l1_cache();
    push(H_IN);
    W32(B + STAMP_A)[2] = get_timestamp_32b();
    for (uint32_t i = 0; i < me.heads(); ++i) {
        cb_reserve_back(H_W, 1);
        for (uint32_t p = 0; p < HEADW; ++p) noc_async_read(page(carg(A_WQ), WPAGE, (me.j + i * TEAM) * HEADW + p), B + P_WQ + (i & 1) * HEADW * WPAGE + p * WPAGE, WPAGE);
        noc_async_read_barrier();
        cb_push_back(H_W, 1);
    }
    // Three things in whatever order they become possible, never waiting for one while another could go on (the others wait for all
    // three): the start of scoring once all heads' queries are here; keys, two pages of 16 groups make 4 bfp8 tiles [32 groups x 32];
    // the best groups of a portion for half of this core's queries
    W32(B + STAMP_A)[3] = get_timestamp_32b();
    volatile uint16_t* pt = reinterpret_cast<volatile uint16_t*>(B + P_PT);
    const uint32_t blocks = (me.end + 255) >> 8, n = me.my_tiles(), all = me.tiles(), portions = me.q0() < me.q1() ? (all + PORT - 1) / PORT : 0;
    Best best(me, B, 1, clock);
    clock(0);
    bool go = false;
    for (uint32_t i = 0, p = 0; i < n || p < portions || !go;) {
        invalidate_l1_cache();
        if (!go && *W32(B + C_IQ) >= 16) {
            push(H_GO);
            go = true;
        }
        if (i < n && cb_pages_reservable_at_back(H_KEY, 1)) {
            const uint32_t s = me.j + i * TEAM, raw = B + P_KRAW + (i & 1) * 2 * KEYPAGE, out = B + P_KEYS + i % KSLOTS * 4 * T8;
            for (uint32_t k = 0; k < 2; ++k)
                if (2 * s + k < blocks) noc_async_read(page(carg(A_KEY), KEYPAGE, pt[2 * s + k]), raw + k * KEYPAGE, KEYPAGE);
            noc_async_read_barrier();
            for (uint32_t k = 0; k < 2; ++k)
                for (uint32_t t = 0; t < 4; ++t) {
                    const uint32_t from = raw + k * KEYPAGE + t * 544, to = out + t * T8;
                    noc_async_read(get_noc_addr(from), to + k * 32, 32);
                    noc_async_read(get_noc_addr(from + 32), to + 64 + k * 512, 512);
                }
            noc_async_read_barrier();
            push(H_KEY);
            ++i;
            clock(1);
            continue;
        }
        const uint32_t stop = umin(p * PORT + PORT, all);
        clock(2);
        if (p < portions && *W32(B + C_SC) >= stop) best.take(p++, stop);
    }
    best.finish();
    noc_async_full_barrier();
    clock.end(8);
    W32(B + STAMP_A)[1] = get_timestamp_32b();
}
