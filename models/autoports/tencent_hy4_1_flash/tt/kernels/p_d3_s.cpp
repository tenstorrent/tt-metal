// Prefill sparse attention, stage 3a, sender of latents, NCRISC (NoC 0). The four senders of a set take turns: half N of the set's
// stream is made by sender N % 4, two halves ahead of the head cores. See p_d3.hpp.
#include "p_d3.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B), chip = get_arg_val<uint32_t>(1);
    const Role me(get_arg_val<uint32_t>(0));
    if (!me.sends()) return;
    Clock clock(B, 0);  // 0 start, 1 waiting for lists, 2 making blocks, 3 waiting for reads, 4 for credits, 5 sending
    W32(B + STAMP_A)[0] = get_timestamp_32b();
    const uint32_t set = me.s() / SENDERS, mine = me.s() % SENDERS;
    noc_async_read(page(carg(A_CHUNK), 4096, 0), B + CHUNK, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t start = W32(B + CHUNK)[0] + carg(A_ROW0) * 32, end = W32(B + CHUNK)[1], slot = W32(B + CHUNK)[2];
    noc_async_read(page(carg(A_PT), PTPAGE, slot), B + S_PT, umin((((end + 255) >> 8) * 2 + 63) & ~63u, PTPAGE));
    for (uint32_t i = 0; i < 32; ++i) W32(B + S_ZERO)[i] = 0;
    (void)W32(B + S_ZERO)[31];
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint16_t* pt = reinterpret_cast<const uint16_t*>(B + S_PT);
    auto rect = [&](uint32_t a, uint32_t b) {
        const uint32_t p = W32(B + XYS)[a], q = W32(B + XYS)[b];
        return get_noc_multicast_addr(p & 0xffff, p >> 16, q & 0xffff, q >> 16, 0);
    };
    const uint32_t boxes = set == 2 ? 2 : 1, dests = 32 / boxes;
    const uint64_t to[2] = {set == 2 ? rect(8 * 11, 9 * 11 + 7) : rect(set * 44, set * 44 + 33 + 7), rect(8, 7 * 11 + 9)};
    auto spread = [&](uint32_t from, uint32_t dst, uint32_t n) {
        for (uint32_t b = 0; b < boxes; ++b) noc_async_write_multicast(from, to[b] | dst, n, dests);
    };
    uint32_t N = 0, made = 0, credit = 0;
    clock(0);
    for (uint32_t i = 0; i < rows_of(set); ++i) {
        const uint32_t r = set + i * SETS, p0 = start + r * 32, own0 = p0 / 16, nq = p0 >= end ? 0 : umin(end - p0, 32), join = B + S_JOIN + (i & 1) * JOIN;
        wait_ge(B + F_JOIN + (i & 1) * 16, i + 1);
        clock(1);
        const uint32_t groups = W32(join)[0], blocks = groups ? (groups + 7) / 8 : 1, halves = (blocks + HALF - 1) / HALF;
        const uint32_t* jm = reinterpret_cast<const uint32_t*>(join + JM);
        const uint16_t* jg = reinterpret_cast<const uint16_t*>(join + JG);
        for (uint32_t n = 0; n < halves; ++n, ++N) {
            if (N % SENDERS != mine) continue;
            const uint32_t nb = umin(HALF, blocks - n * HALF), base = B + P_RING + (made++ & 1) * HALF * BLOCK;
            noc_async_writes_flushed();  // the half before the last one has left this buffer
            clock(5);
            uint32_t k = n * HALF * 8;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint32_t blk = base + b * BLOCK;
                uint32_t* mt = reinterpret_cast<uint32_t*>(blk + 18 * T16);
                for (uint32_t s = 0; s < 8; ++s, ++k) {
                    const bool any = k < groups;
                    const uint32_t m = any ? jm[k] : 0, g = any ? jg[k] : 0, face = s >> 2, dst = blk + face * 1024 + (s & 3) * 128;
                    for (uint32_t h = 0; h < 2; ++h) {  // 4 tokens: two words of a face row
                        uint32_t* w = mt + (h * 2 + face) * 128 + (s & 3) * 2;
                        for (uint32_t q = 0, v = m >> (h * 16); q < 16; ++q, v >>= 1, w += 8) w[0] = w[1] = v & 1 ? 0x3F803F80 : 0;
                    }
                    uint64_t src = get_noc_addr(B + S_ZERO);  // no group: zeros, as what lies there from before may be infinite
                    uint32_t step = 0;
                    if (any) {
                        if (g >= own0) {  // tokens of the group itself: up to the token
                            const uint32_t q0 = (g - own0) * 16 + chip * 4;
                            for (uint32_t u = 0; u < 4 && q0 + u < nq; ++u) {
                                uint32_t* w = mt + (((q0 + u) >> 4) * 2 + face) * 128 + ((q0 + u) & 15) * 8 + (s & 3) * 2;
                                w[0] = u ? 0x3F803F80 : 0x3F80;
                                w[1] = u == 3 ? 0x3F803F80 : u == 2 ? 0x3F80 : 0;
                            }
                        }
                        src = page(carg(A_LAT), GROUP, pt[g >> 4] * 16 + (g & 15));
                        step = 128;
                    }
                    noc_async_read_one_packet_set_state(src, 128);
                    uint32_t a = (uint32_t)src, d = dst;
                    for (uint32_t p = 0; p < 18; ++p, d += T16) {
                        noc_async_read_one_packet_with_state(a, d);
                        a += step;
                        noc_async_read_one_packet_with_state(a, d + 512);
                        a += step;
                    }
                }
                (void)*reinterpret_cast<volatile uint32_t*>(mt + 511);
            }
            clock(2);
            noc_async_read_barrier();
            clock(3);
            if (N >= 2) wait_ge(B + C_CR, credit += 32);  // all have used half N - 2
            clock(4);
            const uint32_t f = B + F_SRC + (made & 1) * 32;
            if (n == 0) {
                W32(f)[0] = i + 1;
                W32(f)[1] = blocks;
                (void)W32(f)[1];
                spread(f, B + F_ROW + (i & 1) * 16, 16);
            }
            spread(base, B + P_RING + (N & 1) * HALF * BLOCK, nb * BLOCK);
            W32(f)[4] = N + 1;
            (void)W32(f)[4];
            spread(f + 16, B + F_HALF + (N & 1) * 16, 16);
            clock(5);
        }
        if (i + 2 < rows_of(set)) noc_semaphore_inc(at(sender_core(set, (i + 2) % SENDERS), B + C_JOIN), 1);  // its place is free
    }
    noc_async_full_barrier();
    clock.end(5);
    W32(B + STAMP_A)[1] = get_timestamp_32b();
}
