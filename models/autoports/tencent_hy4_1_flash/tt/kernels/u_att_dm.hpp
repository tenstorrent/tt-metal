// user core, data movement of the sparse attention (u_dsa.hpp), the same on both RISCs: half 0 reads groups 0-3 of every unit and moves latents
// 0-255 of the output, half 1 the others
#pragma once
#include "u_dm.hpp"
#include "u_user_cbs.hpp"
#include "u_give_up.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_dm.h"
namespace d16 {
inline void wait_tag(uint32_t a, uint32_t v) {
#ifdef U_BAIL
    const uint32_t t0 = get_timestamp_32b();
#endif
    do { invalidate_l1_cache(); } while (*L(a) != v
#ifdef U_BAIL
        && !gave_up(t0, a, v)
#endif
    );
}
struct Attend {
    uint32_t B, me, chip, item, seq, lat, half;  // lat: the layer's latents
    uint32_t pos;
    inline uint64_t page(uint32_t G) const { return get_noc_addr_from_bank_id<true>(G & 7, lat + (G >> 3) * dsa::GROUP); }
    inline uint32_t unit(uint32_t s) const { return B + UUN + (s >> 3) % NUNIT * UNITB + (s >> 2 & 1) * 1024 + (s & 3) * 128; }
    // group G: 36 pieces of 128 B = [4 tokens x 16 values], two to a tile
    __attribute__((noinline)) void read(uint32_t G, uint32_t s) const {
        const uint64_t a = page(G);
        noc_async_read_one_packet_set_state(a, 128);
        uint32_t src = (uint32_t)a, d = unit(s);
        for (uint32_t t = 0; t < 18; ++t, src += 256, d += 2048) {
            noc_async_read_one_packet_with_state(src, d);
            noc_async_read_one_packet_with_state(src + 128, d + 512);
        }
    }
    void own_row(uint32_t G, uint32_t s) const {  // the new token: into its unit and into the pool
        const uint32_t r = pos & 3, d = unit(s) + r * 32;
        const uint64_t p = page(G) + r * 32;
        wait_tag(B + URDY, seq);
        for (uint32_t i = 0; i < 36; ++i) {
            noc_async_write_one_packet(B + UTOK + i * 32, get_noc_addr(d + (i >> 1) * 2048 + (i & 1) * 512), 32);
            noc_async_write_one_packet(B + UTOK + i * 32, p + i * 128, 32);
        }
        noc_async_write_barrier();
    }
    // the batches: 64 groups each, two buffers. Both RISCs give a page for every batch, also where they had nothing to read
    void run(uint32_t rd, uint32_t fr) const {
        const volatile tt_l1_ptr uint32_t *l = L(B + VUK + vs::LST), *h2 = L(B + VUK + vs::HDR2);
        wait_tag(B + VUK + vs::C_L1, seq);
        const uint32_t n1 = *L(B + VUK + vs::HDR1);
        uint32_t m = ~0u, b = 0;
        auto all = [&] { if (m == ~0u) wait_tag(B + VUK + vs::C_L2, seq), m = h2[0]; };
        for (;; ++b) {
            if (b >= 2) take(fr);
            for (uint32_t g = b * 64 + half * 4; g < b * 64 + 64; g += 8) {
                for (uint32_t s = g; s < g + 4; ++s) {
                    if (s >= n1) all();
                    if (s < m) read(l[s], s);
                }
            }
            if (b * 64 + 64 >= n1) all();
            const bool last = b * 64 + 64 >= m;
            noc_async_read_barrier();
            stamp(B, half ? DM1 : DM0, item, (half ? 4 : 13) + (b != 0));
            if (last && (int32_t)pos >= 0 && (pos >> 2 & 3) == chip && ((m - 1) >> 2 & 1) == half) own_row(l[m - 1], m - 1);
            if (!half) {
                volatile tt_l1_ptr uint32_t* d = L(B + UBD + (b & 1) * 16);
                d[0] = last ? (m - b * 64 + 7) >> 3 : 8, d[1] = last ? h2[1] - b * 256 : 256, d[2] = last;
                (void)d[2];
                d[3] = vs::tag(seq, b + 1);
            }
            give(rd);
            if (last) break;
        }
        for (uint32_t i = 0; i < (b ? 2u : 1u); ++i) take(fr);
    }
    // this half of o of every chip's 8 heads and the divisors of 4 of them: to the lane, or here
    void parts(const uint32_t* lanes, uint32_t fr) const {
        take(fr);
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t c = (chip + 1 + i) & 3, slot = me * 3 + i;
            const uint64_t to = c == chip ? get_noc_addr(B + UCH + (chip * 2 + half) * OPK) : at(lanes[half ^ (me & 1)], B + LOC + slot * OPK);
            const uint32_t face = (c >> 1) * 2, row = (c & 1) * 8;
            for (uint32_t j = 0; j < 16; ++j)
                noc_async_write_one_packet(B + UOB + (half * 8 + (j >> 1)) * 2048 + (face + (j & 1)) * 512 + row * 32, to + j * 256, 256);
            const uint32_t den = B + UOS + 16 * T32 + face * 1024 + (row + half * 4) * 64;
            L(den)[63] = item + 1;  // an odd column: not used
            (void)L(den)[63];
            noc_async_write_one_packet(den, to + 4096, 256);
        }
        noc_async_writes_flushed();
    }
    // the chips' parts are here: rd tells the compute kernel. sinks: exp(sink) of this chip's 8 heads
    void gather(const volatile tt_l1_ptr uint32_t* sinks, uint32_t rd) const {
        for (uint32_t k = half; k < 2; ++k)
            for (uint32_t c = 0; c < 4; ++c) wait_tag(B + UCH + (c * 2 + k) * OPK + OPK - 4, item + 1);
        if (!half) {  // all divisors, chip c in face c, rows = heads, and the sinks below those of chip 0
            for (uint32_t c = 0; c < 4; ++c)
                for (uint32_t k = 0; k < 2; ++k) noc_async_write_one_packet(B + UCH + (c * 2 + k) * OPK + 4096, get_noc_addr(B + UDT + c * 1024 + k * 256), 256);
            volatile tt_l1_ptr uint32_t* t = L(B + UDT);
            noc_async_write_barrier();
            for (uint32_t h = 0; h < 8; ++h) {
                const uint32_t v = sinks[h];
                for (uint32_t c = 0; c < 16; c += 2) t[(8 + h) * 16 + c] = v;
            }
            (void)t[15 * 16 + 14];
        }
        give(rd);
    }
    // o of the user, half of the latents, to its row in the heads' first W cores
    template <class W>
    void rows(W wcore, uint32_t fr) const {
        take(fr);
        Tx tx;
        tx.begin(32);
        for (uint32_t h = 0; h < 8; ++h) {
            const uint32_t core = Tx::core(wcore(h));
            uint32_t s = B + UOF + half * 4096 + h * 32, d = B + OL + half * 8192 + me * 32;
            for (uint32_t j = 0; j < 16; ++j, s += 256, d += 512) tx.send(core, s, d);
        }
        tx.end();
        noc_async_writes_flushed();
        for (uint32_t h = 0; h < 8; ++h) noc_semaphore_inc(at(wcore(h), B + S_KO), 1);
    }
};
}  // namespace d16
