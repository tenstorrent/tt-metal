// user core, data movement of the sparse attention (u_dsa.hpp), the same on both RISCs: they share the reads, half 0 moves latents 0-255 of
// the output, half 1 the others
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
    inline uint32_t unit(uint32_t s) const { return B + UUN + (s / BG & 1) * BU * UNITB + (s % BG >> 3) * UNITB + (s >> 2 & 1) * 1024 + (s & 3) * 128; }
    // A group is 36 pieces of 128 B = [4 tokens x 16 values] in a row; two go to a tile. One read brings a group (36 small ones wait 36 times
    // in the banks' queues, behind the 16 KB reads of the weights); writes within the core put its pieces into the tiles
    inline uint32_t stage(uint32_t k) const { return B + UUN + 2 * BU * UNITB + (half * 2 + (k & 1)) * 4 * dsa::GROUP; }
    __attribute__((noinline)) void scatter(uint32_t k, uint32_t s0, uint32_t n) const {
        noc_async_read_barrier_with_trid(1 + (k & 1));
        Tx tx;
        tx.begin(128);
        const uint32_t self = Tx::core(my_x[noc_index] | my_y[noc_index] << 8);
        uint32_t src = stage(k);
        for (uint32_t s = s0; s < s0 + n; ++s)
            for (uint32_t t = 0, d = unit(s); t < 18; ++t, src += 256, d += 2048) {
                tx.send(self, src, d);
                tx.send(self, src + 128, d + 512);
            }
        tx.end();
    }
    __attribute__((noinline)) void fetch(uint32_t k, const volatile tt_l1_ptr uint32_t* G, uint32_t n) const {
        noc_async_writes_flushed();  // what was staged here has left
        noc_async_read_set_trid(1 + (k & 1));
        for (uint32_t i = 0; i < n; ++i) noc_async_read_one_packet(page(G[i]), stage(k) + i * dsa::GROUP, dsa::GROUP);
        noc_async_read_set_trid(0);
    }
    void own_row(uint32_t G, uint32_t s) const {  // the new token: into its unit and into the pool
        const uint32_t r = pos & 3, d = unit(s) + r * 32;
        const uint64_t p = page(G) + r * 32;
        wait_tag(B + URDY, seq);
#ifdef KV_LATE  // attend() needs the row in its unit only. The one in the pool: own_dram, behind the mark
        (void)p;
        for (uint32_t i = 0; i < 36; ++i) noc_async_write_one_packet(B + UTOK + i * 32, get_noc_addr(d + (i >> 1) * 2048 + (i & 1) * 512), 32);
#else
        for (uint32_t i = 0; i < 36; ++i) {
            noc_async_write_one_packet(B + UTOK + i * 32, get_noc_addr(d + (i >> 1) * 2048 + (i & 1) * 512), 32);
            noc_async_write_one_packet(B + UTOK + i * 32, p + i * 128, 32);
        }
#endif
        noc_async_write_barrier();
    }
#ifdef KV_LATE
    // Who could read it: this RISC in the next step (fetch of the open group), a prefill, snapshot or one-user step behind this one. All of them are other programs,
    // and this one ends behind noc_async_full_barrier. UTOK is written again for the next attention layer, which needs this one's output, sent after the flush here
    void own_dram(uint32_t G) const {
#ifdef KV_HOLD  // tests: much later than it could be
        for (const uint32_t t = get_timestamp_32b(); get_timestamp_32b() - t < KV_HOLD;);
#endif
        for (uint32_t i = 0; i < 36; ++i) noc_async_write_one_packet(B + UTOK + i * 32, page(G) + (pos & 3) * 32 + i * 128, 32);
        noc_async_writes_flushed();
    }
#endif
    // Reading the units. A batch is BG groups, BP parts of 4; two batches fit. RISC 1 takes a batch's parts from the front as soon as the
    // list is there, RISC 0 (it brings the query meanwhile) from the back, also while it waits: `Ahead`. Who takes a part says so first:
    // the front looks at the back's claims before it claims, the back after it, so a part can be read twice, but never by nobody.
    // The new token's group is RISC 0's alone: its row is put in behind the read, and a second read would undo that.
    struct Ahead {
        uint32_t b = 0, i = 0, n1 = 0, m = ~0u;  // batch, own parts of it so far, certain groups, all groups (~0: not known yet)
        uint32_t put = 0, got = 0;               // parts asked for, parts in their tiles: at most two on their way
        uint32_t s0[2], n[2];
        bool n1_known = false;
        inline bool arrived() const { return ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (got & 1)); }
    };
    inline bool own_here() const { return (pos >> 2 & 3) == chip; }
    inline volatile tt_l1_ptr uint32_t* claim(uint32_t who, uint32_t b) const { return L(B + UCL + who * 16 + (b & 1) * 4); }
    inline uint32_t claimed(uint32_t who, uint32_t b) const {
        const uint32_t v = *claim(who, b);
        return v >> 5 == vs::tag(seq, b) ? v & 31 : 0;
    }
    // what is known of the list; wait: until group s is
    inline bool known(Ahead& h, uint32_t s, bool wait) const {
        if (!h.n1_known) {
            if (wait) wait_tag(B + VUK + vs::C_L1, seq);
            else if (*L(B + VUK + vs::C_L1) != seq) return false;
            h.n1 = *L(B + VUK + vs::HDR1);
            h.n1_known = true;
        }
        if (s < h.n1 || h.m != ~0u) return true;
        if (wait) wait_tag(B + VUK + vs::C_L2, seq);
        else if (*L(B + VUK + vs::C_L2) != seq) return false;
        h.m = L(B + VUK + vs::HDR2)[0];
        return true;
    }
    void place(Ahead& h) const { scatter(h.got, h.s0[h.got & 1], h.n[h.got & 1]), ++h.got; }
    // asks for the next part of batch h.b: false if it is not known yet or none is left for this RISC (h.i = BP)
    __attribute__((noinline)) bool part(Ahead& h, bool wait) const {
        if (h.i == BP) return false;
        const uint32_t p = half ? h.i : BP - 1 - h.i, s0 = h.b * BG + p * 4;
        if (!known(h, s0 + 3, wait)) return false;
        invalidate_l1_cache();
        const uint32_t mine = vs::tag(seq, h.b) << 5 | (h.i + 1);
        if (half) {
            if (claimed(0, h.b) >= BP - p) return h.i = BP, false;
            *claim(1, h.b) = mine;
        } else {
            *claim(0, h.b) = mine;
            (void)*claim(0, h.b);
            invalidate_l1_cache();
            if (claimed(1, h.b) > p) return h.i = BP, false;
        }
        const volatile tt_l1_ptr uint32_t* l = L(B + VUK + vs::LST);
        const uint32_t end = h.m == ~0u ? h.n1 : own_here() ? h.m - 1 : h.m;
        ++h.i;
        if (s0 >= end) return true;
        const uint32_t k = h.put & 1, n = end - s0 < 4 ? end - s0 : 4;
        if (h.put - h.got == 2) place(h);
        fetch(k, l + s0, n);
        h.s0[k] = s0, h.n[k] = n;
        ++h.put;
        return true;
    }
    void ahead(Ahead& h) const {  // a little of it, if something can be done now
        if (h.put != h.got && h.arrived()) return place(h);
        if (h.put - h.got < 2 && h.b < 2 && !part(h, false) && h.i == BP) ++h.b, h.i = 0;
    }
    void run(Ahead& h, uint32_t rd, uint32_t fr) const {
        for (uint32_t b = 0;; ++b) {
            if (b >= 2) take(fr);
            if (h.b == b) {
                while (part(h, true));
                ++h.b, h.i = 0;
            }
            known(h, b * BG + BG, true);  // the next batch's first group: so both RISCs find the same last batch, whatever they have looked at
            const bool last = h.m != ~0u && b * BG + BG >= h.m, own = last && !half && own_here();
            const uint32_t end = h.m - 1;
            const volatile tt_l1_ptr uint32_t* l = L(B + VUK + vs::LST);
            while (h.got != h.put) place(h);
            if (own) fetch(0, l + end, 1), scatter(0, end, 1);
            noc_async_write_barrier();
            stamp(B, half ? DM1 : DM0, item, (half ? 4 : 13) + (b != 0));
            if (own) own_row(l[end], end);
            if (!half) {
                volatile tt_l1_ptr uint32_t* d = L(B + UBD + (b & 1) * 16);
                d[0] = last ? (h.m - b * BG + 7) >> 3 : BU, d[1] = last ? L(B + VUK + vs::HDR2)[1] - b * BG * 4 : BG * 4, d[2] = last;
                (void)d[2];
                d[3] = vs::tag(seq, b + 1);
            }
            give(rd);
#ifdef KV_LATE
            if (own) own_dram(l[end]);
#endif
            if (last) {
                for (uint32_t i = 0; i < (b ? 2u : 1u); ++i) take(fr);
                return;
            }
        }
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
