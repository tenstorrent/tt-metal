// user core, data movement (NoC 1): one user's routing (the 16 best of 512 scores) and scalars of every boundary. Args: user
#include "u_dm.hpp"
#include "bnd.hpp"
using namespace d16;
using bnd::H_K; using bnd::H_P; using bnd::H_STATS; using bnd::word_of;
using bnd::PL_AA; using bnd::PL_BASE; using bnd::PL_FD;  using bnd::PL_M; using bnd::PL_OO; using bnd::PL_POST; using bnd::PL_SA; using bnd::PL_SCALE;
// the 16 largest of this user's 512 scores as a min-heap (dec_best.hpp). Scores lie in rows of 16
struct Best {
    int32_t key[TOPK];  // floats as integers in the same order
    uint32_t id[TOPK];
    int32_t lim;        // a raw value above it may belong here
    static int32_t order(int32_t v) { return v ^ (int32_t)((uint32_t)(v >> 31) >> 1); }
    inline void down(uint32_t i, int32_t v, uint32_t n) {
        for (;;) {
            uint32_t c = 2 * i + 1;
            if (c >= TOPK) break;
            if (c + 1 < TOPK && key[c + 1] < key[c]) ++c;
            if (key[c] >= v) break;
            key[i] = key[c]; id[i] = id[c];
            i = c;
        }
        key[i] = v; id[i] = n;
    }
    // negative floats are negative integers in the wrong order: until 16 values >= 0 are in, everything is looked at
    inline void set_lim() { lim = key[0] >= 0 ? key[0] : INT32_MIN; }
    inline void add(int32_t raw, uint32_t n) {
        const int32_t v = order(raw);
        if (v > key[0]) { down(0, v, n); set_lim(); }
    }
    void scan(uint32_t row) {  // row: address of the user's values 0-15; the next 16 are a face further
        const tt_l1_ptr int32_t* s = reinterpret_cast<const tt_l1_ptr int32_t*>(row);
        for (uint32_t i = 0; i < TOPK; ++i) key[i] = order(s[i]), id[i] = i;
        for (int32_t i = TOPK / 2 - 1; i >= 0; --i) down(i, key[i], id[i]);
        set_lim();
        for (uint32_t f = 1; f < 32; ++f) {
            s += 256;
            for (uint32_t j = 0; j < 16; j += 8) {  // eight at a time: a load's result takes several cycles
                const uint32_t i = 16 * f + j;
                const int32_t a = s[j], b = s[j + 1], c = s[j + 2], d = s[j + 3], e = s[j + 4], g = s[j + 5], h = s[j + 6], k = s[j + 7];
                if (a > lim) add(a, i);
                if (b > lim) add(b, i + 1);
                if (c > lim) add(c, i + 2);
                if (d > lim) add(d, i + 3);
                if (e > lim) add(e, i + 4);
                if (g > lim) add(g, i + 5);
                if (h > lim) add(h, i + 6);
                if (k > lim) add(k, i + 7);
            }
        }
    }
};
// n consecutive words to the first values of planes p...: all loads first, a load's result takes several cycles
template <uint32_t... p>
inline void lay(volatile tt_l1_ptr uint32_t* t, const volatile tt_l1_ptr uint32_t* s) {
    constexpr uint32_t at[4] = {word_of(p)...};
    const uint32_t v0 = s[0], v1 = s[1], v2 = s[2], v3 = s[3];
    t[at[0]] = v0; t[at[1]] = v1; t[at[2]] = v2; t[at[3]] = v3;
}
template <uint32_t p>
inline void lay8(volatile tt_l1_ptr uint32_t* t, const volatile tt_l1_ptr uint32_t* s) {
    lay<p, p + 1, p + 2, p + 3>(t, s);
    lay<p + 4, p + 5, p + 6, p + 7>(t, s + 4);
}
void kernel_main() {
    U_ARGS;
    U_WHO(DM0);
    const uint32_t me = get_arg_val<uint32_t>(0), hub = get_common_arg_val<uint32_t>(A_HUB);
    uint32_t &moe = cnt[0], &g = cnt[1];
    volatile tt_l1_ptr uint32_t *t = L(B + UT), *o = L(B + UO), *gs = L(B + GS);
    auto send_k = [&](uint32_t from) {  // 512 B of the owners' message
        noc_async_write(B + from, at(hub, B + K + 512 * me), 512);
        count_up(at(hub, B + S_KM));
    };
    for (uint32_t it = item0; it < item0 + items; ++it) {
        volatile tt_l1_ptr uint32_t* e = entry(B, it, ntab);
        const uint32_t kind = e[T_KIND];
        if (kind == HEAD) continue;
        for (uint32_t i = 0; i < 10; ++i) t[word_of((i < 8 ? PL_BASE : PL_SCALE - 8) + i)] = L(B + HCB + e[T_CONST] * 64)[i];
        if (kind == ENG) {
            wait_for(B + S_G, g += OWN);
            give(H_P);
            take(H_STATS);
            send_k(UO);
        } else if (kind == MOE) {
            wait_for(B + S_SC, ++moe);
            stamp(B, DM0, it, 0);
            volatile tt_l1_ptr uint16_t* n = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + TIDS);
            volatile tt_l1_ptr uint32_t* w = L(B + TIDS + 32);
            if ((int32_t)L(B + HDR + 4 * H_POS)[me] >= 0) {
                const uint32_t row = B + SCORES + me * 64;
                Best best;
                best.scan(row);
                stamp(B, DM0, it, 1);
                volatile tt_l1_ptr uint32_t *b = L(B + TBIAS + e[T_SUB] * 2048), *q = L(B + TB), *r = L(B + TO);
                for (uint32_t i = 0; i < TOPK; ++i) {
                    const uint32_t id = best.id[i];
                    n[i] = id;
                    q[word_of(i)] = L(row)[id / 16 * 256 + id % 16];
                    q[word_of(16 + i)] = b[id];
                }
                give(H_P);
                take(H_STATS);
                invalidate_l1_cache();
                for (uint32_t i = 0; i < TOPK; ++i) w[i] = r[word_of(i)];
            } else {  // a row that is not in use chooses nothing
                give(H_P);
                take(H_STATS);
                for (uint32_t i = 0; i < TOPK; ++i) n[i] = 0xFFFF, w[i] = 0;
            }
            (void)w[TOPK - 1];
            noc_async_write(B + TIDS, at(hub, B + IDS + 32 * me), 32);
            noc_async_write(B + TIDS + 32, at(hub, B + IDS + 512 + 64 * me), 64);
            count_up(at(hub, B + S_IDS));
            stamp(B, DM0, it, 2);
        }
        wait_for(B + S_G, g += OWN);
        stamp(B, DM0, it, 3);
        give(H_P);
        take(H_STATS);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* q = gs + 4 * (me % 4);  // see u_stats
        lay<0, 1, 2, 3>(t, q);
        lay<4, 5, 6, 7>(t, q + 16);
        lay<8, 9, 10, 11>(t, q + 32);
        lay<12, 13, 14, 15>(t, q + 48);
        for (uint32_t i = 0; i < 4; ++i) t[word_of(PL_SA + i)] = q[16 * (4 + i)];
        t[word_of(PL_AA)] = q[16 * 10];
        t[word_of(PL_OO)] = q[16 * 11 + 1];
        lay8<PL_M>(t, gs + 128);
        lay8<PL_M + 8>(t, gs + 136);
        lay8<PL_M + 16>(t, gs + 192);
        lay8<PL_M + 24>(t, gs + 200);
        lay8<PL_FD>(t, gs + 144);
        lay8<PL_FD + 8>(t, gs + 152);
        lay8<PL_FD + 16>(t, gs + 208);
        lay8<PL_FD + 24>(t, gs + 216);
        (void)t[word_of(PL_FD + 31)];
        give(H_K);
        take(H_STATS);
        send_k(UO);  // root_message (bnd.hpp): rows 0-3 u_i, rows 4-7 k_i, below them the next post weights
        stamp(B, DM0, it, 4);
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 4; ++i) t[word_of(PL_POST + i)] = o[word_of(4 + i)];
    }
    noc_async_full_barrier();
    cnt.save(items);
}
