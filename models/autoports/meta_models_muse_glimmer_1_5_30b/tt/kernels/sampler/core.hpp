// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The sampler's arithmetic: selection, merge, weights, draw. Plain C++ on 32-bit words, so tests/test_sampler_core.py
// compiles it on the host too. Bit for bit the rule of tt/sampling_ref.py.
#pragma once
#include <cstdint>

namespace sampler {

constexpr uint32_t K = 64;
constexpr int32_t LOWEST = INT32_MIN;

struct Cand {
    int32_t key;  // fp32 bits mapped to a signed integer of the same order
    uint32_t id;
};

struct Params {  // one row, 8 words, written by the host
    uint32_t k;  // 1 = greedy
    uint32_t p;  // Q32, 0xFFFFFFFF = off
    uint32_t gain;
    uint32_t seed_lo, seed_hi;
    uint32_t softcap;  // Q32, 0 = none
    uint32_t pad[2];
};

inline int32_t key_of(int32_t bits) { return bits ^ ((bits >> 31) & 0x7FFFFFFF); }
inline bool worse(const Cand& a, const Cand& b) { return a.key != b.key ? a.key < b.key : a.id > b.id; }

// Largest key of a tile row's 32 fp32 words, from the raw bits. As signed integers they are in order once one value is
// positive; as unsigned ones the smallest is the answer if all are negative. `negative` guesses which from the tile
// before; each pass tells whether it was the right one.
template <typename P>
inline int32_t tile_row_max(P left, P right, bool& negative) {
    for (;;) {
        if (!negative) {
            int32_t m = LOWEST;
            for (P v = left;; v = right) {
                for (uint32_t i = 0; i < 16; i += 4) {
                    const int32_t a = v[i], b = v[i + 1], c = v[i + 2], d = v[i + 3];
                    if (a > m) m = a;
                    if (b > m) m = b;
                    if (c > m) m = c;
                    if (d > m) m = d;
                }
                if (v == right) break;
            }
            if (m >= 0) return m;
        } else {
            uint32_t m = 0xFFFFFFFF;
            for (P v = left;; v = right) {
                for (uint32_t i = 0; i < 16; i += 4) {
                    const uint32_t a = v[i], b = v[i + 1], c = v[i + 2], d = v[i + 3];
                    if (a < m) m = a;
                    if (b < m) m = b;
                    if (c < m) m = c;
                    if (d < m) m = d;
                }
                if (v == right) break;
            }
            if (int32_t(m) < 0) return key_of(int32_t(m));
        }
        negative = !negative;
    }
}

// The `cap` best seen so far; h[0] is the worst of them.
struct Best {
    Cand h[K] = {};
    uint32_t cap, n = 0;
    constexpr explicit Best(uint32_t cap) : cap(cap) {}
    int32_t floor() const { return n == cap ? h[0].key : LOWEST; }  // nothing below it can still enter

    void add(Cand c) {
        if (n < cap) {
            uint32_t i = n++;
            while (i) {
                const uint32_t up = (i - 1) >> 1;
                if (!worse(c, h[up])) break;
                h[i] = h[up];
                i = up;
            }
            h[i] = c;
        } else if (worse(h[0], c)) {
            sift(c, cap);
        }
    }
    void sift(Cand c, uint32_t size) {
        uint32_t i = 0;
        for (uint32_t kid = 1; kid < size; kid = 2 * i + 1) {
            if (kid + 1 < size && worse(h[kid + 1], h[kid])) kid++;
            if (!worse(h[kid], c)) break;
            h[i] = h[kid];
            i = kid;
        }
        h[i] = c;
    }
    void sort() {  // best first
        for (uint32_t size = n; size > 1; size--) {
            const Cand w = h[0], last = h[size - 1];
            sift(last, size - 1);
            h[size - 1] = w;
        }
    }
};

// Best `k` of `lists` sorted lists of K entries each (key LOWEST: absent).
template <typename P>
inline uint32_t merge(const P* list, uint32_t lists, uint32_t k, Cand* out) {
    uint32_t at[8] = {};
    for (uint32_t n = 0; n < k; n++) {
        uint32_t from = lists;
        Cand top{LOWEST, 0};
        for (uint32_t l = 0; l < lists; l++) {
            if (at[l] == K) continue;
            const Cand c{list[l][at[l]].key, list[l][at[l]].id};
            if (c.key != LOWEST && (from == lists || worse(top, c))) {
                top = c;
                from = l;
            }
        }
        if (from == lists) return n;
        at[from]++;
        out[n] = top;
    }
    return k;
}

inline uint32_t mulhi(uint32_t a, uint32_t b) { return (uint64_t(a) * b) >> 32; }

inline uint32_t uniform(uint32_t seed_lo, uint32_t seed_hi, uint32_t position) {  // Philox4x32-10
    uint32_t c0 = position, c1 = 0, c2 = 0, c3 = 0x4D555345, k0 = seed_lo, k1 = seed_hi;
    for (uint32_t i = 0; i < 10; i++) {
        const uint64_t p0 = uint64_t(0xD2511F53) * c0, p1 = uint64_t(0xCD9E8D57) * c2;
        c0 = uint32_t(p1 >> 32) ^ c1 ^ k0;
        c1 = uint32_t(p1);
        c2 = uint32_t(p0 >> 32) ^ c3 ^ k1;
        c3 = uint32_t(p0);
        k0 += 0x9E3779B9;
        k1 += 0xBB67AE85;
    }
    return c0;
}

// 2^-(j / 64), Q31
constexpr uint32_t EXP_TABLE[64] = {
    0x80000000, 0x7E9F0606, 0x7D41D96E, 0x7BE86FBA, 0x7A92BE8B, 0x7940BB9E, 0x77F25CCE, 0x76A7980F,
    0x75606374, 0x741CB528, 0x72DC8374, 0x719FC4B9, 0x70666F76, 0x6F307A41, 0x6DFDDBCC, 0x6CCE8AE1,
    0x6BA27E65, 0x6A79AD56, 0x69540EC9, 0x683199ED, 0x6712460B, 0x65F60A7F, 0x64DCDEC3, 0x63C6BA64,
    0x62B39509, 0x61A3666D, 0x60962665, 0x5F8BCCDB, 0x5E8451D0, 0x5D7FAD59, 0x5C7DD7A4, 0x5B7EC8F2,
    0x5A82799A, 0x5988E209, 0x5891FAC1, 0x579DBC57, 0x56AC1F75, 0x55BD1CDB, 0x54D0AD5A, 0x53E6C9DA,
    0x52FF6B55, 0x521A8AD7, 0x51382182, 0x50582888, 0x4F7A9930, 0x4E9F6CD4, 0x4DC69CDD, 0x4CF022CA,
    0x4C1BF829, 0x4B4A169C, 0x4A7A77D4, 0x49AD1598, 0x48E1E9BA, 0x4818EE22, 0x47521CC6, 0x468D6FAE,
    0x45CAE0F2, 0x450A6ABB, 0x444C0740, 0x438FB0CB, 0x42D561B4, 0x421D1462, 0x4166C34C, 0x40B268FA,
};

inline uint32_t exp2neg(uint32_t y) {  // Q26 -> Q31
    const uint32_t n = y >> 26;
    if (n > 31) return 0;
    const uint32_t f = y & ((1u << 26) - 1);
    const uint32_t r = (uint64_t(f & ((1u << 20) - 1)) * 0xB17217F8u) >> 26;
    const uint32_t r2 = mulhi(r, r), r3 = mulhi(r2, r);
    const uint32_t m = 0xFFFFFFFFu - r + (r2 >> 1) - mulhi(r3, 0x2AAAAAAB);
    return mulhi(EXP_TABLE[f >> 20], m) >> n;
}

inline int32_t tanh_q30(int32_t x) {  // Q28 -> Q30, |x| < 2^31
    const uint32_t a = x < 0 ? -uint32_t(x) : uint32_t(x);
    const uint32_t e = exp2neg(mulhi(a, 0xB8AA3B29));
    const uint32_t d = 0x80000000u + e;
    uint32_t rem = 0x80000000u - e, q = 0;
    if (e == 0) {
        q = 1u << 30;
    } else {
        for (uint32_t i = 0; i < 30; i++) {
            const bool carry = rem >> 31;
            rem <<= 1;
            q <<= 1;
            if (carry || rem >= d) {
                rem -= d;
                q |= 1;
            }
        }
    }
    return x < 0 ? -int32_t(q) : int32_t(q);
}

inline int32_t fixed_q20(int32_t bits) {
    const uint32_t ex = (uint32_t(bits) >> 23) & 0xFF, man = (uint32_t(bits) & 0x7FFFFF) | 0x800000;
    uint32_t mag;
    if (ex >= 138) {
        mag = 0x7FFFFFFF;
    } else if (ex >= 130) {
        mag = man << (ex - 130);
    } else {
        mag = ex > 98 ? man >> (130 - ex) : 0;
    }
    if (ex == 0) mag = 0;
    return bits < 0 ? -int32_t(mag) : int32_t(mag);
}

// A candidate's logit after the softcap: Q30 of the cap, or Q20 without one.
inline int32_t level(int32_t key, uint32_t softcap) {
    const int32_t q = fixed_q20(key_of(key));  // the mapping is its own inverse
    if (!softcap) return q;
    const uint64_t s = (uint64_t(q < 0 ? -uint32_t(q) : uint32_t(q)) * softcap) >> 24;
    const int32_t x = s > 0x7FFFFFFF ? 0x7FFFFFFF : int32_t(s);
    return tanh_q30(q < 0 ? -x : x);
}

// Weights (Q31) of candidates part, part + parts, ... of the n sorted ones; the best one's is 1.
template <typename P>
inline void weights(const Cand* c, uint32_t n, const Params& par, P w, uint32_t part, uint32_t parts) {
    const uint32_t shift = par.softcap ? 22 : 12;
    const int32_t q0 = level(c[0].key, par.softcap);
    bool zero = false;  // and so are all after it
    for (uint32_t i = part; i < n; i += parts) {
        uint32_t v = 0;
        if (!zero) {
            const uint64_t y = (uint64_t(uint32_t(q0 - level(c[i].key, par.softcap))) * par.gain) >> shift;
            v = exp2neg(y > 0xFFFFFFFFu ? 0xFFFFFFFFu : uint32_t(y));
            zero = v == 0;
        }
        w[i] = v;
    }
}

// Index of the drawn candidate from the weights of the n sorted ones.
template <typename P>
inline uint32_t draw(P w, uint32_t n, const Params& par, uint32_t position) {
    uint64_t sum = 0;
    for (uint32_t i = 0; i < n; i++) sum += w[i];
    if (par.p != 0xFFFFFFFFu) {
        const uint64_t limit = ((sum >> 6) * par.p) >> 26;
        uint64_t acc = 0;
        for (uint32_t i = 0; i < n; i++) {
            if (i && acc >= limit) {
                n = i;
                break;
            }
            acc += w[i];
        }
        sum = acc;
    }
    const uint64_t target = ((sum >> 6) * uniform(par.seed_lo, par.seed_hi, position)) >> 26;
    uint64_t acc = 0;
    for (uint32_t i = 0; i < n; i++) {
        acc += w[i];
        if (target < acc) return i;
    }
    return 0;
}

// A key that at least `want` of the maxima reach, close below the want-th largest; LOWEST if they spread too far (then
// every tile qualifies). m[s]: the tile maxima of source s, n[s] of them. count: 256 words of scratch.
template <typename M, typename N>
inline int32_t threshold(M m, N n, uint32_t sources, uint32_t want, uint32_t* count) {
    int32_t top = LOWEST;
    for (uint32_t s = 0; s < sources; s++) {
        const auto* v = m(s);
        for (uint32_t t = 0, e = n(s); t < e; t++) {
            if (v[t] > top) top = v[t];
        }
    }
    if (want == 1) return top;
    for (uint32_t i = 0; i < 256; i++) count[i] = 0;
    constexpr uint32_t SHIFT = 15;  // buckets of 1/16 for a top logit in [16, 32), finer below
    for (uint32_t s = 0; s < sources; s++) {
        const auto* v = m(s);
        for (uint32_t t = 0, e = n(s); t < e; t++) {
            const uint32_t d = (uint32_t(top) - uint32_t(v[t])) >> SHIFT;
            if (d < 256) count[d]++;
        }
    }
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 256; i++) {
        sum += count[i];
        if (sum >= want) {
            const int64_t key = int64_t(top) - int64_t(((i + 1) << SHIFT) - 1);
            return key < LOWEST + 1 ? LOWEST : int32_t(key);
        }
    }
    return LOWEST;
}

}  // namespace sampler
