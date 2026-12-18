// SPDX-License-Identifier: Apache-2.0
// LM head + device sampler pieces (namespace q4::lm), used by test_lmhead.cpp (see docs/LMHEAD_STAGE.md).
//
// Candidate lists: per user row a list of K = 32 (key, vocab id) sorted best first, 256 B = 32 int32 keys followed by
// 32 uint32 ids. key = monotone int32 image of the fp32 logit bits (f2key); order = key descending, then id
// ascending (ties go to the lowest vocab id, like torch.argmax). Empty slots: key INT32_MIN, id 0xFFFFFFFF.
//
// Sampler (integer only: the baby RISC-V cores have no FPU, and integer math is bit-reproducible on host and on both
// chips): w_i = exp(-(l_0 - l_i) / T) in Q24 from a fixed-point exp2, top_k -> top_p -> min_p prefix of the sorted
// candidates, u = splitmix64(seed + (counter + 1) * golden) >> 32, pick the first i with cumsum_i > u * S / 2^32.
#pragma once
#include "common.hpp"

namespace q4::lm {

constexpr uint32_t K = 32;
constexpr uint32_t LIST_BYTES = 256;
constexpr int32_t KEY_MIN = (int32_t)0x80000000;

// --------------------------------------------------------------------------------------------- keys
FORCE_INLINE int32_t f2key(uint32_t b) { return (int32_t)(b ^ ((uint32_t)((int32_t)b >> 31) & 0x7FFFFFFFu)); }
FORCE_INLINE uint32_t key2f(int32_t k) { return (uint32_t)k ^ ((uint32_t)(k >> 31) & 0x7FFFFFFFu); }

FORCE_INLINE void list_init(uint32_t addr) {
    int32_t* k = reinterpret_cast<int32_t*>(addr);
    uint32_t* id = reinterpret_cast<uint32_t*>(addr + 128);
    for (uint32_t i = 0; i < K; i++) {
        k[i] = KEY_MIN;
        id[i] = 0xFFFFFFFFu;
    }
}

// Order: better = larger key, then smaller id. Per-row lists are kept as min-heaps (worst at the root) while
// scanning / merging, and heap-sorted (best first) when a sorted list is needed.
FORCE_INLINE bool better(int32_t ka, uint32_t ia, int32_t kb, uint32_t ib) { return ka > kb || (ka == kb && ia < ib); }

// put (kk, ii) at the root (replacing the worst) and restore the heap of n entries
FORCE_INLINE void sift_root(int32_t* k, uint32_t* id, int32_t kk, uint32_t ii, uint32_t n = K) {
    uint32_t pos = 0;
    while (true) {
        uint32_t c = 2 * pos + 1;
        if (c >= n) {
            break;
        }
        if (c + 1 < n && better(k[c], id[c], k[c + 1], id[c + 1])) {
            c++;  // the worse child
        }
        if (!better(kk, ii, k[c], id[c])) {
            break;
        }
        k[pos] = k[c];
        id[pos] = id[c];
        pos = c;
    }
    k[pos] = kk;
    id[pos] = ii;
}

// heap with few real entries (pruned scan) -> sorted best first, empty slots last: insertion sort of the real
// entries only (cost ~n^2 for n real entries)
FORCE_INLINE void compact_sort(uint32_t addr) {
    int32_t* k = reinterpret_cast<int32_t*>(addr);
    uint32_t* id = reinterpret_cast<uint32_t*>(addr + 128);
    uint32_t n = 0;
    for (uint32_t i = 0; i < K; i++) {
        const int32_t kk = k[i];
        const uint32_t ii = id[i];
        if (kk == KEY_MIN && ii == 0xFFFFFFFFu) {
            continue;
        }
        uint32_t p = n++;
        while (p > 0 && better(kk, ii, k[p - 1], id[p - 1])) {
            k[p] = k[p - 1];
            id[p] = id[p - 1];
            p--;
        }
        k[p] = kk;
        id[p] = ii;
    }
    for (uint32_t i = n; i < K; i++) {
        k[i] = KEY_MIN;
        id[i] = 0xFFFFFFFFu;
    }
}

// heap (worst at root) -> sorted best first, in place
FORCE_INLINE void heap_sort(uint32_t addr) {
    int32_t* k = reinterpret_cast<int32_t*>(addr);
    uint32_t* id = reinterpret_cast<uint32_t*>(addr + 128);
    for (uint32_t end = K - 1; end > 0; end--) {
        const int32_t kk = k[end];
        const uint32_t ii = id[end];
        k[end] = k[0];
        id[end] = id[0];
        sift_root(k, id, kk, ii, end);
    }
}

// heap at `heap` += candidates of list `in` (sorted: stop at the first one that does not enter)
FORCE_INLINE void heap_merge(uint32_t heap, uint32_t in, bool sorted) {
    int32_t* k = reinterpret_cast<int32_t*>(heap);
    uint32_t* id = reinterpret_cast<uint32_t*>(heap + 128);
    const int32_t* ik = reinterpret_cast<const int32_t*>(in);
    const uint32_t* ii = reinterpret_cast<const uint32_t*>(in + 128);
    for (uint32_t i = 0; i < K; i++) {
        const int32_t kk = ik[i];
        if (kk < k[0]) {
            if (sorted) {
                break;
            }
            continue;
        }
        const uint32_t v = ii[i];
        if (!better(kk, v, k[0], id[0])) {
            if (sorted) {
                break;
            }
            continue;
        }
        sift_root(k, id, kk, v);
    }
}

// Merge L lists (256 B each, consecutive at `lists`) into a sorted best-K list at `out`.
// sorted lists: k-way merge with a heap of the L list heads (K pops); unsorted (heap-ordered) lists: threshold
// selection into a K-heap. Heaps live on the stack.
FORCE_INLINE void merge_lists(uint32_t out, uint32_t lists, uint32_t L, bool sorted) {
    int32_t* ok = reinterpret_cast<int32_t*>(out);
    uint32_t* oi = reinterpret_cast<uint32_t*>(out + 128);
    if (sorted) {
        // max-heap of heads: hk/hi = head key/id, hl = list index, hp = position in its list
        constexpr uint32_t LMAX = 128;
        int32_t hk[LMAX];
        uint32_t hi[LMAX], hl[LMAX], hp[LMAX];
        uint32_t n = 0;
        auto lk = [&](uint32_t l, uint32_t p) { return reinterpret_cast<const int32_t*>(lists + l * LIST_BYTES)[p]; };
        auto li = [&](uint32_t l, uint32_t p) {
            return reinterpret_cast<const uint32_t*>(lists + l * LIST_BYTES + 128)[p];
        };
        auto down = [&](uint32_t pos) {
            const int32_t k0 = hk[pos];
            const uint32_t i0 = hi[pos], l0 = hl[pos], p0 = hp[pos];
            while (true) {
                uint32_t c = 2 * pos + 1;
                if (c >= n) {
                    break;
                }
                if (c + 1 < n && better(hk[c + 1], hi[c + 1], hk[c], hi[c])) {
                    c++;
                }
                if (!better(hk[c], hi[c], k0, i0)) {
                    break;
                }
                hk[pos] = hk[c];
                hi[pos] = hi[c];
                hl[pos] = hl[c];
                hp[pos] = hp[c];
                pos = c;
            }
            hk[pos] = k0;
            hi[pos] = i0;
            hl[pos] = l0;
            hp[pos] = p0;
        };
        for (uint32_t l = 0; l < L && l < LMAX; l++) {
            hk[n] = lk(l, 0);
            hi[n] = li(l, 0);
            hl[n] = l;
            hp[n] = 0;
            n++;
        }
        for (int32_t q = (int32_t)n / 2 - 1; q >= 0; q--) {
            down(q);
        }
        for (uint32_t o = 0; o < K; o++) {
            ok[o] = hk[0];
            oi[o] = hi[0];
            const uint32_t l = hl[0], p = hp[0] + 1;
            if (p < K) {
                hk[0] = lk(l, p);
                hi[0] = li(l, p);
                hp[0] = p;
            } else {
                hk[0] = KEY_MIN;
                hi[0] = 0xFFFFFFFFu;
            }
            down(0);
        }
        return;
    }
    int32_t k[K];
    uint32_t id[K];
    for (uint32_t i = 0; i < K; i++) {
        k[i] = KEY_MIN;
        id[i] = 0xFFFFFFFFu;
    }
    // every list's worst entry (heap root) bounds the global K-th from below
    int32_t t0 = KEY_MIN;
    for (uint32_t l = 0; l < L; l++) {
        const int32_t r = reinterpret_cast<const int32_t*>(lists + l * LIST_BYTES)[0];
        t0 = r > t0 ? r : t0;
    }
    for (uint32_t l = 0; l < L; l++) {
        const int32_t* ik = reinterpret_cast<const int32_t*>(lists + l * LIST_BYTES);
        const uint32_t* ii = reinterpret_cast<const uint32_t*>(lists + l * LIST_BYTES + 128);
        int32_t thr = k[0] > t0 ? k[0] : t0;
        for (uint32_t i = 0; i < K; i++) {
            const int32_t kk = ik[i];
            if (kk < thr) {
                continue;
            }
            const uint32_t v = ii[i];
            if (!better(kk, v, k[0], id[0])) {
                continue;
            }
            sift_root(k, id, kk, v);
            thr = k[0] > t0 ? k[0] : t0;
        }
    }
    for (uint32_t end = K - 1; end > 0; end--) {
        const int32_t kk = k[end];
        const uint32_t ii = id[end];
        k[end] = k[0];
        id[end] = id[0];
        sift_root(k, id, kk, ii, end);
    }
    for (uint32_t i = 0; i < K; i++) {
        ok[i] = k[i];
        oi[i] = id[i];
    }
}

// two sorted lists -> sorted best K into out (out must not alias a or b)
FORCE_INLINE void merge2(uint32_t out, uint32_t a, uint32_t b) {
    const int32_t* ak = reinterpret_cast<const int32_t*>(a);
    const uint32_t* ai = reinterpret_cast<const uint32_t*>(a + 128);
    const int32_t* bk = reinterpret_cast<const int32_t*>(b);
    const uint32_t* bi = reinterpret_cast<const uint32_t*>(b + 128);
    int32_t* ok = reinterpret_cast<int32_t*>(out);
    uint32_t* oi = reinterpret_cast<uint32_t*>(out + 128);
    uint32_t p = 0, q = 0;
    for (uint32_t i = 0; i < K; i++) {
        if (better(ak[p], ai[p], bk[q], bi[q])) {
            ok[i] = ak[p];
            oi[i] = ai[p];
            p++;
        } else {
            ok[i] = bk[q];
            oi[i] = bi[q];
            q++;
        }
    }
}

// Scan one fp32 32x32 logits tile (vocab ids gid0 .. gid0+31 in its columns) into the per-row heaps at `cand`
// (row r at cand + r*256), rows 0..B-1. Tile layout: faces of 16x16, face = 2*(r>=16) + (c>=16). Ids arrive in
// ascending order, so a candidate equal to the root never enters (the lower id already in wins).
//
// bnd[r]: a global lower bound on row r's 32nd-best key (from the bound board, see test_lmhead.cpp): 32 distinct
// vocab entries on other cores are known to be >= bnd[r], so a value < bnd[r] can never be in the final top-32 and is
// skipped (values == bnd[r] are kept, so ties resolve exactly as before). mx[r]: the best key this core has inserted
// for row r (posted to the board). Returns true if any mx[r] grew.
// rm: the tile's exact fp32 row maxima in column 0 (TRISC SFPU reduce): with a positive threshold, a row whose max
// is <= the threshold (or negative: raw < 0) is skipped with one load.
FORCE_INLINE bool scan_tile(
    uint32_t tile, uint32_t rm, uint32_t cand, uint32_t B, uint32_t gid0, const volatile int32_t* bnd, int32_t* mx) {
    bool grew = false;
    for (uint32_t r = 0; r < B; r++) {
        int32_t* k = reinterpret_cast<int32_t*>(cand + r * LIST_BYTES);
        uint32_t* id = reinterpret_cast<uint32_t*>(cand + r * LIST_BYTES + 128);
        const int32_t* row = reinterpret_cast<const int32_t*>(tile) + (r >> 4) * 512 + (r & 15) * 16;
        const int32_t bd = bnd[r];
        const int32_t bm1 = bd == KEY_MIN ? KEY_MIN : bd - 1;  // enter iff key > max(root, bnd - 1)
        int32_t thr = k[0] > bm1 ? k[0] : bm1;
        if (rm && thr >= 0 && reinterpret_cast<const int32_t*>(rm)[(r >> 4) * 512 + (r & 15) * 16] <= thr) {
            continue;
        }
        int32_t best = mx[r];
        for (uint32_t h = 0; h < 2; h++) {
            const int32_t* v = row + h * 256;
            const uint32_t g = gid0 + h * 16;
            if (thr >= 0) {
                // threshold is a positive float: raw bits compare as int32 (negative floats are negative ints)
                int32_t m = v[0];
#pragma GCC unroll 15
                for (uint32_t c = 1; c < 16; c++) {
                    m = v[c] > m ? v[c] : m;
                }
                if (m <= thr) {
                    continue;
                }
                for (uint32_t c = 0; c < 16; c++) {
                    const int32_t x = v[c];
                    if (x > thr) {
                        sift_root(k, id, x, g + c);
                        thr = k[0] > bm1 ? k[0] : bm1;
                        best = x > best ? x : best;
                    }
                }
            } else {
                for (uint32_t c = 0; c < 16; c++) {
                    const int32_t x = f2key((uint32_t)v[c]);
                    if (x > thr) {
                        sift_root(k, id, x, g + c);
                        thr = k[0] > bm1 ? k[0] : bm1;
                        best = x > best ? x : best;
                    }
                }
            }
        }
        if (best != mx[r]) {
            mx[r] = best;
            grew = true;
        }
    }
    return grew;
}

// 32nd largest of n (>= 32) keys in a[] (partially reorders a). Quickselect, descending.
FORCE_INLINE int32_t kth_largest(int32_t* a, uint32_t n, uint32_t kth) {
    uint32_t lo = 0, hi = n - 1;
    while (lo < hi) {
        const int32_t piv = a[(lo + hi) >> 1];
        uint32_t i = lo, j = hi;
        while (i <= j) {
            while (a[i] > piv) {
                i++;
            }
            while (a[j] < piv) {
                j--;
            }
            if (i <= j) {
                const int32_t t = a[i];
                a[i] = a[j];
                a[j] = t;
                i++;
                if (j == 0) {
                    break;
                }
                j--;
            }
        }
        if (kth <= j) {
            hi = j;
        } else if (kth >= i) {
            lo = i;
        } else {
            return a[kth];
        }
    }
    return a[kth];
}

// --------------------------------------------------------------------------------------------- sampler
// params row (16 x int32, one 64 B DRAM page per user):
enum Param : uint32_t {
    P_FLAGS = 0,  // bit0: greedy (temperature 0)
    P_TOPK = 1,   // 1..32 (<= 0 or > 32 -> 32)
    P_INVT = 2,   // round(65536 / temperature)
    P_TOPP = 3,   // round(top_p * 2^30), >= 2^30 disables
    P_MINP = 4,   // round(min_p * 2^24), 0 disables
    P_SEED_LO = 5,
    P_SEED_HI = 6,
    P_COUNTER = 7,  // draw counter: incremented on device after each sample
};

constexpr uint32_t EXP2_TBL[64] = {
    1073741824u, 1062175491u, 1050733751u, 1039415261u, 1028218693u, 1017142735u, 1006186087u, 995347464u,
    984625594u,  974019220u,  963527098u,  953147997u,  942880699u,  932724001u,  922676710u,  912737649u,
    902905651u,  893179563u,  883558244u,  874040567u,  864625413u,  855311680u,  846098274u,  836984114u,
    827968132u,  819049271u,  810226483u,  801498734u,  792865000u,  784324269u,  775875538u,  767517817u,
    759250125u,  751071493u,  742980960u,  734977579u,  727060411u,  719228525u,  711481005u,  703816941u,
    696235434u,  688735596u,  681316545u,  673977412u,  666717336u,  659535466u,  652430958u,  645402981u,
    638450708u,  631573326u,  624770026u,  618040012u,  611382493u,  604796689u,  598281827u,  591837143u,
    585461881u,  579155293u,  572916640u,  566745190u,  560640218u,  554601009u,  548626854u,  542717053u};

// fp32 bits -> Q20 fixed point (|x| < 2^39)
FORCE_INLINE int64_t f2fix(uint32_t b) {
    const int32_t e = (int32_t)((b >> 23) & 0xFF);
    if (e == 0) {
        return 0;
    }
    const int64_t m = (int64_t)((b & 0x7FFFFFu) | 0x800000u);
    const int32_t sh = e - 130;  // e - 127 - 23 + 20
    int64_t v;
    if (sh >= 0) {
        v = m << (sh > 39 ? 39 : sh);
    } else {
        v = (sh <= -32) ? 0 : (m >> (-sh));
    }
    return (b >> 31) ? -v : v;
}

// exp(-y) for y >= 0 in Q20 -> Q24
FORCE_INLINE uint32_t exp_neg_q24(int64_t y) {
    if (y >= (32ll << 20)) {
        return 0;
    }
    const int64_t z = (y * 1512775) >> 20;  // y * log2(e), Q20
    const int64_t n = z >> 20;
    if (n >= 25) {
        return 0;
    }
    const uint32_t f = (uint32_t)(z & 0xFFFFF);
    const uint32_t j = f >> 14;
    const uint32_t rr = f & 0x3FFF;
    const int64_t a = ((int64_t)rr * 744261118) >> 20;       // rr * ln2, Q30 (< 2^24)
    const int64_t poly = (1ll << 30) - a + ((a * a) >> 31);  // exp(-a), Q30
    const uint64_t w30 = ((uint64_t)EXP2_TBL[j] * (uint64_t)poly) >> 30;
    return (uint32_t)(w30 >> (6 + n));
}

FORCE_INLINE uint32_t rng_u32(uint32_t seed_lo, uint32_t seed_hi, uint32_t counter) {
    uint64_t z = (((uint64_t)seed_hi << 32) | seed_lo) + ((uint64_t)counter + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (uint32_t)(z >> 32);
}

// list: sorted candidates (256 B); par: 16 int32 params. Returns the index into the list.
FORCE_INLINE uint32_t sample(uint32_t list, const volatile int32_t* par) {
    const int32_t* k = reinterpret_cast<const int32_t*>(list);
    if (par[P_FLAGS] & 1) {
        return 0;
    }
    int32_t topk = par[P_TOPK];
    if (topk <= 0 || topk > (int32_t)K) {
        topk = K;
    }
    const int64_t invt = (int64_t)(uint32_t)par[P_INVT];
    const int64_t l0 = f2fix(key2f(k[0]));
    uint32_t w[K];
    uint32_t n = 0;
    uint64_t S = 0;
    for (int32_t i = 0; i < topk; i++) {
        if (k[i] == KEY_MIN) {
            break;
        }
        const int64_t d = l0 - f2fix(key2f(k[i]));
        w[i] = exp_neg_q24((d * invt) >> 16);
        S += w[i];
        n++;
    }
    // top_p: keep i while the mass before it < p * S
    const uint64_t p30 = (uint32_t)par[P_TOPP];
    if (p30 < (1u << 30)) {
        uint64_t cum = 0;
        uint32_t m = 0;
        while (m < n && (cum << 30) < p30 * S) {
            cum += w[m];
            m++;
        }
        n = m < 1 ? 1 : m;
    }
    // min_p: keep w_i >= min_p * w_0 (w_0 = 2^24)
    const uint32_t mp = (uint32_t)par[P_MINP];
    if (mp) {
        uint32_t m = 1;
        while (m < n && w[m] >= mp) {
            m++;
        }
        n = m;
    }
    uint64_t Sm = 0;
    for (uint32_t i = 0; i < n; i++) {
        Sm += w[i];
    }
    const uint32_t u = rng_u32((uint32_t)par[P_SEED_LO], (uint32_t)par[P_SEED_HI], (uint32_t)par[P_COUNTER]);
    const uint64_t t = ((uint64_t)u * Sm) >> 32;
    uint64_t cum = 0;
    for (uint32_t i = 0; i < n; i++) {
        cum += w[i];
        if (cum > t) {
            return i;
        }
    }
    return n - 1;
}

}  // namespace q4::lm
