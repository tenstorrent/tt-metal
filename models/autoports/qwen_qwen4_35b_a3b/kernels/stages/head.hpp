// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// qmk stage "head" (tt/mk/head_stage.py; contract: doc/MK_DESIGN.md "Decode head"): per-chip top-k of the LM-head
// logits, merge, the candidate exchange (an all-reduce used as an all-gather, see head_stage.py), sampling, and the
// next step's input (embedding row -> residual stream r, decode state update). Data-movement RISCs only.
//
//   hd_topk   (BRISC + NCRISC of every "hd" core): the logits tiles [n0, n0 + ntiles) of this chip ([TR, 32] fp32,
//             written by the LM-head matvec) -> per user the top-32 of this RISC's half of the tiles (sortable u32
//             keys, ties -> lower vocab id) -> the user's merge core inbox slot, + 1 on its HD_IN semaphore
//   hd_merge  (BRISC of merge core m): users u = m, m + M, ..: top-32 of the 2 * NT slots -> encoded as 6 byte-valued
//             bf16 per candidate (key bytes 0-3, local id bytes 0-1: integers 0..255 are exact in bf16 and through
//             the bf16 matvec / fp32 all-reduce) into row u of the candidate x buffer [TR, 512] on the producer, then
//             + 1 on the producer's HD_C semaphore
//   hd_sample (NCRISC of merge core m): after the exchange (the packed all-reduce result: 4 chips x 32 candidates
//             per user, identical bits on every chip): per user top-k (k <= 32), temperature, top-p, a counter-based
//             RNG (seed, position) -> token; state row update; the token -> every r core's token slot u, + 1 on its
//             HD_EMB semaphore
//   hd_embed  (BRISC + NCRISC of every r core s, users by parity): its 32 T columns of the embedding row (bf16 DRAM)
//             -> fp32 into its part of r (4 branches); spread over the NG r cores: the DM RISCs' L1 loads / stores and
//             NoC issue are the cost, not bytes
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_TRISC)
namespace hd {

constexpr uint32_t KC = 32;  // candidates per list

// decode state row (u32 words per user; tt/mk/head_stage.py STATE_* must match)
constexpr uint32_t S_TOK = 0, S_POS = 1, S_CTX0 = 2, S_CTX1 = 3, S_SEED_LO = 4, S_SEED_HI = 5, S_TEMP = 6, S_TOPK = 7,
                   S_TOPP = 8, S_LAST = 9, S_NKEEP = 10, S_RNG = 11, S_WORDS = 16;

FORCE_INLINE uint32_t key_of(uint32_t bits) {  // branchless: negative -> ~bits, else bits | sign
    return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
}
FORCE_INLINE uint32_t bits_of(uint32_t key) { return (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key; }
FORCE_INLINE bool better(uint32_t k, uint32_t i, uint32_t k2, uint32_t i2) { return k > k2 || (k == k2 && i < i2); }

// top-KC selection: candidates above the current threshold are appended to a 4 KC buffer; a full buffer is cut to
// its KC best by quickselect (order (key desc, id asc); ids are unique, so the order is strict) and the threshold
// rises to the worst of them. finish(): cut + sort, n = min(n, KC). Inputs that arrive sorted can stop at the first
// push() that returns false.
// profile words of the probe array (98..126 are free): absolute timestamp or summed cycles
FORCE_INLINE void stamp(uint32_t w, uint32_t v) {
#if defined(QMK_PROBE_ADDR)
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(QMK_PROBE_ADDR)[w] = v;
#endif
}
#if defined(COMPILE_FOR_TRISC)
FORCE_INLINE uint32_t now() { return 0; }
#else
FORCE_INLINE uint32_t now() { return static_cast<uint32_t>(get_timestamp()); }
#endif

struct TopK {
    static constexpr uint32_t CAP = 4 * KC;
    uint32_t key[CAP];
    uint32_t id[CAP];
    uint32_t n, tk, ti;  // threshold (key, id); tk = 0 and ti = ~0: none yet
    FORCE_INLINE void init() {
        n = 0;
        tk = 0;
        ti = 0xFFFFFFFFu;
    }
    FORCE_INLINE void swap(uint32_t a, uint32_t b) {
        const uint32_t k = key[a], i = id[a];
        key[a] = key[b];
        id[a] = id[b];
        key[b] = k;
        id[b] = i;
    }
    void cut() {  // the KC best into [0, KC), n = KC, threshold = the worst of them
        uint32_t lo = 0, hi = n - 1;
        constexpr uint32_t k = KC - 1;
        while (lo < hi) {
            const uint32_t m = (lo + hi) >> 1;
            const uint32_t pk = key[m], pi = id[m];
            uint32_t i = lo, j = hi;
            while (i <= j) {
                while (better(key[i], id[i], pk, pi)) {
                    ++i;
                }
                while (better(pk, pi, key[j], id[j])) {
                    --j;
                }
                if (i <= j) {
                    swap(i, j);
                    ++i;
                    if (j == 0) {
                        break;
                    }
                    --j;
                }
            }
            if (k <= j && j < hi) {
                hi = j;
            } else if (k >= i) {
                lo = i;
            } else {
                break;
            }
        }
        n = KC;
        uint32_t w = 0;
        for (uint32_t a = 1; a < KC; ++a) {
            if (better(key[w], id[w], key[a], id[a])) {
                w = a;
            }
        }
        tk = key[w];
        ti = id[w];
    }
    FORCE_INLINE bool push(uint32_t k, uint32_t i) {
        if (!better(k, i, tk, ti)) {
            return false;
        }
        key[n] = k;
        id[n] = i;
        if (++n == CAP) {
            cut();
        }
        return true;
    }
    void finish() {
        if (n > KC) {
            cut();
        }
        for (uint32_t a = 1; a < n; ++a) {  // insertion sort of <= KC
            const uint32_t k = key[a], i = id[a];
            uint32_t j = a;
            while (j > 0 && better(k, i, key[j - 1], id[j - 1])) {
                key[j] = key[j - 1];
                id[j] = id[j - 1];
                --j;
            }
            key[j] = k;
            id[j] = i;
        }
    }
    FORCE_INLINE void store(uint32_t addr) const {  // KC keys then KC ids (n == KC)
        volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(addr);
        for (uint32_t j = 0; j < KC; ++j) {
            p[j] = key[j];
            p[KC + j] = id[j];
        }
    }
};

// 2^-(k/256) in Q31, k = 0..256 (compile time)
struct Exp2Tab {
    uint32_t v[257];
    constexpr Exp2Tab() : v() {
        v[0] = 0x80000000u;
        for (uint32_t k = 1; k <= 256; ++k) {
            v[k] = static_cast<uint32_t>((static_cast<uint64_t>(v[k - 1]) * 2141676973ull) >> 31);
        }
    }
};
constexpr Exp2Tab EXP2TAB{};

// bf16 bits <-> small integers 0..255 (exact)
FORCE_INLINE uint32_t byte_to_bf16(uint32_t v) {
    if (v == 0) {
        return 0;
    }
    const uint32_t e = 31 - __builtin_clz(v);
    return ((127 + e) << 7) | ((v << (7 - e)) & 0x7F);
}
// byte -> bf16 bits as a table (the merge encodes 192 bytes per user; no clz on the DM RISCs)
struct ByteBf16Tab {
    uint16_t v[256];
    constexpr ByteBf16Tab() : v() {
        for (uint32_t b = 1; b < 256; ++b) {
            uint32_t e = 0;
            while ((b >> (e + 1)) != 0) {
                ++e;
            }
            v[b] = static_cast<uint16_t>(((127 + e) << 7) | ((b << (7 - e)) & 0x7F));
        }
    }
};
constexpr ByteBf16Tab B2BF{};
FORCE_INLINE uint32_t bf16_to_byte(uint32_t b) {
    b &= 0xFFFF;
    if (b == 0) {
        return 0;
    }
    const int32_t e = static_cast<int32_t>((b >> 7) & 0xFF) - 127;
    const uint32_t m = (b & 0x7F) | 0x80;
    return e >= 7 ? (m << (e - 7)) : (m >> (7 - e));
}

FORCE_INLINE uint32_t fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}
// counter-based uniform 24-bit draw of (seed, position): depends on nothing else (batch-invariant, reproducible)
FORCE_INLINE uint32_t rng24(uint32_t seed_lo, uint32_t seed_hi, uint32_t pos) {
    uint32_t h = fmix32(pos * 0x9E3779B9u + 0x7F4A7C15u);
    h = fmix32(h ^ seed_hi ^ 0x632BE5ABu);
    h = fmix32(h ^ seed_lo);
    return h >> 8;
}

FORCE_INLINE float f_of(uint32_t b) { return __builtin_bit_cast(float, b); }
FORCE_INLINE uint32_t b_of(float f) { return __builtin_bit_cast(uint32_t, f); }

}  // namespace hd

// ---------------------------------------------------------------------------------------------------------------------
// streaming top-k. Tile n of the chip's logits (n < NTILE) lands on top-k core n % NT at slot n / NT ([TR, 32] fp32,
// LTB bytes, written by hd_mv_io on the LM-head readers) with its flag word (16 B stride) set to 0x00010001. RISC R
// owns users u = R, R + NR, ..: per user a 32-entry heap in local memory (key = order-preserving u32 of the fp32 bits,
// id = chip-local vocab id, root = the worst of the kept, (key desc, id asc) order) fed while the LM head streams;
// a slot is scanned as soon as its flag is up (BRISC clears the flags once every scanning RISC is done). At the end
// the sorted 32 per user -> the user's merge core inbox slot (u / M) NT + rank, + 1 on its HD_IN semaphore.
namespace hd {
constexpr uint32_t MAXU = 16;  // users per RISC (B <= 32)
// scratch CB layout (SCR_BYTES = 16 KB): top-k lists per RISC [0, 4096) / [4096, 8192), merge encoding at 8192,
// sampler state row + token slot at 9216
constexpr uint32_t SCR_RISC = 4096, SCR_ENC = 8192, SCR_SAMPLE = 9216;
struct Heap {
    uint32_t key[KC];
    uint16_t id[KC];
    uint32_t n;
    // a worse than b
    FORCE_INLINE static bool worse(uint32_t ka, uint32_t ia, uint32_t kb, uint32_t ib) {
        return ka < kb || (ka == kb && ia > ib);
    }
    FORCE_INLINE void push(uint32_t k, uint32_t i) {
        if (n < KC) {  // sift up
            uint32_t c = n++;
            while (c > 0) {
                const uint32_t p = (c - 1) >> 1;
                if (!worse(k, i, key[p], id[p])) {
                    break;
                }
                key[c] = key[p];
                id[c] = id[p];
                c = p;
            }
            key[c] = k;
            id[c] = static_cast<uint16_t>(i);
            return;
        }
        if (!worse(key[0], id[0], k, i)) {  // not better than the worst kept
            return;
        }
        uint32_t c = 0;  // sift down from the root
        while (true) {
            uint32_t l = 2 * c + 1;
            if (l >= KC) {
                break;
            }
            if (l + 1 < KC && worse(key[l + 1], id[l + 1], key[l], id[l])) {
                ++l;
            }
            if (!worse(key[l], id[l], k, i)) {
                break;
            }
            key[c] = key[l];
            id[c] = id[l];
            c = l;
        }
        key[c] = k;
        id[c] = static_cast<uint16_t>(i);
    }
    FORCE_INLINE uint32_t thr() const { return n < KC ? 0u : key[0]; }
};
}  // namespace hd

// C: B, TR, NT (top-k cores), NTILE (chip logit tiles), M (merge cores), LTB (logit tile bytes), IN_SEM, SCR, NR
// (scanning RISCs: 2 = BRISC + NCRISC, 5 = + the three TRISC threads), RT.
// runtime args at RT: rank, lbuf, flags, inbox, 0 (was tl: the TRISC heaps / lists / ready words are the CB_TL
// region now), then M x (noc x, y).
// RISC R (0 BRISC, 1 NCRISC, 2 + k TRISC thread k) owns users u = R, R + NR, ..; a TRISC has no NoC: it heapsorts
// its lists into tl and sets its ready word, BRISC sends them. The flags are cleared by BRISC once every scanning
// RISC is done (ready words; NCRISC's too), then the ready words are reset (all for the next launch).
namespace hd {
constexpr uint32_t TL_HEAP = 256;                    // one heap / one list (KC keys + KC ids, u32) per 256 B
constexpr uint32_t TL_MAXU = 8;                      // users per TRISC thread
constexpr uint32_t TL_RISC = 2 * TL_MAXU * TL_HEAP;  // per TRISC thread: TL_MAXU heaps, then TL_MAXU lists
constexpr uint32_t TL_READY = 3 * TL_RISC;           // ready word of RISC R at TL_READY + 4 R (R = 1..4)
constexpr uint32_t TL_BYTES = TL_READY + 64;
constexpr uint32_t TL_MAIL = 4;  // byte offset in the flags tensor: the TRISC 0 -> math thread CB_TL base mailbox
FORCE_INLINE void fence() { asm volatile("fence" ::: "memory"); }

// heapsort in place (best first), then KC keys + KC ids (u32, missing: key 0 / id 0xFFFF) at out
FORCE_INLINE void sort_store(Heap& hp, uint32_t out) {
    const uint32_t n = hp.n;
    for (uint32_t e = n; e > 1; --e) {
        const uint32_t k = hp.key[e - 1], i = hp.id[e - 1];
        hp.key[e - 1] = hp.key[0];
        hp.id[e - 1] = hp.id[0];
        uint32_t c = 0;
        const uint32_t m2 = e - 1;
        while (true) {
            uint32_t l = 2 * c + 1;
            if (l >= m2) {
                break;
            }
            if (l + 1 < m2 && Heap::worse(hp.key[l + 1], hp.id[l + 1], hp.key[l], hp.id[l])) {
                ++l;
            }
            if (!Heap::worse(hp.key[l], hp.id[l], k, i)) {
                break;
            }
            hp.key[c] = hp.key[l];
            hp.id[c] = hp.id[l];
            c = l;
        }
        hp.key[c] = k;
        hp.id[c] = static_cast<uint16_t>(i);
    }
    volatile uint32_t* o = reinterpret_cast<volatile uint32_t*>(out);
    for (uint32_t a = 0; a < KC; ++a) {
        o[a] = a < n ? hp.key[a] : 0u;
        o[KC + a] = a < n ? hp.id[a] : 0xFFFFu;
    }
}

// the streaming scan of RISC R (NU users) into heaps h[0..NU); returns the summed scan cycles (DM) / 0 (TRISC)
template <class C, uint32_t R, uint32_t NU>
FORCE_INLINE uint32_t scan(Heap* h, uint32_t rank, uint32_t lbuf, uint32_t flags, uint32_t& t_first) {
    const uint32_t nslots = (C::NTILE - rank + C::NT - 1) / C::NT;
    for (uint32_t j = 0; j < NU; ++j) {
        h[j].n = 0;
    }
    // pending slots: one bit per slot, 2 words (nslots <= 128: rpb 4 leaves 27 top-k cores -> 72 slots)
    uint64_t pend[2] = {
        nslots >= 64 ? ~0ull : ((1ull << nslots) - 1),
        nslots <= 64 ? 0ull : (nslots >= 128 ? ~0ull : ((1ull << (nslots - 64)) - 1))};
    uint32_t c_scan = 0;
    while (pend[0] | pend[1]) {
        fence();
        for (uint32_t s = 0; s < nslots; ++s) {
            if (!((pend[s >> 6] >> (s & 63)) & 1)) {
                continue;
            }
            if (*reinterpret_cast<volatile uint32_t*>(flags + s * 16) == 0) {
                continue;
            }
            const uint32_t t0 = now();
            if (!t_first) {
                t_first = t0;
            }
            pend[s >> 6] &= ~(1ull << (s & 63));
            const uint32_t base = (s * C::NT + rank) * 32;
            for (uint32_t j = 0; j < NU; ++j) {
                const uint32_t u = C::NR * j + R;
                const uint32_t row = ((u >> 4) * 2) * (C::TR < 16 ? C::TR * 16 : 256) +
                                     (u & 15) * 16;  // face (u / 16) * 2, row u % 16 (words)
                Heap& hp = h[j];
                uint32_t tk = hp.thr();
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(
                        lbuf + s * C::LTB + (row + fc * (C::TR < 16 ? C::TR * 16 : 256)) * 4);
                    uint32_t v[16];
#pragma GCC unroll 16
                    for (uint32_t c = 0; c < 16; ++c) {
                        v[c] = p[c];
                    }
                    uint32_t mx = 0;
#pragma GCC unroll 16
                    for (uint32_t c = 0; c < 16; ++c) {
                        v[c] = key_of(v[c]);
                        mx = v[c] > mx ? v[c] : mx;
                    }
                    if (__builtin_expect(mx >= tk, 0)) {
                        for (uint32_t c = 0; c < 16; ++c) {
                            if (v[c] >= tk) {
                                hp.push(v[c], base + fc * 16 + c);
                                tk = hp.thr();
                            }
                        }
                    }
                }
            }
            c_scan += now() - t0;
        }
    }
    return c_scan;
}
}  // namespace hd

template <class C>
FORCE_INLINE void hd_topk() {
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t R = 0;
#elif defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t R = 1;
#else
    constexpr uint32_t R = 2 + COMPILE_FOR_TRISC;
#endif
    static_assert(C::NR == 2 || C::NR == 5, "hd_topk: NR 2 or 5");
    constexpr uint32_t NR = C::NR;
    constexpr uint32_t NU = R < NR ? (C::B + NR - 1 - R) / NR : 0;  // users of this RISC
    static_assert(NU <= hd::MAXU, "hd_topk: B <= 32");
    [[maybe_unused]] const uint32_t rank = get_arg_val<uint32_t>(C::RT + 0);
    [[maybe_unused]] const uint32_t lbuf = get_arg_val<uint32_t>(C::RT + 1);
    [[maybe_unused]] const uint32_t flags = get_arg_val<uint32_t>(C::RT + 2);
    // tl: the CB_TL region (NR 5; static CB, base in bytes on every RISC); the runtime arg RT + 4 is unused (0)
    // The math thread (TRISC 1) has no CB interface: TRISC 0 posts the base in the mailbox word flags + TL_MAIL (an
    // unused word of slot 0's 16 B flag); the math thread waits for it only if it has users (the BRISC clears it at
    // the end, after the ready words of every RISC with users).
    // TL_CB 0 (default until validated on device): tl = the runtime arg RT + 4 (an L1 tensor)
    uint32_t tl = C::TL_CB ? 0 : get_arg_val<uint32_t>(C::RT + 4);
#if defined(COMPILE_FOR_TRISC) && COMPILE_FOR_TRISC == 1
    if constexpr (C::TL_CB && NU > 0) {
        volatile uint32_t* mail = reinterpret_cast<volatile uint32_t*>(flags + hd::TL_MAIL);
        while ((tl = *mail) == 0) {
        }
    }
#else
    if constexpr (C::TL_CB && NR == 5) {
        tl = (get_local_cb_interface(C::CB_TL).fifo_limit - get_local_cb_interface(C::CB_TL).fifo_size)
             << cb_addr_shift;
#if defined(COMPILE_FOR_TRISC) && COMPILE_FOR_TRISC == 0
        *reinterpret_cast<volatile uint32_t*>(flags + hd::TL_MAIL) = tl;
#endif
    }
#endif
    [[maybe_unused]] volatile uint32_t* ready = reinterpret_cast<volatile uint32_t*>(tl + hd::TL_READY);
    [[maybe_unused]] uint32_t t_first = 0;
#if defined(COMPILE_FOR_TRISC)
    if constexpr (NU > 0) {
        static_assert(NU <= hd::TL_MAXU, "hd_topk: TRISC users");
        const uint32_t base = tl + (R - 2) * hd::TL_RISC;
        hd::Heap* h = reinterpret_cast<hd::Heap*>(base);
        hd::scan<C, R, NU>(h, rank, lbuf, flags, t_first);
        for (uint32_t j = 0; j < NU; ++j) {
            hd::sort_store(h[j], base + (hd::TL_MAXU + j) * hd::TL_HEAP);
        }
        hd::fence();
        ready[R] = 1;
    }
#else
    const uint32_t inbox = get_arg_val<uint32_t>(C::RT + 3);
    constexpr uint32_t MXY = C::RT + 5;
    hd::Heap h[NU > 0 ? NU : 1];
    uint32_t c_scan = 0;
    if constexpr (NU > 0) {
        c_scan = hd::scan<C, R, NU>(h, rank, lbuf, flags, t_first);
    }
    const uint32_t t_end = hd::now();
    const uint32_t scr = get_write_ptr(C::SCR) + R * hd::SCR_RISC;  // NU lists of 256 B
    auto send = [&](uint32_t u, uint32_t src) {
        const uint32_t m = u % C::M, slot = (u / C::M) * C::NT + rank;
        const uint32_t mx = get_arg_val<uint32_t>(MXY + 2 * m), my = get_arg_val<uint32_t>(MXY + 1 + 2 * m);
        noc_async_write(src, get_noc_addr(mx, my, inbox + slot * 2 * hd::KC * 4), 2 * hd::KC * 4);
    };
    for (uint32_t j = 0; j < NU; ++j) {
        hd::sort_store(h[j], scr + j * 2 * hd::KC * 4);
        send(NR * j + R, scr + j * 2 * hd::KC * 4);
    }
    if constexpr (R == 0 && NR == 5) {  // the TRISC threads' lists
        for (uint32_t r = 2; r < 5; ++r) {
            const uint32_t nu = (C::B + NR - 1 - r) / NR;
            if (nu == 0) {
                continue;
            }
            do {
                invalidate_l1_cache();
            } while (ready[r] == 0);
            for (uint32_t j = 0; j < nu; ++j) {
                send(NR * j + r, tl + (r - 2) * hd::TL_RISC + (hd::TL_MAXU + j) * hd::TL_HEAP);
            }
        }
    }
    noc_async_write_barrier();  // all lists landed: now the semaphores
    for (uint32_t u = 0; u < C::B; ++u) {
        const uint32_t ru = u % NR;
        if (ru == R || (R == 0 && ru >= 2)) {
            const uint32_t m = u % C::M;
            qmk::sem_inc(get_arg_val<uint32_t>(MXY + 2 * m), get_arg_val<uint32_t>(MXY + 1 + 2 * m), C::IN_SEM);
        }
    }
    if constexpr (R == 0 && C::LDRAM) {  // QMK_HEAD_LOGITS_DRAM: this core's logit tiles -> DRAM page n (host readback)
        constexpr auto largs = TensorAccessorArgs<C::CT>();
        const auto ld = TensorAccessor(largs, get_arg_val<uint32_t>(MXY + 2 * C::M), C::LTB);
        const uint32_t nsl = (C::NTILE - rank + C::NT - 1) / C::NT;
        for (uint32_t s = 0; s < nsl; ++s) {
            noc_async_write_page(s * C::NT + rank, ld, lbuf + s * C::LTB);
        }
    }
    if constexpr (R == 1) {
        ready[1] = 1;  // NCRISC's flag reads are over
    }
    if constexpr (R == 0) {  // every scanning RISC is done: clear the flags and the ready words for the next launch
        for (uint32_t r = 1; r < NR; ++r) {
            if ((C::B + NR - 1 - r) / NR == 0) {
                continue;
            }
            do {
                invalidate_l1_cache();
            } while (ready[r] == 0);
            ready[r] = 0;
        }
        const uint32_t nslots = (C::NTILE - rank + C::NT - 1) / C::NT;
        for (uint32_t s = 0; s < nslots; ++s) {
            *reinterpret_cast<volatile uint32_t*>(flags + s * 16) = 0;
        }
        if constexpr (C::TL_CB) {
            *reinterpret_cast<volatile uint32_t*>(flags + hd::TL_MAIL) = 0;
        }
    }
    hd::stamp(100 + 4 * R, t_first);
    hd::stamp(101 + 4 * R, c_scan);
    hd::stamp(102 + 4 * R, hd::now() - t_end);
    hd::stamp(103 + 4 * R, t_end);
    noc_async_write_barrier();
#endif
    qmk::mark(C::MARK);
}

// C: B, TR, NT, M, IN_SEM, C_SEM (producer), SCR, RT. runtime args at RT: m (merge index; >= M: idle), inbox, cbuf
// (candidate x buffer on the producer), producer noc x, y. Users j = R, R + 2, .. of the merge core on RISC R (BRISC
// 0, NCRISC 1: B > M splits a merge core's users over both); every RISC with users +1 on C_SEM.
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
template <class C>
FORCE_INLINE void hd_merge() {
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t R = 0;
#else
    constexpr uint32_t R = 1;
#endif
    const uint32_t m = get_arg_val<uint32_t>(C::RT + 0);
    if (m >= C::M || (C::B - m + C::M - 1) / C::M <= R) {
        return;
    }
    const uint32_t inbox = get_arg_val<uint32_t>(C::RT + 1);
    const uint32_t cbuf = get_arg_val<uint32_t>(C::RT + 2);
    const uint32_t px = get_arg_val<uint32_t>(C::RT + 3), py = get_arg_val<uint32_t>(C::RT + 4);
    const uint32_t nu = (C::B - m + C::M - 1) / C::M;  // users of this merge core
    constexpr uint32_t SLOTS = C::NT, SLOT_W = 2 * hd::KC;  // one list per (top-k core, user)
    constexpr uint32_t XTB = C::TR * 32 * 2;  // [TR, 32] bf16 tile bytes
    qmk::sem_wait_ge(C::IN_SEM, SLOTS * nu);
    invalidate_l1_cache();
    if constexpr (R == 0) {
        hd::stamp(108, hd::now());
    }
    const uint32_t enc = get_write_ptr(C::SCR) + hd::SCR_ENC + R * 512;  // 192 bf16 (12 runs of 16)
    // tournament: a max-heap (best at the root) of the list heads, entry = (key, id, list, position)
    uint32_t hk[SLOTS], hi[SLOTS], hl[SLOTS], hp[SLOTS];
    for (uint32_t j = R; j < nu; j += 2) {
        const uint32_t u = m + j * C::M;
        noc_async_writes_flushed();
        // K-way merge of the sorted lists: the 32 best heads in order (2 loads per taken candidate)
        const uint32_t* in = reinterpret_cast<const uint32_t*>(inbox) + j * SLOTS * SLOT_W;
        auto sift = [&](uint32_t c, uint32_t n) {
            const uint32_t k = hk[c], i = hi[c], l = hl[c], p = hp[c];
            while (true) {
                uint32_t ch = 2 * c + 1;
                if (ch >= n) {
                    break;
                }
                if (ch + 1 < n && hd::better(hk[ch + 1], hi[ch + 1], hk[ch], hi[ch])) {
                    ++ch;
                }
                if (!hd::better(hk[ch], hi[ch], k, i)) {
                    break;
                }
                hk[c] = hk[ch];
                hi[c] = hi[ch];
                hl[c] = hl[ch];
                hp[c] = hp[ch];
                c = ch;
            }
            hk[c] = k;
            hi[c] = i;
            hl[c] = l;
            hp[c] = p;
        };
        for (uint32_t s = 0; s < SLOTS; ++s) {
            hk[s] = in[s * SLOT_W];
            hi[s] = in[s * SLOT_W + hd::KC];
            hl[s] = s;
            hp[s] = 0;
        }
        for (uint32_t s = SLOTS / 2; s-- > 0;) {
            sift(s, SLOTS);
        }
        volatile uint16_t* e = reinterpret_cast<volatile uint16_t*>(enc);
        for (uint32_t i = 0; i < hd::KC; ++i) {
            const uint32_t k = hk[0], id = hi[0], l = hl[0];
            if (++hp[0] < hd::KC) {
                hk[0] = in[l * SLOT_W + hp[0]];
                hi[0] = in[l * SLOT_W + hd::KC + hp[0]];
            } else {
                hk[0] = 0;
                hi[0] = 0xFFFFFFFFu;
            }
            sift(0, SLOTS);
            e[6 * i + 0] = hd::B2BF.v[k & 0xFF];
            e[6 * i + 1] = hd::B2BF.v[(k >> 8) & 0xFF];
            e[6 * i + 2] = hd::B2BF.v[(k >> 16) & 0xFF];
            e[6 * i + 3] = hd::B2BF.v[k >> 24];
            e[6 * i + 4] = hd::B2BF.v[id & 0xFF];
            e[6 * i + 5] = hd::B2BF.v[(id >> 8) & 0xFF];
        }
        // row u of the [TR, 512] tile buffer: run r (columns 16 r .. 16 r + 15) -> tile r / 2, face (u/16)*2 + r%2
        for (uint32_t r = 0; r < 12; ++r) {
            const uint32_t face = (u >> 4) * 2 + (r & 1);
            const uint32_t dst = cbuf + (r >> 1) * XTB + (face * (C::TR < 16 ? C::TR * 16 : 256) + (u & 15) * 16) * 2;
            noc_async_write(enc + r * 32, get_noc_addr(px, py, dst), 32);
        }
        noc_async_write_barrier();
    }
    qmk::sem_inc(px, py, C::C_SEM);
    noc_async_write_barrier();
    if constexpr (R == 0) {
        hd::stamp(109, hd::now());
    }
    qmk::mark(C::MARK);
}
#endif

// C: B, BROWS (all-reduce packed rows: B <= 16 ? B : 32), M, VCHIP, RES_SEM, RES_TARGET, SCR, NG (r cores), EMB_SEM,
// CT (state accessor), RT.
// runtime args at RT: m, abuf (packed all-reduce result), state address, token slots address (on the r cores), then NG
// x (noc x, y) of the r cores
#if defined(COMPILE_FOR_NCRISC)
template <class C>
FORCE_INLINE void hd_sample() {
    const uint32_t m = get_arg_val<uint32_t>(C::RT + 0);
    if (m >= C::M) {
        return;
    }
    const uint32_t abuf = get_arg_val<uint32_t>(C::RT + 1);
    const uint32_t tslot = get_arg_val<uint32_t>(C::RT + 3);
    constexpr auto sargs = TensorAccessorArgs<C::CT>();
    const auto st = TensorAccessor(sargs, get_arg_val<uint32_t>(C::RT + 2), hd::S_WORDS * 4);
    const uint32_t nu = (C::B - m + C::M - 1) / C::M;
    // scratch: state row (64 B), token slot (16 B)
    const uint32_t st_a = (get_write_ptr(C::SCR) + hd::SCR_SAMPLE + 63) & ~63u;
    volatile uint32_t* srow = reinterpret_cast<volatile uint32_t*>(st_a);
    const uint32_t tok_a = st_a + 64;
    volatile uint32_t* tokw = reinterpret_cast<volatile uint32_t*>(tok_a);
    const uint32_t* tab = hd::EXP2TAB.v;
    uint32_t prob[hd::KC];
    qmk::sem_wait_ge(C::RES_SEM, C::RES_TARGET);
    invalidate_l1_cache();
    hd::TopK t;
    for (uint32_t j = 0; j < nu; ++j) {
        const uint32_t u = m + j * C::M;
        noc_async_writes_flushed();  // the previous user's state row and staging left the scratch
        noc_async_read_page(u, st, st_a);
        // ---- state
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t temp = srow[hd::S_TEMP];
        uint32_t kk = srow[hd::S_TOPK];
        if (kk == 0 || kk > hd::KC) {
            kk = hd::KC;
        }
        const bool greedy = (temp & 0x7FFFFFFFu) == 0 || (temp & 0x80000000u);
        if (greedy) {
            kk = 1;
        }
        // ---- the kk best of the 4 chips' sorted lists (4-way merge, (key desc, id asc)): kk + 3 decodes
        auto dec = [&](uint32_t c, uint32_t i, uint32_t& k, uint32_t& id) {
            uint32_t v[6];
            for (uint32_t q = 0; q < 6; ++q) {
                const uint32_t col = 512 * c + 6 * i + q;
                const uint32_t n = col >> 5, f = (col >> 4) & 1;
                uint32_t off;
                if constexpr (C::BROWS <= 16) {
                    off = n * 64 * C::BROWS + f * C::BROWS * 32 + u * 32 + (col & 15) * 2;
                } else {
                    off = n * 2048 + ((u >> 4) * 2 + f) * 512 + (u & 15) * 32 + (col & 15) * 2;
                }
                v[q] = hd::bf16_to_byte(*reinterpret_cast<const uint16_t*>(abuf + off));
            }
            k = v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24);
            id = c * C::VCHIP + (v[4] | (v[5] << 8));
        };
        uint32_t hk[4], hi[4], hp[4];
        for (uint32_t c = 0; c < 4; ++c) {
            dec(c, 0, hk[c], hi[c]);
            hp[c] = 0;
        }
        for (uint32_t r = 0; r < kk; ++r) {
            uint32_t bc = 0;
            for (uint32_t c = 1; c < 4; ++c) {
                if (hd::better(hk[c], hi[c], hk[bc], hi[bc])) {
                    bc = c;
                }
            }
            t.key[r] = hk[bc];
            t.id[r] = hi[bc];
            if (++hp[bc] < hd::KC) {
                dec(bc, hp[bc], hk[bc], hi[bc]);
            } else {
                hk[bc] = 0;
                hi[bc] = 0xFFFFFFFFu;
            }
        }
        uint32_t tok = t.id[0], nkeep = 1, draw = 0;
        if (!greedy) {
            // p_i = 2^-((l0 - l_i) / T * log2 e) in Q31, fixed point
            const float l0 = hd::f_of(hd::bits_of(t.key[0]));
            const float sc = 1.4426950408889634f / hd::f_of(temp);
            uint64_t tot = 0;
            for (uint32_t r = 0; r < kk; ++r) {
                const float d = (l0 - hd::f_of(hd::bits_of(t.key[r]))) * sc;
                uint32_t p = 0;
                if (d < 40.0f) {
                    const uint32_t q = static_cast<uint32_t>(d * 65536.0f);
                    const uint32_t n = q >> 16, k = (q >> 8) & 0xFF, lo = q & 0xFF;
                    const uint32_t a = tab[k], b2 = tab[k + 1];
                    const uint32_t v = a - static_cast<uint32_t>((static_cast<uint64_t>(a - b2) * lo) >> 8);
                    p = n >= 32 ? 0 : (v >> n);
                }
                prob[r] = p;
                tot += p;
            }
            // top-p: keep r while the mass before it < top_p * total
            const float tp = hd::f_of(srow[hd::S_TOPP]);
            nkeep = kk;
            if (tp < 1.0f) {
                const uint64_t lim = static_cast<uint64_t>(static_cast<uint32_t>(tp * 16777216.0f)) * tot;
                uint64_t before = 0;
                for (uint32_t r = 0; r < kk; ++r) {
                    if ((before << 24) >= lim && r > 0) {
                        nkeep = r;
                        break;
                    }
                    before += prob[r];
                }
            }
            uint64_t kept = 0;
            for (uint32_t r = 0; r < nkeep; ++r) {
                kept += prob[r];
            }
            draw = hd::rng24(srow[hd::S_SEED_LO], srow[hd::S_SEED_HI], srow[hd::S_POS]);
            const uint64_t target = (static_cast<uint64_t>(draw) * kept) >> 24;
            uint64_t cum = 0;
            uint32_t pick = nkeep - 1;
            for (uint32_t r = 0; r < nkeep; ++r) {
                cum += prob[r];
                if (cum > target) {
                    pick = r;
                    break;
                }
            }
            tok = t.id[pick];
        }
        // ---- state update: ctx <- (ctx1, tok_in), tok_in <- tok, pos + 1. An inactive row (POS = 0xFFFFFFFF) keeps
        // its state row exactly; its r gets the embedding of its own pending TOK (finite, unused)
        if (srow[hd::S_POS] == 0xFFFFFFFFu) {
            tok = srow[hd::S_TOK];
            if (tok >= 4 * C::VCHIP) {
                tok = 0;
            }
        } else {
            srow[hd::S_CTX0] = srow[hd::S_CTX1];
            srow[hd::S_CTX1] = srow[hd::S_TOK];
            srow[hd::S_TOK] = tok;
            srow[hd::S_POS] = srow[hd::S_POS] + 1;
            srow[hd::S_LAST] = tok;
            srow[hd::S_NKEEP] = nkeep;
            srow[hd::S_RNG] = draw;
            noc_async_write_page(u, st, st_a);
        }
        // ---- the token -> every r core's slot u
        tokw[0] = tok;
        for (uint32_t s = 0; s < C::NG; ++s) {
            const uint32_t x = get_arg_val<uint32_t>(C::RT + 4 + 2 * s), y = get_arg_val<uint32_t>(C::RT + 5 + 2 * s);
            noc_async_write(tok_a, get_noc_addr(x, y, tslot + u * 16), 16);
        }
        noc_async_writes_flushed();
        for (uint32_t s = 0; s < C::NG; ++s) {
            qmk::sem_inc(
                get_arg_val<uint32_t>(C::RT + 4 + 2 * s), get_arg_val<uint32_t>(C::RT + 5 + 2 * s), C::EMB_SEM);
        }
    }
    noc_async_write_barrier();
    qmk::mark(C::MARK);
}
#endif

#if !defined(COMPILE_FOR_TRISC)
// C: B, T (column tiles per branch per r core), RB (r rows per half), NQ (pages per half; user u in half u / RB at
// u / RB * NQ * 4096), EMB_PB (embedding page bytes, 4096), EMB_SEM, SCR, CT
// (embedding accessor), RT. runtime args at RT: s (r core index), token slots address, embedding address, r address.
// r (gr_stage.py Layout, flat): core s, chunk j = b T + t, half h: RB rows x 16 fp32 at ((j 2 + h) RB + u) 64 B;
// branch column (s T + t) 32 + 16 h + i
template <class C>
FORCE_INLINE void hd_embed() {
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t R = 0;
#else
    constexpr uint32_t R = 1;
#endif
    const uint32_t s = get_arg_val<uint32_t>(C::RT + 0);
    const volatile uint32_t* tslot = reinterpret_cast<const volatile uint32_t*>(get_arg_val<uint32_t>(C::RT + 1));
    constexpr auto eargs = TensorAccessorArgs<C::CT>();
    const auto emb = TensorAccessor(eargs, get_arg_val<uint32_t>(C::RT + 2), C::EMB_PB);
    const uint32_t raddr = get_arg_val<uint32_t>(C::RT + 3);
    constexpr uint32_t NB = C::T * 64;  // bf16 bytes of this core's columns
    const uint32_t buf = ((get_write_ptr(C::SCR) + 63) & ~63u) + R * ((NB + 63) & ~63u);
    qmk::sem_wait_ge(C::EMB_SEM, C::B);
    invalidate_l1_cache();
    for (uint32_t u = R; u < C::B; u += 2) {
        noc_async_read(emb.get_noc_addr(tslot[u * 4], s * NB), buf, NB);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t* e = reinterpret_cast<const uint32_t*>(buf);
        for (uint32_t t = 0; t < C::T; ++t) {
            for (uint32_t h = 0; h < 2; ++h) {
                uint32_t v[16];
#pragma GCC unroll 8
                for (uint32_t i = 0; i < 8; ++i) {  // bf16 pairs -> fp32
                    const uint32_t w = e[t * 16 + h * 8 + i];
                    v[2 * i] = w << 16;
                    v[2 * i + 1] = w & 0xFFFF0000u;
                }
                for (uint32_t b = 0; b < 4; ++b) {
                    uint32_t* d = reinterpret_cast<uint32_t*>(
                        raddr + (u / C::RB) * C::NQ * 4096 + (((b * C::T + t) * 2 + h) * C::RB + u % C::RB) * 64);
#pragma GCC unroll 16
                    for (uint32_t i = 0; i < 16; ++i) {
                        d[i] = v[i];
                    }
                }
            }
        }
    }
    qmk::mark(C::MARK);
}
#endif  // !COMPILE_FOR_TRISC
#endif
