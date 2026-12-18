// SPDX-License-Identifier: Apache-2.0
// Sparse-prefill indexer, one pass of the exact per-query top-2048 (radix select on the 16-bit order keys of the
// fp32 scores, 4 bits per pass), one program per chip. PASS 1..4: per query row, the histogram (16 bins) of the
// keys whose higher bits equal the row's prefix so far; PASS 5: the selection (keys above the threshold key, plus
// the row's tie quota of keys equal to it, in position order) as union records per unit of 16 query rows.
//
// The caches are sharded by sequence (cache.py): chip c holds positions [32c, 32c + 32) of each block of B = 32 ND;
// every chip scores all query rows of the chunk against its own keys; the histograms are summed over the chips by
// the caller (all-gather between passes), so every chip derives the same prefixes / thresholds / tie quotas.
//
// Query tile qt: rows 32 qt .. of the tile-aligned chunk (position p0 + row; rows a .. a + n_valid - 1 are the real
// queries). Its visible local key tiles j (positions j B + 32 c ..): j B + 32 c <= qs (qs = p0 + 32 qt); the last
// one is the diagonal tile when (qs % B) / 32 == c (masked by + I x MASK: -1e30 above the diagonal).
//
// Per score tile (32 queries x 32 keys): D_h = qI_h kI^T (4 heads x 4 matmuls), relu, S = sum_h diag(wI_h) relu(D_h).
//
// NCRISC  constants, page table, per query tile: qI (16 tiles), diag(wI_h) (4 tiles), the key tiles (4 bfp8 each).
// TRISC   scores, histogram (SFPU) or classification + bit packing (FPU: mask x P_t, 16 key tiles per tile).
// BRISC   per query tile: the row parameters from the gathered histograms of the previous passes; PASS < 5: sums the
//         accumulator flushes into the row histograms (fp32 tile out); PASS 5: selection words -> union records.
//
// common RT args: see ARG_* below; per-core RT args: nq, qt_0 .. qt_{nq-1}
#include "../../../fused/kernels/fused_common.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "sp_sfpu.h"
#endif

#define NAMED(x) get_named_compile_time_arg_val(x)
constexpr uint32_t PASS = NAMED("PASS");
constexpr uint32_t ND = NAMED("ND");
constexpr uint32_t BLK = 32 * ND;
constexpr uint32_t NS = NAMED("NS");  // score tiles per DST round (3 histogram passes, 2 final pass)
constexpr uint32_t CAP = NAMED("CAP");  // records per unit
// sampling (v2): the histogram passes may process only the key tiles j % STRIDE == STRIDE - 1; SAMP: the stride of
// the histograms this program reads (row targets from the sample sizes, see row_need)
constexpr uint32_t STRIDE = NAMED("STRIDE");
constexpr uint32_t SAMP = NAMED("SAMP");
constexpr uint32_t CAPQ = NAMED("CAPQ");  // PASS 6: candidates per query row and chip
constexpr uint32_t cb_q = NAMED("cb_q");
constexpr uint32_t cb_w = NAMED("cb_w");
constexpr uint32_t cb_k = NAMED("cb_k");
constexpr uint32_t cb_const = NAMED("cb_const");
constexpr uint32_t cb_relu = NAMED("cb_relu");
constexpr uint32_t cb_acc = NAMED("cb_acc");
constexpr uint32_t cb_hout = NAMED("cb_hout");
constexpr uint32_t cb_par = NAMED("cb_par");
constexpr uint32_t cb_cls = NAMED("cb_cls");
constexpr uint32_t cb_bits = NAMED("cb_bits");
constexpr uint32_t cb_pt = NAMED("cb_pt");
constexpr uint32_t cb_raw = NAMED("cb_raw");
constexpr uint32_t cb_bs = NAMED("cb_bs");
constexpr uint32_t cb_rec = NAMED("cb_rec");
constexpr uint32_t cb_sc = NAMED("cb_sc");

constexpr uint32_t K_I = 0, K_MASK = 1, K_P0 = 2, N_CONST = 18;
constexpr uint32_t FLUSH_TILES = 63;  // 6-bit fields
constexpr uint32_t SH = (PASS <= 4) ? 12 - 4 * (PASS - 1) : 0;
constexpr uint32_t BF16_TILE = 2048, F32_TILE = 4096, BFP8_TILE = 1088;

enum {
    ARG_IDX = 0, ARG_PT, ARG_PT_BYTES, ARG_QI, ARG_WI, ARG_CONST, ARG_HOUT, ARG_HIN1, ARG_HIN2, ARG_HIN3, ARG_HIN4,
    ARG_REC, ARG_CNT, ARG_P0, ARG_A, ARG_NV, ARG_CHIP, ARG_NQT, ARG_LIST, ARG_H256
};

FORCE_INLINE uint32_t carg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

// visible local key tiles of a query tile starting at position qs, on chip c
FORCE_INLINE uint32_t n_keys(uint32_t qs, uint32_t c) { return qs >= 32 * c ? (qs - 32 * c) / BLK + 1 : 0; }
FORCE_INLINE bool has_diag(uint32_t qs, uint32_t c) { return (qs % BLK) / 32 == c; }
// key tiles this program processes: j = STRIDE - 1, 2 STRIDE - 1, .. < nk (all for STRIDE = 1); the k-th is
// j = k STRIDE + STRIDE - 1; the diagonal tile (j = nk - 1) only when nk % STRIDE == 0
FORCE_INLINE uint32_t n_proc(uint32_t nk) { return nk / STRIDE; }
FORCE_INLINE uint32_t proc_j(uint32_t k) { return k * STRIDE + STRIDE - 1; }

// face-ordered 32x32 tile element index
FORCE_INLINE uint32_t tidx(uint32_t r, uint32_t c) { return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15); }

#if defined(COMPILE_FOR_BRISC)
FORCE_INLINE uint32_t f2u(uint32_t bits) {  // exact non-negative integer-valued fp32 -> uint
    if (bits == 0) {
        return 0;
    }
    const int e = (int)((bits >> 23) & 0xFF) - 127;
    const uint32_t m = (bits & 0x7FFFFF) | 0x800000;
    return e >= 23 ? (m << (e - 23)) : (m >> (23 - e));
}
FORCE_INLINE uint32_t u2f(uint32_t n) {  // n < 2^24 -> fp32 bits
    if (n == 0) {
        return 0;
    }
    int e = 23;
    while ((n >> e) == 0) {
        --e;
    }
    return ((uint32_t)(127 + e) << 23) | ((n << (23 - e)) & 0x7FFFFF);
}
#endif

void kernel_main() {
    const uint32_t chip = carg(ARG_CHIP);
    const uint32_t p0 = carg(ARG_P0);
    const uint32_t nq = get_arg_val<uint32_t>(0);

#if defined(COMPILE_FOR_NCRISC)
    // ============================================================ NCRISC: inputs
    {
        const InterleavedAddrGen<true> cg{.bank_base_address = carg(ARG_CONST), .page_size = BF16_TILE};
        cb_reserve_back(cb_const, N_CONST);
        const uint32_t l1 = get_write_ptr(cb_const);
        for (uint32_t i = 0; i < N_CONST; ++i) {
            noc_async_read(cg.get_noc_addr(i), l1 + i * BF16_TILE, BF16_TILE);
        }
        const uint32_t pt_bytes = carg(ARG_PT_BYTES);
        const InterleavedAddrGen<true> pg{.bank_base_address = carg(ARG_PT), .page_size = pt_bytes};
        noc_async_read(pg.get_noc_addr(0), get_write_ptr(cb_pt), pt_bytes);
        // diag(wI) tiles: zero both CB slots once, then only the diagonals are rewritten
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_w));
        for (uint32_t i = 0; i < 8 * BF16_TILE / 4; ++i) {
            w[i] = 0;
        }
        noc_async_read_barrier();
        cb_push_back(cb_const, N_CONST);
    }
    volatile tt_l1_ptr uint32_t* pt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_pt));
    const InterleavedAddrGen<true> qg{.bank_base_address = carg(ARG_QI), .page_size = BF16_TILE};
    const InterleavedAddrGen<true> wg{.bank_base_address = carg(ARG_WI), .page_size = BF16_TILE};
    const InterleavedAddrGen<true> kg{.bank_base_address = carg(ARG_IDX), .page_size = BFP8_TILE};
    const uint32_t raw = get_write_ptr(cb_raw);
    for (uint32_t i = 0; i < nq; ++i) {
        const uint32_t qt = get_arg_val<uint32_t>(1 + i);
        const uint32_t qs = p0 + 32 * qt;
        cb_reserve_back(cb_q, 16);
        const uint32_t lq = get_write_ptr(cb_q);
        for (uint32_t t = 0; t < 16; ++t) {
            noc_async_read(qg.get_noc_addr(qt * 16 + t), lq + t * BF16_TILE, BF16_TILE);
        }
        noc_async_read(wg.get_noc_addr(qt), raw, BF16_TILE);
        cb_reserve_back(cb_w, 4);
        noc_async_read_barrier();
        cb_push_back(cb_q, 16);
        volatile tt_l1_ptr uint16_t* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw);
        volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_w));
        for (uint32_t h = 0; h < 4; ++h) {
            for (uint32_t r = 0; r < 32; ++r) {
                dst[h * (BF16_TILE / 2) + tidx(r, r)] = src[tidx(r, h)];
            }
        }
        cb_push_back(cb_w, 4);
        const uint32_t np = n_proc(n_keys(qs, chip));
        for (uint32_t k = 0; k < np; ++k) {
            const uint32_t j = proc_j(k);
            cb_reserve_back(cb_k, 4);
            const uint32_t lk = get_write_ptr(cb_k);
            const uint32_t pg0 = pt[j] * 4;
            for (uint32_t t = 0; t < 4; ++t) {
                noc_async_read(kg.get_noc_addr(pg0 + t), lk + t * BFP8_TILE, BFP8_TILE);
            }
            noc_async_read_barrier();
            cb_push_back(cb_k, 4);
        }
    }

#elif defined(COMPILE_FOR_BRISC)
    // ============================================================ BRISC: row parameters, histograms / records
    const uint32_t a = carg(ARG_A);
    const uint32_t nv = carg(ARG_NV);
    const uint32_t NQT = carg(ARG_NQT);
    // scratch: [0, 4K) one gathered histogram tile; [4K, 6K) tot[32][16]; [6K, 14K) per-chip pass-4 rows
    // [ND][32][16]; then need[32], pref[32], quota[32], hist[32][16]
    const uint32_t bs = get_write_ptr(cb_bs);
    volatile tt_l1_ptr uint32_t* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bs);
    uint32_t* tot = reinterpret_cast<uint32_t*>(bs + 4096);
    uint32_t* h4 = reinterpret_cast<uint32_t*>(bs + 6144);
    uint32_t* need = reinterpret_cast<uint32_t*>(bs + 6144 + ND * 2048);
    uint32_t* pref = need + 32;
    uint32_t* quota = pref + 32;
    uint32_t* hist = quota + 32;
    const uint32_t hin[4] = {carg(ARG_HIN1), carg(ARG_HIN2), carg(ARG_HIN3), carg(ARG_HIN4)};
    const InterleavedAddrGen<true> hog{.bank_base_address = carg(ARG_HOUT), .page_size = F32_TILE};
    const InterleavedAddrGen<true> recg{.bank_base_address = carg(ARG_REC), .page_size = CAP * 8};
    const InterleavedAddrGen<true> cntg{.bank_base_address = carg(ARG_CNT), .page_size = 64};
    for (uint32_t i = 0; i < nq; ++i) {
        const uint32_t qt = get_arg_val<uint32_t>(1 + i);
        const uint32_t qs = p0 + 32 * qt;
        const uint32_t nk = n_keys(qs, chip);
        // ---- row state from the previous passes
        // 0 invalid, 1 all keys (position < 2048), 2 select, 3 (sampled programs) every key is a candidate
        uint32_t kind[32];
        uint32_t samp = 0;  // keys in the sample (SAMP > 1): sampled tiles of every chip
        if (SAMP > 1) {
            for (uint32_t c = 0; c < ND; ++c) {
                samp += n_keys(qs, c) / SAMP * 32;
            }
        }
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t row = 32 * qt + r;
            const bool valid = row >= a && row < a + nv;
            const uint32_t npos = qs + r + 1;
            kind[r] = !valid ? 0 : (npos <= 2048 ? 1 : 2);
            need[r] = 2048;
            if (SAMP > 1 && kind[r] == 2) {
                // candidates: the keys >= the sample's key of rank 2 x 2048 x (sample / positions)
                if (npos <= 2048 * ND || samp == 0) {
                    kind[r] = 3;
                } else {
                    need[r] = (4096 * samp + npos - 1) / npos;
                }
            }
            pref[r] = 0;
        }
        for (uint32_t p = 1; p < PASS && p <= 4; ++p) {
            const InterleavedAddrGen<true> hg{.bank_base_address = hin[p - 1], .page_size = F32_TILE};
            for (uint32_t k = 0; k < 512; ++k) {
                tot[k] = 0;
            }
            for (uint32_t c = 0; c < ND; ++c) {
                noc_async_read(hg.get_noc_addr(c * NQT + qt), bs, F32_TILE);
                noc_async_read_barrier();
                for (uint32_t r = 0; r < 32; ++r) {
                    for (uint32_t b = 0; b < 16; ++b) {
                        const uint32_t n = f2u(tile[tidx(r, b)]);
                        tot[r * 16 + b] += n;
                        if (p == 4) {
                            h4[(c * 32 + r) * 16 + b] = n;
                        }
                    }
                }
            }
            for (uint32_t r = 0; r < 32; ++r) {
                uint32_t cum = 0;
                int b = 15;
                for (; b > 0; --b) {
                    if (cum + tot[r * 16 + b] >= need[r]) {
                        break;
                    }
                    cum += tot[r * 16 + b];
                }
                need[r] -= cum;
                pref[r] = pref[r] * 16 + (uint32_t)b;
            }
        }
        // ---- parameter tile: 2^23 + p in every column of row r
        cb_reserve_back(cb_par, 1);
        {
            volatile tt_l1_ptr uint32_t* pp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_par));
            for (uint32_t r = 0; r < 32; ++r) {
                uint32_t v;
                if (PASS < 5) {
                    v = pref[r];
                    quota[r] = 0;
                } else if (kind[r] == 0) {
                    v = 0x10000;  // nothing above, no ties
                    quota[r] = 0;
                } else if (kind[r] == 1 || kind[r] == 3) {
                    v = 0;  // every key above
                    quota[r] = 0;
                } else if (PASS == 6) {
                    v = pref[r] - 1;  // candidates: u >= the sampled threshold key
                    quota[r] = 0;
                } else {
                    v = pref[r];
                    const uint32_t b4 = pref[r] & 15;
                    uint32_t before = 0;
                    for (uint32_t c = 0; c < chip; ++c) {
                        before += h4[(c * 32 + r) * 16 + b4];
                    }
                    const uint32_t mine = h4[(chip * 32 + r) * 16 + b4];
                    const uint32_t q = need[r] > before ? need[r] - before : 0;
                    quota[r] = q < mine ? q : mine;
                }
                const uint32_t bits = 0x4B000000u + v;
                for (uint32_t c = 0; c < 32; ++c) {
                    pp[tidx(r, c)] = bits;
                }
            }
        }
        cb_push_back(cb_par, 1);

        if constexpr (PASS < 5) {
            for (uint32_t k = 0; k < 512; ++k) {
                hist[k] = 0;
            }
            // accumulator flushes (as TRISC: after every batch that would overflow the 6-bit fields, and the last)
            const uint32_t np = n_proc(nk);
            const uint32_t nb = (np + NS - 1) / NS;
            uint32_t nacc = 0;
            for (uint32_t bi = 0; bi < nb; ++bi) {
                const uint32_t ns = (np - bi * NS) < NS ? (np - bi * NS) : NS;
                nacc += ns;
                if (bi + 1 == nb || nacc + NS > FLUSH_TILES) {
                    nacc = 0;
                    cb_wait_front(cb_hout, 4);
                    volatile tt_l1_ptr uint32_t* ac =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_hout));
                    for (uint32_t g = 0; g < 4; ++g) {
                        for (uint32_t e = 0; e < 1024; ++e) {
                            const uint32_t bits = ac[g * 1024 + e];
                            if (bits == 0) {
                                continue;
                            }
                            const uint32_t n = f2u(bits);
                            const uint32_t f = e >> 8;
                            const uint32_t r = (f >> 1) * 16 + ((e & 255) >> 4);
                            uint32_t* hr = hist + r * 16 + g * 4;
                            hr[0] += n & 63;
                            hr[1] += (n >> 6) & 63;
                            hr[2] += (n >> 12) & 63;
                            hr[3] += (n >> 18) & 63;
                        }
                    }
                    cb_pop_front(cb_hout, 4);
                }
            }
            // row histograms -> fp32 tile (cols 0..15)
            for (uint32_t k = 0; k < 1024; ++k) {
                tile[k] = 0;
            }
            for (uint32_t r = 0; r < 32; ++r) {
                for (uint32_t b = 0; b < 16; ++b) {
                    tile[tidx(r, b)] = u2f(hist[r * 16 + b]);
                }
            }
            noc_async_write(bs, hog.get_noc_addr(qt), F32_TILE);
            noc_async_write_barrier();
        } else if constexpr (PASS == 6) {
            // ---- candidates (u >= the sampled threshold): (local key index, 32-bit order key of the fp32 score)
            //      per row -> list rows (CAPQ), per-row 256-bin histogram of key >> 24 -> h256 rows
            const InterleavedAddrGen<true> lg{.bank_base_address = carg(ARG_LIST), .page_size = CAPQ * 8};
            const InterleavedAddrGen<true> h2g{.bank_base_address = carg(ARG_H256), .page_size = 1024};
            uint32_t* h256 = hist + 512;
            for (uint32_t k = 0; k < 32 * 256; ++k) {
                h256[k] = 0;
            }
            const uint32_t stg = get_write_ptr(cb_rec);  // 32 rows x 32 entries x 8 B
            uint32_t ncand[32], nst[32], nfl[32];
            for (uint32_t r = 0; r < 32; ++r) {
                ncand[r] = nst[r] = nfl[r] = 0;
            }
            const bool dg = has_diag(qs, chip);
            const uint32_t ngrp = (nk + 15) / 16;
            for (uint32_t gi = 0; gi < ngrp; ++gi) {
                const uint32_t ng = (nk - gi * 16) < 16 ? (nk - gi * 16) : 16;
                cb_wait_front(cb_sc, 16);
                cb_wait_front(cb_bits, 2);
                volatile tt_l1_ptr uint32_t* ab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_bits));
                volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_sc));
                for (uint32_t t = 0; t < ng; ++t) {
                    const uint32_t j = gi * 16 + t;
                    for (uint32_t r = 0; r < 32; ++r) {
                        uint32_t aw = f2u(ab[tidx(r, 2 * t)]) | (f2u(ab[tidx(r, 2 * t + 1)]) << 16);
                        if (dg && j + 1 == nk) {
                            aw &= (r == 31) ? 0xFFFFFFFFu : ((2u << r) - 1);
                        }
                        while (aw) {
                            uint32_t col = 0;
                            while (((aw >> col) & 1u) == 0) {
                                ++col;
                            }
                            aw &= aw - 1;
                            const uint32_t b = sc[t * 1024 + tidx(r, col)];
                            const uint32_t key = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
                            h256[r * 256 + (key >> 24)]++;
                            if (ncand[r] < CAPQ) {
                                volatile tt_l1_ptr uint32_t* e =
                                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg + r * 256 + nst[r] * 8);
                                e[0] = j * 32 + col;
                                e[1] = key;
                                if (++nst[r] == 32) {
                                    noc_async_write(stg + r * 256, lg.get_noc_addr(qt * 32 + r, nfl[r] * 8), 256);
                                    noc_async_write_barrier();
                                    nfl[r] += 32;
                                    nst[r] = 0;
                                }
                            }
                            ++ncand[r];
                        }
                    }
                }
                cb_pop_front(cb_bits, 2);
                cb_pop_front(cb_sc, 16);
            }
            for (uint32_t r = 0; r < 32; ++r) {
                if (nst[r]) {
                    noc_async_write(stg + r * 256, lg.get_noc_addr(qt * 32 + r, nfl[r] * 8), (nst[r] * 8 + 63) / 64 * 64);
                }
            }
            noc_async_write_barrier();
            for (uint32_t r = 0; r < 32; ++r) {
                noc_async_write(reinterpret_cast<uint32_t>(h256 + r * 256), h2g.get_noc_addr(qt * 32 + r), 1024);
            }
            noc_async_write_barrier();
        } else {
            // ---- selection words per row and key tile -> union records of the 2 units (rows 0-15, 16-31)
            const uint32_t rec = get_write_ptr(cb_rec);  // 2 units x 256 records x 8 B
            uint32_t nrec[2] = {0, 0};
            uint32_t nst[2] = {0, 0};   // records staged
            uint32_t nwr[2] = {0, 0};   // records written
            const bool dg = has_diag(qs, chip);
            uint32_t sel[32];
            const uint32_t ngrp = (nk + 15) / 16;
            for (uint32_t gi = 0; gi < ngrp; ++gi) {
                const uint32_t ng = (nk - gi * 16) < 16 ? (nk - gi * 16) : 16;
                cb_wait_front(cb_bits, 2);
                volatile tt_l1_ptr uint32_t* ab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_bits));
                volatile tt_l1_ptr uint32_t* ti = ab + 1024;
                for (uint32_t t = 0; t < ng; ++t) {
                    const uint32_t j = gi * 16 + t;
                    for (uint32_t r = 0; r < 32; ++r) {
                        uint32_t aw = f2u(ab[tidx(r, 2 * t)]) | (f2u(ab[tidx(r, 2 * t + 1)]) << 16);
                        uint32_t tw = f2u(ti[tidx(r, 2 * t)]) | (f2u(ti[tidx(r, 2 * t + 1)]) << 16);
                        if (dg && j + 1 == nk) {
                            const uint32_t m = (r == 31) ? 0xFFFFFFFFu : ((2u << r) - 1);
                            aw &= m;
                            tw &= m;
                        }
                        uint32_t q = quota[r];
                        while (tw && q) {
                            const uint32_t lsb = tw & (~tw + 1);
                            aw |= lsb;
                            tw ^= lsb;
                            --q;
                        }
                        quota[r] = q;
                        sel[r] = aw;
                    }
                    for (uint32_t u = 0; u < 2; ++u) {
                        uint32_t uw = 0;
                        for (uint32_t r = 0; r < 16; ++r) {
                            uw |= sel[u * 16 + r];
                        }
                        volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec + u * 2048);
                        while (uw) {
                            uint32_t col = 0;
                            while (((uw >> col) & 1u) == 0) {
                                ++col;
                            }
                            uw &= uw - 1;
                            uint32_t qb = 0;
                            for (uint32_t r = 0; r < 16; ++r) {
                                qb |= ((sel[u * 16 + r] >> col) & 1u) << r;
                            }
                            if (nrec[u] < CAP) {
                                st[2 * nst[u]] = j * 32 + col;
                                st[2 * nst[u] + 1] = qb;
                                ++nst[u];
                                ++nrec[u];
                                if (nst[u] == 256) {
                                    noc_async_write(rec + u * 2048, recg.get_noc_addr(2 * qt + u, nwr[u] * 8), 2048);
                                    noc_async_write_barrier();
                                    nwr[u] += 256;
                                    nst[u] = 0;
                                }
                            }
                        }
                    }
                }
                cb_pop_front(cb_bits, 2);
            }
            for (uint32_t u = 0; u < 2; ++u) {
                if (nst[u]) {  // whole 64 B granules
                    const uint32_t bytes = (nst[u] * 8 + 63) / 64 * 64;
                    noc_async_write(rec + u * 2048, recg.get_noc_addr(2 * qt + u, nwr[u] * 8), bytes);
                }
            }
            noc_async_write_barrier();
            volatile tt_l1_ptr uint32_t* cw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec + 4096);
            for (uint32_t u = 0; u < 2; ++u) {
                cw[u * 16] = nrec[u];
                for (uint32_t k = 1; k < 16; ++k) {
                    cw[u * 16 + k] = 0;
                }
                noc_async_write(rec + 4096 + u * 64, cntg.get_noc_addr(2 * qt + u), 64);
            }
            noc_async_write_barrier();
        }
    }

#elif defined(COMPILE_FOR_TRISC)
    // ============================================================ TRISC: scores, histogram / classification
    compute_kernel_hw_startup(cb_q, cb_k, cb_relu);
    cb_wait_front(cb_const, N_CONST);
    for (uint32_t i = 0; i < nq; ++i) {
        const uint32_t qt = get_arg_val<uint32_t>(1 + i);
        const uint32_t qs = p0 + 32 * qt;
        const uint32_t nk = n_keys(qs, chip);
        const bool dg = has_diag(qs, chip);
        cb_wait_front(cb_q, 16);
        cb_wait_front(cb_w, 4);
        cb_wait_front(cb_par, 1);
        const uint32_t np = n_proc(nk);
        const uint32_t nb = (np + NS - 1) / NS;
        uint32_t nacc = 0;
        bool fresh = true;
        uint32_t ncls = 0;  // final pass: classified tiles of the current group of 16
        for (uint32_t bi = 0; bi < nb; ++bi) {
            const uint32_t j0 = bi * NS;
            const uint32_t ns = (np - j0) < NS ? (np - j0) : NS;
            // ---- relu(D_h) of the batch's key tiles -> cb_relu (4 per key tile; always 4 NS pushed)
            reconfig_data_format(cb_k, cb_q);
            pack_reconfig_data_format(cb_relu);
            cb_reserve_back(cb_relu, 4 * NS);
            for (uint32_t s = 0; s < ns; ++s) {
                cb_wait_front(cb_k, 4);
                matmul_init(cb_q, cb_k, 1);
                tile_regs_acquire();
                for (uint32_t h = 0; h < 4; ++h) {
                    for (uint32_t k = 0; k < 4; ++k) {
                        matmul_tiles(cb_q, cb_k, h * 4 + k, k, h);
                    }
                }
                relu_tile_init();
                for (uint32_t h = 0; h < 4; ++h) {
                    relu_tile(h);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t h = 0; h < 4; ++h) {
                    pack_tile(h, cb_relu);
                }
                tile_regs_release();
                cb_pop_front(cb_k, 4);
            }
            cb_push_back(cb_relu, 4 * NS);
            cb_wait_front(cb_relu, 4 * NS);
            // the batch holds the diagonal tile (its last; with sampling only when it is a processed tile)
            const bool diag_in = dg && (j0 + ns == np) && (proc_j(np - 1) == nk - 1);
            tile_regs_acquire();
            if constexpr (PASS < 5) {
                reconfig_data_format_srca(cb_par);
                copy_init(cb_par);
                copy_tile(cb_par, 0, 7);
                if (fresh) {
                    MATH((sp_sfpu::sfpu_init()));
                    MATH((sp_sfpu::zero4(3)));
                } else {
                    cb_wait_front(cb_acc, 4);
                    reconfig_data_format_srca(cb_acc);
                    copy_init(cb_acc);
                    for (uint32_t g = 0; g < 4; ++g) {
                        copy_tile(cb_acc, g, 3 + g);
                    }
                    cb_pop_front(cb_acc, 4);
                    // a 32-bit unpack to DEST tile t re-clears the zero flags of tile t % 4 (the LLK assumes 4-tile
                    // banks; this kernel runs full sync with 8): the copies to slots 4..6 expose stale data in
                    // slots 0..2, which the score matmuls would accumulate onto -> write real zeros there
                    MATH((sp_sfpu::sfpu_init()));
                    MATH((sp_sfpu::zero3(0)));
                }
            } else {
                reconfig_data_format_srca(cb_par);
                copy_init(cb_par);
                copy_tile(cb_par, 0, 2);
            }
            // S_s = sum_h diag(wI_h) relu_{s,h} (+ I x MASK on the diagonal tile)
            reconfig_data_format(cb_relu, cb_w);
            matmul_init(cb_w, cb_relu, 0);
            for (uint32_t s = 0; s < ns; ++s) {
                for (uint32_t h = 0; h < 4; ++h) {
                    matmul_tiles(cb_w, cb_relu, h, s * 4 + h, s);
                }
            }
            if (diag_in) {
                reconfig_data_format(cb_const, cb_const);
                matmul_init(cb_const, cb_const, 0);
                matmul_tiles(cb_const, cb_const, K_I, K_MASK, ns - 1);
            }
            MATH((sp_sfpu::sfpu_init()));
            if constexpr (PASS < 5) {
                if (ns == 3) {
                    MATH((sp_sfpu::hist<SH, 3>(0)));
                } else if (ns == 2) {
                    MATH((sp_sfpu::hist<SH, 2>(0)));
                } else {
                    MATH((sp_sfpu::hist<SH, 1>(0)));
                }
                nacc += ns;
                const bool flush = (bi + 1 == nb) || (nacc + NS > FLUSH_TILES);
                const uint32_t ocb = flush ? cb_hout : cb_acc;
                tile_regs_commit();
                pack_reconfig_data_format(ocb);
                cb_reserve_back(ocb, 4);
                tile_regs_wait();
                for (uint32_t g = 0; g < 4; ++g) {
                    pack_tile(3 + g, ocb);
                }
                tile_regs_release();
                cb_push_back(ocb, 4);
                if (flush) {
                    nacc = 0;
                    fresh = true;
                } else {
                    fresh = false;
                }
                cb_pop_front(cb_relu, 4 * NS);
            } else {
                if (ns == 2) {
                    MATH((sp_sfpu::classify<2>(0)));
                } else {
                    MATH((sp_sfpu::classify<1>(0)));
                }
                tile_regs_commit();
                pack_reconfig_data_format(cb_cls);
                if (ncls == 0) {
                    cb_reserve_back(cb_cls, 32);
                    if constexpr (PASS == 6) {
                        cb_reserve_back(cb_sc, 16);
                    }
                }
                tile_regs_wait();
                for (uint32_t s = 0; s < 2 * ns; ++s) {
                    pack_tile(3 + s, cb_cls);
                }
                if constexpr (PASS == 6) {  // the fp32 scores for BRISC (32-bit order keys)
                    pack_reconfig_data_format(cb_sc);
                    for (uint32_t s = 0; s < ns; ++s) {
                        pack_tile(s, cb_sc);
                    }
                }
                tile_regs_release();
                cb_pop_front(cb_relu, 4 * NS);
                ncls += ns;
                // a group of 16 key tiles complete (NS = 2 divides 16), or the last: bit-pack
                if (ncls == 16 || bi + 1 == nb) {
                    if constexpr (PASS == 6) {
                        cb_push_back(cb_sc, 16);
                    }
                    cb_push_back(cb_cls, 32);
                    cb_wait_front(cb_cls, 32);
                    reconfig_data_format(cb_const, cb_cls);
                    pack_reconfig_data_format(cb_bits);
                    matmul_init(cb_cls, cb_const, 0);
                    cb_reserve_back(cb_bits, 2);
                    tile_regs_acquire();
                    for (uint32_t t = 0; t < ncls; ++t) {
                        matmul_tiles(cb_cls, cb_const, 2 * t, K_P0 + t, 0);
                        matmul_tiles(cb_cls, cb_const, 2 * t + 1, K_P0 + t, 1);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_bits);
                    pack_tile(1, cb_bits);
                    tile_regs_release();
                    cb_push_back(cb_bits, 2);
                    cb_pop_front(cb_cls, 32);
                    ncls = 0;
                }
            }
        }
        cb_pop_front(cb_q, 16);
        cb_pop_front(cb_w, 4);
        cb_pop_front(cb_par, 1);
    }
#endif
}
