// SPDX-License-Identifier: Apache-2.0
// Sparse-prefill indexer v2, exact selection from the candidate lists (idx_pass.cpp PASS 6), BRISC only.
// Per query row: the candidates of every chip (keys >= a sampled threshold) with their 16-bit order keys; the mesh
// top-2048 among them by a 16-bit radix select in two 8-bit rounds (histograms summed over chips by the caller's
// all-gathers):
//   PHASE 1: high byte from the gathered 256-bin histograms (PASS 6); this chip's low-byte histogram of its
//            candidates in that high byte -> l256 rows; per query tile a fail flag: a chip's list overflowed (CAPQ) or
//            fewer candidates than 2048 for a row that needs 2048 (the sampled threshold too high) -> the caller
//            reruns the exact 5-pass indexer.
//   PHASE 2: threshold key A and tie quota per chip (chip order, then position order), the selection -> union
//            records per unit of 16 rows (as idx_pass.cpp PASS 5).
// common RT args: see ARG_*; per-core: nq, qt_0 ..
#include "../../../fused/kernels/fused_common.hpp"

#define NAMED(x) get_named_compile_time_arg_val(x)
constexpr uint32_t PHASE = NAMED("PHASE");
constexpr uint32_t ND = NAMED("ND");
constexpr uint32_t CAP = NAMED("CAP");
constexpr uint32_t CAPQ = NAMED("CAPQ");
constexpr uint32_t cb_bs = NAMED("cb_bs");

enum { ARG_LIST = 0, ARG_H256G, ARG_L256, ARG_FLAG, ARG_REC, ARG_CNT, ARG_P0, ARG_A, ARG_NV, ARG_CHIP, ARG_TP };

FORCE_INLINE uint32_t carg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

// 8-bit radix step: the bin b holding the need-th largest; need -> rank within b
FORCE_INLINE uint32_t pick(const uint32_t* tot, uint32_t& need) {
    uint32_t cum = 0;
    for (int b = 255; b >= 0; --b) {
        if (cum + tot[b] >= need) {
            need -= cum;
            return (uint32_t)b;
        }
        cum += tot[b];
    }
    need -= cum;
    return 0;
}

void kernel_main() {
#if defined(COMPILE_FOR_BRISC)
    const uint32_t nq = get_arg_val<uint32_t>(0);
    const uint32_t chip = carg(ARG_CHIP), p0 = carg(ARG_P0), a = carg(ARG_A), nv = carg(ARG_NV), Tp = carg(ARG_TP);
    const InterleavedAddrGen<true> lg{.bank_base_address = carg(ARG_LIST), .page_size = CAPQ * 8};
    const InterleavedAddrGen<true> hg{.bank_base_address = carg(ARG_H256G), .page_size = 1024};
    const InterleavedAddrGen<true> l2g{.bank_base_address = carg(ARG_L256), .page_size = 1024};
    const InterleavedAddrGen<true> fg{.bank_base_address = carg(ARG_FLAG), .page_size = 64};
    const InterleavedAddrGen<true> recg{.bank_base_address = carg(ARG_REC), .page_size = CAP * 8};
    const InterleavedAddrGen<true> cntg{.bank_base_address = carg(ARG_CNT), .page_size = 64};
    // scratch: [0, 4K) read buffer (512 list entries); [4K, 5K) one 256-bin row; tot[256], lo[256] (2K);
    // [8K, 8K + 64) flag / counts; [9K, 11K) record staging (256 records);
    // [16K, 16K + 128K) selection of the unit's 16 rows (2048 local key indices each)
    const uint32_t bs = get_write_ptr(cb_bs);
    volatile tt_l1_ptr uint32_t* rb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bs);
    volatile tt_l1_ptr uint32_t* hb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bs + 4096);
    uint32_t* tot = reinterpret_cast<uint32_t*>(bs + 5120);
    uint32_t* lo = tot + 256;
    volatile tt_l1_ptr uint32_t* fw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bs + 8192);
    const uint32_t stg = bs + 9216;
    uint32_t* sel = reinterpret_cast<uint32_t*>(bs + 16384);
    uint32_t seln[16];

    for (uint32_t i = 0; i < nq; ++i) {
        const uint32_t qt = get_arg_val<uint32_t>(1 + i);
        uint32_t fail = 0;
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t row = qt * 32 + r;
            const bool valid = row >= a && row < a + nv;
            const uint32_t npos = p0 + row + 1;
            // ---- high byte from the gathered histograms (all chips)
            for (uint32_t b = 0; b < 256; ++b) {
                tot[b] = 0;
            }
            uint32_t total = 0, mine = 0;
            for (uint32_t c = 0; c < ND; ++c) {
                noc_async_read(hg.get_noc_addr(c * Tp + row), bs + 4096, 1024);
                noc_async_read_barrier();
                uint32_t n = 0;
                for (uint32_t b = 0; b < 256; ++b) {
                    tot[b] += hb[b];
                    n += hb[b];
                }
                if (n > CAPQ) {
                    fail = 1;
                }
                total += n;
                if (c == chip) {
                    mine = n;
                }
            }
            uint32_t need = valid ? (total < 2048 ? total : 2048) : 0;
            if (valid && npos > 2048 && total < 2048) {
                fail = 1;
            }
            const uint32_t bh = need ? pick(tot, need) : 0x100;
            uint32_t A = 0x10000, quota = 0;
            if constexpr (PHASE == 2) {
                if (need) {
                    for (uint32_t b = 0; b < 256; ++b) {
                        tot[b] = 0;
                    }
                    uint32_t before = 0, mylo = 0;
                    uint32_t lc[ND];
                    for (uint32_t c = 0; c < ND; ++c) {
                        noc_async_read(l2g.get_noc_addr(c * Tp + row), bs + 4096, 1024);
                        noc_async_read_barrier();
                        for (uint32_t b = 0; b < 256; ++b) {
                            tot[b] += hb[b];
                        }
                        lc[c] = 0;
                    }
                    const uint32_t bl = pick(tot, need);  // need -> ties to take at A
                    A = (bh << 8) | bl;
                    for (uint32_t c = 0; c < ND; ++c) {
                        noc_async_read(l2g.get_noc_addr(c * Tp + row), bs + 4096, 1024);
                        noc_async_read_barrier();
                        lc[c] = hb[bl];
                    }
                    for (uint32_t c = 0; c < chip; ++c) {
                        before += lc[c];
                    }
                    mylo = lc[chip];
                    const uint32_t q = need > before ? need - before : 0;
                    quota = q < mylo ? q : mylo;
                }
            }
            // ---- own candidates: PHASE 1 low-byte histogram; PHASE 2 the selection
            for (uint32_t b = 0; b < 256; ++b) {
                lo[b] = 0;
            }
            uint32_t* srow = sel + (r & 15) * 2048;
            uint32_t ns = 0;
            const uint32_t n = mine < CAPQ ? mine : CAPQ;
            if (need) {
                for (uint32_t e0 = 0; e0 < n; e0 += 512) {
                    const uint32_t ne = (n - e0) < 512 ? (n - e0) : 512;
                    noc_async_read(lg.get_noc_addr(row, e0 * 8), bs, (ne * 8 + 63) / 64 * 64);
                    noc_async_read_barrier();
                    for (uint32_t e = 0; e < ne; ++e) {
                        const uint32_t key = rb[2 * e + 1];
                        if constexpr (PHASE == 1) {
                            if ((key >> 8) == bh) {
                                lo[key & 255]++;
                            }
                        } else {
                            if (key > A || (key == A && quota)) {
                                if (key == A) {
                                    --quota;
                                }
                                if (ns < 2048) {
                                    srow[ns++] = rb[2 * e];
                                }
                            }
                        }
                    }
                }
            }
            if constexpr (PHASE == 1) {
                volatile tt_l1_ptr uint32_t* ob = hb;
                for (uint32_t b = 0; b < 256; ++b) {
                    ob[b] = lo[b];
                }
                noc_async_write(bs + 4096, l2g.get_noc_addr(row), 1024);
                noc_async_write_barrier();
            } else {
                seln[r & 15] = ns;
                if ((r & 15) == 15) {
                    // ---- union records of the unit (rows r-15 .. r): merge the sorted selections by key tile
                    const uint32_t u = 2 * qt + (r >> 4);
                    uint32_t h[16];
                    for (uint32_t q = 0; q < 16; ++q) {
                        h[q] = 0;
                    }
                    uint32_t nrec = 0, nst = 0, nwr = 0;
                    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg);
                    while (true) {
                        uint32_t jmin = 0xFFFFFFFFu;
                        for (uint32_t q = 0; q < 16; ++q) {
                            if (h[q] < seln[q]) {
                                const uint32_t j = sel[q * 2048 + h[q]] >> 5;
                                jmin = j < jmin ? j : jmin;
                            }
                        }
                        if (jmin == 0xFFFFFFFFu) {
                            break;
                        }
                        uint32_t w[16];
                        uint32_t uw = 0;
                        for (uint32_t q = 0; q < 16; ++q) {
                            uint32_t x = 0;
                            while (h[q] < seln[q] && (sel[q * 2048 + h[q]] >> 5) == jmin) {
                                x |= 1u << (sel[q * 2048 + h[q]] & 31);
                                ++h[q];
                            }
                            w[q] = x;
                            uw |= x;
                        }
                        while (uw) {
                            uint32_t col = 0;
                            while (((uw >> col) & 1u) == 0) {
                                ++col;
                            }
                            uw &= uw - 1;
                            uint32_t qb = 0;
                            for (uint32_t q = 0; q < 16; ++q) {
                                qb |= ((w[q] >> col) & 1u) << q;
                            }
                            if (nrec < CAP) {
                                st[2 * nst] = jmin * 32 + col;
                                st[2 * nst + 1] = qb;
                                ++nst;
                                ++nrec;
                                if (nst == 256) {
                                    noc_async_write(stg, recg.get_noc_addr(u, nwr * 8), 2048);
                                    noc_async_write_barrier();
                                    nwr += 256;
                                    nst = 0;
                                }
                            }
                        }
                    }
                    if (nst) {
                        noc_async_write(stg, recg.get_noc_addr(u, nwr * 8), (nst * 8 + 63) / 64 * 64);
                        noc_async_write_barrier();
                    }
                    fw[0] = nrec;
                    for (uint32_t k = 1; k < 16; ++k) {
                        fw[k] = 0;
                    }
                    noc_async_write(bs + 8192, cntg.get_noc_addr(u), 64);
                    noc_async_write_barrier();
                }
            }
        }
        if constexpr (PHASE == 1) {
            fw[0] = fail;
            for (uint32_t k = 1; k < 16; ++k) {
                fw[k] = 0;
            }
            noc_async_write(bs + 8192, fg.get_noc_addr(qt), 64);
            noc_async_write_barrier();
        }
    }
#endif
}
