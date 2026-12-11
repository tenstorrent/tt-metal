// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA prefill indexer scores, work-unit variant (QSA_PF_SCORE2): data movement (BRISC reader with -DQPF_READER,
// NCRISC writer otherwise). Same per-tile values as qsa_pf_score_dm.cpp; differs in the work split (QPF_FOR_UNITS:
// every core busy, not one tile-row per core), K tiles read KB per barrier, and the writer flushes per tile with one
// barrier at the end (no write round trip per tile).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/qsa_pf_score.hpp"

using namespace qpf;

#ifndef QPF_PROBE
#define QPF_PROBE 0  // timing probes (QSA_PF_SCORE2_PROBE): 4 writer drops the tiles, 5 reader skips the K reads
#endif

namespace {
FORCE_INLINE uint64_t pg(uint32_t addr, uint32_t page, uint32_t p, uint32_t off) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * page + off);
}
}  // namespace

void kernel_main() {
    ScoreArgs a;
    QPF_READ_SCORE_ARGS(a)
#if defined(QPF_READER)
    const uint32_t bt = get_write_ptr(CB_SCR);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, a.bt_addr), bt, (a.nbt * 4 + 63) / 64 * 64);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* btv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bt);
    QPF_FOR_UNITS(a, k, nr, j0, j1) {
        cb_reserve_back(CB_Q, 16 * nr);
        uint32_t w = get_write_ptr(CB_Q);
        for (uint32_t r = 0; r < nr; r++) {
            const uint32_t rt = (a.c0 / 32) + k + r * a.nchip;
            for (uint32_t h = 0; h < 4; h++) {
                for (uint32_t d = 0; d < 4; d++) {
                    noc_async_read(pg(a.iq_addr, 4096, (h * a.Spt + rt) * 4 + d, 0), w, 4096);
                    w += 4096;
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_Q, 16 * nr);
        for (uint32_t j = j0; j < j1; j += KB) {
            const uint32_t nb = (j1 - j < KB) ? (j1 - j) : KB;
            cb_reserve_back(CB_KC, 4 * KB);
            uint32_t kw = get_write_ptr(CB_KC);
            for (uint32_t t = 0; t < (QPF_PROBE == 5 ? 0u : nb); t++) {
                const uint32_t b = btv[j + t];
                for (uint32_t d = 0; d < 4; d++) {
                    noc_async_read(pg(a.kc_addr, 2048, 4 * b + d, 0), kw, 2048);
                    kw += 2048;
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_KC, 4 * KB);
        }
    }
#else
#if defined(QPF_SCBM)  // QSA_PF_SCBM: + the 32-group block maxima [n, bmw] u32 for the selection (qsa_pf_selt2.cpp)
    const uint32_t bm_addr = get_arg_val<uint32_t>(16);
    const uint32_t bmw = get_arg_val<uint32_t>(17);
    const uint32_t bmb = get_write_ptr(CB_BM);
    {  // unwritten slots (tiles past a row's own) stay 0
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bmb);
        for (uint32_t x = 0; x < QPF_R * 32 * JU; x++) {
            z[x] = 0;
        }
    }
#endif
    QPF_FOR_UNITS(a, k0, nr, j0, j1) {
        uint32_t njr[QPF_R];
        for (uint32_t q = 0; q < nr; q++) {
            njr[q] = row_tiles(a, k0 + q * a.nchip);
        }
        for (uint32_t jq = 0; jq < (j1 - j0) * nr; jq++) {
            const uint32_t j = j0 + jq / nr, q = jq % nr, k = k0 + q * a.nchip;
            cb_wait_front(CB_SC, 1);
            const uint32_t t = get_read_ptr(CB_SC);
            for (uint32_t r = 0; r < (QPF_PROBE == 4 || j >= njr[q] ? 0u : 32u); r++) {
                const uint64_t dst = pg(a.sc_addr, a.Gp * 4, 32 * k + r, 128 * j);
#if defined(QPF_UNTIL)  // row-major tile from the packer: row r = 128 B at 128 r
                noc_async_write(t + 128 * r, dst, 128);
#else
                const uint32_t f = (r / 16) * 2;
                const uint32_t src = t + f * 1024 + (r % 16) * 64;
                noc_async_write(src, dst, 64);
                noc_async_write(src + 1024, dst + 64, 64);
#endif
            }
#if defined(QPF_SCBM)
            {  // block maxima of this tile per row: max over the row's groups < cg of the fp32 bits as int32, from 0
                const uint32_t cb0 = a.p0 + a.c0 + 32 * k + 1;  // cg of row r = (cb0 + r) / 4
                volatile tt_l1_ptr int32_t* bb = reinterpret_cast<volatile tt_l1_ptr int32_t*>(bmb) + q * 32 * JU;
                for (uint32_t r = 0; r < 32; r++) {
                    const uint32_t cgr = (cb0 + r) / 4;
                    const uint32_t lim = cgr > 32 * j ? (cgr - 32 * j < 32 ? cgr - 32 * j : 32) : 0;
                    const int32_t* w = reinterpret_cast<const int32_t*>(t + (r / 16) * 2048 + (r % 16) * 64);
                    int32_t m = 0;
                    if (lim == 32) {  // the common case: both 16-word face rows, 4 independent max chains
                        asm volatile("" ::: "memory");
                        int32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
#pragma GCC unroll 4
                        for (uint32_t c = 0; c < 16; c += 4) {
                            const int32_t a0 = w[c], a1 = w[c + 1], a2 = w[256 + c], a3 = w[256 + c + 1];
                            const int32_t b0 = w[c + 2], b1 = w[c + 3], b2 = w[256 + c + 2], b3 = w[256 + c + 3];
                            m0 = a0 > m0 ? a0 : m0;
                            m1 = a1 > m1 ? a1 : m1;
                            m2 = a2 > m2 ? a2 : m2;
                            m3 = a3 > m3 ? a3 : m3;
                            m0 = b0 > m0 ? b0 : m0;
                            m1 = b1 > m1 ? b1 : m1;
                            m2 = b2 > m2 ? b2 : m2;
                            m3 = b3 > m3 ? b3 : m3;
                        }
                        m0 = m1 > m0 ? m1 : m0;
                        m2 = m3 > m2 ? m3 : m2;
                        m = m2 > m0 ? m2 : m0;
                    } else {
                        for (uint32_t c = 0; c < lim; c++) {
                            const int32_t v = w[(c / 16) * 256 + (c % 16)];
                            m = v > m ? v : m;
                        }
                    }
                    bb[r * JU + (j - j0)] = m;
                }
            }
#endif
            noc_async_writes_flushed();
            cb_pop_front(CB_SC, 1);
        }
#if defined(QPF_SCBM)
        for (uint32_t q = 0; q < nr; q++) {
            for (uint32_t r = 0; r < 32; r++) {
                noc_async_write(
                    bmb + (q * 32 + r) * JU * 4, pg(bm_addr, bmw * 4, 32 * (k0 + q * a.nchip) + r, j0 * 4), JU * 4);
            }
        }
        noc_async_writes_flushed();  // bmb is refilled by the next unit
#endif
    }
    noc_async_write_barrier();
#endif
}
