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
    QPF_FOR_UNITS(a, k, j0, j1) {
        const uint32_t rt = (a.c0 / 32) + k;
        cb_reserve_back(CB_Q, 16);
        uint32_t w = get_write_ptr(CB_Q);
        for (uint32_t h = 0; h < 4; h++) {
            for (uint32_t d = 0; d < 4; d++) {
                noc_async_read(pg(a.iq_addr, 4096, (h * a.Spt + rt) * 4 + d, 0), w, 4096);
                w += 4096;
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_Q, 16);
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
    QPF_FOR_UNITS(a, k, j0, j1) {
        for (uint32_t j = j0; j < j1; j++) {
            cb_wait_front(CB_SC, 1);
            const uint32_t t = get_read_ptr(CB_SC);
            for (uint32_t r = 0; r < (QPF_PROBE == 4 ? 0u : 32u); r++) {
                const uint32_t f = (r / 16) * 2;
                const uint32_t src = t + f * 1024 + (r % 16) * 64;
                const uint64_t dst = pg(a.sc_addr, a.Gp * 4, 32 * k + r, 128 * j);
                noc_async_write(src, dst, 64);
                noc_async_write(src + 1024, dst + 64, 64);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_SC, 1);
        }
    }
    noc_async_write_barrier();
#endif
}
