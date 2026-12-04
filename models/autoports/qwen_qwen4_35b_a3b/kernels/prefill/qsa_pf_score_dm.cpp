// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA prefill indexer scores: data movement (BRISC reader with -DQPF_READER, NCRISC writer otherwise).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/qsa_pf_score.hpp"

using namespace qpf;

namespace {
FORCE_INLINE uint64_t pg(uint32_t addr, uint32_t page, uint32_t p, uint32_t off) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * page + off);
}
}  // namespace

void kernel_main() {
    ScoreArgs a;
    QPF_READ_SCORE_ARGS(a)
#if defined(QPF_READER)
    // block ids of the user (u32), read once
    const uint32_t bt = get_write_ptr(CB_SCR);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, a.bt_addr), bt, (a.nbt * 4 + 63) / 64 * 64);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* btv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bt);
    for (uint32_t k = a.me; k < a.ntr; k += a.NC) {
        const uint32_t nj = row_tiles(a, k);
        if (nj == 0) {
            continue;
        }
        const uint32_t rt = (a.c0 / 32) + k;  // q_idx tile-row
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
        for (uint32_t j = 0; j < nj; j++) {
            cb_reserve_back(CB_KC, 4);
            const uint32_t kw = get_write_ptr(CB_KC);
            const uint32_t b = btv[j];
            for (uint32_t d = 0; d < 4; d++) {
                noc_async_read(pg(a.kc_addr, 2048, 4 * b + d, 0), kw + d * 2048, 2048);
            }
            noc_async_read_barrier();
            cb_push_back(CB_KC, 4);
        }
    }
#else
    for (uint32_t k = a.me; k < a.ntr; k += a.NC) {
        const uint32_t nj = row_tiles(a, k);
        for (uint32_t j = 0; j < nj; j++) {
            cb_wait_front(CB_SC, 1);
            const uint32_t t = get_read_ptr(CB_SC);
            for (uint32_t r = 0; r < 32; r++) {
                const uint32_t f = (r / 16) * 2;
                const uint32_t src = t + f * 1024 + (r % 16) * 64;
                const uint64_t dst = pg(a.sc_addr, a.Gp * 4, 32 * k + r, 128 * j);
                noc_async_write(src, dst, 64);
                noc_async_write(src + 1024, dst + 64, 64);
            }
            noc_async_write_barrier();
            cb_pop_front(CB_SC, 1);
        }
    }
#endif
}
