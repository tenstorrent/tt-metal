// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA prefill prologue: data movement (BRISC reader with -DQPRO_READER, NCRISC writer). See qsa_pf_pro.hpp.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/qsa_pf_pro.hpp"

using namespace qpro;

namespace {
FORCE_INLINE uint64_t pg(uint32_t addr, uint32_t page, uint32_t p) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * page);
}
}  // namespace

void kernel_main() {
    Args a;
    QPRO_ARGS(a)
    // -DQPRO_ITEMS: work items (tile-row R, unit u), item i = R * NUNIT + u over the cores (every unit is independent:
    // same math per unit); otherwise one item = a whole tile-row (all units in order)
#if defined(QPRO_ITEMS)
    const uint32_t ni = a.ntr * NUNIT;
#else
    const uint32_t ni = a.ntr;
#endif
#if defined(QPRO_READER)
    if (a.me < ni) {
        cb_reserve_back(CB_W, 20);
        const uint32_t w = get_write_ptr(CB_W);
        for (uint32_t t = 0; t < 20; t++) {
            noc_async_read(pg(a.w_addr, 4096, t), w + 4096 * t, 4096);
        }
        noc_async_read_barrier();
        cb_push_back(CB_W, 20);
    }
    for (uint32_t i = a.me; i < ni; i += a.NC) {
#if defined(QPRO_ITEMS)
        const uint32_t R = i / NUNIT, u0 = i % NUNIT, u1 = u0 + 1;
#else
        const uint32_t R = i, u0 = 0, u1 = NUNIT;
#endif
        cb_reserve_back(CB_R, 2);
        const uint32_t r = get_write_ptr(CB_R);
        noc_async_read(pg(a.rope_addr, 4096, 2 * R), r, 4096);
        noc_async_read(pg(a.rope_addr, 4096, 2 * R + 1), r + 4096, 4096);
        noc_async_read_barrier();
        cb_push_back(CB_R, 2);
        for (uint32_t u = u0; u < u1; u++) {
            const uint32_t nt = unit_nt(u), c0 = unit_col(u);
            cb_reserve_back(CB_X, nt);
            const uint32_t x = get_write_ptr(CB_X);
            for (uint32_t d = 0; d < nt; d++) {
                noc_async_read(pg(a.xw_addr, 4096, R * 100 + c0 + d), x + 4096 * d, 4096);
            }
            noc_async_read_barrier();
            cb_push_back(CB_X, nt);
        }
    }
#else
    for (uint32_t i = a.me; i < ni; i += a.NC) {
#if defined(QPRO_ITEMS)
        const uint32_t R = i / NUNIT, u0 = i % NUNIT, u1 = u0 + 1;
#else
        const uint32_t R = i, u0 = 0, u1 = NUNIT;
#endif
        for (uint32_t u = u0; u < u1; u++) {
            const uint32_t nt = unit_nt(u);
            if (unit_bf16(u)) {
                cb_wait_front(CB_O16, nt);
                const uint32_t s = get_read_ptr(CB_O16);
                for (uint32_t d = 0; d < nt; d++) {
                    uint64_t dst;
                    if (u < 4) {
                        dst = pg(a.q_addr, 2048, (u * a.Spt + R) * 8 + d);
                    } else {
                        dst = pg(a.kv_addr, 2048, R * 16 + (u - 4) * 8 + d);
                    }
                    noc_async_write(s + 2048 * d, dst, 2048);
                }
                noc_async_write_barrier();
                cb_pop_front(CB_O16, nt);
                if (a.rk_addr != 0 && u == 4) {  // debug: the k unit's 1 / rms tile
                    cb_wait_front(CB_RK, 1);
                    noc_async_write(get_read_ptr(CB_RK), pg(a.rk_addr, 4096, R), 4096);
                    noc_async_write_barrier();
                    cb_pop_front(CB_RK, 1);
                }
            } else {
                cb_wait_front(CB_O32, nt);
                const uint32_t s = get_read_ptr(CB_O32);
                for (uint32_t d = 0; d < nt; d++) {
                    noc_async_write(s + 4096 * d, pg(a.iq_addr, 4096, ((u - 6) * a.Spt + R) * 4 + d), 4096);
                }
                noc_async_write_barrier();
                cb_pop_front(CB_O32, nt);
            }
        }
    }
#endif
}
