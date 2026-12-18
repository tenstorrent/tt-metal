// SPDX-License-Identifier: Apache-2.0
// Fused wide residual (resid_common.h): writer. Common args: R, NG, X0, X1, X2, h0, h1 (DRAM addresses).
// Per-core args: k, m, then G (noc x, noc y) of the group's cores by slot. Program semaphores 0 / 1 count the
// partials landed for even / odd local tile-rows (cumulative; the parity split keeps a fast peer's next-but-one row
// from satisfying the wait for this one).
#include "api/dataflow/dataflow_api.h"
#include "resid_common.h"

using namespace rk;

void kernel_main() {
    const uint32_t R = get_common_arg_val<uint32_t>(0);
    const uint32_t NG = get_common_arg_val<uint32_t>(1);
    const uint32_t ax[3] = {get_common_arg_val<uint32_t>(2), get_common_arg_val<uint32_t>(3),
                            get_common_arg_val<uint32_t>(4)};
    const uint32_t ah[2] = {get_common_arg_val<uint32_t>(5), get_common_arg_val<uint32_t>(6)};
    const uint32_t k = get_arg_val<uint32_t>(0);
    const uint32_t m = get_arg_val<uint32_t>(1);
    uint32_t px[G], py[G];
    for (uint32_t s = 0; s < G; ++s) {
        px[s] = get_arg_val<uint32_t>(2 + 2 * s);
        py[s] = get_arg_val<uint32_t>(3 + 2 * s);
    }
    const uint32_t land = get_write_ptr(CB_LAND);  // base (nothing reserved yet); same address on every core
    const uint32_t sem[2] = {get_semaphore(0), get_semaphore(1)};

    uint32_t it = 0;
    for (uint32_t r = m; r < R; r += NG, ++it) {
        const uint32_t base = r * NCOL;
        if constexpr (WR) {
            for (uint32_t ch = 0; ch < NCH; ++ch) {
                cb_wait_front(CB_XO, 3 * B);
                uint32_t src = get_read_ptr(CB_XO);
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t o = base + ch * B + b;
                    for (uint32_t s = 0; s < 3; ++s) {
                        noc_async_write(src, get_noc_addr_from_bank_id<true>(k, ax[s] + o * FB), FB);
                        src += FB;
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_XO, 3 * B);
            }
        }
        if constexpr (NR > 0) {
            const uint32_t par = it & 1;
            cb_wait_front(CB_PART, NR);
            const uint32_t src = get_read_ptr(CB_PART);
            const uint32_t off = land + par * NR * G * FB;
            for (uint32_t s = 0; s < G; ++s) {
                for (uint32_t q = 0; q < NR; ++q) {
                    noc_async_write(src + q * FB, get_noc_addr(px[s], py[s], off + (q * G + k) * FB), FB);
                }
            }
            noc_async_write_barrier();
            for (uint32_t s = 0; s < G; ++s) {
                noc_semaphore_inc(get_noc_addr(px[s], py[s], sem[par]), 1);
            }
            cb_pop_front(CB_PART, NR);
            cb_reserve_back(CB_LAND, NR * G);
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem[par]), G * (it / 2 + 1));
            cb_push_back(CB_LAND, NR * G);
            for (uint32_t q = 0; q < NR; ++q) {
                for (uint32_t ch = 0; ch < NCH; ++ch) {
                    cb_wait_front(CB_H, B);
                    uint32_t hs = get_read_ptr(CB_H);
                    for (uint32_t b = 0; b < B; ++b) {
                        const uint32_t o = base + ch * B + b;
                        noc_async_write(hs, get_noc_addr_from_bank_id<true>(k, ah[q] + o * HB), HB);
                        hs += HB;
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_H, B);
                }
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
