// SPDX-License-Identifier: Apache-2.0
// Prefill row-local RMSNorm, writer (see pf_norm_common.hpp). Exchanges the part sums among the G cores of a tile row
// (each core writes its K part tiles into slot c * K of every row core's CB_PARTS, then increments their semaphore),
// and writes the outputs. G = 1: the core is its own only peer.
#include "api/dataflow/dataflow_api.h"
#include "pf_norm_common.hpp"

using namespace pfn;

constexpr uint32_t MODE = get_named_compile_time_arg_val("mode");
constexpr uint32_t WANT_N = get_named_compile_time_arg_val("want_n");
constexpr uint32_t OUT_TB = get_named_compile_time_arg_val("out_tb");
constexpr uint32_t T = get_named_compile_time_arg_val("t");
constexpr uint32_t K = get_named_compile_time_arg_val("k");
constexpr uint32_t P = get_named_compile_time_arg_val("p");
constexpr uint32_t G = get_named_compile_time_arg_val("g");
constexpr uint32_t WT = get_named_compile_time_arg_val("wt");
constexpr uint32_t NT = K * T;

static uint32_t peer_x[G], peer_y[G];

static void exchange(uint32_t parts_cb, uint32_t base, uint32_t sem_id, uint32_t c, uint32_t u) {
    cb_wait_front(CB_PART, K);
    cb_reserve_back(parts_cb, P);  // the previous unit's parts are consumed (G = 1: several units per core)
    const uint32_t src = get_read_ptr(CB_PART);
    const uint32_t dst = base + c * K * FTB;
    for (uint32_t g = 0; g < G; ++g) {
        noc_async_write(src, get_noc_addr(peer_x[g], peer_y[g], dst), K * FTB);
    }
    noc_async_write_barrier();
    const uint32_t sem = get_semaphore(sem_id);
    for (uint32_t g = 0; g < G; ++g) {
        noc_semaphore_inc(get_noc_addr(peer_x[g], peer_y[g], sem), 1);
    }
    cb_pop_front(CB_PART, K);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), G * (u + 1));
    cb_push_back(parts_cb, P);
}

static void write_stream(uint32_t cb, const InterleavedAddrGen<true>& og, uint32_t base) {
    for (uint32_t j = 0; j < K; ++j) {
        cb_wait_front(cb, T);
        const uint32_t l1 = get_read_ptr(cb);
        for (uint32_t t = 0; t < T; ++t) {
            noc_async_write(l1 + t * OUT_TB, og.get_noc_addr(base + j * T + t), OUT_TB);
        }
        noc_async_write_barrier();
        cb_pop_front(cb, T);
    }
}

void kernel_main() {
    const uint32_t r_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t n_units = get_arg_val<uint32_t>(0);
    const uint32_t r0 = get_arg_val<uint32_t>(1);
    const uint32_t rstride = get_arg_val<uint32_t>(2);
    const uint32_t c = get_arg_val<uint32_t>(3);
    for (uint32_t g = 0; g < G; ++g) {
        peer_x[g] = get_arg_val<uint32_t>(4 + 2 * g);
        peer_y[g] = get_arg_val<uint32_t>(5 + 2 * g);
    }
    const uint32_t parts1 = get_write_ptr(CB_PARTS);  // CB base: same address on every core
    const uint32_t parts2 = get_write_ptr(CB_PARTS2);
    const InterleavedAddrGen<true> rg{.bank_base_address = r_addr, .page_size = FTB};
    const InterleavedAddrGen<true> og{.bank_base_address = out_addr, .page_size = OUT_TB};
    const uint32_t t0 = c * NT;
    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t base = (r0 + u * rstride) * WT + t0;
        exchange(CB_PARTS, parts1, 0, c, u);
        if constexpr (MODE == 0) {
            write_stream(CB_OUT, og, base);
        } else {
            for (uint32_t j = 0; j < K; ++j) {
                cb_wait_front(CB_R, (j + 1) * T);  // kept: compute reads r again for the second norm
                const uint32_t l1 = get_read_ptr(CB_R) + j * T * FTB;
                for (uint32_t t = 0; t < T; ++t) {
                    noc_async_write(l1 + t * FTB, rg.get_noc_addr(base + j * T + t), FTB);
                }
            }
            noc_async_write_barrier();
            cb_reserve_back(CB_SYNC, 1);
            cb_push_back(CB_SYNC, 1);
            if constexpr (WANT_N) {
                exchange(CB_PARTS2, parts2, 1, c, u);
                write_stream(CB_OUT, og, base);
            }
        }
    }
}
