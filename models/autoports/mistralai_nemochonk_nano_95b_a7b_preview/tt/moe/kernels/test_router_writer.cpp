// SPDX-License-Identifier: Apache-2.0
// Router test writer (BRISC): two-level top-10 (4 segments of 128 = the 4 chips, then merge of 40 candidates) and
// one-level top-10 over all 512; writes both route records, p, key and wall-clock ticks to DRAM.
// out (uint32 [2048], bank 0): [0:32] route (2-level), [32:64] route (1-level), [64:68] ticks, [512:1024] p,
// [1024:1536] key.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "router_stage.hpp"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t cb_p = get_compile_time_arg_val(0);
    constexpr uint32_t cb_key = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(2);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(3);
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    cb_wait_front(cb_p, n_tiles);
    cb_wait_front(cb_key, n_tiles);
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_p));
    auto* key = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_key));
    cb_reserve_back(cb_scratch, 1);
    auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scratch));  // 2048 words
    auto* cand = out + 128;  // 4 records x 48 words
    const uint32_t t0 = wall();
    for (uint32_t s = 0; s < 4; ++s) {
        nemo_moe::router_local_topk(key + 128 * s, p + 128 * s, 128, 128 * s, cand + nemo_moe::CAND_WORDS * s);
    }
    const uint32_t t1 = wall();
    nemo_moe::router_finalize(cand, 4, out);
    const uint32_t t2 = wall();
    nemo_moe::router_local_topk(key, p, 512, 0, cand + 4 * nemo_moe::CAND_WORDS);
    nemo_moe::router_finalize(cand + 4 * nemo_moe::CAND_WORDS, 1, out + 32);
    const uint32_t t3 = wall();
    out[64] = t1 - t0;
    out[65] = t2 - t1;
    out[66] = t3 - t2;
    for (uint32_t i = 0; i < 512; ++i) {
        out[512 + i] = p[i];
        out[1024 + i] = key[i];
    }
    noc_async_write(get_write_ptr(cb_scratch), get_noc_addr_from_bank_id<true>(0, out_addr), 2048 * 4);
    noc_async_write_barrier();
}
