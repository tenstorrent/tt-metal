// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// NCRISC side of the conditioning micro-bench (see cond_variants.hpp).
#include "api/dataflow/dataflow_api.h"
#include "cond_variants.hpp"

using namespace micro;

constexpr uint32_t WORDS = 512;
constexpr uint32_t NUM_CONC = 3;
constexpr uint32_t TIMING_ROW = NUM_SOLO + NUM_CONC;

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t nonce = get_arg_val<uint32_t>(2);
    const auto in = TensorAccessor(in_args, in_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t stage = get_write_ptr(0);
    volatile tt_l1_ptr uint32_t* res = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(1));
    volatile tt_l1_ptr uint32_t* sync = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(2));
    tt_l1_ptr uint32_t* words = reinterpret_cast<tt_l1_ptr uint32_t*>(stage);
    for (uint32_t i = 0; i < WORDS; ++i) {
        res[i] = 0;
    }
    auto reload = [&]() {
        noc_async_read(in.get_noc_addr(0), stage, WORDS * 4);
        noc_async_read_barrier();
        fence();
    };
    auto store = [&](uint32_t r) {
        noc_async_write(stage, out.get_noc_addr(r), WORDS * 4);
        noc_async_write_barrier();
    };
    // Solo, twice (second pass at res[32 + v]).
    for (uint32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t v = 0; v < NUM_SOLO; ++v) {
            reload();
            res[pass * 48 + v] = run_variant(v, words, WORDS, &res[500]);
            if (pass == 0) {
                store(v);
            }
        }
    }
    // Concurrent: NCRISC first half, BRISC second half.
    const uint32_t conc[NUM_CONC] = {V_BASE_FLAT_C, V_B16_C, V_BASE_FLAT};
    for (uint32_t t = 0; t < NUM_CONC; ++t) {
        reload();
        sync[0] = nonce + t + 1;
        res[96 + t] = run_variant(conc[t], words, WORDS / 2, &res[500]);
        while (sync[1] != (nonce ^ 0xFFFF0000u) + t + 1) {
        }
        fence();
        store(NUM_SOLO + t);
    }
    // Solo half, for reference.
    for (uint32_t t = 0; t < NUM_CONC; ++t) {
        reload();
        res[112 + t] = run_variant(conc[t], words, WORDS / 2, &res[500]);
    }
    noc_async_write(get_write_ptr(1), out.get_noc_addr(TIMING_ROW), WORDS * 4);
    noc_async_write_barrier();
    sync[0] = 0;
}
