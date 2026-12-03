// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// BRISC side of the conditioning micro-bench: the second half of the stage, started by the NCRISC's flag.
#include "api/dataflow/dataflow_api.h"
#include "cond_variants.hpp"

using namespace micro;

constexpr uint32_t WORDS = 512;
constexpr uint32_t NUM_CONC = 3;

void kernel_main() {
    const uint32_t nonce = get_arg_val<uint32_t>(2);
    volatile tt_l1_ptr uint32_t* res = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(1));
    volatile tt_l1_ptr uint32_t* sync = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(2));
    tt_l1_ptr uint32_t* words = reinterpret_cast<tt_l1_ptr uint32_t*>(get_write_ptr(0));
    const uint32_t conc[NUM_CONC] = {V_BASE_FLAT_C, V_B16_C, V_BASE_FLAT};
    for (uint32_t t = 0; t < NUM_CONC; ++t) {
        while (sync[0] != nonce + t + 1) {
        }
        fence();
        res[128 + t] = run_variant(conc[t], words + WORDS / 2, WORDS / 2, &res[501]);
        fence();
        sync[1] = (nonce ^ 0xFFFF0000u) + t + 1;
    }
}
