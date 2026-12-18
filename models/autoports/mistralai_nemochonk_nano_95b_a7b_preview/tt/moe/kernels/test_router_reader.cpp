// SPDX-License-Identifier: Apache-2.0
// Router test reader (NCRISC): 512 fp32 logits + 512 fp32 biases from DRAM (single pages, bank 0).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_logit = get_compile_time_arg_val(0);
    constexpr uint32_t cb_bias = get_compile_time_arg_val(1);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(2);
    const uint32_t logit_addr = get_arg_val<uint32_t>(0);
    const uint32_t bias_addr = get_arg_val<uint32_t>(1);
    cb_reserve_back(cb_logit, n_tiles);
    cb_reserve_back(cb_bias, n_tiles);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, logit_addr), get_write_ptr(cb_logit), n_tiles * 128);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, bias_addr), get_write_ptr(cb_bias), n_tiles * 128);
    noc_async_read_barrier();
    cb_push_back(cb_logit, n_tiles);
    cb_push_back(cb_bias, n_tiles);
}
