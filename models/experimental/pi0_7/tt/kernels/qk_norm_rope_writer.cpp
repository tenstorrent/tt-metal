// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused head split + q/k RMSNorm + RoPE: writer. Writes the unit's Ht output tiles to consecutive pages from dst_tile0
// of q (mode 0) or of the k / v buffer (mode 1 / 2; may be a [prefix | suffix] K/V buffer at a row offset).
// Runtime args: n_units, then per unit: dst_addr, dst_tile0, mode
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t Ht = get_compile_time_arg_val(0);
    constexpr auto ta_q = TensorAccessorArgs<1>();
    constexpr auto ta_kv = TensorAccessorArgs<ta_q.next_compile_time_args_offset()>();

    const uint32_t n_units = get_arg_val<uint32_t>(0);
    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t dst_addr = get_arg_val<uint32_t>(1 + 3 * u);
        const uint32_t dst_tile0 = get_arg_val<uint32_t>(2 + 3 * u);
        const uint32_t mode = get_arg_val<uint32_t>(3 + 3 * u);

        const uint32_t cb_out = mode == 0 ? 16 : 17;  // k / v tiles come in the K/V buffer's dtype
        const uint32_t tb = get_tile_size(cb_out);
        const auto acc_q = TensorAccessor(ta_q, dst_addr, tb);
        const auto acc_kv = TensorAccessor(ta_kv, dst_addr, tb);
        for (uint32_t j = 0; j < Ht; ++j) {
            cb_wait_front(cb_out, 1);
            const uint32_t p = get_read_ptr(cb_out);
            if (mode == 0) {
                noc_async_write_page(dst_tile0 + j, acc_q, p);
            } else {
                noc_async_write_page(dst_tile0 + j, acc_kv, p);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    noc_async_write_barrier();
}
