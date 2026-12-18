// SPDX-License-Identifier: Apache-2.0
// Prefill q/k/v head post-processing (PQ) writer (BRISC): each item's DHt output tiles into q [1, NQ, S, hd],
// k or v [1, NKV, S, hd] (tile ((h * RT + r) * DHt + d)).
// Compile-time args: cb_out, DHt, NQ, NKV, RT, then TensorAccessor args: q, k, v
// Runtime args: item0, n_items, q_addr, k_addr, v_addr
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t cb_out = get_compile_time_arg_val(0);
constexpr uint32_t DHt = get_compile_time_arg_val(1);
constexpr uint32_t NQ = get_compile_time_arg_val(2);
constexpr uint32_t NKV = get_compile_time_arg_val(3);
constexpr uint32_t RT = get_compile_time_arg_val(4);
constexpr uint32_t TA0 = 5;
constexpr uint32_t NSLOT = NQ + 2 * NKV;

void kernel_main() {
    const uint32_t item0 = get_arg_val<uint32_t>(0);
    const uint32_t n_items = get_arg_val<uint32_t>(1);
    if (n_items == 0) {
        return;
    }
    const uint32_t q_addr = get_arg_val<uint32_t>(2);
    const uint32_t k_addr = get_arg_val<uint32_t>(3);
    const uint32_t v_addr = get_arg_val<uint32_t>(4);
    constexpr auto q_args = TensorAccessorArgs<TA0>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    const uint32_t tb = get_tile_size(cb_out);
    const auto qa = TensorAccessor(q_args, q_addr, tb);
    const auto ka = TensorAccessor(k_args, k_addr, tb);
    const auto va = TensorAccessor(v_args, v_addr, tb);
    for (uint32_t it = item0; it < item0 + n_items; ++it) {
        const uint32_t r = it / NSLOT;
        const uint32_t slot = it % NSLOT;
        cb_wait_front(cb_out, DHt);
        uint32_t l1 = get_read_ptr(cb_out);
        if (slot < NQ) {
            const uint32_t t0 = (slot * RT + r) * DHt;
            for (uint32_t d = 0; d < DHt; ++d, l1 += tb) {
                noc_async_write_tile(t0 + d, qa, l1);
            }
        } else if (slot < NQ + NKV) {
            const uint32_t t0 = ((slot - NQ) * RT + r) * DHt;
            for (uint32_t d = 0; d < DHt; ++d, l1 += tb) {
                noc_async_write_tile(t0 + d, ka, l1);
            }
        } else {
            const uint32_t t0 = ((slot - NQ - NKV) * RT + r) * DHt;
            for (uint32_t d = 0; d < DHt; ++d, l1 += tb) {
                noc_async_write_tile(t0 + d, va, l1);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, DHt);
    }
}
