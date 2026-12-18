// SPDX-License-Identifier: Apache-2.0
// probe_mm_unpack reader (BRISC): loads KT in0 tiles ([TH, 32] bf16) and NW1 in1 tiles (bfp8 32x32) once.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
constexpr uint32_t cb_in1 = get_compile_time_arg_val(1);
constexpr uint32_t KT = get_compile_time_arg_val(2);
constexpr uint32_t NW1 = get_compile_time_arg_val(3);
constexpr uint32_t T0 = get_compile_time_arg_val(4);  // in0 tile bytes
constexpr uint32_t T1 = get_compile_time_arg_val(5);  // in1 tile bytes

void kernel_main() {
    const uint32_t a0 = get_arg_val<uint32_t>(0);
    const uint32_t a1 = get_arg_val<uint32_t>(1);
    constexpr auto args0 = TensorAccessorArgs<6>();
    constexpr auto args1 = TensorAccessorArgs<args0.next_compile_time_args_offset()>();
    const auto s0 = TensorAccessor(args0, a0, T0);
    const auto s1 = TensorAccessor(args1, a1, T1);
    cb_reserve_back(cb_in0, KT);
    uint32_t w = get_write_ptr(cb_in0);
    for (uint32_t i = 0; i < KT; ++i) {
        noc_async_read(s0.get_noc_addr(i), w + i * T0, T0);
    }
    cb_reserve_back(cb_in1, NW1);
    w = get_write_ptr(cb_in1);
    for (uint32_t i = 0; i < NW1; ++i) {
        noc_async_read(s1.get_noc_addr(i), w + i * T1, T1);
    }
    noc_async_read_barrier();
    cb_push_back(cb_in0, KT);
    cb_push_back(cb_in1, NW1);
}
