// SPDX-License-Identifier: Apache-2.0
// Probe: one core multicasts BYTES from its CB to up to two rectangles in CHUNK-sized writes, ITERS times.
// Writes [cycles] to the output tensor (page 0, 32 uint32: per-iteration cycle counts).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t BYTES = get_compile_time_arg_val(1);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(2);
    constexpr uint32_t ITERS = get_compile_time_arg_val(3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(4);
    constexpr auto out_args = TensorAccessorArgs<5>();
    uint32_t a = 0;
    const uint32_t nrect = get_arg_val<uint32_t>(a++);
    uint32_t r[2][5];
    for (uint32_t i = 0; i < nrect; ++i) {
        for (uint32_t j = 0; j < 5; ++j) {
            r[i][j] = get_arg_val<uint32_t>(a++);
        }
    }
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const auto out = TensorAccessor(out_args, out_addr, 128);
    const uint32_t base = get_write_ptr(cb);
    volatile tt_l1_ptr uint32_t* res = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_out));
    for (uint32_t it = 0; it < ITERS; ++it) {
        const uint32_t t0 = get_timestamp_32b();
        for (uint32_t off = 0; off < BYTES; off += CHUNK) {
            for (uint32_t i = 0; i < nrect; ++i) {
                uint64_t mc = noc_index == 0 ? get_noc_multicast_addr(r[i][0], r[i][1], r[i][2], r[i][3], base + off)
                                             : get_noc_multicast_addr(r[i][2], r[i][3], r[i][0], r[i][1], base + off);
                noc_async_write_multicast(base + off, mc, CHUNK, r[i][4]);
            }
        }
        noc_async_write_barrier();
        res[it] = get_timestamp_32b() - t0;
    }
    noc_async_write(get_write_ptr(cb_out), out.get_noc_addr(0), 128);
    noc_async_write_barrier();
}
