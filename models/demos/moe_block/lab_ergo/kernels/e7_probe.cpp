// LAB E7 probe: the NoC coordinates (as encoded by the TensorAccessor) of DRAM pages 0..15, for NOC 0 and NOC 1,
// and this core's my_x / my_y on both NoCs; written to y page 0 as uint32 words.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr auto x_args = TensorAccessorArgs<1>();
    constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto xs = TensorAccessor(x_args, get_arg_val<uint32_t>(0));
    const auto ys = TensorAccessor(y_args, get_arg_val<uint32_t>(1));
    cb_reserve_back(cb, 1);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
    for (uint32_t i = 0; i < 16; ++i) {
        for (uint32_t n = 0; n < 2; ++n) {
            const uint64_t a = xs.get_noc_addr(i, 0, n);
            p[4 * i + 2 * n] = (uint32_t)((a >> NOC_ADDR_LOCAL_BITS) & ((1 << NOC_ADDR_NODE_ID_BITS) - 1));
            p[4 * i + 2 * n + 1] = (uint32_t)((a >> (NOC_ADDR_LOCAL_BITS + NOC_ADDR_NODE_ID_BITS)) & ((1 << NOC_ADDR_NODE_ID_BITS) - 1));
        }
    }
    p[64] = my_x[0]; p[65] = my_y[0]; p[66] = my_x[1]; p[67] = my_y[1];
    noc_async_write_page(0, ys, get_write_ptr(cb));
    noc_async_write_barrier();
}
