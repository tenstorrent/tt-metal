// jw fused mHC mix writer: per unit u, 4 bf16 output tiles (k = 0..3) from cb_out -> out_k page u.
// rt args: o0, o1, o2, o3, u0, n_units
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t oa[4];
    for (uint32_t k = 0; k < 4; ++k) oa[k] = get_arg_val<uint32_t>(k);
    const uint32_t u0 = get_arg_val<uint32_t>(4);
    const uint32_t n = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb_out = 16;
    constexpr auto o_args = TensorAccessorArgs<0>();  // all four outputs share one layout
    const uint32_t page = get_tile_size(cb_out);
    const auto s0 = TensorAccessor(o_args, oa[0], page);
    const auto s1 = TensorAccessor(o_args, oa[1], page);
    const auto s2 = TensorAccessor(o_args, oa[2], page);
    const auto s3 = TensorAccessor(o_args, oa[3], page);
    for (uint32_t u = u0; u < u0 + n; ++u) {
        cb_wait_front(cb_out, 4);
        uint32_t rp = get_read_ptr(cb_out);
        noc_async_write_page(u, s0, rp);
        noc_async_write_page(u, s1, rp + page);
        noc_async_write_page(u, s2, rp + 2 * page);
        noc_async_write_page(u, s3, rp + 3 * page);
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 4);
    }
    noc_async_write_barrier();
}
