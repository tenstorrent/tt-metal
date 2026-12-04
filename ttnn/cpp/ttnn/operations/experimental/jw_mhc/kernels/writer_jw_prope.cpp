// jw in-place partial RoPE writer: R result tiles per unit back into T's rope tiles.  rt: t_addr, u0, n, Dt, R
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t t_addr = get_arg_val<uint32_t>(0);
    const uint32_t u0 = get_arg_val<uint32_t>(1);
    const uint32_t n = get_arg_val<uint32_t>(2);
    const uint32_t Dt = get_arg_val<uint32_t>(3);
    const uint32_t R = get_arg_val<uint32_t>(4);
    constexpr auto t_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_out = 16;
    const uint32_t page = get_tile_size(cb_out);
    const auto st_ = TensorAccessor(t_args, t_addr, page);
    for (uint32_t u = u0; u < u0 + n; ++u) {
        const uint32_t base = u * Dt + (Dt - R);
        cb_wait_front(cb_out, R);
        const uint32_t rp = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < R; ++j) {
            noc_async_write_page(base + j, st_, rp + j * page);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, R);
    }
    noc_async_write_barrier();
}
