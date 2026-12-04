// jw in-place partial RoPE reader. Unit u = (bh, st): T pages (bh*St + st)*Dt + Dt-R .. +R-1 -> cb_x (R tiles);
// cos/sin pages st*R + j -> cb_cos/cb_sin (R each). Trans mat (1 tile) -> cb_tm once.
// rt: t_addr, cos_addr, sin_addr, tm_addr, u0, n, St, Dt, R
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t t_addr = get_arg_val<uint32_t>(0);
    const uint32_t cos_addr = get_arg_val<uint32_t>(1);
    const uint32_t sin_addr = get_arg_val<uint32_t>(2);
    const uint32_t tm_addr = get_arg_val<uint32_t>(3);
    const uint32_t u0 = get_arg_val<uint32_t>(4);
    const uint32_t n = get_arg_val<uint32_t>(5);
    const uint32_t St = get_arg_val<uint32_t>(6);
    const uint32_t Dt = get_arg_val<uint32_t>(7);
    const uint32_t R = get_arg_val<uint32_t>(8);
    constexpr auto t_args = TensorAccessorArgs<0>();
    constexpr auto c_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_x = 0, cb_cos = 1, cb_sin = 2, cb_tm = 3;
    const uint32_t page = get_tile_size(cb_x);
    const auto st_ = TensorAccessor(t_args, t_addr, page);
    const auto sc = TensorAccessor(c_args, cos_addr, page);
    const auto ss = TensorAccessor(s_args, sin_addr, page);
    const auto sm = TensorAccessor(m_args, tm_addr, page);
    cb_reserve_back(cb_tm, 1);
    noc_async_read_page(0, sm, get_write_ptr(cb_tm));
    noc_async_read_barrier();
    cb_push_back(cb_tm, 1);
    for (uint32_t u = u0; u < u0 + n; ++u) {
        const uint32_t st = u % St;
        const uint32_t base = u * Dt + (Dt - R);
        cb_reserve_back(cb_x, R);
        cb_reserve_back(cb_cos, R);
        cb_reserve_back(cb_sin, R);
        uint32_t px = get_write_ptr(cb_x), pc = get_write_ptr(cb_cos), ps = get_write_ptr(cb_sin);
        for (uint32_t j = 0; j < R; ++j) {
            noc_async_read_page(base + j, st_, px + j * page);
            noc_async_read_page(st * R + j, sc, pc + j * page);
            noc_async_read_page(st * R + j, ss, ps + j * page);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, R);
        cb_push_back(cb_cos, R);
        cb_push_back(cb_sin, R);
    }
}
