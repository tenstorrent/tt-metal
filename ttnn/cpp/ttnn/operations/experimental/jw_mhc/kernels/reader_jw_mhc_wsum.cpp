// jw fused mHC mix reader. Unit u = (tile row r, tile col c), u = r*Wt + c.
// Per unit: 4 stream tiles X[h] (fp32, page h*HtWt+u) -> cb_x, y tile (bf16, page u) -> cb_y.
// On a new tile row: 20 broadcast weight tiles W[r, 0..19] (fp32, page r*20+t) -> cb_w.
// rt args: x_addr, y_addr, w_addr, u0, n_units, Wt, HtWt, NW, has_y  (y_addr ignored when !has_y)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t y_addr = get_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_arg_val<uint32_t>(2);
    const uint32_t u0 = get_arg_val<uint32_t>(3);
    const uint32_t n = get_arg_val<uint32_t>(4);
    const uint32_t Wt = get_arg_val<uint32_t>(5);
    const uint32_t HtWt = get_arg_val<uint32_t>(6);
    const uint32_t NW = get_arg_val<uint32_t>(7);
    const uint32_t has_y = get_arg_val<uint32_t>(8);

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_x = 0, cb_y = 1, cb_w = 2;
    constexpr uint32_t HC = 4;

    const uint32_t x_page = get_tile_size(cb_x);
    const uint32_t y_page = get_tile_size(cb_y);
    const uint32_t w_page = get_tile_size(cb_w);
    const auto sx = TensorAccessor(x_args, x_addr, x_page);
    const auto sy = TensorAccessor(y_args, y_addr, y_page);
    const auto sw = TensorAccessor(w_args, w_addr, w_page);

    uint32_t prev_r = 0xFFFFFFFF;
    for (uint32_t u = u0; u < u0 + n; ++u) {
        const uint32_t r = u / Wt;
        if (r != prev_r) {
            cb_reserve_back(cb_w, NW);
            uint32_t wp = get_write_ptr(cb_w);
            for (uint32_t t = 0; t < NW; ++t) {
                noc_async_read_page(r * NW + t, sw, wp);
                wp += w_page;
            }
            noc_async_read_barrier();
            cb_push_back(cb_w, NW);
            prev_r = r;
        }
        cb_reserve_back(cb_x, HC);
        uint32_t xp = get_write_ptr(cb_x);
        for (uint32_t h = 0; h < HC; ++h) {
            noc_async_read_page(h * HtWt + u, sx, xp);
            xp += x_page;
        }
        if (has_y) {
            cb_reserve_back(cb_y, 1);
            noc_async_read_page(u, sy, get_write_ptr(cb_y));
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, HC);
        if (has_y) {
            cb_push_back(cb_y, 1);
        }
    }
}
