// jw fused mHC weighted-sum reader, bf16 streams read directly (no fp32 stack).
// Unit u = (tile row r, tile col c), u = r*Wt + c. Per unit: NJ bf16 tiles (streams 0..3, then y if NJ == 5),
// each from its own tensor (page u) -> cb_x. On a new tile row: NW fp32 column-broadcast weight tiles -> cb_w.
// rt args: a0, a1, a2, a3, a4, w_addr, u0, n_units, Wt, NJ, NW   (a4 ignored when NJ == 4)
// ct args: TensorAccessorArgs x0, x1, x2, x3, x4, w
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t a0 = get_arg_val<uint32_t>(0);
    const uint32_t a1 = get_arg_val<uint32_t>(1);
    const uint32_t a2 = get_arg_val<uint32_t>(2);
    const uint32_t a3 = get_arg_val<uint32_t>(3);
    const uint32_t a4 = get_arg_val<uint32_t>(4);
    const uint32_t w_addr = get_arg_val<uint32_t>(5);
    const uint32_t u0 = get_arg_val<uint32_t>(6);
    const uint32_t n = get_arg_val<uint32_t>(7);
    const uint32_t Wt = get_arg_val<uint32_t>(8);
    const uint32_t NJ = get_arg_val<uint32_t>(9);
    const uint32_t NW = get_arg_val<uint32_t>(10);

    constexpr auto x0_args = TensorAccessorArgs<0>();
    constexpr auto x1_args = TensorAccessorArgs<x0_args.next_compile_time_args_offset()>();
    constexpr auto x2_args = TensorAccessorArgs<x1_args.next_compile_time_args_offset()>();
    constexpr auto x3_args = TensorAccessorArgs<x2_args.next_compile_time_args_offset()>();
    constexpr auto x4_args = TensorAccessorArgs<x3_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<x4_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_x = 0, cb_w = 2;

    const uint32_t x_page = get_tile_size(cb_x);
    const uint32_t w_page = get_tile_size(cb_w);
    const auto s0 = TensorAccessor(x0_args, a0, x_page);
    const auto s1 = TensorAccessor(x1_args, a1, x_page);
    const auto s2 = TensorAccessor(x2_args, a2, x_page);
    const auto s3 = TensorAccessor(x3_args, a3, x_page);
    const auto s4 = TensorAccessor(x4_args, a4, x_page);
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
        cb_reserve_back(cb_x, NJ);
        const uint32_t xp = get_write_ptr(cb_x);
        noc_async_read_page(u, s0, xp);
        noc_async_read_page(u, s1, xp + x_page);
        noc_async_read_page(u, s2, xp + 2 * x_page);
        noc_async_read_page(u, s3, xp + 3 * x_page);
        if (NJ == 5) {
            noc_async_read_page(u, s4, xp + 4 * x_page);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, NJ);
    }
}
