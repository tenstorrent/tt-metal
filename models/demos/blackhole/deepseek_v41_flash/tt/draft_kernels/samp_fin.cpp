// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Spec verify sampler trace S, tail (DSV41_SAMP_FIN), one core: a_in[r] = greedy[r] ? base[r] : drawn[r] for the T rows
// of this mesh row.
//   drawn: the shared sampler's token slots (uint32 / int32 row-major, W elements per page, slot r = row r; ids <
//   2^24), greedy: column 4 of the fp32 params tile (0.0 or 1.0, written by SharedSamplerAdapter.set_params /
//   alloc_params), base: the exact greedy tokens (uint32 row-major [T,1]).
// The stock tail computes greedy * base + (1 - greedy) * drawn in fp32 and casts to uint32: for a flag of 0.0 / 1.0 and
// integral ids below 2^24 that is the selected id, bit for bit. Replaces reshape / slice / reshape / typecast /
// to_layout / typecast, the params slice / reshape, base to_layout / typecast, multiply / subtract / multiply / add,
// typecast / to_layout and the copy into a_in.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t T = get_compile_time_arg_val(1);
    constexpr uint32_t W = get_compile_time_arg_val(2);       // elements per page of the drawn-token tensor
    constexpr uint32_t D_PAGE = get_compile_time_arg_val(3);  // bytes read per page (W * 4)
    constexpr uint32_t SLOT = get_compile_time_arg_val(4);    // L1 bytes per staged page (64 B multiple)
    constexpr auto d_args = TensorAccessorArgs<5>();
    constexpr auto p_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr uint32_t NDP = (T + W - 1) / W;  // drawn-token pages read
    static_assert(T >= 1 && T <= 32);

    Noc noc;
    const auto d_acc = TensorAccessor(d_args, get_common_arg_val<uint32_t>(0));  // aligned page size
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(1), 4096);
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(2));
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(3));
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    // L1 layout: [0, NDP * SLOT) drawn pages | params face rows (64 B per row r) | base pages (SLOT each) | output
    // words (SLOT each)
    constexpr uint32_t OFF_P = NDP * SLOT;
    constexpr uint32_t OFF_B = OFF_P + T * 64;
    constexpr uint32_t OFF_O = OFF_B + T * SLOT;
    for (uint32_t p = 0; p < NDP; ++p) {
        noc.async_read(d_acc, cb, D_PAGE, {.page_id = p, .offset_bytes = 0}, {.offset_bytes = p * SLOT});
    }
    for (uint32_t r = 0; r < T; ++r) {
        // fp32 tile: face (r >> 4) * 2 holds columns 0..15 of rows 16 (r >> 4) .. +15, 64 B per face row
        const uint32_t roff = ((r >> 4) << 11) + ((r & 15) << 6);
        noc.async_read(p_acc, cb, 64, {.page_id = 0, .offset_bytes = roff}, {.offset_bytes = OFF_P + r * 64});
        noc.async_read(b_acc, cb, 4, {.page_id = r, .offset_bytes = 0}, {.offset_bytes = OFF_B + r * SLOT});
    }
    noc.async_read_barrier();
    volatile tt_l1_ptr uint32_t* l1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb.get_write_ptr());
    for (uint32_t r = 0; r < T; ++r) {
        const uint32_t g = l1[(OFF_P + r * 64) / 4 + 4];  // column 4 of row r
        const uint32_t drawn = l1[((r / W) * SLOT) / 4 + (r % W)];
        const uint32_t base = l1[(OFF_B + r * SLOT) / 4];
        l1[(OFF_O + r * SLOT) / 4] = (g == 0x3F800000u) ? base : drawn;
    }
    for (uint32_t r = 0; r < T; ++r) {
        noc.async_write(cb, o_acc, 4, {.offset_bytes = OFF_O + r * SLOT}, {.page_id = r, .offset_bytes = 0});
    }
    noc.async_write_barrier();
}
