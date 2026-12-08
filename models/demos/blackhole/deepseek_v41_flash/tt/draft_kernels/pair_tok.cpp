// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Verify sampler, global half (DSV41_HEAD_ARGPACK), one core per row u: the all-gathered pair tiles [1,1,T,64*COLS] fp32 TILE (the max of
// column c in col 0 of tile 2c, its local index in col 0 of tile 2c+1) -> token = best * SHARD + index, uint32 row-major [T,1] (4 B pages).
// The best column is ttnn.argmax's choice over the COLS maxima (argmax_float32_greater: first maximum, +0 == -0, NaN above every number):
// the to_layout / slice / slice / argmax / gather / typecast / multiply / add / typecast / reshape tail of sample_global_rm in one program.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

namespace {
// argmax_float32_greater(a, b) == (key(a) > key(b)); see argtile.cpp
inline uint32_t key(uint32_t x) {
    const uint32_t m2 = x << 1;
    if (m2 - 1u >= 0xFF000000u) {
        return m2 ? 0xFFFFFFFFu : 0x80000000u;
    }
    return x ^ ((uint32_t)((int32_t)x >> 31) | 0x80000000u);
}

inline uint32_t f32_bits_to_u32(uint32_t b) {  // exact for the integral floats 0 .. 2^24 the index lanes hold
    const uint32_t e = (b >> 23) & 0xFF;
    if (e < 127) {
        return 0;
    }
    return ((b & 0x7FFFFFu) | 0x800000u) >> (150 - e);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t SHARD = get_compile_time_arg_val(1);
    constexpr uint32_t COLS = get_compile_time_arg_val(2);
    constexpr auto p_args = TensorAccessorArgs<3>();
    constexpr auto t_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    const uint32_t u = get_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t t_addr = get_common_arg_val<uint32_t>(1);

    Noc noc;
    const auto p_acc = TensorAccessor(p_args, p_addr, 4096);
    const auto t_acc = TensorAccessor(t_args, t_addr);  // the aligned page size: rows >= the bank count sit at page offsets of it
    experimental::CB cb(cb_id);
    cb.reserve_back(1);

    const uint32_t roff = ((u >> 4) << 11) + ((u & 15) << 6);  // row u, columns 0..15 of a tile: face 0 (rows 0..15) / face 2
    for (uint32_t t = 0; t < 2 * COLS; ++t) {
        noc.async_read(p_acc, cb, 64, {.page_id = t, .offset_bytes = roff}, {.offset_bytes = t * 64});
    }
    noc.async_read_barrier();
    volatile tt_l1_ptr uint32_t* pr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb.get_write_ptr());
    uint32_t best = 0, bk = key(pr[0]);
    for (uint32_t c = 1; c < COLS; ++c) {
        const uint32_t k = key(pr[32 * c]);  // tile 2c, element 0 (16 words per 64 B piece)
        if (k > bk) {
            bk = k;
            best = c;
        }
    }
    pr[16 * 2 * COLS] = best * SHARD + f32_bits_to_u32(pr[32 * best + 16]);
    noc.async_write(cb, t_acc, 4, {.offset_bytes = 64 * 2 * COLS}, {.page_id = u, .offset_bytes = 0});
    noc.async_write_barrier();
}
