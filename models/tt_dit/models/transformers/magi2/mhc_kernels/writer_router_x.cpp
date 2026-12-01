// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 router logits (router_kernel.py), x side and output. Per output tile u = (head, row-tile, expert-tile) of
// this core: the DT bf16 x tiles x[head, r, jb] into a private scratch (re-read only when (head, r) changes), then per
// j in the compute kernel's order one COLUMN-broadcast source tile (fp32): column 0 = x[head, r*32 : r*32+32, j]
// widened to fp32 (exact; the rest of the tile is not read); then writes the finished output tile u.
//
// Tile layout (32x32, 4 faces of 16x16, row-major within a face): datum (t, c) sits at element
// ((t / 16) * 2 + c / 16) * 256 + (t % 16) * 16 + c % 16.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

namespace {
FORCE_INLINE uint32_t tile_el(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}
}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t core_i = get_absolute_logical_x() * RT_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = RT_TOTAL / RT_NCORES, REM = RT_TOTAL % RT_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_xraw = get_compile_time_arg_val(0);
    constexpr uint32_t cb_xb = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t DT = get_compile_time_arg_val(3);
    constexpr uint32_t ET = get_compile_time_arg_val(4);
    constexpr uint32_t LANES = get_compile_time_arg_val(5);
    constexpr uint32_t LOG_LANES = get_compile_time_arg_val(6);
    constexpr uint32_t STEPS = DT * 32 / LANES;
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t x_page = get_local_cb_interface(cb_xraw).fifo_page_size;
    const uint32_t out_page = get_local_cb_interface(cb_out).fifo_page_size;
    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_out = TensorAccessor(out_args, out_addr);

    Noc noc;
    CircularBuffer cbraw(cb_xraw), cbxb(cb_xb), cbo(cb_out);
    cbraw.reserve_back(DT);  // private scratch: reserved once, never pushed
    const uint32_t raw_base = get_write_ptr(cb_xraw);

    uint32_t cur = 0xFFFFFFFFu;
    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t hr = u / ET;  // head * RT + r
        if (hr != cur) {
            for (uint32_t jb = 0; jb < DT; ++jb) {
                noc.async_read(s_x, cbraw, x_page, {.page_id = hr * DT + jb}, {.offset_bytes = jb * x_page});
            }
            noc.async_read_barrier();
            cur = hr;
        }
        for (uint32_t i = 0; i < LANES; ++i) {
            uint32_t lane = 0;
            for (uint32_t b = 0; b < LOG_LANES; ++b) {
                lane |= ((i >> b) & 1u) << (LOG_LANES - 1 - b);
            }
            for (uint32_t m = 0; m < STEPS; ++m) {
                const uint32_t j = lane + LANES * m;
                const uint32_t jc = j & 31;
                volatile tt_l1_ptr uint16_t* src =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw_base + (j >> 5) * x_page);
                cbxb.reserve_back(1);
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_xb));
#pragma GCC unroll 8
                for (uint32_t t = 0; t < 32; ++t) {
                    dst[tile_el(t, 0)] = static_cast<uint32_t>(src[tile_el(t, jc)]) << 16;  // bf16 -> fp32, exact
                }
                cbxb.push_back(1);
            }
        }
        cbo.wait_front(1);
        noc.async_write(cbo, s_out, out_page, {.offset_bytes = 0}, {.page_id = u});
        noc.async_write_barrier();
        cbo.pop_front(1);
    }
}
