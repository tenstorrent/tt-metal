// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 router logits (router_kernel.py), gate side. Per output tile u = (head, row-tile, expert-tile) of this
// core: the DT gate tiles g[head, jb, et] (fp32) into a private scratch (re-read only when (head, et) changes), then
// per j in the compute kernel's order one ROW-broadcast source tile: row 0 = g[head, j, et*32 : et*32+32] (face 0
// row 0 = columns 0-15, face 1 row 0 = columns 16-31; the rest of the tile is not read).
//
// fp32 tile layout (32x32, 4 faces of 16x16, row-major within a face): datum (t, c) sits at word
// ((t / 16) * 2 + c / 16) * 256 + (t % 16) * 16 + c % 16.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t g_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t core_i = get_absolute_logical_x() * RT_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = RT_TOTAL / RT_NCORES, REM = RT_TOTAL % RT_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_graw = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gb = get_compile_time_arg_val(1);
    constexpr uint32_t DT = get_compile_time_arg_val(2);  // d / 32
    constexpr uint32_t ET = get_compile_time_arg_val(3);  // experts / 32
    constexpr uint32_t RT = get_compile_time_arg_val(4);  // row tiles
    constexpr uint32_t LANES = get_compile_time_arg_val(5);
    constexpr uint32_t LOG_LANES = get_compile_time_arg_val(6);
    constexpr uint32_t STEPS = DT * 32 / LANES;
    constexpr auto g_args = TensorAccessorArgs<7>();

    const uint32_t page = get_local_cb_interface(cb_graw).fifo_page_size;
    const auto s_g = TensorAccessor(g_args, g_addr);

    Noc noc;
    CircularBuffer cbraw(cb_graw), cbgb(cb_gb);
    cbraw.reserve_back(DT);  // private scratch: reserved once, never pushed
    const uint32_t raw_base = get_write_ptr(cb_graw);

    uint32_t cur = 0xFFFFFFFFu;
    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t et = u % ET;
        const uint32_t hh = u / (ET * RT);
        const uint32_t key = hh * ET + et;
        if (key != cur) {
            for (uint32_t jb = 0; jb < DT; ++jb) {
                noc.async_read(s_g, cbraw, page, {.page_id = (hh * DT + jb) * ET + et}, {.offset_bytes = jb * page});
            }
            noc.async_read_barrier();
            cur = key;
        }
        // lanes in bit-reversed order (the pairwise lane sum's post-order), each lane's j = lane + LANES * m
        for (uint32_t i = 0; i < LANES; ++i) {
            uint32_t lane = 0;
            for (uint32_t b = 0; b < LOG_LANES; ++b) {
                lane |= ((i >> b) & 1u) << (LOG_LANES - 1 - b);
            }
            for (uint32_t m = 0; m < STEPS; ++m) {
                const uint32_t j = lane + LANES * m;
                const uint32_t jr = j & 31;
                volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    raw_base + (j >> 5) * page) + ((jr >> 4) * 2) * 256 + (jr & 15) * 16;
                cbgb.reserve_back(1);
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_gb));
#pragma GCC unroll 16
                for (uint32_t k = 0; k < 16; ++k) {
                    dst[k] = src[k];
                    dst[256 + k] = src[256 + k];
                }
                cbgb.push_back(1);
            }
        }
    }
}
