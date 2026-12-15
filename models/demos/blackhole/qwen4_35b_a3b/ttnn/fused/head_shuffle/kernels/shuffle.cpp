// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// head_shuffle: the lane-major row layout of the draft's projections <-> the attention layout, as ONE data-movement
// program (K-E phase 2).
//   projections: [1, 1, 32, W]       row u * 8 + j (lane u, block row j), the heads of a row side by side (head h =
//   tile columns off + h * HT .. + HT - 1) attention  : [B, 1, NH * 8, hd]  batch = lane u, row h * 8 + j (head h,
//   block row j): the Q of one stock SDPA with a per-lane ring (K / V [B, 1, RS, hd]) and mask
// MODE 0 (split):  attention <- projections (columns from tile column SRC_OFF), unit = destination tile (u, tile row rt
// = (h / 4), tile column c): 4 source tiles
//                  (heads 4 rt .. 4 rt + 3) -> rows (h % 4) * 8 + j of the destination tile.
// MODE 1 (merge):  projections <- attention, unit = destination tile (h, c): B source tiles (u = 0 .. B - 1, tile row h
// / 4) -> rows u * 8 + j; rows >= B * 8 are zero. A destination tile is written whole by ONE unit (no cross-core
// read-modify-write); the tiles are bf16, a row's 32 columns = two 16-element face pieces. Compile-time args: 0 MODE, 1
// B, 2 NH, 3 HT (= hd / 32), 4 SRC_OFF, then TensorAccessorArgs of src, dst. Runtime args: 0 src address, 1 dst
// address, 2 unit.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);
    constexpr uint32_t B = get_compile_time_arg_val(1);
    constexpr uint32_t NH = get_compile_time_arg_val(2);
    constexpr uint32_t HT = get_compile_time_arg_val(3);
    constexpr uint32_t SRC_OFF = get_compile_time_arg_val(4);
    constexpr auto src_args = TensorAccessorArgs<5>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    static_assert(NH % 4 == 0 && B >= 1 && B <= 4, "4 heads of 8 rows per tile");
    constexpr uint32_t NRT = NH / 4, rows = 8, tile_bytes = 2048, l1_align = 64;

    const auto src = TensorAccessor(src_args, get_arg_val<uint32_t>(0));
    const auto dst = TensorAccessor(dst_args, get_arg_val<uint32_t>(1));
    const uint32_t unit0 = get_arg_val<uint32_t>(2), count = get_arg_val<uint32_t>(3);
    const Noc noc;

    // scratch: [dst tile][4 source tiles]
    CircularBuffer cb(0);
    cb.reserve_back(1);
    const uint32_t base = (cb.get_write_ptr() + l1_align - 1) & ~(l1_align - 1);
    const CoreLocalMem<volatile uint32_t> d(base);
    const uint32_t nsrc = MODE == 0 ? 4 : B;
    for (uint32_t unit = unit0; unit < unit0 + count; ++unit) {
        uint32_t dst_page, a, b;  // MODE 0: a = u, b = rt; MODE 1: a = h
        if (MODE == 0) {
            a = unit / (NRT * HT);
            b = (unit / HT) % NRT;
        } else {
            a = unit / HT;
            b = 0;
        }
        const uint32_t c = unit % HT;
        for (uint32_t i = 0; i < nsrc; ++i) {
            const uint32_t page = MODE == 0 ? SRC_OFF + (b * 4 + i) * HT + c : (i * NRT + a / 4) * HT + c;
            noc.async_read(
                src,
                CoreLocalMem<uint32_t>(base + (1 + i) * tile_bytes),
                tile_bytes,
                {.page_id = page, .offset_bytes = 0},
                {.offset_bytes = 0});
        }
        for (uint32_t w = 0; w < tile_bytes / 4; ++w) {
            d[w] = 0;
        }
        noc.async_read_barrier();
        invalidate_l1_cache();

        // bf16 tile element (r, col) = 16-bit word (r >> 4) * 512 + (col >> 4) * 256 + (r & 15) * 16 + (col & 15); a
        // row piece (one face column) = 8 32-bit words
        for (uint32_t i = 0; i < nsrc; ++i) {
            const CoreLocalMem<volatile uint32_t> s(base + (1 + i) * tile_bytes);
            for (uint32_t j = 0; j < rows; ++j) {
                const uint32_t rs = MODE == 0 ? a * rows + j : (a % 4) * rows + j;  // source row
                const uint32_t rd = MODE == 0 ? i * rows + j : i * rows + j;        // destination row
                const uint32_t so = ((rs >> 4) * 512 + (rs & 15) * 16) / 2,
                               dof = ((rd >> 4) * 512 + (rd & 15) * 16) / 2;
                for (uint32_t f = 0; f < 2; ++f) {
                    for (uint32_t k = 0; k < 8; ++k) {
                        d[dof + f * 128 + k] = s[so + f * 128 + k];
                    }
                }
            }
        }
        dst_page = MODE == 0 ? (a * NRT + b) * HT + c : a * HT + c;
        noc.async_write(
            CoreLocalMem<uint32_t>(base),
            dst,
            tile_bytes,
            {.offset_bytes = 0},
            {.page_id = dst_page, .offset_bytes = 0});
        noc.async_write_barrier();
    }
}
