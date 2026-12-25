// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// draft_ring SLAB write (prefill fill, D-797): the same unit geometry as ``ring_write.cpp`` but every unit writes
// ``NG`` 32-row granules of one lane (positions p0 .. p0 + 32*NG - 1) in ONE program, instead of one 32-row granule
// per program.  The prefill fill used to launch ~9 programs per 32 rows per chunk (a 2048-row chunk: 576 eager ops,
// ~0.9 ms of host dispatch per slice = 58 ms measured), a slab is one program per 32*NG rows.  ``NG == 1`` is the
// shipping 32-row program (``ring_write.cpp`` is still the kernel the decode path uses: nothing there changes).
//
// Tensors (same contracts as ring_write.cpp, row layout 2 only):
//   rows_k, rows_v : [L, 1, 32*NG, W] TILE bf16 (granule g of layer l = tile row l*NG + g; page (l*NG + g) * W/32 + OFF
//   + c) ring_k, ring_v : L tensors [B, 1, RS, hd]  (addresses are runtime args) pos            : [1, 1, 1, 16] uint32
//   RM   word u = p_u (lane LANE0's first row position)
// Compile-time args: 0 B, 1 RS, 2 ROW_LAYOUT (== 2), 3 HT, 4 L, 5 RK_STRIDE, 6 RK_OFF, 7 RV_STRIDE, 8 RV_OFF,
// 9 LANE0, then TensorAccessorArgs of rows_k, rows_v, pos, ring_k, ring_v, then R, then NT (= the slab's tile
// rows per layer: 32*NT rows). Runtime args: 0 rows_k, 1 rows_v, 2 pos, 3 unit, 4 count, 5 NG, 6.. the L K ring
// addresses, then the L V ring addresses. Unit u: layer = u / (2 * HT), which = (u / HT) % 2 (0 = K), c = u % HT.
// NG <= RS/32 (a slab never revisits a ring tile: its granules cover 32*NG <= RS slots).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t RS = get_compile_time_arg_val(1);
    constexpr uint32_t ROW_LAYOUT = get_compile_time_arg_val(2);
    constexpr uint32_t HT = get_compile_time_arg_val(3);
    constexpr uint32_t L = get_compile_time_arg_val(4);
    constexpr uint32_t RK_STRIDE = get_compile_time_arg_val(5), RK_OFF = get_compile_time_arg_val(6);
    constexpr uint32_t RV_STRIDE = get_compile_time_arg_val(7), RV_OFF = get_compile_time_arg_val(8);
    constexpr uint32_t LANE0 = get_compile_time_arg_val(9);
    constexpr auto rk_args = TensorAccessorArgs<10>();
    constexpr auto rv_args = TensorAccessorArgs<rk_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<rv_args.next_compile_time_args_offset()>();
    constexpr auto gk_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto gv_args = TensorAccessorArgs<gk_args.next_compile_time_args_offset()>();
    constexpr uint32_t LANE_R = get_compile_time_arg_val(gv_args.next_compile_time_args_offset());
    constexpr uint32_t NT = get_compile_time_arg_val(gv_args.next_compile_time_args_offset() + 1);
    static_assert(RS % 32 == 0 && RS >= 64, "the ring is whole tiles");
    static_assert(ROW_LAYOUT == 2, "the slab write is the prefill row layout (32 rows of one lane)");
    static_assert(NT >= 1 && NT <= RS / 32, "a slab's granules are distinct ring tiles");
    constexpr uint32_t rows = 32, tile_bytes = 2048, pos_bytes = 64, l1_align = 64;

    const auto rows_k = TensorAccessor(rk_args, get_arg_val<uint32_t>(0));
    const auto rows_v = TensorAccessor(rv_args, get_arg_val<uint32_t>(1));
    const auto pos = TensorAccessor(pos_args, get_arg_val<uint32_t>(2));
    const uint32_t unit0 = get_arg_val<uint32_t>(3), count = get_arg_val<uint32_t>(4);
    const uint32_t ng = get_arg_val<uint32_t>(5);
    const Noc noc;
    CircularBuffer cb(0);
    cb.reserve_back(1);
    const uint32_t base = (cb.get_write_ptr() + l1_align - 1) & ~(l1_align - 1);
    const uint32_t o_rows = pos_bytes, o_t0 = o_rows + tile_bytes, o_t1 = o_t0 + tile_bytes;
    for (uint32_t unit = unit0; unit < unit0 + count; ++unit) {
        const uint32_t layer = unit / (2 * HT), which = (unit / HT) % 2, c = unit % HT;
        const auto ring_k = TensorAccessor(gk_args, get_arg_val<uint32_t>(6 + layer));
        const auto ring_v = TensorAccessor(gv_args, get_arg_val<uint32_t>(6 + L + layer));

        noc.async_read(
            pos, CoreLocalMem<uint32_t>(base), pos_bytes, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        invalidate_l1_cache();
        const uint32_t p0 = CoreLocalMem<volatile uint32_t>(base)[LANE0];

        const uint32_t lane_tiles = (RS / 32) * HT;
        const uint32_t page_lane = LANE0 * lane_tiles;
        for (uint32_t g = 0; g < ng; ++g) {
            const uint32_t p = p0 + rows * g;
            const uint32_t s0 = p % RS;
            const uint32_t tr0 = s0 / 32,
                           tr1 = ((s0 + rows - 1) % RS) / 32;  // first / last slot (consecutive modulo RS)
            const uint32_t page0 = page_lane + tr0 * HT + c, page1 = page_lane + tr1 * HT + c;
            const uint32_t row_page = (layer * ng + g) * RK_STRIDE + (which == 0 ? RK_OFF : RV_OFF) + c;
            const auto rows_t = which == 0 ? rows_k : rows_v;
            const auto ring_t = which == 0 ? ring_k : ring_v;

            noc.async_read(
                rows_t,
                CoreLocalMem<uint32_t>(base + o_rows),
                tile_bytes,
                {.page_id = row_page, .offset_bytes = 0},
                {.offset_bytes = 0});
            noc.async_read(
                ring_t,
                CoreLocalMem<uint32_t>(base + o_t0),
                tile_bytes,
                {.page_id = page0, .offset_bytes = 0},
                {.offset_bytes = 0});
            if (tr1 != tr0) {
                noc.async_read(
                    ring_t,
                    CoreLocalMem<uint32_t>(base + o_t1),
                    tile_bytes,
                    {.page_id = page1, .offset_bytes = 0},
                    {.offset_bytes = 0});
            }
            noc.async_read_barrier();
            invalidate_l1_cache();

            // bf16 tile element (r, col) is 16-bit word (r >> 4) * 512 + (col >> 4) * 256 + (r & 15) * 16 + (col & 15)
            const CoreLocalMem<volatile uint16_t> src(base + o_rows), t0(base + o_t0), t1(base + o_t1);
            for (uint32_t j = 0; j < rows; ++j) {
                const uint32_t d = (s0 + j) % RS;
                const uint32_t dr = d % 32;
                const bool second = (d / 32) != tr0;
                const uint32_t so = (j >> 4) * 512 + (j & 15) * 16, dof = (dr >> 4) * 512 + (dr & 15) * 16;
                for (uint32_t f = 0; f < 2; ++f) {
                    for (uint32_t i = 0; i < 16; ++i) {
                        if (second) {
                            t1[dof + f * 256 + i] = src[so + f * 256 + i];
                        } else {
                            t0[dof + f * 256 + i] = src[so + f * 256 + i];
                        }
                    }
                }
            }
            noc.async_write(
                CoreLocalMem<uint32_t>(base + o_t0),
                ring_t,
                tile_bytes,
                {.offset_bytes = 0},
                {.page_id = page0, .offset_bytes = 0});
            if (tr1 != tr0) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(base + o_t1),
                    ring_t,
                    tile_bytes,
                    {.offset_bytes = 0},
                    {.page_id = page1, .offset_bytes = 0});
            }
            noc.async_write_barrier();  // the next granule reuses the scratch tiles
        }
    }
}
