// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Reader for frame_stats_compute.cpp. key and value are `[F, H, S, 128]` bf16 tiled; unit u = f H + h. Per row tile s
// of a unit: the 4 key tiles, the 4 value tiles and beta^T, a bf16 tile whose row 0 holds beta of the 32 rows (face 0
// row 0: rows 0-15, face 1 row 0: rows 16-31) for the compute's row broadcast; rows >= S, and heads past the last
// one, get 0, so padded tokens and padded heads add nothing. A zero tile goes out once.
//
// beta is a bf16 tiled tensor of `width` column tiles whose rows are tokens and columns heads. Unit u reads beta
// frame b = u / units_per_frame, head g = head0 + u % units_per_frame (column g), rows from row tile
// row_tile0 + b stride_tiles. The heads_column layout `[F, H, S, 1]` is units_per_frame = 1, head0 = 0,
// stride_tiles = RT, width = 1; the token rows `[1, 1, R, heads]` are units_per_frame = H, stride_tiles = the
// frame slot. Only the two faces holding the column are read.
//
// Compile-time args: uniform, grid width, then the tensor accessor args of key, value, beta.
// Common runtime args: key, value, beta addresses, S (rows), RT (row tiles), row_tile0, stride_tiles, width (beta
// column tiles), units_per_frame, head0, heads (beta's real heads), batch (row tiles read per barrier, dividing the
// compute's chunk).
// Runtime args (none when uniform: core i of the grid, row-major, reads all of unit i and finishes it): number of
// segments, then per segment (in the compute's order) unit, first row tile, row tiles, finish, partials received. After a
// finishing segment the reader waits for each partial's semaphore (raised by the sender once its 26 tiles landed in
// this core's inbox buffer) and hands the inbox to the compute.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_k = 0;
constexpr uint32_t cb_v = 1;
constexpr uint32_t cb_bt = 2;
constexpr uint32_t cb_zero = 3;
constexpr uint32_t cb_scratch = 4;
constexpr uint32_t HEAD_TILES = 4;
constexpr uint32_t FACE_BYTES = 512;  // 16 x 16 bf16
constexpr uint32_t FACE_ELEMS = 256;
constexpr uint32_t FACE_ROW_ELEMS = 16;
constexpr uint32_t cb_in[2] = {26, 27};
constexpr uint32_t ACC_TILES = 26;
}  // namespace

void kernel_main() {
    const uint32_t k_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t beta_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t rows = get_common_arg_val<uint32_t>(3);
    const uint32_t rt = get_common_arg_val<uint32_t>(4);
    const uint32_t row_tile0 = get_common_arg_val<uint32_t>(5);
    const uint32_t stride_tiles = get_common_arg_val<uint32_t>(6);
    const uint32_t width = get_common_arg_val<uint32_t>(7);
    const uint32_t units_per_frame = get_common_arg_val<uint32_t>(8);
    const uint32_t head0 = get_common_arg_val<uint32_t>(9);
    const uint32_t heads = get_common_arg_val<uint32_t>(10);
    const uint32_t BATCH = get_common_arg_val<uint32_t>(11);  // row tiles per barrier (<= 4: the scratch holds faces)
    constexpr bool uniform = get_compile_time_arg_val(0) != 0;
    constexpr uint32_t grid_x = get_compile_time_arg_val(1);
    const uint32_t index = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
    const uint32_t segments = uniform ? 1 : get_arg_val<uint32_t>(0);

    constexpr auto k_args = TensorAccessorArgs<2>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto beta_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer k_buf(cb_k);
    DataflowBuffer v_buf(cb_v);
    DataflowBuffer bt_buf(cb_bt);
    DataflowBuffer zero_buf(cb_zero);
    DataflowBuffer scratch(cb_scratch);
    const auto key = TensorAccessor(k_args, k_addr);
    const auto value = TensorAccessor(v_args, v_addr);
    const auto beta = TensorAccessor(beta_args, beta_addr);
    const uint32_t tile_bytes = k_buf.get_entry_size();

    zero_buf.reserve_back(1);
    {
        auto* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_buf.get_write_ptr());
        for (uint32_t i = 0; i < tile_bytes / 4; ++i) {
            z[i] = 0;
        }
    }
    zero_buf.push_back(1);

    scratch.reserve_back(1);  // the two beta faces holding the column, never pushed
    const auto* faces = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch.get_write_ptr());

    DataflowBuffer inbox0(cb_in[0]);
    DataflowBuffer inbox1(cb_in[1]);
    inbox0.reserve_back(ACC_TILES);  // the senders write into them; pushed once their tiles have landed
    inbox1.reserve_back(ACC_TILES);

    for (uint32_t g = 0; g < segments; ++g) {
        const uint32_t u = uniform ? index : get_arg_val<uint32_t>(1 + 5 * g);
        const uint32_t s_first = uniform ? 0 : get_arg_val<uint32_t>(2 + 5 * g);
        const uint32_t s_end = uniform ? rt : s_first + get_arg_val<uint32_t>(3 + 5 * g);
        const bool finish = uniform || get_arg_val<uint32_t>(4 + 5 * g) != 0;
        const uint32_t partials = uniform ? 0 : get_arg_val<uint32_t>(5 + 5 * g);
        const uint32_t head = head0 + u % units_per_frame;
        const bool real_head = head < heads;
        const uint32_t col = head % 32;
        const uint32_t face = col / 16;  // 0: faces 0 and 2, 1: faces 1 and 3
        const uint32_t elem = col % 16;
        const uint32_t beta_row_tile = row_tile0 + (u / units_per_frame) * stride_tiles;
        // BATCH row tiles per barrier, so about BATCH x 17 KB are in flight per core.
        for (uint32_t s0 = s_first; s0 < s_end; s0 += BATCH) {
            const uint32_t n = s_end - s0 < BATCH ? s_end - s0 : BATCH;
            k_buf.reserve_back(n * HEAD_TILES);
            v_buf.reserve_back(n * HEAD_TILES);
            bt_buf.reserve_back(n);
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t s = s0 + j;
                const uint32_t row_tile = u * rt + s;
                for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                    const uint32_t page = row_tile * HEAD_TILES + c;
                    const uint32_t at = (j * HEAD_TILES + c) * tile_bytes;
                    noc.async_read(key, k_buf, tile_bytes, {.page_id = page}, {.offset_bytes = at});
                    noc.async_read(value, v_buf, tile_bytes, {.page_id = page}, {.offset_bytes = at});
                }
                if (real_head) {
                    const uint32_t page = (beta_row_tile + s) * width + head / 32;
                    noc.async_read(
                        beta,
                        scratch,
                        FACE_BYTES,
                        {.page_id = page, .offset_bytes = face * FACE_BYTES},
                        {.offset_bytes = 2 * j * FACE_BYTES});
                    noc.async_read(
                        beta,
                        scratch,
                        FACE_BYTES,
                        {.page_id = page, .offset_bytes = (2 + face) * FACE_BYTES},
                        {.offset_bytes = (2 * j + 1) * FACE_BYTES});
                }
            }
            noc.async_read_barrier();

            // Column `col` of the two faces -> row 0 of faces 0 and 1.
            for (uint32_t j = 0; j < n; ++j) {
                auto* bt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bt_buf.get_write_ptr() + j * tile_bytes);
                const auto* src = faces + 2 * j * FACE_ELEMS;
                const uint32_t row0 = (s0 + j) * 32;
                for (uint32_t r = 0; r < FACE_ROW_ELEMS; ++r) {
                    bt[r] = real_head && row0 + r < rows ? src[r * FACE_ROW_ELEMS + elem] : 0;
                    bt[FACE_ELEMS + r] =
                        real_head && row0 + 16 + r < rows ? src[FACE_ELEMS + r * FACE_ROW_ELEMS + elem] : 0;
                }
            }
            k_buf.push_back(n * HEAD_TILES);
            v_buf.push_back(n * HEAD_TILES);
            bt_buf.push_back(n);
        }
        if (finish) {
            for (uint32_t p = 0; p < partials; ++p) {
                auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(p));
                noc_semaphore_wait(sem, 1);
                noc_semaphore_set(sem, 0);
                (p == 0 ? inbox0 : inbox1).push_back(ACC_TILES);
            }
        }
    }
}
