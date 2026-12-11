// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Reader for frame_stats_compute.cpp. key and value are `[F, H, S, 128]` bf16 tiled, beta `[F, H, S, 1]` bf16 tiled
// (one column tile per 32 rows); unit u = f H + h. Per row tile s of a unit: the 4 key tiles, the 4 value tiles and
// beta^T, a bf16 tile whose row 0 holds beta of the 32 rows (face 0 row 0: rows 0-15, face 1 row 0: rows 16-31) for
// the compute's row broadcast; rows >= S get 0, so padded tokens add nothing. Only faces 0 and 2 of a beta tile
// (column 0 lives there) are read. A zero tile goes out once.
//
// Compile-time args: the tensor accessor args of key, value, beta.
// Runtime args: key, value, beta addresses, first unit, number of units, S (rows), RT (row tiles).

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
constexpr uint32_t FACE_BYTES = 512;   // 16 x 16 bf16
constexpr uint32_t FACE_ELEMS = 256;
constexpr uint32_t FACE_ROW_ELEMS = 16;
}  // namespace

void kernel_main() {
    const uint32_t k_addr = get_arg_val<uint32_t>(0);
    const uint32_t v_addr = get_arg_val<uint32_t>(1);
    const uint32_t beta_addr = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    const uint32_t rows = get_arg_val<uint32_t>(5);
    const uint32_t rt = get_arg_val<uint32_t>(6);

    constexpr auto k_args = TensorAccessorArgs<0>();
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

    scratch.reserve_back(1);  // beta faces 0 and 2, never pushed
    const uint32_t scratch_base = scratch.get_write_ptr();
    const auto* faces = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch_base);

    for (uint32_t u = first; u < first + count; ++u) {
        for (uint32_t s = 0; s < rt; ++s) {
            const uint32_t row_tile = u * rt + s;
            k_buf.reserve_back(HEAD_TILES);
            v_buf.reserve_back(HEAD_TILES);
            for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                const uint32_t page = row_tile * HEAD_TILES + c;
                noc.async_read(key, k_buf, tile_bytes, {.page_id = page}, {.offset_bytes = c * tile_bytes});
                noc.async_read(value, v_buf, tile_bytes, {.page_id = page}, {.offset_bytes = c * tile_bytes});
            }
            noc.async_read(beta, scratch, FACE_BYTES, {.page_id = row_tile, .offset_bytes = 0}, {.offset_bytes = 0});
            noc.async_read(
                beta, scratch, FACE_BYTES, {.page_id = row_tile, .offset_bytes = 2 * FACE_BYTES}, {.offset_bytes = FACE_BYTES});
            bt_buf.reserve_back(1);
            noc.async_read_barrier();

            // Column 0 of faces 0 and 2 -> row 0 of faces 0 and 1.
            auto* bt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bt_buf.get_write_ptr());
            const uint32_t row0 = s * 32;
            for (uint32_t r = 0; r < FACE_ROW_ELEMS; ++r) {
                bt[r] = row0 + r < rows ? faces[r * FACE_ROW_ELEMS] : 0;
                bt[FACE_ELEMS + r] = row0 + 16 + r < rows ? faces[FACE_ELEMS + r * FACE_ROW_ELEMS] : 0;
            }
            k_buf.push_back(HEAD_TILES);
            v_buf.push_back(HEAD_TILES);
            bt_buf.push_back(1);
        }
    }
}
