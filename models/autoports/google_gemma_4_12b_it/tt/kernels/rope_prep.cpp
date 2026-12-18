// SPDX-License-Identifier: Apache-2.0
// Per-step rope tiles for P1 (BRISC, one tile per core): tile `page` of the tiles tensor is a [TH, 32] fp32 tile in
// face layout (face 0: TH rows x 16 values, then face 1) whose row b holds the 32 cos (or sin) values of rope pair
// `col` at user b's position, read from the per-position table rows [cos(hd/2) | sin(hd/2)] (see pre_attn.rope_table).
// P1 used to gather these B x units x 4 fragments itself in every layer (35-60 µs of its writer at B=16).
// Compile-time args: cb_buf, cb_pos, B, TH, then TensorAccessor args: table, pos, tiles
// Runtime args: table_addr, pos_addr, tiles_addr, row_bytes (hd * 4), page, src offset in the row (bytes)
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t cb_buf = get_compile_time_arg_val(0);
constexpr uint32_t cb_pos = get_compile_time_arg_val(1);
constexpr uint32_t B = get_compile_time_arg_val(2);
constexpr uint32_t TH = get_compile_time_arg_val(3);
constexpr uint32_t TA0 = 4;
constexpr uint32_t T32 = TH * 128;

void kernel_main() {
    const uint32_t table_addr = get_arg_val<uint32_t>(0);
    const uint32_t pos_addr = get_arg_val<uint32_t>(1);
    const uint32_t tiles_addr = get_arg_val<uint32_t>(2);
    const uint32_t row_bytes = get_arg_val<uint32_t>(3);
    const uint32_t page = get_arg_val<uint32_t>(4);
    const uint32_t off = get_arg_val<uint32_t>(5);
    constexpr auto table_args = TensorAccessorArgs<TA0>();
    constexpr auto pos_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr auto tiles_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    const auto table = TensorAccessor(table_args, table_addr, row_bytes);
    const auto pos_t = TensorAccessor(pos_args, pos_addr, B * 4);
    const auto tiles = TensorAccessor(tiles_args, tiles_addr, T32);

    const uint32_t pos_l1 = get_write_ptr(cb_pos);
    noc_async_read(pos_t.get_noc_addr(0), pos_l1, 64);  // as P1 did (B <= 16)
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pos_l1);
    const uint32_t buf = get_write_ptr(cb_buf);
    for (uint32_t b = 0; b < B; ++b) {
        const uint64_t src = table.get_noc_addr(pos[b] < 0 ? 0u : (uint32_t)pos[b]) + off;  // -1: inactive slot
        noc_async_read(src, buf + b * 64, 64);
        noc_async_read(src + 64, buf + TH * 64 + b * 64, 64);
    }
    noc_async_read_barrier();
    noc_async_write(buf, tiles.get_noc_addr(page), T32);
    noc_async_write_barrier();
}
