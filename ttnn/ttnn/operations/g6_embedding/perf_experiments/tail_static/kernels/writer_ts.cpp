// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// tail_static writer (BRISC / NoC1): the op's writer as one templated phase, run for the main units and
// for the tail pieces (same order as the reader). A token-split piece writes only its face-row band.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(0);
constexpr uint32_t main_w = get_compile_time_arg_val(1);
constexpr uint32_t main_wc = get_compile_time_arg_val(2);
constexpr uint32_t tensor_width_tiles = get_compile_time_arg_val(3);
constexpr uint32_t out_page_bytes = get_compile_time_arg_val(4);
constexpr uint32_t main_ts = get_compile_time_arg_val(5);
constexpr bool main_dual = get_compile_time_arg_val(6) != 0;
constexpr uint32_t tail_w = get_compile_time_arg_val(7);
constexpr uint32_t tail_wc = get_compile_time_arg_val(8);
constexpr uint32_t tail_ts = get_compile_time_arg_val(9);
constexpr uint32_t tail_row0 = get_compile_time_arg_val(10);
constexpr auto out_args = TensorAccessorArgs<11>();

template <uint32_t bw, uint32_t wc, uint32_t token_split, typename OA>
void run_phase(const OA& out_acc, uint32_t unit_begin, uint32_t num_units, uint32_t tile_row_base) {
    const uint32_t tile_bytes = get_tile_size(cb_output_tiles);
    for (uint32_t j = 0; j < num_units; ++j) {
        const uint32_t u = unit_begin + j;
        const uint32_t wu = u / token_split;
        const uint32_t tile_row = tile_row_base + wu / wc;
        const uint32_t chunk = wu % wc;
        const uint32_t base_tile = tile_row * tensor_width_tiles + chunk * bw;
        cb_wait_front(cb_output_tiles, bw);
        const uint32_t l1_base = get_read_ptr(cb_output_tiles);
        if constexpr (token_split == 1) {
            for (uint32_t k = 0; k < bw; ++k) {
                noc_async_write(l1_base + k * tile_bytes, out_acc.get_noc_addr(base_tile + k), tile_bytes);
            }
        } else {
            constexpr uint32_t sub_rows = 32 / token_split;
            constexpr uint32_t face_row_bytes = 16 * 2;
            constexpr uint32_t face_bytes = 16 * face_row_bytes;
            constexpr uint32_t band_bytes = sub_rows * face_row_bytes;
            const uint32_t t0 = (u % token_split) * sub_rows;
            const uint32_t off = (t0 >= 16 ? 2 * face_bytes : 0) + (t0 % 16) * face_row_bytes;
            for (uint32_t k = 0; k < bw; ++k) {
                const uint32_t src = l1_base + k * tile_bytes + off;
                if constexpr (sub_rows == 16) {
                    noc_async_write(src, out_acc.get_noc_addr(base_tile + k, off), 2 * face_bytes);
                } else {
                    noc_async_write(src, out_acc.get_noc_addr(base_tile + k, off), band_bytes);
                    noc_async_write(
                        src + face_bytes, out_acc.get_noc_addr(base_tile + k, off + face_bytes), band_bytes);
                }
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_output_tiles, bw);
    }
}

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t main_begin = get_arg_val<uint32_t>(1);
    const uint32_t main_n = get_arg_val<uint32_t>(2);
    const uint32_t tail_begin = get_arg_val<uint32_t>(3);
    const uint32_t tail_n = get_arg_val<uint32_t>(4);
    const uint32_t tail_first = get_arg_val<uint32_t>(5);
    const auto out_acc = TensorAccessor(out_args, out_addr, out_page_bytes);

    if (tail_first) {
        run_phase<tail_w, tail_wc, tail_ts>(out_acc, tail_begin, tail_n, tail_row0);
    }
    run_phase<main_w, main_wc, main_ts>(out_acc, main_begin, main_n, 0);
    if (!tail_first) {
        run_phase<tail_w, tail_wc, tail_ts>(out_acc, tail_begin, tail_n, tail_row0);
    }
    noc_async_write_barrier();
    if constexpr (main_dual) {
        noc_reads_num_issued[noc_index] = NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_RESP_RECEIVED);
    }
}
