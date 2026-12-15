// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t FACE_BYTES = 512;
constexpr uint32_t ROW_HALF_BYTES = 32;

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_start = get_arg_val<uint32_t>(1);
    const uint32_t unit_count = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_out_id = get_compile_time_arg_val(0);
    constexpr uint32_t T_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t C_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t chunk_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t chunks_per_seq = get_compile_time_arg_val(4);
    constexpr uint32_t OUT_TILE_BYTES = get_compile_time_arg_val(5);
    constexpr uint32_t B = get_compile_time_arg_val(6);
    constexpr uint32_t cb_scratch_id = get_compile_time_arg_val(7);
    constexpr uint32_t cb_dw_go_id = get_compile_time_arg_val(8);
    constexpr uint32_t cb_dw_done_id = get_compile_time_arg_val(9);
    constexpr uint32_t K = get_compile_time_arg_val(10);

    constexpr auto out_args = TensorAccessorArgs<11>();
    const auto sout = TensorAccessor(out_args, out_addr);
    const Noc noc;
    CircularBuffer cb_out(cb_out_id);
    CircularBuffer cb_scratch(cb_scratch_id);
    CircularBuffer cb_dw_go(cb_dw_go_id);
    CircularBuffer cb_dw_done(cb_dw_done_id);

    constexpr uint32_t pad = K / 2;
    constexpr uint32_t buf_rows = 32 + 2 * pad;
    constexpr uint32_t buf_L_off = 3 * TILE_BYTES;
    constexpr uint32_t buf_R_off = buf_L_off + buf_rows * ROW_HALF_BYTES;
    const uint32_t scratch_base = cb_scratch.get_write_ptr();
    const uint32_t buf_L_addr = scratch_base + buf_L_off;
    const uint32_t buf_R_addr = scratch_base + buf_R_off;
    const uint64_t my_xy_noc = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);

    const uint32_t unit_end = unit_start + unit_count;
    uint32_t out_u = unit_start;
    uint32_t out_i = 0;

    auto drain_one = [&]() {
        const uint32_t seq = out_u / chunks_per_seq;
        const uint32_t ch = out_u % chunks_per_seq;
        const uint32_t tc = seq / B;
        const uint32_t b = seq % B;
        const uint32_t t_start = ch * chunk_tiles;
        const uint32_t pid = (b * T_tiles + t_start + out_i) * C_tiles + tc;
        noc.async_write(cb_out, sout, OUT_TILE_BYTES, {.offset_bytes = 0}, {.page_id = pid, .offset_bytes = 0});
        noc.async_writes_flushed();
        cb_out.pop_front(1);
        if (++out_i == chunk_tiles) {
            out_i = 0;
            ++out_u;
        }
    };

    // Dual-RISC NoC 1 helper: copy k=pad+1..K-1 faces concurrently with BRISC (NoC 0), draining cb_out non-blocking!
    const uint32_t total_tiles = unit_count * chunk_tiles;
    for (uint32_t t = 0; t < total_tiles; ++t) {
        while (!cb_dw_go.pages_available_at_front(1)) {
            if (out_u < unit_end && cb_out.pages_available_at_front(1)) {
                drain_one();
            }
        }
        cb_dw_go.wait_front(1);
        invalidate_l1_cache();
        const uint32_t cb_s_wr = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cb_dw_go.get_read_ptr());
        noc_async_read_one_packet_set_state(my_xy_noc, FACE_BYTES);
        for (uint32_t k = pad + 1; k < K; ++k) {
            const uint32_t dst_t = cb_s_wr + k * TILE_BYTES;
            const uint32_t k_off = k * ROW_HALF_BYTES;
            noc_async_read_one_packet_with_state<true>(buf_L_addr + k_off, dst_t + 0 * FACE_BYTES);
            noc_async_read_one_packet_with_state<true>(buf_R_addr + k_off, dst_t + 1 * FACE_BYTES);
            noc_async_read_one_packet_with_state<true>(buf_L_addr + k_off + FACE_BYTES, dst_t + 2 * FACE_BYTES);
            noc_async_read_one_packet_with_state<true>(buf_R_addr + k_off + FACE_BYTES, dst_t + 3 * FACE_BYTES);
        }
        noc.async_read_barrier();
        cb_dw_go.pop_front(1);
        cb_dw_done.reserve_back(1);
        cb_dw_done.push_back(1);

        while (out_u < unit_end && cb_out.pages_available_at_front(1)) {
            drain_one();
        }
    }

    while (out_u < unit_end) {
        cb_out.wait_front(1);
        drain_one();
    }
    noc.async_write_barrier();
}
