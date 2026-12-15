// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t FACE_BYTES = 512;
constexpr uint32_t ROW_HALF_BYTES = 32;

void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t tile_start = get_arg_val<uint32_t>(1);
    const uint32_t tile_count = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_tmp_id = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t B = get_compile_time_arg_val(3);

    constexpr auto in_args = TensorAccessorArgs<4>();
    const auto sin = TensorAccessor(in_args, in_addr);
    const Noc noc;
    CircularBuffer cb_tmp(cb_tmp_id);

    constexpr uint32_t HD_tiles = H * D_tiles;

    for (uint32_t i = 0; i < tile_count; ++i) {
        const uint32_t ot = tile_start + i;
        const uint32_t bt = ot / HD_tiles;
        const uint32_t rem = ot % HD_tiles;
        const uint32_t h = rem / D_tiles;
        const uint32_t d = rem % D_tiles;

        const uint32_t src_off_L = h * ROW_HALF_BYTES;
        const uint32_t src_off_R = FACE_BYTES + h * ROW_HALF_BYTES;
        const uint32_t b_base = bt * 32;

        cb_tmp.reserve_back(1);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t b_idx = (b_base + r < B) ? (b_base + r) : (B - 1);
            const uint32_t pid = b_idx * D_tiles + d;
            const uint32_t dst_face_L = (r >= 16) ? 2 : 0;
            const uint32_t dst_fr = r & 15;
            const uint32_t dst_off_L = dst_face_L * FACE_BYTES + dst_fr * ROW_HALF_BYTES;
            const uint32_t dst_off_R = (dst_face_L + 1) * FACE_BYTES + dst_fr * ROW_HALF_BYTES;
            noc.async_read(
                sin, cb_tmp, ROW_HALF_BYTES,
                {.page_id = pid, .offset_bytes = src_off_L},
                {.offset_bytes = dst_off_L});
            noc.async_read(
                sin, cb_tmp, ROW_HALF_BYTES,
                {.page_id = pid, .offset_bytes = src_off_R},
                {.offset_bytes = dst_off_R});
        }
        noc.async_read_barrier();
        cb_tmp.push_back(1);
    }
}
