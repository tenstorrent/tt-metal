// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t FACE_BYTES = 512;
constexpr uint32_t W3 = 16;
constexpr uint32_t OUT_W_TILES = W3 * 8;  // 128 tiles wide (4096 cols)

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t len_addr = get_arg_val<uint32_t>(1);
    const uint32_t unit_start = get_arg_val<uint32_t>(2);
    const uint32_t unit_count = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_out_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scratch_id = get_compile_time_arg_val(1);
    constexpr uint32_t B = get_compile_time_arg_val(2);
    constexpr uint32_t pairs_per_batch = get_compile_time_arg_val(3);  // H3 / 2 = 224
    constexpr uint32_t H3 = get_compile_time_arg_val(4);               // 448

    constexpr auto out_args = TensorAccessorArgs<5>();
    constexpr auto len_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const auto sout = TensorAccessor(out_args, out_addr);
    const auto slen = TensorAccessor(len_args, len_addr);
    const Noc noc;
    CircularBuffer cb_out(cb_out_id);
    CircularBuffer cb_scratch(cb_scratch_id);

    // Scratch: [0..63] = 64B zeros, [64..255] = lengths (3*B*4 <= 192B for B <= 16)
    noc.async_read(
        UnicastEndpoint{},
        cb_scratch,
        64,
        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = MEM_ZEROS_BASE},
        {.offset_bytes = 0});
    noc.async_read(slen, cb_scratch, 3 * B * 4, {.page_id = 0}, {.offset_bytes = 64});
    noc.async_read_barrier();
    invalidate_l1_cache();

    const uint32_t scratch_base = cb_scratch.get_write_ptr();
    const volatile tt_l1_ptr int32_t* len_ptr = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(scratch_base + 64);
    uint32_t L3[16];
    for (uint32_t b = 0; b < B; ++b) {
        L3[b] = static_cast<uint32_t>(len_ptr[2 * B + b]);
    }

    // Zero-copy direct 32B L1-to-L1 NoC writes straight from cb_out into [1, 1, B*H3, W3*256] TILE_LAYOUT!
    // Zero RISC-V loads/stores, zero staging buffer, ONE flush per unit!
    for (uint32_t u = unit_start; u < unit_start + unit_count; ++u) {
        const uint32_t b = u / pairs_per_batch;
        const uint32_t p = u % pairs_per_batch;
        const uint32_t h3_even = 2 * p;
        const uint32_t h3_odd = h3_even + 1;
        const uint32_t l3 = L3[b];

        const uint32_t g_even = b * H3 + h3_even;
        const uint32_t out_rt = g_even >> 5;
        const uint32_t r_even = g_even & 31;
        const uint32_t dst_face_L = (r_even >= 16) ? 2u : 0u;
        const uint32_t dst_fr = r_even & 15u;
        const uint32_t dst_even_L = dst_face_L * FACE_BYTES + dst_fr * 32u;
        const uint32_t dst_even_R = (dst_face_L + 1u) * FACE_BYTES + dst_fr * 32u;
        const uint32_t dst_odd_L = dst_even_L + 32u;
        const uint32_t dst_odd_R = dst_even_R + 32u;
        const uint32_t rt_pid_base = out_rt * OUT_W_TILES;

        cb_out.wait_front(8);
        if (h3_even >= l3) {
            for (uint32_t w3 = 0; w3 < W3; ++w3) {
                const uint32_t pid_base = rt_pid_base + w3 * 8u;
                for (uint32_t c = 0; c < 8; ++c) {
                    const uint32_t pid = pid_base + c;
                    noc.async_write(cb_scratch, sout, 64u, {.offset_bytes = 0}, {.page_id = pid, .offset_bytes = dst_even_L});
                    noc.async_write(cb_scratch, sout, 64u, {.offset_bytes = 0}, {.page_id = pid, .offset_bytes = dst_even_R});
                }
            }
        } else if (h3_odd < l3) {
            for (uint32_t w3 = 0; w3 < W3; ++w3) {
                const uint32_t pid_base = rt_pid_base + w3 * 8u;
                const uint32_t w3_off = w3 * 32u;
                for (uint32_t c = 0; c < 8; ++c) {
                    const uint32_t pid = pid_base + c;
                    const uint32_t t_off = c * TILE_BYTES + w3_off;
                    noc.async_write(cb_out, sout, 32u, {.offset_bytes = t_off + 0 * FACE_BYTES}, {.page_id = pid, .offset_bytes = dst_even_L});
                    noc.async_write(cb_out, sout, 32u, {.offset_bytes = t_off + 1 * FACE_BYTES}, {.page_id = pid, .offset_bytes = dst_even_R});
                    noc.async_write(cb_out, sout, 32u, {.offset_bytes = t_off + 2 * FACE_BYTES}, {.page_id = pid, .offset_bytes = dst_odd_L});
                    noc.async_write(cb_out, sout, 32u, {.offset_bytes = t_off + 3 * FACE_BYTES}, {.page_id = pid, .offset_bytes = dst_odd_R});
                }
            }
        } else {
            for (uint32_t w3 = 0; w3 < W3; ++w3) {
                const uint32_t pid_base = rt_pid_base + w3 * 8u;
                const uint32_t w3_off = w3 * 32u;
                for (uint32_t c = 0; c < 8; ++c) {
                    const uint32_t pid = pid_base + c;
                    const uint32_t t_off = c * TILE_BYTES + w3_off;
                    noc.async_write(cb_out, sout, 32u, {.offset_bytes = t_off + 0 * FACE_BYTES}, {.page_id = pid, .offset_bytes = dst_even_L});
                    noc.async_write(cb_out, sout, 32u, {.offset_bytes = t_off + 1 * FACE_BYTES}, {.page_id = pid, .offset_bytes = dst_even_R});
                    noc.async_write(cb_scratch, sout, 32u, {.offset_bytes = 0}, {.page_id = pid, .offset_bytes = dst_odd_L});
                    noc.async_write(cb_scratch, sout, 32u, {.offset_bytes = 0}, {.page_id = pid, .offset_bytes = dst_odd_R});
                }
            }
        }
        noc.async_writes_flushed();
        cb_out.pop_front(8);
    }
    noc.async_write_barrier();
}
