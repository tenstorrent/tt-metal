// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused [up | gate] matmul + geglu: writer. The weights are this core's shard (CB backed by it, k-major: tile (k, c) at
// k * 2 * NCOL + c, up columns then gate columns), so it only marks them available; then it writes output tiles
// (r, j0 + c) of the [Mt, Ft] interleaved result. On the multicast sender it first reads h into the h CB chunk by chunk
// (k-major, see ugg_reader.cpp) and flags each chunk in local semaphore 1, on this kernel's NoC so the reads overlap
// the reader's multicasts on the other one (18.9 -> 16.9 us vs reading in the reader).
// Compile-time args: Mt, Kt, Ft, NCOL, KC, TensorAccessorArgs(out), TensorAccessorArgs(h).
// Runtime args: out_addr, j0, is_sender, h_addr
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Ft = get_compile_time_arg_val(2);
    constexpr uint32_t NCOL = get_compile_time_arg_val(3);
    constexpr uint32_t KC = get_compile_time_arg_val(4);
    constexpr auto ta_o = TensorAccessorArgs<5>();
    constexpr auto ta_h = TensorAccessorArgs<ta_o.next_compile_time_args_offset()>();
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t j0 = get_arg_val<uint32_t>(1);
    const uint32_t sender = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_h = 0, cb_w = 1, cb_out = 16;
    cb_reserve_back(cb_w, Kt * 2 * NCOL);
    cb_push_back(cb_w, Kt * 2 * NCOL);
    if (sender) {
        const uint32_t th = get_tile_size(cb_h);
        const auto acc_h = TensorAccessor(ta_h, get_arg_val<uint32_t>(3), th);
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        const uint32_t base = get_write_ptr(cb_h);  // the reader reserves the whole CB; nothing is in it yet
        for (uint32_t c = 0; c < Kt / KC; ++c) {
            for (uint32_t k = c * KC; k < (c + 1) * KC; ++k) {
                for (uint32_t r = 0; r < Mt; ++r) {
                    noc_async_read_page(r * Kt + k, acc_h, base + (k * Mt + r) * th);
                }
            }
            noc_async_read_barrier();
            *ready = c + 1;
        }
    }
    const uint32_t tb = get_tile_size(cb_out);
    const auto acc = TensorAccessor(ta_o, o_addr, tb);
    cb_wait_front(cb_out, Mt * NCOL);
    uint32_t p = get_read_ptr(cb_out);
    for (uint32_t r = 0; r < Mt; ++r) {
        for (uint32_t c = 0; c < NCOL; ++c) {
            noc_async_write_page(r * Ft + j0 + c, acc, p);
            p += tb;
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, Mt * NCOL);
}
