// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused [up | gate] matmul + geglu: writer. The weights are this core's shard (CB backed by it, k-major: tile (k, c) at
// k * 2 * NCOL + c, up columns then gate columns), so it only marks them available; then it writes output tiles
// (r, j0 + c) of the [Mt, Ft] interleaved result. On the multicast sender it first reads h into the h CB chunk by chunk
// (k-major, see ugg_reader.cpp) and flags each chunk in local semaphore 1, on this kernel's NoC so the reads overlap
// the reader's multicasts on the other one (18.9 -> 16.9 us vs reading in the reader).
// With SHARDED_OUT the output CB is this core's shard of a width-sharded result, so nothing is written. With PF_TILES,
// it also reads this core's share of the next down matmul's weights (PF_TILES tiles, contiguous in one DRAM bank) into
// CB 7, which fused_down declares at the same L1 address (both programs list it first) and uses without fetching:
// tiles PF_H1.. here, the first PF_H1 by the reader on the other NoC (all of them here on the multicast sender).
// Compile-time args: Mt, Kt, Ft, NCOL, KC, SHARDED_OUT, PF_TILES, PF_H1, WCOLS, TensorAccessorArgs(out),
// TensorAccessorArgs(h). Runtime args: out_addr, j0, is_sender, h_addr, pf_addr, pf_bank, pf_offset
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Ft = get_compile_time_arg_val(2);
    constexpr uint32_t NCOL = get_compile_time_arg_val(3);
    constexpr uint32_t KC = get_compile_time_arg_val(4);
    constexpr uint32_t SHARDED_OUT = get_compile_time_arg_val(5);
    constexpr uint32_t PF_TILES = get_compile_time_arg_val(6);
    constexpr uint32_t PF_H1 = get_compile_time_arg_val(7);
    constexpr uint32_t WCOLS = get_compile_time_arg_val(8);  // weight tiles per k: 2 * NCOL (up | gate), NCOL (plain)
    constexpr auto ta_o = TensorAccessorArgs<9>();
    constexpr auto ta_h = TensorAccessorArgs<ta_o.next_compile_time_args_offset()>();
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t j0 = get_arg_val<uint32_t>(1);
    const uint32_t sender = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_h = 0, cb_w = 1, cb_pf = 7, cb_out = 16;
    cb_reserve_back(cb_w, Kt * WCOLS);
    cb_push_back(cb_w, Kt * WCOLS);
    if constexpr (PF_TILES > 0) {
        if (!sender) {
            // only once h is in (the reader's semaphore 0 counts its chunks): earlier, these reads slow the sender's h
            // reads on this NoC and so the whole kernel (17 -> 27 us); the sender reads h first anyway
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), Kt / KC);
            const uint32_t t = get_tile_size(cb_pf);
            noc_async_read(
                get_noc_addr_from_bank_id<true>(
                    get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(4) + get_arg_val<uint32_t>(6) + PF_H1 * t),
                get_write_ptr(cb_pf) + PF_H1 * t,
                (PF_TILES - PF_H1) * t);
        }
    }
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
        if constexpr (PF_TILES > 0) {
            noc_async_read(
                get_noc_addr_from_bank_id<true>(
                    get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(4) + get_arg_val<uint32_t>(6)),
                get_write_ptr(cb_pf),
                PF_TILES * get_tile_size(cb_pf));
        }
    }
    if constexpr (SHARDED_OUT) {
        noc_async_read_barrier();
        return;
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
    noc_async_read_barrier();
    cb_pop_front(cb_out, Mt * NCOL);
}
