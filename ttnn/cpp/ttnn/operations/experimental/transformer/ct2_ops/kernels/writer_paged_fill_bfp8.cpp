// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Writer for ct2_batched_paged_fill_bfp8:
// Reads block 0 page index self_pt[b, 0] and writes 4 BFP8 tiles each into self_k & self_v caches
// at ((blk * KV + h) * 2 + 0) * 4 + {0..3} (block_size=64 = 2 tiles, S_pad=32 = tile 0).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KV = get_compile_time_arg_val(0);
    constexpr uint32_t PT_PAGE_BYTES = get_compile_time_arg_val(1);

    constexpr auto kc_args = TensorAccessorArgs<2>();
    constexpr auto vc_args = TensorAccessorArgs<kc_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<vc_args.next_compile_time_args_offset()>();

    const uint32_t kc_addr = get_arg_val<uint32_t>(0);
    const uint32_t vc_addr = get_arg_val<uint32_t>(1);
    const uint32_t pt_addr = get_arg_val<uint32_t>(2);
    const uint32_t b       = get_arg_val<uint32_t>(3);
    const uint32_t h       = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_pt    = tt::CBIndex::c_2;
    constexpr uint32_t cb_k_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_v_out = tt::CBIndex::c_17;
    constexpr uint32_t bfp8_bytes = 1088;

    const auto kc_acc = TensorAccessor(kc_args, kc_addr, bfp8_bytes);
    const auto vc_acc = TensorAccessor(vc_args, vc_addr, bfp8_bytes);
    const auto pt_acc = TensorAccessor(pt_args, pt_addr, PT_PAGE_BYTES);

    cb_reserve_back(cb_pt, 1);
    const uint32_t pt_l1 = get_write_ptr(cb_pt);
    noc_async_read(pt_acc.get_noc_addr(b), pt_l1, PT_PAGE_BYTES);
    noc_async_read_barrier();

    const uint32_t blk = static_cast<uint32_t>(reinterpret_cast<const volatile tt_l1_ptr int32_t*>(pt_l1)[0]);
    const uint32_t cache_base = ((blk * KV + h) * 2) * 4;

    cb_wait_front(cb_k_out, 4);
    uint32_t kl = get_read_ptr(cb_k_out);
    for (uint32_t k = 0; k < 4; ++k) {
        noc_async_write_page(cache_base + k, kc_acc, kl + k * bfp8_bytes);
    }

    cb_wait_front(cb_v_out, 4);
    uint32_t vl = get_read_ptr(cb_v_out);
    for (uint32_t k = 0; k < 4; ++k) {
        noc_async_write_page(cache_base + k, vc_acc, vl + k * bfp8_bytes);
    }

    noc_async_write_barrier();
    cb_pop_front(cb_k_out, 4);
    cb_pop_front(cb_v_out, 4);
}
