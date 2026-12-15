// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Reader for ct2_batched_paged_fill_bfp8 (prompt self-KV fill for all B sequences in 1 launch).
// Input pk, pv: [B, KV, 32, 128] L1 TILE BF16. Core u=(b, h) reads 4 K tiles + 4 V tiles.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto pk_args = TensorAccessorArgs<0>();
    constexpr auto pv_args = TensorAccessorArgs<pk_args.next_compile_time_args_offset()>();

    const uint32_t pk_addr = get_arg_val<uint32_t>(0);
    const uint32_t pv_addr = get_arg_val<uint32_t>(1);
    const uint32_t u       = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_k_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_v_in = tt::CBIndex::c_1;
    constexpr uint32_t tile_bytes = 2048;

    const auto pk_acc = TensorAccessor(pk_args, pk_addr, tile_bytes);
    const auto pv_acc = TensorAccessor(pv_args, pv_addr, tile_bytes);

    cb_reserve_back(cb_k_in, 4);
    cb_reserve_back(cb_v_in, 4);
    uint32_t kl = get_write_ptr(cb_k_in);
    uint32_t vl = get_write_ptr(cb_v_in);
    const uint32_t base = u * 4;
    for (uint32_t k = 0; k < 4; ++k) {
        noc_async_read_page(base + k, pk_acc, kl + k * tile_bytes);
        noc_async_read_page(base + k, pv_acc, vl + k * tile_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_k_in, 4);
    cb_push_back(cb_v_in, 4);
}
