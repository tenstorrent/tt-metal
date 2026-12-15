// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Cross-KV Split + K-RMSNorm + BFP8 Paged Cache Fill Writer:
// Reads bidx [B] int32 once from DRAM page 0, then writes K and V directly into paged BFP8 pools
// k_pool / v_pool [N_pool * nblks, H, blk_sz, hd] using async_writes_flushed().

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc;

    const uint32_t k_pool_addr = get_arg_val<uint32_t>(0);
    const uint32_t v_pool_addr = get_arg_val<uint32_t>(1);
    const uint32_t bidx_addr = get_arg_val<uint32_t>(2);
    const uint32_t start_unit = get_arg_val<uint32_t>(3);
    const uint32_t num_units = get_arg_val<uint32_t>(4);

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t Ht = get_compile_time_arg_val(2);
    constexpr uint32_t hd_t = get_compile_time_arg_val(3);
    constexpr uint32_t blk_tiles = get_compile_time_arg_val(4);  // blk_sz / 32 = 2
    constexpr uint32_t nblks = get_compile_time_arg_val(5);      // Ht / blk_tiles = 7
    constexpr uint32_t BYPASS_V = get_compile_time_arg_val(6);
    constexpr uint32_t bidx_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t units_per_b = H * Ht;

    constexpr auto k_args = TensorAccessorArgs<8>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto bidx_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_id_bidx = tt::CBIndex::c_4;
    constexpr uint32_t cb_id_k_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_id_v_out = (BYPASS_V == 1) ? tt::CBIndex::c_1 : tt::CBIndex::c_17;

    const uint32_t tile_bytes = get_tile_size(cb_id_k_out);

    const auto s_k = TensorAccessor(k_args, k_pool_addr);
    const auto s_v = TensorAccessor(v_args, v_pool_addr);
    const auto s_bidx = TensorAccessor(bidx_args, bidx_addr);

    CircularBuffer cb_bidx(cb_id_bidx);
    CircularBuffer cb_k_out(cb_id_k_out);
    CircularBuffer cb_v_out(cb_id_v_out);

    // Read bidx [B] int32 once from DRAM page 0 into scratch L1
    cb_bidx.reserve_back(1);
    uint32_t bidx_l1 = cb_bidx.get_write_ptr();
    noc.async_read(s_bidx, CoreLocalMem<uint32_t>(bidx_l1), bidx_bytes, {.page_id = 0}, {});
    noc.async_read_barrier();
    volatile tt_l1_ptr uint32_t* bidx_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bidx_l1);
    uint32_t bidx_arr[64];
    for (uint32_t b = 0; b < B; ++b) {
        bidx_arr[b] = bidx_ptr[b];
    }
    cb_bidx.push_back(1);
    cb_bidx.wait_front(1);
    cb_bidx.pop_front(1);

    bool prev_out_unpopped = false;
    for (uint32_t u = 0; u < num_units; ++u) {
        const uint32_t uid = start_unit + u;
        const uint32_t b = uid / units_per_b;
        const uint32_t rem = uid - b * units_per_b;
        const uint32_t h = rem / Ht;
        const uint32_t ti = rem - h * Ht;

        const uint32_t ps = bidx_arr[b];
        const uint32_t blk = ti / blk_tiles;
        const uint32_t in_blk = ti - blk * blk_tiles;
        const uint32_t block_id = ps * nblks + blk;
        const uint32_t out_base = (((block_id * H) + h) * blk_tiles + in_blk) * hd_t;

        // Wait for V[u] BEFORE flushing V[u-1]+K[u-1] -> 100% write-compute overlap & 1 flush per unit!
        cb_v_out.wait_front((prev_out_unpopped ? 2u : 1u) * hd_t);
        if (prev_out_unpopped) {
            noc.async_writes_flushed();
            cb_v_out.pop_front(hd_t);
            cb_k_out.pop_front(hd_t);
            prev_out_unpopped = false;
        }
        uint32_t v_l1 = cb_v_out.get_read_ptr();
        for (uint32_t c = 0; c < hd_t; ++c) {
            noc.async_write(CoreLocalMem<uint32_t>(v_l1 + c * tile_bytes), s_v, tile_bytes, {}, {.page_id = out_base + c});
        }

        // K
        cb_k_out.wait_front(hd_t);
        uint32_t k_l1 = cb_k_out.get_read_ptr();
        for (uint32_t c = 0; c < hd_t; ++c) {
            noc.async_write(CoreLocalMem<uint32_t>(k_l1 + c * tile_bytes), s_k, tile_bytes, {}, {.page_id = out_base + c});
        }
        prev_out_unpopped = true;
    }
    if (prev_out_unpopped) {
        noc.async_writes_flushed();
        cb_v_out.pop_front(hd_t);
        cb_k_out.pop_front(hd_t);
    }
    noc.async_write_barrier();
}
