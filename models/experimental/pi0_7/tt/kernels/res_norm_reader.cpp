// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused residual RMSNorm pair: reader (NOC1). a, x and the x' output are width-sharded (one tile column per core, the
// CBs sit on the shards); this core's tile of the norm weight vectors comes from interleaved tensors. J (ones) and, on
// the reducers, Jw (1 / W) only need row 0 (only row 0 of their products is used): zero-filled tiles + 16 stores.
// NORM_ONLY: no a / w1 / first norm; x' is this core's tile column of the interleaved [M, NC * 32] tensor at w1_addr,
// read straight into the x' shard (TensorAccessorArgs of that tensor follow the weights').
// PER_ROW (= tile columns): the weights are [Mt * 32, W] (a value per row, RTC): Mt tiles each, page r * PER_ROW + c.
// Runtime args: w1_addr, w2_addr, b2_addr, c (core index = weight tile; c < Mt: reducer of tile row c)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t HAS2 = get_compile_time_arg_val(1);
    constexpr uint32_t INV_W = get_compile_time_arg_val(2);  // bf16 bits of 1 / W, twice
    constexpr auto ta_w = TensorAccessorArgs<3>();

    const uint32_t w1_addr = get_arg_val<uint32_t>(0);
    const uint32_t w2_addr = get_arg_val<uint32_t>(1);
    const uint32_t b2_addr = get_arg_val<uint32_t>(2);
    const uint32_t c = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_a = 0, cb_x = 1, cb_w1 = 2, cb_w2 = 3, cb_b2 = 4, cb_j = 5, cb_jw = 10;
    const uint32_t tb = get_tile_size(cb_w1);
#ifdef PER_ROW
    constexpr uint32_t WT = Mt;
    auto wpage = [&](uint32_t r) { return r * PER_ROW + c; };
#else
    constexpr uint32_t WT = 1;
    auto wpage = [&](uint32_t) { return c; };
#endif

#ifdef NORM_ONLY
    constexpr uint32_t Mt_ = Mt, cb_xo = 16;
    constexpr auto ta_x = TensorAccessorArgs<ta_w.next_compile_time_args_offset()>();
    constexpr uint32_t NCOL = get_compile_time_arg_val(ta_x.next_compile_time_args_offset());
    {
        const uint32_t tx = get_tile_size(cb_xo);
        const auto acc_x = TensorAccessor(ta_x, w1_addr, tx);
        cb_reserve_back(cb_xo, Mt_);
        for (uint32_t r = 0; r < Mt_; ++r) {
            noc_async_read_page(r * NCOL + c, acc_x, get_write_ptr(cb_xo) + r * tx);
        }
    }
#else
    cb_reserve_back(cb_w1, WT);
    for (uint32_t r = 0; r < WT; ++r) {
        noc_async_read_page(wpage(r), TensorAccessor(ta_w, w1_addr, tb), get_write_ptr(cb_w1) + r * tb);
    }
#endif
    if constexpr (HAS2) {
        cb_reserve_back(cb_w2, WT);
        cb_reserve_back(cb_b2, WT);
        for (uint32_t r = 0; r < WT; ++r) {
            noc_async_read_page(wpage(r), TensorAccessor(ta_w, w2_addr, tb), get_write_ptr(cb_w2) + r * tb);
            noc_async_read_page(wpage(r), TensorAccessor(ta_w, b2_addr, tb), get_write_ptr(cb_b2) + r * tb);
        }
    }
    cb_reserve_back(cb_j, 1);
    if (c < Mt) {
        cb_reserve_back(cb_jw, 1);
    }
    {
        Noc noc;
        noc.async_write_zeros(CircularBuffer(cb_j), tb);
        if (c < Mt) {
            noc.async_write_zeros(CircularBuffer(cb_jw), tb);
        }
        noc.write_zeros_l1_barrier();
    }
    for (uint32_t f = 0; f < 2; ++f) {  // row 0 of faces 0 and 1
        volatile tt_l1_ptr uint32_t* j = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_j) + f * 512);
        for (uint32_t i = 0; i < 8; ++i) {
            j[i] = 0x3f803f80u;
        }
        if (c < Mt) {
            volatile tt_l1_ptr uint32_t* w =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_jw) + f * 512);
            for (uint32_t i = 0; i < 8; ++i) {
                w[i] = INV_W;
            }
        }
    }
    cb_push_back(cb_j, 1);
    if (c < Mt) {
        cb_push_back(cb_jw, 1);
    }
#ifdef NORM_ONLY
    noc_async_read_barrier();
    cb_push_back(cb_xo, Mt_);
#else
    // a, x: already in place
    cb_reserve_back(cb_a, Mt);
    cb_push_back(cb_a, Mt);
    cb_reserve_back(cb_x, Mt);
    cb_push_back(cb_x, Mt);
    noc_async_read_barrier();
    cb_push_back(cb_w1, WT);
#endif
    if constexpr (HAS2) {
        cb_push_back(cb_w2, WT);
        cb_push_back(cb_b2, WT);
    }
}
