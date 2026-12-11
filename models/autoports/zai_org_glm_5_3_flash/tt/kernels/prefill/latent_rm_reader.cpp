// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Stage 16 latents_rm_bounded (tt/prefill_tp.py): a paged bf16 TILE latent store -> a ROW_MAJOR key store, for the
// blocks below a device word (units; x BPU blocks per unit). GLM53_PF_LAT_BOUND (SparseCtx.local_latents_rm): the BQ
// attention's store, the VISIBLE local blocks of the cache through the slot's LOCAL table (word =
// ChunkInputs.pool_units_u); GLM53_PF_LAT_FUSED (SparseCtx.latents_rm): the all-gathered window through lat_g2l (word =
// the window's units). Reader: the word clamps this core's static block range; the count goes to compute through
// CB_META; then every block's TROWS tile rows (TPR tiles each) are read from page table[lb].
// Blocks are STRIDED over the cores (core i: blocks i, i + NC, ...) so the blocks below the word spread over all of
// them. Compile-time: TILE_BYTES, TABLE_BYTES, TABLE_ALIGNED, TPR, TROWS, TPP, BPU. Runtime: source store, table,
// bound, core i, total blocks NB (the table's), core count NC.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t TILE_BYTES = get_compile_time_arg_val(0);
    constexpr uint32_t TABLE_BYTES = get_compile_time_arg_val(1);
    constexpr uint32_t TABLE_ALIGNED = get_compile_time_arg_val(2);
    constexpr uint32_t TPR = get_compile_time_arg_val(3);
    constexpr uint32_t TROWS = get_compile_time_arg_val(4);
    constexpr uint32_t TPP = get_compile_time_arg_val(5);
    constexpr uint32_t BPU = get_compile_time_arg_val(6);
    constexpr uint32_t CB_IN = 0, CB_META = 2, CB_SCR = 3;
    const uint32_t cache_addr = get_arg_val<uint32_t>(0);
    const uint32_t table_addr = get_arg_val<uint32_t>(1);
    const uint32_t bound_addr = get_arg_val<uint32_t>(2);
    const uint32_t ci = get_arg_val<uint32_t>(3);
    const uint32_t nb = get_arg_val<uint32_t>(4);
    const uint32_t nc = get_arg_val<uint32_t>(5);

    const uint32_t scr = get_write_ptr(CB_SCR);
    const auto bound_g = TensorAccessor(tensor_accessor::make_interleaved_dspec</*is_dram=*/true>(), bound_addr, 4);
    noc_async_read(bound_g.get_noc_addr(0), scr, 64);  // its own 64-byte slot (BH DRAM read alignment)
    noc_async_read_barrier();
    uint32_t lim = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr)[0] * BPU;
    lim = lim < nb ? lim : nb;
    const uint32_t n = lim <= ci ? 0u : (lim - ci + nc - 1) / nc;  // this core's blocks ci, ci + nc, .. < lim
    cb_reserve_back(CB_META, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_META))[0] = n;
    cb_push_back(CB_META, 1);
    if (n == 0) {
        return;
    }
    const auto table_g =
        TensorAccessor(tensor_accessor::make_interleaved_dspec</*is_dram=*/true>(), table_addr, TABLE_BYTES);
    noc_async_read(table_g.get_noc_addr(0), scr + 64, TABLE_BYTES);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* table = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr + 64);
    const auto src =
        TensorAccessor(tensor_accessor::make_interleaved_dspec</*is_dram=*/true>(), cache_addr, TILE_BYTES);
    for (uint32_t lb = ci; lb < lim; lb += nc) {
        const int32_t p_ = table[lb];
        const uint32_t p0 = (p_ < 0 ? 0u : static_cast<uint32_t>(p_)) * TPP;
        for (uint32_t tr = 0; tr < TROWS; ++tr) {
            cb_reserve_back(CB_IN, TPR);
            const uint32_t l1 = get_write_ptr(CB_IN);
            for (uint32_t j = 0; j < TPR; ++j) {
                noc_async_read(src.get_noc_addr(p0 + tr * TPR + j), l1 + j * TILE_BYTES, TILE_BYTES);
            }
            noc_async_read_barrier();
            cb_push_back(CB_IN, TPR);
        }
    }
}
