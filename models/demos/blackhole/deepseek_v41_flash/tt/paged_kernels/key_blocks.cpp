// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// pone APC (tt/p_apc.py, DSV41_PONE_APC=1): SAVE / LOAD 512-token key blocks between rel7's DECODE key slab (k_cache of
// an index-key owner: the slab P's chunks write through tt/p_store.py) and the APC key store, as raw tile-page copies
// (bfloat8_b tiles both sides: no conversion, bit-exact). Tensor driven (the block table is a device tensor).
//
//   slab  TILE [U, 1, NL, 128]        decode key slab, per device: page of (user u, tile row t, tile column c) =
//                                     u * DP + t * 4 + c; 512-token block i of user u = pages u * DP + i * NP + [0, NP)
//                                     (column-sharded slab: entry e on column e % cols, local row e // cols, so block i
//                                     is local rows [i * NP / 4 * 32, (i + 1) * NP / 4 * 32) on every column)
//   tab   uint32 ROW_MAJOR [U, W]     per device: row u = [i0, n, slot_0, ..., slot_{n-1}, SKIP...]: blocks i0 + j of
//                                     user u <-> store slot slot_j (slot SKIP: that block is left alone; i0 SKIP: user
//                                     u has nothing to do)
//   store TILE [K, 1, NP / 4 * 32, 128]  key store, page of (slot k, p) = k * NP + p
//
// DIR 0 = save (store[slot_j] = slab block i0 + j), 1 = load (slab block i0 + j = store[slot_j]). Core (c, u) of the
// grid takes user u's blocks j = c, c + CPU, ... (runtime args u, c). Blocks i >= MAXB (past the slab) are skipped.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t NP = get_compile_time_arg_val(0);
    constexpr uint32_t DP = get_compile_time_arg_val(1);
    constexpr uint32_t PAGE_B = get_compile_time_arg_val(2);
    constexpr uint32_t cb_id = get_compile_time_arg_val(3);
    constexpr uint32_t K = get_compile_time_arg_val(4);
    constexpr uint32_t W = get_compile_time_arg_val(5);
    constexpr uint32_t DIR = get_compile_time_arg_val(6);
    constexpr uint32_t CPU = get_compile_time_arg_val(7);
    constexpr uint32_t MAXB = get_compile_time_arg_val(8);
    constexpr auto slab_args = TensorAccessorArgs<9>();
    constexpr auto tab_args = TensorAccessorArgs<slab_args.next_compile_time_args_offset()>();
    constexpr auto store_args = TensorAccessorArgs<tab_args.next_compile_time_args_offset()>();

    constexpr uint32_t TAB_B = W * 4;
    constexpr uint32_t B_T = (TAB_B + 63) / 64 * 64;  // (staged pages start 64-byte aligned)
    constexpr uint32_t SKIP = 0xFFFFFFFFu;

    const uint32_t a_slab = get_common_arg_val<uint32_t>(0), a_tab = get_common_arg_val<uint32_t>(1),
                   a_store = get_common_arg_val<uint32_t>(2);
    const uint32_t u = get_arg_val<uint32_t>(0);
    const uint32_t c = get_arg_val<uint32_t>(1);

    Noc noc;
    const auto slab_acc = TensorAccessor(slab_args, a_slab, PAGE_B);
    const auto tab_acc = TensorAccessor(tab_args, a_tab, TAB_B);
    const auto store_acc = TensorAccessor(store_args, a_store, PAGE_B);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* tab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);

    noc.async_read(tab_acc, cb, TAB_B, {.page_id = u, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const uint32_t i0 = tab[0];
    const uint32_t n = tab[1];
    if (i0 == SKIP || n == SKIP) {
        return;
    }
    for (uint32_t j = c; j < n && j + 2 < W; j += CPU) {
        const uint32_t slot = tab[2 + j];
        const uint32_t i = i0 + j;
        if (slot == SKIP || slot >= K || i >= MAXB) {
            continue;
        }
        const uint32_t sp = u * DP + i * NP;  // slab pages of block i of user u
        const uint32_t kp = slot * NP;        // store pages of the slot
        for (uint32_t p = 0; p < NP; ++p) {
            if constexpr (DIR == 0) {
                noc.async_read(
                    slab_acc, cb, PAGE_B, {.page_id = sp + p, .offset_bytes = 0}, {.offset_bytes = B_T + p * PAGE_B});
            } else {
                noc.async_read(
                    store_acc, cb, PAGE_B, {.page_id = kp + p, .offset_bytes = 0}, {.offset_bytes = B_T + p * PAGE_B});
            }
        }
        noc.async_read_barrier();
        for (uint32_t p = 0; p < NP; ++p) {
            if constexpr (DIR == 0) {
                noc.async_write(
                    cb, store_acc, PAGE_B, {.offset_bytes = B_T + p * PAGE_B}, {.page_id = kp + p, .offset_bytes = 0});
            } else {
                noc.async_write(
                    cb, slab_acc, PAGE_B, {.offset_bytes = B_T + p * PAGE_B}, {.page_id = sp + p, .offset_bytes = 0});
            }
        }
        noc.async_write_barrier();
    }
}
