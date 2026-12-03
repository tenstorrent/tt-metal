// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Two-node APC import (tt/apc_paged_model.py PagedApc.import_prefix): SAVE history chunk blocks of the single-trace key
// slab into the key STORE (the inverse of key_load.cpp; same table): store[tab[u][i]] = slab history block i of user u,
// for every i whose entry is not 0xFFFFFFFF (a sparse table, unlike key_load). The keys of a prefix restored from a P
// node sit in the history rows of the slab (restore_users); key_save.cpp only reads the SCRATCH rows (the chunk being
// prefilled), so the blocks of a restored prefix could not be published without this kernel. Compile args / tensors as
// key_load.cpp, with slab as the source (read only) and the store as the destination (written IN PLACE).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t NP = get_compile_time_arg_val(0);
    constexpr uint32_t DP = get_compile_time_arg_val(1);
    constexpr uint32_t TILE_B = get_compile_time_arg_val(2);
    constexpr uint32_t cb_id = get_compile_time_arg_val(3);
    constexpr uint32_t K = get_compile_time_arg_val(4);
    constexpr uint32_t NBMAX = get_compile_time_arg_val(5);
    constexpr uint32_t MAXI = get_compile_time_arg_val(6);
    constexpr auto src_args = TensorAccessorArgs<7>();  // the SLAB (source)
    constexpr auto tab_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<tab_args.next_compile_time_args_offset()>();

    constexpr uint32_t TAB_B = NBMAX * 4;
    constexpr uint32_t B_TAB = 0, B_T = TAB_B;
    constexpr uint32_t SKIP = 0xFFFFFFFFu;

    const uint32_t a_src = get_common_arg_val<uint32_t>(0), a_tab = get_common_arg_val<uint32_t>(1),
                   a_dst = get_common_arg_val<uint32_t>(2);
    const uint32_t u = get_arg_val<uint32_t>(0);

    Noc noc;
    const auto src_acc = TensorAccessor(src_args, a_src, TILE_B);
    const auto tab_acc = TensorAccessor(tab_args, a_tab, TAB_B);
    const auto dst_acc = TensorAccessor(dst_args, a_dst, TILE_B);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* tab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + B_TAB);

    noc.async_read(tab_acc, cb, TAB_B, {.page_id = u, .offset_bytes = 0}, {.offset_bytes = B_TAB});
    noc.async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < NBMAX && i < MAXI; ++i) {
        const uint32_t slot = tab[i];
        if (slot == SKIP || slot >= K) {
            continue;  // (sparse: a block that already exists in the store is not saved again)
        }
        for (uint32_t p = 0; p < NP; ++p) {
            noc.async_read(
                src_acc,
                cb,
                TILE_B,
                {.page_id = u * DP + NP * (1 + i) + p, .offset_bytes = 0},
                {.offset_bytes = B_T + p * TILE_B});
        }
        noc.async_read_barrier();
        for (uint32_t p = 0; p < NP; ++p) {
            noc.async_write(
                cb, dst_acc, TILE_B, {.offset_bytes = B_T + p * TILE_B}, {.page_id = slot * NP + p, .offset_bytes = 0});
        }
        noc.async_write_barrier();
    }
}
