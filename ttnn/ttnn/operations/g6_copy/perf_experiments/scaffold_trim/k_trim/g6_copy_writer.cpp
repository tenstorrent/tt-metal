// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// store_block: cb_page_staging -> destination DRAM (scaffold_trim variant).
// Raw dataflow by design: no kernel-lib helper writes multi-burst DRAM bank runs from a CB.
//
// Same args as the scaffold_trim reader. G6T_LIGHT: the last block skips noc_async_writes_flushed
// (the reader never refills a slot after its last push, and the final write barrier covers it).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_copy_stage_zones.hpp"
#include "g6_copy_page_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb_page_staging = get_compile_time_arg_val(0);
    constexpr uint32_t block_pages = get_compile_time_arg_val(1);
    constexpr bool bank_major = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t tensor_pages = get_compile_time_arg_val(5);
    constexpr bool one_block = get_compile_time_arg_val(6) != 0;
    constexpr bool one_packet = get_compile_time_arg_val(7) != 0;
    constexpr auto dst_args = TensorAccessorArgs<8>();

    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t core_first_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);
#if defined(G6T_KDIV)
    const uint32_t rot_full = get_arg_val<uint32_t>(3);
    const uint32_t rot_last = rot_full;
#else
    const uint32_t rot_full = get_arg_val<uint32_t>(3);
    const uint32_t rot_last = get_arg_val<uint32_t>(4);
#endif

    const auto dst = TensorAccessor(dst_args, dst_addr);

    if constexpr (one_block) {
        {
            G6C_STAGE_ZONE("G6C-WR-WAIT");
            cb_wait_front(cb_page_staging, block_pages);
        }
        {
            G6C_STAGE_ZONE("G6C-WR-ISSUE");
            g6_copy::walk_block<false, bank_major, one_packet, tensor_pages>(
                dst, core_first_page, core_pages, rot_last, get_read_ptr(cb_page_staging));
        }
#if !defined(G6T_LIGHT)
        {
            G6C_STAGE_ZONE("G6C-WR-FLUSH");
            noc_async_writes_flushed();
        }
#endif
        {
            G6C_STAGE_ZONE("G6C-WR-POP");
            cb_pop_front(cb_page_staging, block_pages);
        }
        {
            G6C_STAGE_ZONE("G6C-WR-DRAIN");
            noc_async_write_barrier();
        }
        return;
    }

#if defined(G6T_KDIV)
    const uint32_t num_blocks = (core_pages + block_pages - 1) / block_pages;
#else
    const uint32_t num_blocks = get_arg_val<uint32_t>(2);
#endif
    uint32_t block_first = core_first_page;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const bool last = block_idx + 1 == num_blocks;
        const uint32_t block_len = last ? core_pages - (block_first - core_first_page) : block_pages;
        {
            G6C_STAGE_ZONE("G6C-WR-WAIT");
            cb_wait_front(cb_page_staging, block_pages);
        }
        {
            G6C_STAGE_ZONE("G6C-WR-ISSUE");
            g6_copy::walk_block<false, bank_major, one_packet, tensor_pages>(
                dst, block_first, block_len, last ? rot_last : rot_full, get_read_ptr(cb_page_staging));
        }
#if defined(G6T_LIGHT)
        if (!last)
#endif
        {
            G6C_STAGE_ZONE("G6C-WR-FLUSH");
            noc_async_writes_flushed();
        }
        {
            G6C_STAGE_ZONE("G6C-WR-POP");
            cb_pop_front(cb_page_staging, block_pages);
        }
        block_first += block_len;
    }

    {
        G6C_STAGE_ZONE("G6C-WR-DRAIN");
        noc_async_write_barrier();
    }
}
