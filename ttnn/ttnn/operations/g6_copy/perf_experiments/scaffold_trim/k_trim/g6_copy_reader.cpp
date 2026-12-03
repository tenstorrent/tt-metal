// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// load_block: source DRAM -> cb_page_staging (scaffold_trim variant).
// Raw dataflow by design: no kernel-lib helper reads multi-burst DRAM bank runs into a CB.
//
// Scaffold trim vs the op's reader (same transfers, same CB protocol):
//   - plan constants are compile-time args (they are already in the descriptor cache key), so the
//     trid pipeline and the bank-major walk compile away when off;
//   - per-core num_blocks and the walk rotation reduced mod the run count come from the host
//     (no divu / remu on the critical path); ONE_BLOCK cores run one straight-line block;
//   - G6T_LIGHT: block 0 skips cb_reserve_back (the CB is empty at kernel start and holds at least one
//     block, so the reserve cannot block);
//   - ONE_PACKET (host: block bytes <= NOC_MAX_BURST_SIZE): runs issue via noc_async_read_one_packet.
//
// Compile-time args: 0 cb, 1 BLOCK_PAGES, 2 READ_TRIDS, 3 CB_DEPTH_BLOCKS, 4 BANK_MAJOR, 5 TENSOR_PAGES,
//                    6 ONE_BLOCK, 7 ONE_PACKET, 8.. TensorAccessorArgs.
// Common RT args: 0 src address. RT args: 0 first page, 1 pages, 2 num_blocks, 3 rot_full, 4 rot_last.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_copy_stage_zones.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "g6_copy_page_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb_page_staging = get_compile_time_arg_val(0);
    constexpr uint32_t block_pages = get_compile_time_arg_val(1);
    constexpr uint32_t read_trids = get_compile_time_arg_val(2);
    constexpr uint32_t cb_depth_blocks = get_compile_time_arg_val(3);
    constexpr bool bank_major = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t tensor_pages = get_compile_time_arg_val(5);
    constexpr bool one_block = get_compile_time_arg_val(6) != 0;
    constexpr bool one_packet = get_compile_time_arg_val(7) != 0;
    constexpr auto src_args = TensorAccessorArgs<8>();

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t core_first_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);
#if defined(G6T_KDIV)
    const uint32_t num_blocks = one_block ? 1 : (core_pages + block_pages - 1) / block_pages;
    const uint32_t rot_full = get_arg_val<uint32_t>(3);
    const uint32_t rot_last = rot_full;
#else
    const uint32_t rot_full = get_arg_val<uint32_t>(3);
    const uint32_t rot_last = get_arg_val<uint32_t>(4);
#endif

    const auto src = TensorAccessor(src_args, src_addr);

    if constexpr (one_block) {
#if !defined(G6T_LIGHT)
        {
            G6C_STAGE_ZONE("G6C-RD-RESERVE");
            cb_reserve_back(cb_page_staging, block_pages);
        }
#endif
        {
            G6C_STAGE_ZONE("G6C-RD-ISSUE");
            g6_copy::walk_block<true, bank_major, one_packet, tensor_pages>(
                src, core_first_page, core_pages, rot_last, get_write_ptr(cb_page_staging));
        }
        {
            G6C_STAGE_ZONE("G6C-RD-BARRIER");
            noc_async_read_barrier();
        }
        {
            G6C_STAGE_ZONE("G6C-RD-PUSH");
            cb_push_back(cb_page_staging, block_pages);
        }
        return;
    }

#if !defined(G6T_KDIV)
    const uint32_t num_blocks = get_arg_val<uint32_t>(2);
#endif

    if constexpr (read_trids <= 1) {
        uint32_t block_first = core_first_page;
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const bool last = block_idx + 1 == num_blocks;
            const uint32_t block_len = last ? core_pages - (block_first - core_first_page) : block_pages;
#if defined(G6T_LIGHT)
            if (block_idx != 0)
#endif
            {
                G6C_STAGE_ZONE("G6C-RD-RESERVE");
                cb_reserve_back(cb_page_staging, block_pages);
            }
            {
                G6C_STAGE_ZONE("G6C-RD-ISSUE");
                g6_copy::walk_block<true, bank_major, one_packet, tensor_pages>(
                    src, block_first, block_len, last ? rot_last : rot_full, get_write_ptr(cb_page_staging));
            }
            {
                G6C_STAGE_ZONE("G6C-RD-BARRIER");
                noc_async_read_barrier();
            }
            {
                G6C_STAGE_ZONE("G6C-RD-PUSH");
                cb_push_back(cb_page_staging, block_pages);
            }
            block_first += block_len;
        }
        return;
    } else {
        // Trid pipeline (same as the op's; only constants are compile-time).
        Noc noc;
        constexpr uint32_t block_bytes = block_pages * src_args.get_aligned_page_size();
        const uint32_t ring_base = get_write_ptr(cb_page_staging);
        constexpr uint32_t ring_bytes = cb_depth_blocks * block_bytes;

        uint32_t block_first = core_first_page;
        for (uint32_t k = 0; k < num_blocks; ++k) {
            const uint32_t trid = (k % read_trids) + 1;
            if (k >= read_trids) {
                G6C_STAGE_ZONE("G6C-RD-RETIRE");
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
                cb_push_back(cb_page_staging, block_pages);
            }
            const uint32_t in_flight = k < read_trids - 1 ? k : read_trids - 1;
            {
                G6C_STAGE_ZONE("G6C-RD-RESERVE");
                cb_reserve_back(cb_page_staging, (in_flight + 1) * block_pages);
            }
            uint32_t slot = get_write_ptr(cb_page_staging) - ring_base + in_flight * block_bytes;
            if (slot >= ring_bytes) {
                slot -= ring_bytes;
            }
            const bool last = k + 1 == num_blocks;
            const uint32_t block_len = last ? core_pages - (block_first - core_first_page) : block_pages;
            {
                G6C_STAGE_ZONE("G6C-RD-ISSUE");
                dataflow_kernel_lib::set_read_trid(noc, trid);
                g6_copy::walk_block<true, bank_major, one_packet, tensor_pages>(
                    src, block_first, block_len, last ? rot_last : rot_full, ring_base + slot);
            }
            block_first += block_len;
        }
        const uint32_t outstanding = num_blocks < read_trids ? num_blocks : read_trids;
        for (uint32_t k = num_blocks - outstanding; k < num_blocks; ++k) {
            G6C_STAGE_ZONE("G6C-RD-RETIRE");
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, (k % read_trids) + 1);
            cb_push_back(cb_page_staging, block_pages);
        }
        dataflow_kernel_lib::set_read_trid(noc, 0);
    }
}
