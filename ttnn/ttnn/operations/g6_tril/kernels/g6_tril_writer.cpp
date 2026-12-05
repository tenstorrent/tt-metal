// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_tril writer (BRISC, NoC1). Regime store_route (op_design.md):
//   make_zero_page   : prepare_zero_tile (kernel_lib) into cb_zero_tile, once -- only when the plan's
//                      zero source is "zero_page"; with "mem_zeros" every zero tile is written as
//                      MEM_ZEROS_SIZE chunks straight from the firmware-zeroed MEM_ZEROS_BASE
//   store_zero_range : the core's whole zero-list range from the zero source, issued
//                      first (stall shadow: no dependency on the reader)
//   store_block      : per block one cb_wait_front(block_tiles), the block's writes, one
//                      writes-flushed, one cb_pop_front(block_tiles)
// mask_split: a partial tile goes out face by face (write_partial_tile_share<1>: kept faces from the
// slot, zero faces from MEM_ZEROS_BASE, the odd-ordinal partial faces masked here). read_trid: waits
// tile by tile, then the block's nominal total. reader_zero_pct: only the head of the zero range.
// Ends with one noc_async_write_barrier (BB-03). Raw dataflow for the page writes: no kernel_lib
// helper wraps an interleaved-page block write (op_design.md "Helpers considered and rejected").

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "g6_tril_common.hpp"

using namespace g6tril;

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(COMMON_ARG_ADDR);
    const int32_t d_eff = get_common_arg_val<int32_t>(COMMON_ARG_D_EFF);
    const uint32_t core = get_arg_val<uint32_t>(ARG_CORE_INDEX);

    constexpr auto out_args = TensorAccessorArgs<num_common_ct_args>();
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

    const Classification cl = classify(d_eff);
    const uint32_t n_nz = total_nz(cl);
    const Range nz = nz_core_range(n_nz, core);
    const Range zr = writer_zero_part(core_range(tensor_h_tiles * tensor_w_tiles - n_nz, core));

    // [make_zero_page +] store_zero_range
    if (zr.count > 0) {
        RangeWalk<true> zw(cl, zr, core);
        if constexpr (zero_from_mem_zeros) {
            // Firmware-zeroed MEM_ZEROS_BASE is the source: no fill + barrier ahead of the first write.
            static_assert(tile_bytes % MEM_ZEROS_SIZE == 0, "a zero page is whole MEM_ZEROS_SIZE chunks");
            for (uint32_t i = 0; i < zr.count; ++i) {
                const uint32_t page = zw.page_id();
                for (uint32_t off = 0; off < tile_bytes; off += MEM_ZEROS_SIZE) {
                    noc_async_write(MEM_ZEROS_BASE, out_acc.get_noc_addr(page, off), MEM_ZEROS_SIZE);
                }
                zw.next();
            }
        } else {
            dataflow_kernel_lib::prepare_zero_tile<cb_zero_tile>();
            cb_wait_front(cb_zero_tile, 1);
            const uint32_t zero_addr = get_read_ptr(cb_zero_tile);
            for (uint32_t i = 0; i < zr.count; ++i) {
                noc_async_write_page(zw.page_id(), out_acc, zero_addr);
                zw.next();
            }
        }
    }

    // store_block
    if (nz.count > 0) {
        RangeWalk<false> walk(cl, nz, core);
        uint32_t remaining = nz.count;
        while (remaining > 0) {
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
            const uint32_t base = get_read_ptr(cb_input_tiles);
            if constexpr (!read_trid) {
                cb_wait_front(cb_input_tiles, block_tiles);
            }
            for (uint32_t s = 0; s < extent; ++s) {
                if constexpr (read_trid) {
                    cb_wait_front(cb_input_tiles, s + 1);  // the reader pushes tile by tile
                }
                const uint32_t slot = base + s * tile_bytes;
                const int32_t k = walk.k();
                if (mask_split && k > cl.k_full_max) {
                    write_partial_tile_share<1>(out_acc, walk.page_id(), slot, cl.d - TILE_DIM_I * k);
                } else {
                    noc_async_write_page(walk.page_id(), out_acc, slot);
                }
                walk.next();
            }
            if constexpr (read_trid) {
                cb_wait_front(cb_input_tiles, block_tiles);  // the nominal tail of a short block
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_input_tiles, block_tiles);
            remaining -= extent;
        }
    }

    noc_async_write_barrier();
}
