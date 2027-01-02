// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/scratchpad.h"
#include "internal/local_mem/address_access.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#if !defined(ARCH_QUASAR)
// ckernel::load_blocking (the store drain below) is WH/BH only: Quasar's ckernel.h has no load_blocking,
// and from a data-movement build it #errors unless COMPILE_FOR_TRISC is defined. The Quasar branch flushes
// the written range with flush_l2_cache_range instead. Same guard as data_movement/common/kernels/common.hpp.
#include "ckernel.h"
#endif
#include <algorithm>
#include <cstdint>

bool contains_element(uint32_t* arr, uint32_t size, uint32_t val) {
    return std::find(arr, arr + size, val) != arr + size;
}

void kernel_main() {
    // Compile-time args
    // in_page_size: input (DFB) page size in bytes — always the input shard row size
    constexpr uint32_t in_page_size = get_arg(args::in_page_size);
    constexpr uint32_t index_size = get_arg(args::index_size);
    constexpr uint32_t elem_size = get_arg(args::elem_size);
    constexpr bool is_last_dim = get_arg(args::is_last_dim) == 1;

    // Run-time args
    uint32_t start_row = get_arg(args::start_row);
    uint32_t end_row = get_arg(args::end_row);
    uint32_t num_rows_in_dim = get_arg(args::num_rows_in_dim);
    uint32_t dim_size = get_arg(args::dim_size);
    uint32_t fill_value_ = get_arg(args::fill_value);
    uint32_t in_col_shard_id = get_arg(args::in_col_shard_id);  // input col shard (last-dim bounds)
    // Output write params (independent of input layout)
    uint32_t out_col_shard_id = get_arg(args::out_col_shard_id);        // output col shard base index
    uint32_t out_row_page_stride = get_arg(args::out_row_page_stride);  // output page stride per row
    uint32_t out_col_byte_offset = get_arg(args::out_col_byte_offset);  // byte offset within output page
    uint32_t out_num_col_shards = get_arg(args::out_num_col_shards);    // output writes per input row
    uint32_t out_write_size = get_arg(args::out_write_size);            // bytes per output write

    // Derived
    static_assert(elem_size == 2 || elem_size == 4, "Unsupported elem_size");
    using IntType = std::conditional_t<(elem_size == 2), uint16_t, uint32_t>;

    constexpr uint32_t onepage = 1;
    // row_size: number of elements in the input shard page.
    // Used for: pre-fill loop size, and last-dim col_start bounds check.
    constexpr uint32_t row_size = in_page_size / elem_size;

    // col_start: first global column owned by this core's input shard.
    // For INTERLEAVED/HEIGHT input: in_col_shard_id=0 → col_start=0 (bounds check always true).
    const uint32_t col_start = in_col_shard_id * row_size;

    IntType fill_value = static_cast<IntType>(fill_value_);

    Noc noc;
    DataflowBuffer dfb_src(dfb::src);
    DataflowBuffer dfb_index(dfb::index);
    Scratchpad<volatile IntType> fill_page(scratch::fill);

    const auto s = TensorAccessor(tensor::output);

    // Pre-fill a page in L1 with fill_value to avoid re-filling on every row.
    if constexpr (!is_last_dim) {
        for (uint32_t i = 0; i < row_size; ++i) {
            fill_page[i] = fill_value;
        }
        // The fill is baby-RISCV stores and the page is the NoC's source for every filled row below.
        // A store can retire before its write-request lands in L1, and the RISCV core and the NoC are
        // different L1 clients with no program-order guarantee between them
        // (WormholeB0/TensixTile/BabyRISCV/MemoryOrdering.md). Read back the last filled element so
        // the fill is processed before the first NoC write is issued. Same construction as #50374.
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
        // Quasar DM: the fill stores can sit in L1D/L2 while the NoC reads TL1. Flush the fill page (fences on
        // both sides). Matches fill_rm_interleaved.cpp.
        flush_l2_cache_range(
            static_cast<uintptr_t>(local_mem::detail::AddressAccess::address(fill_page.local_mem())),
            static_cast<size_t>(row_size * sizeof(IntType)));
#else
        (void)ckernel::load_blocking(&fill_page[row_size - 1]);
#endif
    }

    // Wait for index tensor to be available
    dfb_index.wait_front(onepage);
    uint32_t index_addr = dfb_index.get_read_ptr();
    uint32_t* index_ptr = reinterpret_cast<uint32_t*>(index_addr);

    // Write output pages.
    // out_num_col_shards > 1 when splitting a full input row into multiple output shards
    // (INTERLEAVED/HEIGHT input → WIDTH/BLOCK output).  In all other cases it equals 1.
    for (uint32_t row_id = start_row; row_id < end_row; ++row_id) {
        bool use_filled_page = false;
        if constexpr (!is_last_dim) {
            uint32_t dim_index = (row_id / num_rows_in_dim) % dim_size;
            use_filled_page = contains_element(index_ptr, index_size, dim_index);
        }

        if (use_filled_page) {
            for (uint32_t kout = 0; kout < out_num_col_shards; ++kout) {
                const uint32_t src_offset = kout * out_write_size;
                const uint32_t write_size = std::min(out_write_size, in_page_size - src_offset);
                noc.async_write(
                    fill_page,
                    s,
                    write_size,
                    {.offset_bytes = src_offset},
                    {.page_id = row_id * out_row_page_stride + out_col_shard_id + kout,
                     .offset_bytes = out_col_byte_offset});
            }
            noc.async_write_barrier();
        } else {
            dfb_src.wait_front(onepage);
            uint32_t input_addr = dfb_src.get_read_ptr();

            // For last dim: fill only the columns this shard owns in the input page.
            // For INTERLEAVED/HEIGHT in → WIDTH/BLOCK out: col_start=0, row_size=full_N,
            // so all matching indices are filled before the page is split into output writes.
            if constexpr (is_last_dim) {
                auto* input_ptr = reinterpret_cast<volatile tt_l1_ptr IntType*>(input_addr);
                volatile tt_l1_ptr IntType* last_written = nullptr;
                for (uint32_t i = 0; i < index_size; ++i) {
                    uint32_t global_col = index_ptr[i];
                    if (global_col >= col_start && global_col < col_start + row_size) {
                        last_written = input_ptr + (global_col - col_start);
                        *last_written = fill_value;
                    }
                }
                // These are baby-RISCV stores into the page the NoC writes out immediately below; the
                // store queue can still hold them when the NoC command is issued (MemoryOrdering.md).
                // Read the last one back so all of them are processed first. Same construction as #50374.
                if (last_written != nullptr) {
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
                    // Quasar DM: the read pointer may be the cached address; flush the input page so the NoC
                    // sees the scattered elements (fences on both sides).
                    flush_l2_cache_range(
                        static_cast<uintptr_t>(input_addr), static_cast<size_t>(row_size * sizeof(IntType)));
#else
                    (void)ckernel::load_blocking(last_written);
#endif
                }
            }

            for (uint32_t kout = 0; kout < out_num_col_shards; ++kout) {
                const uint32_t src_offset = kout * out_write_size;
                const uint32_t write_size = std::min(out_write_size, in_page_size - src_offset);
                noc.async_write(
                    dfb_src,
                    s,
                    write_size,
                    {.offset_bytes = src_offset},
                    {.page_id = row_id * out_row_page_stride + out_col_shard_id + kout,
                     .offset_bytes = out_col_byte_offset});
            }
            noc.async_write_barrier();

            dfb_src.pop_front(onepage);
        }
    }

    // Quasar's kernel-exit drain waits until every pushed entry has been popped.
    dfb_index.pop_front(onepage);
}
