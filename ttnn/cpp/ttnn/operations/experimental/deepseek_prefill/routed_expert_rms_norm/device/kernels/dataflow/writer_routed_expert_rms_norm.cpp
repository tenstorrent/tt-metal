// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer for routed_expert_rms_norm. Takes the counts / offsets / expert-index pages the reader
// published and writes each normalized block of this core's tile-rows back over the same tiles
// of y. A tile-row is written only after compute has consumed all of it, so in place is safe.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tile_constants.h"
#include "ttnn/operations/normalization/kernel_util/generic/blocked_range.h"
#include "ttnn/operations/experimental/deepseek_prefill/routed_expert_rms_norm/device/kernels/routed_expert_rms_norm_split.hpp"

namespace generic = norm::kernel_util::generic;

void kernel_main() {
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_counts = get_named_compile_time_arg_val("cb_counts");
    constexpr uint32_t cb_offsets = get_named_compile_time_arg_val("cb_offsets");
    constexpr uint32_t cb_idx = get_named_compile_time_arg_val("cb_idx");
    constexpr uint32_t Wt = get_named_compile_time_arg_val("Wt");
    constexpr uint32_t block_size = get_named_compile_time_arg_val("block_size");
    using Split = RoutedExpertRmsNormSplit;

    constexpr auto y_args = TensorAccessorArgs<0>();
    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);

    Noc noc;
    CircularBuffer out(cb_out);
    CircularBuffer counts(cb_counts);
    CircularBuffer offsets(cb_offsets);
    CircularBuffer idx(cb_idx);
    const uint32_t tile_bytes = out.get_tile_size();
    const auto y_accessor = TensorAccessor(y_args, y_addr, tile_bytes);

    counts.wait_front(1);
    offsets.wait_front(1);
    idx.wait_front(1);
    const volatile tt_l1_ptr uint32_t* counts_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts.get_read_ptr());
    const volatile tt_l1_ptr uint32_t* offsets_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(offsets.get_read_ptr());
    const volatile tt_l1_ptr uint32_t* idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx.get_read_ptr());

    for (uint32_t e = 0; e < Split::num_experts; ++e) {
        const auto rows = Split::core_rows(counts_ptr, offsets_ptr, idx_ptr, e);
        const uint32_t first_tile_row = offsets_ptr[idx_ptr[e]] / tt::constants::TILE_HEIGHT + rows.first;
        for (uint32_t r = 0; r < rows.count; ++r) {
            const uint32_t first_page = (first_tile_row + r) * Wt;
            for (auto block : generic::blocks(Wt, block_size)) {
                out.wait_front(block.full_block_size());
                for (auto i : block.local()) {
                    noc.async_write(
                        out,
                        y_accessor,
                        tile_bytes,
                        {.offset_bytes = i * tile_bytes},
                        {.page_id = first_page + block.to_global(i)});
                }
                noc.async_writes_flushed();
                out.pop_front(block.full_block_size());
            }
        }
    }
    noc.async_write_barrier();
}
