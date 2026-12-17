// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader for routed_expert_rms_norm. Reads the counts / offsets / expert-index pages once and
// publishes them to the compute and writer kernels, generates the reduce scaler and epsilon
// tiles, then for each local expert streams this core's tile-rows of y into cb_x, one whole
// tile-row at a time. The expert's gamma follows its first tile-row, so it lands while compute
// runs the sum-of-squares pass, and stays resident for the expert's remaining tile-rows.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/assert.h"
#include "api/tile_constants.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "ttnn/operations/normalization/kernel_util/generic/blocked_range.h"
#include "ttnn/operations/normalization/layernorm/device/kernels/dataflow/layernorm_dataflow_utils.h"
#include "ttnn/operations/experimental/deepseek_prefill/routed_expert_rms_norm/device/kernels/routed_expert_rms_norm_split.hpp"

namespace generic = norm::kernel_util::generic;
namespace layernorm_dataflow_utils = norm::layernorm::device::kernels::dataflow;

void kernel_main() {
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_gamma = get_named_compile_time_arg_val("cb_gamma");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t cb_eps = get_named_compile_time_arg_val("cb_eps");
    constexpr uint32_t cb_counts = get_named_compile_time_arg_val("cb_counts");
    constexpr uint32_t cb_offsets = get_named_compile_time_arg_val("cb_offsets");
    constexpr uint32_t cb_idx = get_named_compile_time_arg_val("cb_idx");
    constexpr uint32_t Wt = get_named_compile_time_arg_val("Wt");
    constexpr uint32_t read_batch = get_named_compile_time_arg_val("read_batch");
    constexpr uint32_t y_tile_rows = get_named_compile_time_arg_val("y_tile_rows");
    constexpr uint32_t eps = get_named_compile_time_arg_val("eps");
    using Split = RoutedExpertRmsNormSplit;

    constexpr auto y_args = TensorAccessorArgs<0>();
    constexpr auto gamma_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    constexpr auto offsets_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();

    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t counts_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t offsets_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(3);
    // Then one gamma address per local expert.
    constexpr uint32_t gamma_addrs_arg = 4;

    Noc noc;
    CircularBuffer x(cb_x);
    CircularBuffer gamma(cb_gamma);
    CircularBuffer counts(cb_counts);
    CircularBuffer offsets(cb_offsets);
    CircularBuffer idx(cb_idx);
    const uint32_t x_tile_bytes = x.get_tile_size();
    const uint32_t gamma_tile_bytes = gamma.get_tile_size();
    const auto y_accessor = TensorAccessor(y_args, y_addr, x_tile_bytes);
    const auto counts_accessor = TensorAccessor(counts_args, counts_addr);
    const auto offsets_accessor = TensorAccessor(offsets_args, offsets_addr);
    const auto idx_accessor = TensorAccessor(idx_args, idx_addr);

    counts.reserve_back(1);
    offsets.reserve_back(1);
    idx.reserve_back(1);
    const volatile tt_l1_ptr uint32_t* counts_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts.get_write_ptr());
    const volatile tt_l1_ptr uint32_t* offsets_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(offsets.get_write_ptr());
    const volatile tt_l1_ptr uint32_t* idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx.get_write_ptr());
    noc.async_read(
        counts_accessor, counts, counts_accessor.get_aligned_page_size(), {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(
        offsets_accessor, offsets, offsets_accessor.get_aligned_page_size(), {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(idx_accessor, idx, idx_accessor.get_aligned_page_size(), {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    counts.push_back(1);
    offsets.push_back(1);
    idx.push_back(1);

    dataflow_kernel_lib::
        calculate_and_prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>();
    generate_bcast_col_scalar(CircularBuffer(cb_eps), eps);

    // One tile-row, one NOC barrier per read batch.
    auto read_row = [&](CircularBuffer& cb, const auto& accessor, uint32_t tile_bytes, uint32_t first_page) {
        for (auto batch : generic::blocks(Wt, read_batch)) {
            layernorm_dataflow_utils::read_block_to_dfb(
                noc, cb, accessor, tile_bytes, first_page + batch.start(), batch);
        }
    };

    for (uint32_t e = 0; e < Split::num_experts; ++e) {
        const auto rows = Split::core_rows(counts_ptr, offsets_ptr, idx_ptr, e);
        if (rows.count == 0) {
            continue;
        }
        const uint32_t first_tile_row = offsets_ptr[idx_ptr[e]] / tt::constants::TILE_HEIGHT + rows.first;
        ASSERT(first_tile_row + rows.count <= y_tile_rows);
        const auto gamma_accessor =
            TensorAccessor(gamma_args, get_common_arg_val<uint32_t>(gamma_addrs_arg + e), gamma_tile_bytes);
        for (uint32_t r = 0; r < rows.count; ++r) {
            read_row(x, y_accessor, x_tile_bytes, (first_tile_row + r) * Wt);
            if (r == 0) {
                read_row(gamma, gamma_accessor, gamma_tile_bytes, 0);
            }
        }
    }
}
