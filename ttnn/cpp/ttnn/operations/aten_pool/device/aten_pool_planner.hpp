// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <compare>
#include <cstdint>
#include <optional>
#include <vector>

#include "aten_pool_device_operation_types.hpp"
#include "kernels/aten_pool_args.hpp"

// The Python planner (aten_pool_program_descriptor.py: variant_of, packed_index_applies, axis_geometries,
// footprints, _plan / _fits, solve_blocks, global_window_plan, recip_bits) in C++. Integers in, integers out:
// it reads no tensor and no device, so its result is memoized on PlanKey.
namespace ttnn::operations::aten_pool {

// torch's pooling_output_shape for one pooled dim (Python _out_size); may be < 1 on a geometry the entry refuses.
int64_t pooled_size(int64_t n, int64_t k, int64_t s, int64_t p, int64_t d, bool ceil_mode);

// The output shape torch gives (Python output_shape): x's leading dims, then one size per pooled dim.
std::vector<uint32_t> pool_output_shape(const std::vector<uint32_t>& x_shape, const AtenPoolParams& attrs);

// float32 bits of 1/d, correctly rounded (Python recip_bits), for a non-zero d.
uint32_t recip_bits(int64_t d);

// Everything the plan depends on. The grid and DRAM bank count come from the device the program is cached on.
struct PlanKey {
    std::vector<uint32_t> x_shape;  // logical shape of x
    tt::tt_metal::DataType dtype = tt::tt_metal::DataType::BFLOAT16;
    PoolMode mode = PoolMode::MAX;
    std::vector<uint32_t> kernel, stride, padding, dilation, output_size;
    bool ceil_mode = false;
    bool count_include_pad = true;
    std::optional<int64_t> divisor_override;
    bool return_indices = false;
    bool out_in_dram = true;  // output buffer type is DRAM (ROTATE_OUT_TILES)
    uint32_t grid_x = 0;      // device->compute_with_storage_grid_size()
    uint32_t grid_y = 0;
    uint32_t dram_banks = 0;  // dram_grid_size().x * .y
    auto operator<=>(const PlanKey&) const = default;
};

// One CB the program allocates: id(s), pages, page bytes, format. An aliased CB (alias group A) has two ids
// sharing total_bytes (COLS_RM, WPOOL_RM), each with its own page size and format.
struct CbFormat {
    uint32_t id = 0;
    tt::tt_metal::DataType format = tt::tt_metal::DataType::BFLOAT16;  // INT32 for every 32-bit CB
    uint32_t page_bytes = 0;
};
struct CbPlan {
    uint32_t total_bytes = 0;
    std::vector<CbFormat> formats;  // one entry, or two for alias group A
};

struct AtenPoolPlan {
    std::vector<uint32_t> out_shape;  // torch's output shape
    uint32_t num_units = 0;           // separable blocks, or planes (global_window)
    bool global_window = false;
    bool dest_32bit = false;  // ComputeConfigDescriptor.fp32_dest_acc_en
    // CB ids whose unpack_to_dest_mode is UnpackToDestFp32 (the Int32-labelled sources; empty unless dest_32bit).
    std::vector<uint32_t> unpack_to_dest_fp32_cbs;
    // Every CB, in the Python's order (all on the program's core set).
    std::vector<CbPlan> cbs;
    // Every shared compile-time arg (shared_ct::*), complete. IN_PAGE_BYTES / OUT_PAGE_BYTES / IDX_PAGE_BYTES come
    // from the dtypes' tile sizes; the factory TT_FATALs them equal to the buffers' page sizes (the Python asserts).
    std::array<uint32_t, ::aten_pool::shared_ct::COUNT> shared_ct_args{};
};

// The plan for key, solved once per distinct key (memoized; the reference stays valid for the process).
// Throws FootprintDoesNotFit where the Python raised NotImplementedError.
const AtenPoolPlan& solve_plan(const PlanKey& key);

}  // namespace ttnn::operations::aten_pool
