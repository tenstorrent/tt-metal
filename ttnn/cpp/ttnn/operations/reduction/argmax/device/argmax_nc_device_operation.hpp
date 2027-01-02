// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/types.hpp"

namespace ttnn::prim {

// Parameters for the register-based (compute kernel + Dest accumulation) argmax of bf16 or fp32.
//   TILE input:      reduces a non-HW (outer / "NC") dim and produces a TILE-layout uint32 tensor with
//                    the reduced dim kept at size 1; the caller does any post-processing. `keepdim`
//                    is not read.
//   ROW_MAJOR input: reduces any dim but the last, reading the rows as stored (no tilize), and
//                    produces the ROW_MAJOR uint32 result in its final shape, per `keepdim`.
struct ArgMaxNCParams {
    int32_t dim{};
    bool keepdim = true;
    tt::tt_metal::MemoryConfig output_mem_config;
    ttnn::DeviceComputeKernelConfig compute_kernel_config;
    std::optional<CoreRangeSet> sub_core_grids;
};

struct ArgMaxNCInputs {
    Tensor input;
    std::optional<Tensor> preallocated_output;
};

struct ArgMaxNCProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const ArgMaxNCParams& operation_attributes, const ArgMaxNCInputs& tensor_args, Tensor& tensor_return_value);
};

struct ArgMaxNCDeviceOperation {
    using operation_attributes_t = ArgMaxNCParams;
    using tensor_args_t = ArgMaxNCInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<ArgMaxNCProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// True if the ROW_MAJOR argmax_nc result for `input` has the same pages as `output`: the same volume
// and last dim. The rank may differ.
bool is_page_compatible_row_major_output(const Tensor& input, int32_t dim, bool keepdim, const Tensor& output);

// Facade. For a TILE input, returns a TILE-layout UINT32 tensor with the reduced dim's padded
// extent collapsed to a single tile (i.e. the output has the same padded shape
// as the input but `tile_height`/`tile_width` in the reduced dim position --
// typically one tile). Post-processing (slicing to logical size, layout
// conversion, etc.) is the caller's responsibility.
// For a ROW_MAJOR input, returns the ROW_MAJOR UINT32 result in its final shape (see ArgMaxNCParams),
// or `preallocated_output` filled in place (ROW_MAJOR, UINT32, INTERLEAVED and page-compatible).
Tensor argmax_nc(
    const Tensor& input,
    int32_t dim,
    bool keepdim,
    const std::optional<Tensor>& preallocated_output,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const ttnn::DeviceComputeKernelConfig& compute_kernel_config,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt);

}  // namespace ttnn::prim
