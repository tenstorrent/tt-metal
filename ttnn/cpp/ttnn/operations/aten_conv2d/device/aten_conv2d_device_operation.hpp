// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_conv2d_device_operation_types.hpp"
#include "aten_conv2d_planner.hpp"
#include "aten_conv2d_program_factory.hpp"

namespace ttnn::operations::aten_conv2d {

// torch's conv2d on NCHW TILE tensors, one program in three phases (NCHW -> NHWC scratch, the core, back to NCHW).
//
// Call order (ttnn/api/ttnn/device_operation.hpp): create_output_tensors, the cache key (the default one: every
// attribute plus the specs of x, the prepared weight, the bias, the output and the scratch), then on a hit
// validate_on_program_cache_hit + the factory's override_runtime_arguments, on a miss
// validate_on_program_cache_miss + create_descriptor. The public entry (aten_conv2d.cpp) checks the Python's
// support contract and solves the plan before anything is allocated.
struct AtenConv2dDeviceOperation {
    using operation_attributes_t = AtenConv2dParams;
    using tensor_args_t = AtenConv2dInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenConv2dProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    // The preallocated output and the scratch against the spec the op would allocate, and the memory they share.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes every spec; only where the buffers sit can differ: the overlap checks.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// aten_conv2d's NHWC core on the caller's NHWC TILE tensors (conv2d_nhwc.py's conv2d_nhwc, natively): one program,
// the core alone (no conversion phases, no scratch). Same call order as AtenConv2dDeviceOperation; the cache key is
// every attribute plus the specs of the input, the prepared weight and the prepared bias. The public entry
// (aten_conv2d.cpp, aten_conv2d_nhwc) checks the contract and solves the plan before anything is allocated.
struct AtenConv2dNhwcDeviceOperation {
    using operation_attributes_t = AtenConv2dNhwcParams;
    using tensor_args_t = AtenConv2dNhwcInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenConv2dNhwcProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    // The prepared weight / bias against the plan's layout (a direct prim caller gets the entry's shape checks).
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// aten_conv2d_prepare_weight's program: torch's weight -> the core's banded, tap-strided K layout.
struct AtenConv2dPrepareWeightDeviceOperation {
    using operation_attributes_t = AtenConv2dPrepareWeightParams;
    using tensor_args_t = AtenConv2dPrepareWeightInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenConv2dPrepareWeightProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The solve's inputs of a convolution call: the attributes, x and the bias's presence, plus the device values
// (grid, DRAM banks, the 85 % L1 budget, L1 alignment) and the tile sizes of x's dtype.
planner::ConvPlanInputs conv_plan_inputs(const AtenConv2dParams& attrs, const Tensor& x, bool has_bias);

// The same for an aten_conv2d_nhwc call (the NHWC entry: input (N, H, W, C_in)).
planner::ConvPlanInputs conv_nhwc_plan_inputs(const AtenConv2dNhwcParams& attrs, const Tensor& input, bool has_bias);

// The NHWC entry's geometry of a call (the prepared weight / bias shapes and the output extent derive from it).
planner::ConvGeometry conv_nhwc_geometry(const AtenConv2dNhwcParams& attrs, const Tensor& input);

// The scratch tensor's spec for a plan: [1, 1, scratch_tiles * 32, 32], x's dtype, TILE, DRAM interleaved.
tt::tt_metal::TensorSpec conv_scratch_spec(const planner::ConvPlan& plan, tt::tt_metal::DataType dtype);

}  // namespace ttnn::operations::aten_conv2d

namespace ttnn::prim {

Tensor aten_conv2d(
    const Tensor& x,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& output,
    const std::optional<Tensor>& scratch,
    const ttnn::operations::aten_conv2d::AtenConv2dParams& params);

Tensor aten_conv2d_prepare_weight(
    const Tensor& weight, const ttnn::operations::aten_conv2d::AtenConv2dPrepareWeightParams& params);

Tensor aten_conv2d_nhwc(
    const Tensor& input,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    const ttnn::operations::aten_conv2d::AtenConv2dNhwcParams& params);

}  // namespace ttnn::prim
