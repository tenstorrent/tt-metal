// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The codegen route of Quasar's conv2d: which calls the codegen conv2d takes, and the call itself (run: plan, prepared
// weight and bias, output, the op's copy of a host input, one dispatch).

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <variant>

#include "ttnn/operations/conv/conv2d/device/conv2d_device_operation_types.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_plan.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

// The arguments of one conv2d call (padding as top, bottom, left, right).
struct Conv2dCall {
    Tensor input;
    Tensor weight;
    tt::tt_metal::distributed::MeshDevice* device = nullptr;
    std::uint32_t in_channels = 0, out_channels = 0, batch_size = 0, input_height = 0, input_width = 0;
    std::array<std::uint32_t, 2> kernel{}, stride{};
    std::array<std::uint32_t, 4> padding{};
    std::array<std::uint32_t, 2> dilation{};
    std::uint32_t groups = 1;
    std::optional<DataType> dtype;
    std::optional<Tensor> bias;
    std::optional<ttnn::prim::Conv2dConfig> conv_config;
    std::optional<DeviceComputeKernelConfig> compute_config;
    std::optional<MemoryConfig> memory_config;
    std::optional<ttnn::prim::Conv2dSliceConfig> slice_config;
};

// The call of conv2d's arguments (conv2d.hpp).
Conv2dCall make_call(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    tt::tt_metal::distributed::MeshDevice* device,
    std::uint32_t in_channels,
    std::uint32_t out_channels,
    std::uint32_t batch_size,
    std::uint32_t input_height,
    std::uint32_t input_width,
    std::array<std::uint32_t, 2> kernel_size,
    std::array<std::uint32_t, 2> stride,
    const std::variant<std::array<std::uint32_t, 2>, std::array<std::uint32_t, 4>>& padding,
    std::array<std::uint32_t, 2> dilation,
    std::uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias_tensor,
    const std::optional<const ttnn::prim::Conv2dConfig>& conv_config,
    const std::optional<const DeviceComputeKernelConfig>& compute_config,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<const ttnn::prim::Conv2dSliceConfig>& slice_config);

// The device the call runs on: the input's, or `device` for a host input.
tt::tt_metal::distributed::MeshDevice* call_device(const Conv2dCall& call);

// The controls of how tt-metal's conv2d executes that the codegen conv2d does not implement: a slice
// configuration, and the conv_config fields that pin the sharding (override_sharding_config,
// override_output_sharding_config, core_grid, transpose_shards). A call with any of them stays native.
bool supported_execution_controls(const Conv2dCall& call);

// Why the codegen conv2d does not take the call (empty: it does): a property outside its scope or a malformed call,
// and four restrictions of this route: a host weight in bfloat16, or in float32 where the config has it prepared in
// bfloat16 and the prepared weight is the native op's own (dense rows and channels in whole tiles; the route converts
// it as the native op does); a host bias in bfloat16 or float32; an input not sharded in DRAM; and a weight and bias
// on the device only in the layout this route prepares them in (a [1, 1, K, W] tensor of 32x32 tiles in DRAM whose
// rows are the call's window in one of its two forms, and a [1, 1, 1, W] bias of 32x32 tiles). The planner and the
// kernels read 32x32 tiles only, and the program runs on the input's device, so a tiled input of other tiles, or a
// weight or bias on another device, also stays native.
std::string scope_refusal(const Conv2dCall& call);

// The plan plan_of gives the call (or its refusal). The L1 budget of an input the op uploads into L1 is the bank's
// size less the reserve (l1_budgets), not the largest free block at the call: the two agree while L1 holds nothing
// else, and the route does not depend on what is allocated when it is asked.
PlanChoice plan_of_call(const Conv2dCall& call);

// The static scope: the codegen conv2d takes the call and has a plan for it (every design has a program factory here:
// the base plan, PadPlan, PlanesPlan, NeoChannelsPlan and KsplitPlan).
bool supported_by_codegen(const Conv2dCall& call);

// What the program of a PadPlan call decides on the call's device: the head-first wave.
struct PadRegimes {
    bool head_wave = false;
};
PadRegimes pad_regimes_of_call(const Conv2dCall& call, const Plan& plan);

// Calls the codegen path takes correctly but runs slower than the native op. None so far.
bool is_demoted(const Conv2dCall& call);

// The call's weight is one this route prepared (its shape is the route's for the call) in a layout the native op
// does not read: its logical shape is not the native op's [1, 1, C_in * kH * kW, C_out]. The native op checks a
// device weight's shape only loosely, so such a weight must not reach it.
bool weight_in_codegen_layout_only(const Conv2dCall& call);

// The architecture gate: Quasar only, on the device the call runs on. The codegen path is validated on Quasar alone,
// so on every other architecture the call stays on the native op.
bool supported_arch(const Conv2dCall& call);

// The route's gates, in order: architecture, execution controls, static scope (supported_by_codegen) and perf
// (is_demoted). Failing any one sends the call to the native op. There is no live-L1 gate: the plan reads the static
// L1 sizes.
//
// A weight on the device goes to the path whose layout it has, as far as its shape tells (scope_refusal: the native
// op's prepared weight keeps unpadded dimensions as its logical shape; where they are whole tiles the two layouts
// are one).
bool routes_to_codegen(const Conv2dCall& call);

// The kernels' compute configuration: the call's, else the native op's default for the input's and the
// weight's dtypes (HiFi4, the approximation on, a 32-bit accumulator when both are float32).
DeviceComputeKernelConfig resolved_compute_config(const Conv2dCall& call);

using Conv2dCodegenResult =
    std::tuple<ttnn::Tensor, std::uint32_t, std::uint32_t, ttnn::Tensor, std::optional<ttnn::Tensor>>;

// One call on the codegen path: the output, (H_out, W_out) and the prepared weight and bias. The call must be in
// supported_by_codegen.
Conv2dCodegenResult run(const Conv2dCall& call);

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
