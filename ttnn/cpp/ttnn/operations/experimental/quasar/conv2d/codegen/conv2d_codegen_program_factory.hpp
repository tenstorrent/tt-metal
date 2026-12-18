// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/compute_modes.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_plan.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

// The activation codes the compute kernel knows (its compile-time argument `activation`).
enum class Conv2dCodegenActivation : std::uint32_t { None = 0, Relu = 1 };

struct Conv2dCodegenParams {
    ttnn::operations::experimental::quasar::conv2d_codegen::Plan plan;
    Conv2dCodegenActivation activation = Conv2dCodegenActivation::None;
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi4;
    bool math_approx_mode = true;
    bool fp32_dest_acc_en = false;
};

// The input on the device (the op's own copy of a host input), the prepared weight and bias, and the output, which
// the route allocates before it uploads a host input.
struct Conv2dCodegenInputs {
    Tensor input;
    Tensor weight;
    std::optional<Tensor> bias;
    Tensor output;
    // A LanesPlan's, a SpansPlan's or a ColumnsPlan's store: room in the L1 of every core of its program, which the
    // route allocates for the call.
    std::optional<Tensor> store = std::nullopt;
};

// The Metal 2.0 program of a base-plan call: the kernels in device/kernels_codegen, with the plan's compile-time
// arguments, defines, runtime arguments, dataflow buffers, scratchpad, semaphores and cores
// (conv2d_codegen_program_factory.cpp).
struct Conv2dCodegenProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
};

// The Metal 2.0 program of a PadPlan call (split PADGRID, with STAIR and the head-first wave): its kernels, arguments,
// buffers, semaphores and cores (conv2d_codegen_padgrid.cpp).
struct Conv2dCodegenPadgridProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
};

// The PadPlan program of a call whose input came in tile layout (Geometry::in_untilize): the same kernels with the row
// pass in front, in which every cluster's NEOs untilize their own shard of the input in place and say so with the
// launch's nonce in the cluster's ready block (an entry behind the band in its ring); the band readers ask a shard's
// cluster before they hand over what they read from it. The nonce is a runtime argument that every launch renews, on a
// cache hit too: a cached program's ready blocks still hold the words of its last launch.
struct Conv2dCodegenPadgridRowPassProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const Conv2dCodegenParams& params,
        const Conv2dCodegenInputs& inputs,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// The Metal 2.0 program of a PlanesPlan call (regime PLANES: the input uploaded as tap planes): its
// kernels, arguments, buffers, semaphores and cores (conv2d_codegen_planes.cpp).
struct Conv2dCodegenPlanesProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
};

// The Metal 2.0 program of a NeoChannelsPlan call (regime NEO_CHANNELS: a cluster's NEOs dealt over the output
// channels, the window unpacked in place from the cluster's band): its kernels, arguments, buffers, semaphores and
// cores (conv2d_codegen_neo_channels.cpp).
struct Conv2dCodegenNeoChannelsProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
};

// The Metal 2.0 program of a KsplitPlan call (regime KSPLIT: the input channels cut across K groups, the partial sums
// sent to their owners and added there): its kernels, arguments, buffers, semaphores and cores
// (conv2d_codegen_ksplit.cpp).
struct Conv2dCodegenKsplitProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
};

// The Metal 2.0 program of a LanesPlan call (regime LANES: a tiled input computed where its shards lie
// and, with the spread, a tile-row of a shard on another core; the weights as two lanes the engines follow): its
// kernels, arguments and cores (conv2d_codegen_lanes.cpp). The call's nonce is a runtime argument that every launch
// renews, on a cache hit too.
struct Conv2dCodegenLanesProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const Conv2dCodegenParams& params,
        const Conv2dCodegenInputs& inputs,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// The Metal 2.0 program of a LanesPlan call at stride 2 (the engines copy the kept sticks of a tiled
// input into planes, the cores that compute gather their rows of them, then the lanes' loop): its kernels, arguments
// and cores (conv2d_codegen_lanes_s2.cpp). The nonce is renewed on every launch, as the LanesPlan's.
struct Conv2dCodegenLanesS2ProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const Conv2dCodegenParams& params,
        const Conv2dCodegenInputs& inputs,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// The Metal 2.0 program of a LanesPlan call at stride 2 that is computed where its input lies (Plan::lanes_local:
// the cores of the input's shards lay their bands out from their own shards and compute, the cores of the
// output's shards read their rows home): its kernels, arguments and cores (conv2d_codegen_lanes_s2p.cpp). The nonce
// is renewed on every launch, as the LanesPlan's.
struct Conv2dCodegenLanesLocalProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const Conv2dCodegenParams& params,
        const Conv2dCodegenInputs& inputs,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// The Metal 2.0 program of a SpansPlan call (regime SPANS in place: the window unpacked where the input's
// shards lie, the weights sent once to every core, no dataflow buffer): its kernels, arguments and cores
// (conv2d_codegen_spans.cpp). The call's nonce is a runtime argument that every launch renews, on a cache hit too.
struct Conv2dCodegenSpansProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const Conv2dCodegenParams& params,
        const Conv2dCodegenInputs& inputs,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// The Metal 2.0 program of a ColumnsPlan call (regime COLUMNS: the output's channel tiles dealt to the
// grid's columns, a weight stream each from the column's injector; the window tilized from a padded band): its kernels,
// arguments and cores (conv2d_codegen_columns.cpp). The call's nonce is a runtime argument that every launch renews,
// on a cache hit too.
struct Conv2dCodegenColumnsProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const Conv2dCodegenParams& params,
        const Conv2dCodegenInputs& inputs,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// The Metal 2.0 program of a ColumnsPlan call at stride 2 (a 1x1 window at stride 2 on the column streams; the holders'
// engines copy the even sticks of their shards into their twins, a core gathers a stick a position of its part, and the
// cores of the output's shards read their tile-rows home): its kernels, arguments and cores
// (conv2d_codegen_columns_s2.cpp). The nonce is renewed on every launch, as the ColumnsPlan's.
struct Conv2dCodegenColumnsS2ProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const Conv2dCodegenParams& params,
        const Conv2dCodegenInputs& inputs,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// What the factories of the plans that keep a store share (conv2d_codegen_lanes.cpp, conv2d_codegen_lanes_s2.cpp,
// conv2d_codegen_lanes_s2p.cpp, conv2d_codegen_columns.cpp, conv2d_codegen_columns_s2.cpp, conv2d_codegen_spans.cpp,
// conv2d_codegen_stream.cpp): a value as a kernel's 32-bit argument, a kernel's named compile-time arguments, its
// tensor bindings and the tensors of a launch. Defined here once: the files are sources of one library built in
// unity batches, where a name that two of them defined would be defined twice in a batch that holds both.
namespace conv2d_codegen_kernel_args {

inline std::uint32_t u32_arg(std::int64_t value) {
    TT_FATAL(
        value >= 0 && value <= static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max()),
        "conv2d codegen: {} does not fit a 32-bit argument",
        value);
    return static_cast<std::uint32_t>(value);
}

inline void set_named_args(
    tt::tt_metal::KernelSpec::CompileTimeArgs& args, const std::vector<std::pair<std::string, std::int64_t>>& values) {
    for (const auto& [name, value] : values) {
        args[name] = u32_arg(value);
    }
}

inline void bind_named_tensors(tt::tt_metal::KernelSpec& kernel, const std::vector<std::string>& names) {
    for (const auto& name : names) {
        kernel.tensor_bindings.push_back(
            {.tensor_parameter_name = tt::tt_metal::TensorParamName{name}, .accessor_name = name});
    }
}

// The tensors of a launch, by parameter.
inline void launch_tensor_args(
    tt::tt_metal::ProgramRunArgs& run_args, const Conv2dCodegenInputs& inputs, const Tensor& output) {
    TT_FATAL(
        inputs.bias.has_value() && inputs.store.has_value(),
        "conv2d codegen: a launch of a plan on a store has a bias and the plan's store");
    run_args.tensor_args.insert({tt::tt_metal::TensorParamName{"input"}, inputs.input.mesh_tensor()});
    run_args.tensor_args.insert({tt::tt_metal::TensorParamName{"weight"}, inputs.weight.mesh_tensor()});
    run_args.tensor_args.insert({tt::tt_metal::TensorParamName{"bias"}, inputs.bias->mesh_tensor()});
    run_args.tensor_args.insert({tt::tt_metal::TensorParamName{"output"}, output.mesh_tensor()});
    run_args.tensor_args.insert({tt::tt_metal::TensorParamName{"store"}, inputs.store->mesh_tensor()});
}

// A cache hit's arguments: the tensors of this call, and the launch's nonce for every kernel of `ids`.
inline tt::tt_metal::ProgramRunArgs cache_hit_run_args(
    const std::vector<std::string>& ids, std::uint32_t nonce, const Conv2dCodegenInputs& inputs, const Tensor& output) {
    tt::tt_metal::ProgramRunArgs run_args;
    for (const std::string& id : ids) {
        tt::tt_metal::ProgramRunArgs::KernelRunArgs run{.kernel = tt::tt_metal::KernelSpecName{id}};
        run.common_runtime_arg_values["nonce"] = nonce;
        run_args.kernel_run_args.push_back(std::move(run));
    }
    launch_tensor_args(run_args, inputs, output);
    return run_args;
}

}  // namespace conv2d_codegen_kernel_args

// What the two factories at stride 2 share beside (conv2d_codegen_lanes_s2.cpp, conv2d_codegen_columns_s2.cpp):
// where their kernels' sources lie and the id of their compute kernel.
namespace conv2d_codegen_s2 {

inline constexpr const char* kS2KernelDir =
    "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/";
inline constexpr const char* kS2Compute = "compute";

}  // namespace conv2d_codegen_s2

}  // namespace ttnn::prim
