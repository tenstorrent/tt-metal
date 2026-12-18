// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// automatmul PIPE device operation (DESIGN.md 2.74): a Metal 2.0 spec factory (a pipe binds a Program only through the
// Metal 2.0 host API). One program per call signature (the plan, the io specs, the workers and the pipes' geometry and
// addresses in the key); a cache hit rebinds the pipes (the adapter, from prefetcher_pipes), the output tensor and the
// activation / output addresses (override_runtime_arguments).

#pragma once

#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "pipe_program.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/prefetcher_pipe.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim::automatmul::pipe {

struct PipeParams {
    PipeShape shape;
    PipePlan plan;
    ttnn::PrefetcherPipeList prefetcher_pipes;     // the adapter rebinds these on every cache hit
    std::vector<tt::tt_metal::CoreCoord> workers;  // logical, worker i = output column block i
    std::vector<tt::tt_metal::CoreCoord> owners;   // mcast_in0 Shards: the activation's shard cores, shard order
    uint32_t page0 = 0;                            // interleaved output: the first page (tile) of this call's rows
    bool fabric = false;                           // the fabric bit (DESIGN.md 2.41 item 4): AMM_RD1 on NoC1 kernels
    std::string kernel_dir;
    uint64_t hash = 0;

    static constexpr auto attribute_names = std::forward_as_tuple("hash");
    auto attribute_values() const { return std::forward_as_tuple(hash); }
};

struct PipeInputs {
    const Tensor& a;
    const Tensor& output;
    std::optional<Tensor> bias;
};

struct PipeProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const PipeParams& attrs, const PipeInputs& t, Tensor& output);
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const PipeParams& attrs,
        const PipeInputs& t,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& coord = std::nullopt);
};

struct PipeDeviceOperation {
    using operation_attributes_t = PipeParams;
    using tensor_args_t = PipeInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<PipeProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return PipeProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& t) {
        return t.output.tensor_spec();
    }
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& t) {
        return t.output;
    }
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& a, const tensor_args_t&) {
        return a.hash;
    }
};

// tt-metal's MatmulMultiCoreReuseMultiCast1DProgramConfig fields the pipe transport fixes (the rest is tuning, ignored):
// the form, the delivery order, the K block of an entry (mcast_in0: in0_block_w; gather_in0: the shard width), the
// columns of an entry (per_core_N), the rows (per_core_M: mcast_in0's whole M), the mcast_in0 workers' grid.
struct PipeCall {
    bool gather = true;
    bool stream_in1 = false;
    uint32_t in0_block_w = 1;
    uint32_t per_core_M = 1;
    uint32_t per_core_N = 1;
    uint32_t grid_x = 1, grid_y = 1;
    bool transpose_a = false;   // GCB4: the activation is [K, M] (mcast_in0, interleaved), read in place
    bool untilize_out = false;  // GCB4: a row-major output, untilized natively (compute.cpp AMM_UNTILIZE)
};

struct PipeInfo {
    PipeShape shape;
    PipePlan plan;
};

// The host entry: validate the call against tt-metal's matmul + prefetcher_pipes contract, plan, allocate the output
// (or take output_tensor), launch. fidelity "LoFi" | "HiFi2" | "HiFi4"; dst_fp32 / act_exact as the caller's
// compute_kernel_config; activation as automatmul_matmul's.
Tensor pipe_matmul(
    const Tensor& a,
    const Tensor& w,
    const ttnn::PrefetcherPipeList& prefetcher_pipes,
    const PipeCall& call,
    const std::optional<std::string>& activation,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<Tensor>& bias,
    const std::string& fidelity,
    bool dst_fp32,
    bool act_exact,
    const std::string& kernel_dir,
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id,
    PipeInfo* info = nullptr);

}  // namespace ttnn::experimental::prim::automatmul::pipe
