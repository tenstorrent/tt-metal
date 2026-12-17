// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// automatmul GCB device operation (DESIGN.md 2.49): one program per call signature (the plan's fields, the io specs and
// the global CB's identity in the key); a cache hit patches the activation address and the output CB's address.

#pragma once

#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <tt-metalium/memory/cross_program/global_circular_buffer.hpp>

#include "gcb_program.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim::automatmul::gcb {

struct GcbParams {
    GcbShape shape;
    GcbPlan plan;
    std::optional<tt::tt_metal::experimental::GlobalCircularBuffer> gcb;
    std::string kernel_dir;
    uint64_t hash = 0;

    static constexpr auto attribute_names = std::forward_as_tuple("hash");
    auto attribute_values() const { return std::forward_as_tuple(hash); }
};

struct GcbInputs {
    const Tensor& a;
    const Tensor& output;
};

struct GcbProgramFactory {
    struct shared_variables_t {
        std::vector<tt::tt_metal::CoreCoord> ring;
        tt::tt_metal::CBHandle out_cb = 0;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;
    static cached_program_t create(const GcbParams& attrs, const GcbInputs& t, Tensor& output);
    static void override_runtime_arguments(
        cached_program_t& cached, const GcbParams& attrs, const GcbInputs& t, Tensor& output);
};

struct GcbDeviceOperation {
    using operation_attributes_t = GcbParams;
    using tensor_args_t = GcbInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<GcbProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return GcbProgramFactory{};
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

// The host entry: validate the call against tt-metal's gather_in0 + global_cb contract, plan, allocate the output (or
// take output_tensor), launch. fidelity "LoFi" | "HiFi2" | "HiFi4"; dst_fp32 / act_exact as the caller's
// compute_kernel_config (fp32_dest_acc_en / math_approx_mode=False); activation as automatmul_matmul's.
struct GcbInfo {
    GcbShape shape;
    GcbPlan plan;
};
Tensor gcb_matmul(
    const Tensor& a,
    const Tensor& w,
    const tt::tt_metal::experimental::GlobalCircularBuffer& global_cb,
    const std::optional<std::string>& activation,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::string& fidelity,
    bool dst_fp32,
    bool act_exact,
    const std::string& kernel_dir,
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id,
    GcbInfo* info = nullptr);

}  // namespace ttnn::experimental::prim::automatmul::gcb
