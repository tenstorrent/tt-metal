// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_batch_norm_device_operation.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::operations::aten_batch_norm {

using namespace tt::tt_metal;

namespace {

constexpr std::array<std::string_view, 4> kParamNames = {"weight", "bias", "running_mean", "running_var"};

bool is_float_dtype(DataType d) { return d == DataType::FLOAT32 || d == DataType::BFLOAT16; }

[[noreturn]] void value_error(const std::string& msg) { throw std::invalid_argument("aten_batch_norm: " + msg); }

std::array<const std::optional<Tensor>*, 4> params_of(const AtenBatchNormInputs& t) {
    return {&t.weight, &t.bias, &t.running_mean, &t.running_var};
}

// Two buffers on the same device whose per-bank ranges overlap (a view of a buffer included).
bool shares_memory(const Tensor& a, const Tensor& b) {
    const Buffer* ba = a.buffer();
    const Buffer* bb = b.buffer();
    if (ba == nullptr || bb == nullptr || a.device() != b.device() || ba->buffer_type() != bb->buffer_type()) {
        return false;
    }
    const uint64_t a_lo = ba->address();  // smuggled-rta-ok: alias check in validation, not a runtime arg
    const uint64_t b_lo = bb->address();  // smuggled-rta-ok: alias check in validation, not a runtime arg
    return a_lo < b_lo + bb->aligned_size_per_bank() && b_lo < a_lo + ba->aligned_size_per_bank();
}

void validate_outputs(const AtenBatchNormParams& attrs, const AtenBatchNormInputs& t) {
    TT_FATAL(
        t.output_tensors.size() == output_index::COUNT,
        "aten_batch_norm: output_tensors must hold {} entries, got {}",
        static_cast<uint32_t>(output_index::COUNT),
        t.output_tensors.size());
    bool any = false;
    for (const auto& o : t.output_tensors) {
        any = any || o.has_value();
    }
    if (!any) {
        return;
    }
    const auto specs = AtenBatchNormDeviceOperation::compute_output_specs(attrs, t);
    for (uint32_t i = 0; i < output_index::COUNT; ++i) {
        const auto& given = t.output_tensors[i];
        if (!given.has_value()) {
            continue;
        }
        const TensorSpec& want = specs[i];
        const TensorSpec& have = given->tensor_spec();
        TT_FATAL(given->device() == t.x.device(), "aten_batch_norm: output_tensor {} must be on x's device", i);
        TT_FATAL(
            have.logical_shape() == want.logical_shape(),
            "aten_batch_norm: output_tensor {} shape {} != {}",
            i,
            have.logical_shape(),
            want.logical_shape());
        TT_FATAL(
            have.data_type() == want.data_type(),
            "aten_batch_norm: output_tensor {} dtype {} != {}",
            i,
            have.data_type(),
            want.data_type());
        TT_FATAL(
            have.layout() == want.layout(),
            "aten_batch_norm: output_tensor {} layout {} != {}",
            i,
            have.layout(),
            want.layout());
        TT_FATAL(
            have.memory_config() == want.memory_config(),
            "aten_batch_norm: output_tensor {} memory_config {} != {}",
            i,
            have.memory_config(),
            want.memory_config());
        TT_FATAL(have == want, "aten_batch_norm: output_tensor {} spec {} != {}", i, have, want);
        // In place is refused: every core reads parameter rows and x tiles other cores write, and the writer
        // updates running_mean / running_var in place.
        TT_FATAL(!shares_memory(*given, t.x), "aten_batch_norm: output_tensor {} shares memory with x", i);
        for (size_t p = 0; p < kParamNames.size(); ++p) {
            const auto& param = *params_of(t)[p];
            TT_FATAL(
                !param.has_value() || !shares_memory(*given, *param),
                "aten_batch_norm: output_tensor {} shares memory with {}",
                i,
                kParamNames[p]);
        }
        for (uint32_t j = 0; j < i; ++j) {
            TT_FATAL(
                !t.output_tensors[j].has_value() || !shares_memory(*given, *t.output_tensors[j]),
                "aten_batch_norm: output_tensor {} shares memory with output_tensor {}",
                i,
                j);
        }
    }
}

// _check_contract's checks of x and of a given memory_config (nullptr: None). Returns x's channel count.
uint32_t check_x(const Tensor& x, const MemoryConfig* given_memory_config) {
    if (!ttnn::is_device_tensor(x)) {
        value_error("x must be a ttnn.Tensor on device");
    }
    if (!is_float_dtype(x.dtype())) {
        value_error(fmt::format("x dtype must be float32 or bfloat16, got {}", x.dtype()));
    }
    const auto& shape = x.logical_shape();
    if (shape.rank() < 2) {
        value_error(fmt::format("x must have rank >= 2, got shape {}", shape));
    }
    for (size_t d = 0; d < shape.rank(); ++d) {
        if (shape[d] == 0) {
            value_error(fmt::format("x has a zero-size dim, shape {}", shape));
        }
    }
    if (x.memory_config().is_sharded()) {
        value_error("a sharded x is not accepted (interleaved only)");
    }
    if (given_memory_config != nullptr && given_memory_config->is_sharded()) {
        value_error("a sharded memory_config is not accepted (interleaved only)");
    }
    return shape[1];
}

// _check_contract's checks of one given parameter (kParamNames[index]).
void check_param(size_t index, const Tensor& param, uint32_t channels) {
    const std::string_view name = kParamNames[index];
    if (!ttnn::is_device_tensor(param)) {
        value_error(fmt::format("{} must be a ttnn.Tensor on device", name));
    }
    if (param.layout() != Layout::TILE) {
        value_error(fmt::format("{} must be TILE, got {}", name, param.layout()));
    }
    const auto& ps = param.logical_shape();
    if (ps.rank() != 1 || ps[0] != channels) {
        value_error(fmt::format("{} must have shape ({},), got {}", name, channels, ps));
    }
    if (!is_float_dtype(param.dtype())) {
        value_error(fmt::format("{} dtype must be float32 or bfloat16, got {}", name, param.dtype()));
    }
}

}  // namespace

void check_support(const AtenBatchNormParams& attrs, const AtenBatchNormInputs& t, bool memory_config_given) {
    const Tensor& x = t.x;
    const uint32_t channels = check_x(x, memory_config_given ? &attrs.output_memory_config : nullptr);
    const auto& shape = x.logical_shape();

    std::set<DataType> dtypes;
    const auto params = params_of(t);
    for (size_t p = 0; p < params.size(); ++p) {
        const auto& param = *params[p];
        if (!param.has_value()) {
            continue;
        }
        check_param(p, *param, channels);
        dtypes.insert(param->dtype());
    }
    if (dtypes.size() > 1) {
        value_error("the parameters must share one dtype");
    }
    if (!dtypes.empty() && x.dtype() == DataType::FLOAT32 && dtypes.contains(DataType::BFLOAT16)) {
        value_error("bfloat16 parameters with a float32 x (torch refuses it)");
    }
    if (t.running_mean.has_value() != t.running_var.has_value()) {
        value_error("running_mean and running_var must either both be None or neither be None");
    }
    if (!attrs.training && !t.running_mean.has_value()) {
        value_error("running_mean must be defined in evaluation mode");
    }
    if (attrs.training && shape.volume() / channels < 2) {
        value_error(fmt::format("expected more than 1 value per channel when training, got shape {}", shape));
    }
    // SUPPORTED: every axis but layout is pre-empted by the checks above.
    if (x.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(
            fmt::format("aten_batch_norm: layout={} not in SUPPORTED [Layout.TILE]", x.layout()));
    }
}

[[noreturn]] void refuse_param_type(
    const Tensor& x,
    const std::optional<MemoryConfig>& memory_config,
    const std::array<std::optional<Tensor>, 4>& params,
    size_t param_index,
    const std::string& type_name) {
    const uint32_t channels = check_x(x, memory_config.has_value() ? &*memory_config : nullptr);
    for (size_t p = 0; p < param_index; ++p) {
        if (params[p].has_value()) {
            check_param(p, *params[p], channels);
        }
    }
    value_error(fmt::format("{} must be a ttnn.Tensor on device, got {}", kParamNames[param_index], type_name));
}

AtenBatchNormDeviceOperation::program_factory_t AtenBatchNormDeviceOperation::select_program_factory(
    const operation_attributes_t& attrs, const tensor_args_t& /*tensor_args*/) {
    if (attrs.training) {
        return AtenBatchNormTrainProgramFactory{};
    }
    return AtenBatchNormEvalProgramFactory{};
}

void AtenBatchNormDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The entry checked the contract already; a direct prim caller has not (a given memory_config is assumed).
    check_support(attrs, t, /*memory_config_given=*/true);
    validate_outputs(attrs, t);
}

void AtenBatchNormDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    validate_outputs(attrs, t);
}

ttsl::hash::hash_t AtenBatchNormDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // eps and momentum are left out: override_runtime_arguments re-applies eps_bits / momentum_bits on every hit.
    // The preallocated outputs must match the computed specs exactly, so they add nothing to the key.
    auto hash = tt::tt_metal::operation::hash_operation<AtenBatchNormDeviceOperation>(
        attrs.training,
        attrs.output_memory_config,
        t.x.tensor_spec(),
        t.weight.has_value(),
        t.bias.has_value(),
        t.running_mean.has_value(),
        t.running_var.has_value());
    const std::array<const std::optional<Tensor>*, 4> params{&t.weight, &t.bias, &t.running_mean, &t.running_var};
    for (const std::optional<Tensor>* p : params) {
        if (p->has_value()) {
            hash = ttsl::hash::hash_objects(hash, (*p)->tensor_spec());
        }
    }
    return hash;
}

AtenBatchNormDeviceOperation::spec_return_value_t AtenBatchNormDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const MemoryConfig& mc = attrs.output_memory_config;
    const uint32_t channels = t.x.logical_shape()[1];
    const TensorSpec out(t.x.logical_shape(), TensorLayout(t.x.dtype(), PageConfig(Layout::TILE), mc));
    const TensorSpec save(ttnn::Shape({channels}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), mc));
    return {out, save, save};
}

AtenBatchNormDeviceOperation::tensor_return_value_t AtenBatchNormDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto specs = compute_output_specs(attrs, t);
    tensor_return_value_t outputs;
    outputs.reserve(output_index::COUNT);
    for (uint32_t i = 0; i < output_index::COUNT; ++i) {
        const bool given = i < t.output_tensors.size() && t.output_tensors[i].has_value();
        outputs.push_back(given ? *t.output_tensors[i] : create_device_tensor(specs[i], t.x.device()));
    }
    return outputs;
}

}  // namespace ttnn::operations::aten_batch_norm

namespace ttnn::prim {

std::vector<Tensor> aten_batch_norm(
    const ttnn::operations::aten_batch_norm::AtenBatchNormParams& params,
    const ttnn::operations::aten_batch_norm::AtenBatchNormInputs& inputs) {
    using OperationType = ttnn::operations::aten_batch_norm::AtenBatchNormDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(params, inputs);
}

}  // namespace ttnn::prim
