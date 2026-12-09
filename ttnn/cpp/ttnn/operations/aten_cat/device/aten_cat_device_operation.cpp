// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_cat_device_operation.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "aten_cat_planner.hpp"

namespace ttnn::operations::aten_cat {

using namespace tt::tt_metal;

namespace {

constexpr size_t kAtenCatMaxInputs = 64;

std::string cat_shape_str(const ttnn::Shape& shape) {
    std::vector<uint32_t> dims;
    dims.reserve(shape.rank());
    for (size_t i = 0; i < shape.rank(); ++i) {
        dims.push_back(shape[static_cast<int32_t>(i)]);
    }
    return fmt::format("[{}]", fmt::join(dims, ", "));
}

bool cat_has_elements(const Tensor& t) { return t.logical_shape().volume() > 0; }

}  // namespace

uint32_t check_inputs_fit(const std::vector<Tensor>& tensors) {
    // 2. at least one input with elements
    const auto first_kept = std::find_if(tensors.begin(), tensors.end(), cat_has_elements);
    if (first_kept == tensors.end()) {
        throw std::invalid_argument("aten_cat: no input has elements");
    }
    // 3. one dtype over every input, empty ones included
    std::set<DataType> dtypes;
    for (const Tensor& t : tensors) {
        dtypes.insert(t.dtype());
    }
    if (dtypes.size() != 1) {
        throw std::invalid_argument(fmt::format("aten_cat: inputs have different dtypes {}", fmt::join(dtypes, ", ")));
    }
    return static_cast<uint32_t>(first_kept->logical_shape().rank());
}

uint32_t check_support(
    const std::vector<Tensor>& tensors, int64_t dim, const std::optional<MemoryConfig>& memory_config) {
    // 2. and 3.
    const auto rank = static_cast<int64_t>(check_inputs_fit(tensors));
    std::vector<const Tensor*> kept;
    kept.reserve(tensors.size());
    for (const Tensor& t : tensors) {
        if (cat_has_elements(t)) {
            kept.push_back(&t);
        }
    }
    // 4. dim within [-rank, rank)
    if (dim < -rank || dim >= rank) {
        throw std::invalid_argument(
            fmt::format("aten_cat: dim={} outside [{}, {}) for rank {}", dim, -rank, rank, rank));
    }
    const auto d = static_cast<uint32_t>(((dim % rank) + rank) % rank);
    // 5. one rank, equal sizes outside dim (a 1-D (0,) input is exempt)
    const ttnn::Shape& ref = kept[0]->logical_shape();
    for (size_t k = 0; k < tensors.size(); ++k) {
        const ttnn::Shape& shape = tensors[k].logical_shape();
        if (shape.rank() == 1 && shape[0] == 0) {
            continue;
        }
        if (static_cast<int64_t>(shape.rank()) != rank) {
            throw std::invalid_argument(
                fmt::format("aten_cat: tensors[{}] has rank {}, expected {}", k, shape.rank(), rank));
        }
        for (int32_t i = 0; i < static_cast<int32_t>(rank); ++i) {
            if (static_cast<uint32_t>(i) != d && shape[i] != ref[i]) {
                throw std::invalid_argument(fmt::format(
                    "aten_cat: tensors[{}] shape {} differs from {} outside dim {}",
                    k,
                    cat_shape_str(shape),
                    cat_shape_str(ref),
                    d));
            }
        }
    }
    // 6. interleaved inputs and output
    for (size_t k = 0; k < kept.size(); ++k) {
        if (kept[k]->memory_config().is_sharded()) {
            throw std::invalid_argument(
                fmt::format("aten_cat: tensors[{}] is sharded; only interleaved inputs are accepted", k));
        }
    }
    if (memory_config.has_value() && memory_config->is_sharded()) {
        throw std::invalid_argument("aten_cat: a sharded output memory_config is not accepted (interleaved only)");
    }

    // SUPPORTED: dtype, layout (the first non-TILE layout over every input), n_inputs; cat_dim, dim_alignment and
    // alignment take every value.
    const DataType dtype = kept[0]->dtype();
    if (dtype != DataType::BFLOAT16 && dtype != DataType::FLOAT32 && dtype != DataType::INT32) {
        throw UnsupportedAxisValue(
            fmt::format("aten_cat: dtype={} not in SUPPORTED [BFLOAT16, FLOAT32, INT32]", dtype));
    }
    for (const Tensor& t : tensors) {
        if (t.layout() != Layout::TILE) {
            throw UnsupportedAxisValue(fmt::format("aten_cat: layout={} not in SUPPORTED [TILE]", t.layout()));
        }
    }
    if (kept.size() > kAtenCatMaxInputs) {
        throw UnsupportedAxisValue("aten_cat: n_inputs='over_64' not in SUPPORTED ['two', 'many', 'one']");
    }
    // Mechanism cap: the reader shares one TensorAccessorArgs spec across inputs, so they share a buffer type.
    std::set<BufferType> buffer_types;
    for (const Tensor* t : kept) {
        buffer_types.insert(t->memory_config().buffer_type());
    }
    if (buffer_types.size() != 1) {
        throw UnsupportedAxisValue(
            fmt::format("aten_cat: inputs in different buffer types {}", fmt::join(buffer_types, ", ")));
    }
    return d;
}

AtenCatDeviceOperation::program_factory_t AtenCatDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenCatProgramFactory{};
}

void AtenCatDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    TT_FATAL(!tensor_args.inputs.empty(), "aten_cat: no input has elements");
    if (!tensor_args.output.has_value()) {
        return;
    }
    const Tensor& output = *tensor_args.output;
    const TensorSpec expected = compute_output_specs(attrs, tensor_args);
    const TensorSpec& given = output.tensor_spec();
    TT_FATAL(
        given.logical_shape() == expected.logical_shape(),
        "aten_cat: output_tensor shape {} differs from {}",
        given.logical_shape(),
        expected.logical_shape());
    TT_FATAL(
        given.data_type() == expected.data_type(),
        "aten_cat: output_tensor dtype {} differs from {}",
        given.data_type(),
        expected.data_type());
    TT_FATAL(
        given.layout() == expected.layout(),
        "aten_cat: output_tensor layout {} differs from {}",
        given.layout(),
        expected.layout());
    TT_FATAL(
        given.memory_config() == expected.memory_config(),
        "aten_cat: output_tensor memory_config {} differs from {}",
        given.memory_config(),
        expected.memory_config());
    TT_FATAL(given == expected, "aten_cat: output_tensor spec {} differs from {}", given, expected);
    TT_FATAL(
        output.device() == tensor_args.inputs[0].device(), "aten_cat: output_tensor must be on the inputs' device");
    // In place is refused: a core reads input tiles that other cores' output writes may already have overwritten.
    const Buffer* out_buffer = output.buffer();
    const uint64_t out_lo = out_buffer->address();  // smuggled-rta-ok: in-place overlap check, never a kernel arg
    const uint64_t out_hi = out_lo + out_buffer->aligned_size_per_bank();
    for (const Tensor& input : tensor_args.inputs) {
        const Buffer* in_buffer = input.buffer();
        if (in_buffer->buffer_type() != out_buffer->buffer_type()) {
            continue;
        }
        const uint64_t in_lo = in_buffer->address();  // smuggled-rta-ok: in-place overlap check, never a kernel arg
        const uint64_t in_hi = in_lo + in_buffer->aligned_size_per_bank();
        TT_FATAL(
            in_hi <= out_lo || out_hi <= in_lo,
            "aten_cat: output_tensor may not share memory with an input (in place)");
    }
}

ttsl::hash::hash_t AtenCatDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    // The source's key is the program descriptor's structure: the compile-time args (the dtype's page and element
    // size, the regime and the plan's flags, the inputs' and the output's buffer types), the CBs and the core set (the
    // split's core count, or each bank class's used cores). Left out: dim, the sizes along and across it, the split's
    // page counts and every address, all common runtime args the factory's override_runtime_arguments rewrites, so a
    // decode step one row longer, or the same whole-tile output built along another dim, hits.
    const Tensor& first = tensor_args.inputs.front();
    // The plan is memoized: the hit or the miss of this call reads the same solve, and a call that repeats the last
    // one's shapes solves nothing.
    const AtenCatPlan& plan = solve_aten_cat(tensor_args.inputs, attrs.dim, attrs.output_memory_config.buffer_type());
    auto hash = tt::tt_metal::operation::hash_operation<AtenCatDeviceOperation>(
        attrs.output_memory_config,
        first.dtype(),
        first.memory_config(),
        tensor_args.inputs.size(),
        plan.regime,
        plan.mask_padding,
        plan.writer_zeros,
        plan.writer_shares,
        plan.bank_split,
        plan.bank_split ? 0u : plan.num_cores);
    if (plan.bank_split) {
        for (uint32_t h = 0; h < plan.num_classes; ++h) {
            const BankClass& c = plan.classes[h];
            hash = ttsl::hash::hash_objects(hash, c.x0, c.cols, c.used);
        }
    }
    return hash;
}

AtenCatDeviceOperation::spec_return_value_t AtenCatDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    const Tensor& first = tensor_args.inputs[0];
    const ttnn::Shape& ref = first.logical_shape();
    ttsl::SmallVector<uint32_t> dims;
    for (size_t i = 0; i < ref.rank(); ++i) {
        dims.push_back(ref[static_cast<int32_t>(i)]);
    }
    uint32_t along = 0;
    for (const Tensor& t : tensor_args.inputs) {
        along += t.logical_shape()[static_cast<int32_t>(attrs.dim)];
    }
    dims[attrs.dim] = along;
    return TensorSpec(
        ttnn::Shape(dims), TensorLayout(first.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config));
}

AtenCatDeviceOperation::tensor_return_value_t AtenCatDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    if (tensor_args.output.has_value()) {
        return *tensor_args.output;
    }
    return create_device_tensor(compute_output_specs(attrs, tensor_args), tensor_args.inputs[0].device());
}

}  // namespace ttnn::operations::aten_cat

namespace ttnn::prim {

Tensor aten_cat(
    std::vector<Tensor> kept,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_cat::AtenCatParams& params) {
    using OperationType = ttnn::operations::aten_cat::AtenCatDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.inputs = std::move(kept), .output = output});
}

}  // namespace ttnn::prim
