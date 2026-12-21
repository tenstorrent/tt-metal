// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ds41_kv_compressor_device_operation.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::ds41_kv_compressor {

using namespace tt::tt_metal;

namespace {

constexpr std::array<uint32_t, 4> kSupportedRows = {256, 512, 640, 1024};

// The value is formatted only when the axis is refused: the public entry runs this on every call.
void refuse_axis(bool supported, std::string_view axis, const auto& value, std::string_view allowed) {
    if (!supported) {
        throw UnsupportedAxisValue(
            fmt::format("ds41_kv_compressor: {}={} not in SUPPORTED [{}]", axis, value, allowed));
    }
}

bool is_dram_interleaved(const MemoryConfig& mc) {
    return mc.memory_layout() == TensorMemoryLayout::INTERLEAVED && mc.buffer_type() == BufferType::DRAM;
}

// INPUT_TAGGERS: p's width (1024 -> 2, 512 -> 1, else 0) and row count (0 for rank < 2).
uint32_t tag_ratio(const Tensor& p) {
    const auto& shape = p.logical_shape();
    if (shape.rank() < 1) {
        return 0;
    }
    const uint32_t width = shape[-1];
    if (width == 2 * ::ds41_kv_compressor::D) {
        return 2;
    }
    return width == ::ds41_kv_compressor::D ? 1 : 0;
}

uint32_t tag_rows(const Tensor& p) {
    const auto& shape = p.logical_shape();
    return shape.rank() >= 2 ? shape[-2] : 0;
}

// The Python's contract checks after SUPPORTED: shapes, dtypes, layouts and placement of every input.
void check_structure(const Tensor& p, const Tensor& norm_weight, const Tensor& cos, const Tensor& sin, uint32_t n) {
    const auto& ps = p.logical_shape();
    if (ps.rank() != 4 || ps[0] != 1 || ps[1] != 1) {
        throw std::invalid_argument(fmt::format("ds41_kv_compressor: p must be [1, 1, rows, width], got {}", ps));
    }
    const auto& ws = norm_weight.logical_shape();
    const bool w_shape_ok =
        ws.rank() == 4 && ws[0] == 1 && ws[1] == 1 && ws[2] == 1 && ws[3] == ::ds41_kv_compressor::D;
    if (!w_shape_ok || norm_weight.dtype() != DataType::BFLOAT16) {
        throw std::invalid_argument(fmt::format(
            "ds41_kv_compressor: norm_weight must be [1, 1, 1, {}] bfloat16, got {} {}",
            ::ds41_kv_compressor::D,
            ws,
            norm_weight.dtype()));
    }
    if (norm_weight.layout() != Layout::ROW_MAJOR) {
        throw std::invalid_argument("ds41_kv_compressor: norm_weight must be ROW_MAJOR");
    }
    const std::array<std::pair<std::string_view, const Tensor*>, 2> tables = {{{"cos", &cos}, {"sin", &sin}}};
    for (const auto& [name, t] : tables) {
        const auto& s = t->logical_shape();
        const bool shape_ok =
            s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] == n && s[3] == ::ds41_kv_compressor::ROPE;
        if (!shape_ok || t->dtype() != DataType::BFLOAT16 || t->layout() != Layout::TILE) {
            throw std::invalid_argument(fmt::format(
                "ds41_kv_compressor: {} must be [1, 1, {}, {}] bfloat16 TILE, got {} {} {}",
                name,
                n,
                ::ds41_kv_compressor::ROPE,
                s,
                t->dtype(),
                t->layout()));
        }
        if (!is_dram_interleaved(t->memory_config())) {
            throw std::invalid_argument(fmt::format("ds41_kv_compressor: {} must be DRAM interleaved", name));
        }
    }
    if (!is_dram_interleaved(norm_weight.memory_config())) {
        throw std::invalid_argument("ds41_kv_compressor: norm_weight must be DRAM interleaved");
    }
}

bool shares_buffer(const Tensor& a, const Tensor& b) {
    return a.device() == b.device() && a.buffer()->buffer_type() == b.buffer()->buffer_type() &&
           a.buffer()->address() == b.buffer()->address();  // smuggled-rta-ok: aliasing check, never a kernel arg
}

// A preallocated output must be exactly the spec the op allocates, and must not share a buffer with an input:
// the reader gathers p rows other cores' outputs would land on, so writing in place is never safe.
void check_given_output(
    const std::optional<Tensor>& out, const TensorSpec& spec, std::string_view which, const Ds41KvCompressorInputs& t) {
    if (!out.has_value()) {
        return;
    }
    const Tensor& o = *out;
    TT_FATAL(
        o.logical_shape() == spec.logical_shape(),
        "ds41_kv_compressor: output_tensor ({}) shape {} does not match {}",
        which,
        o.logical_shape(),
        spec.logical_shape());
    TT_FATAL(
        o.dtype() == spec.data_type(),
        "ds41_kv_compressor: output_tensor ({}) dtype {} does not match {}",
        which,
        o.dtype(),
        spec.data_type());
    TT_FATAL(
        o.layout() == spec.layout(),
        "ds41_kv_compressor: output_tensor ({}) layout {} does not match {}",
        which,
        o.layout(),
        spec.layout());
    TT_FATAL(
        o.memory_config() == spec.memory_config(),
        "ds41_kv_compressor: output_tensor ({}) memory_config {} does not match {}",
        which,
        o.memory_config(),
        spec.memory_config());
    TT_FATAL(
        o.tensor_spec() == spec,
        "ds41_kv_compressor: output_tensor ({}) spec {} does not match {}",
        which,
        o.tensor_spec(),
        spec);
    TT_FATAL(o.device() == t.p.device(), "ds41_kv_compressor: output_tensor ({}) must be on p's device", which);
    for (const Tensor* in : {&t.p, &t.norm_weight, &t.cos, &t.sin}) {
        TT_FATAL(
            !shares_buffer(o, *in),
            "ds41_kv_compressor: output_tensor ({}) shares a buffer with an input; in-place is not supported",
            which);
    }
}

void check_outputs(const Ds41KvCompressorParams& attrs, const Ds41KvCompressorInputs& t) {
    if (!t.latent_output.has_value() && !t.records_output.has_value()) {
        return;
    }
    const auto [latent_spec, records_spec] = Ds41KvCompressorDeviceOperation::compute_output_specs(attrs, t);
    check_given_output(t.latent_output, latent_spec, "latent", t);
    check_given_output(t.records_output, records_spec, "records", t);
    if (t.latent_output.has_value() && t.records_output.has_value()) {
        TT_FATAL(
            !shares_buffer(*t.latent_output, *t.records_output),
            "ds41_kv_compressor: output_tensor latent and records share a buffer");
    }
}

}  // namespace

Ds41KvCompressorParams check_support(
    const Tensor& p,
    const Tensor& norm_weight,
    const Tensor& cos,
    const Tensor& sin,
    int64_t valid,
    double eps,
    const std::string& bf16_rounding,
    const std::optional<ComputeConfigDescriptor>& compute_kernel_config) {
    const ComputeConfigDescriptor cfg = compute_kernel_config.has_value() ? *compute_kernel_config
                                                                          : ComputeConfigDescriptor{
                                                                                .math_fidelity = MathFidelity::HiFi2,
                                                                                .fp32_dest_acc_en = true,
                                                                                .math_approx_mode = false,
                                                                            };
    const MemoryConfig& mc = p.memory_config();
    const uint32_t ratio = tag_ratio(p);
    const uint32_t rows = tag_rows(p);

    // SUPPORTED, in its order (tail admits every value).
    refuse_axis(p.dtype() == DataType::FLOAT32, "dtype", p.dtype(), "FLOAT32");
    refuse_axis(p.layout() == Layout::TILE, "layout", p.layout(), "TILE");
    refuse_axis(
        mc.memory_layout() == TensorMemoryLayout::INTERLEAVED, "memory_layout", mc.memory_layout(), "INTERLEAVED");
    refuse_axis(mc.buffer_type() == BufferType::DRAM, "buffer_type", mc.buffer_type(), "DRAM");
    refuse_axis(cfg.fp32_dest_acc_en, "fp32_dest_acc_en", "False", "True");
    if (bf16_rounding != "rne") {
        throw UnsupportedAxisValue(
            fmt::format("ds41_kv_compressor: bf16_rounding='{}' not in SUPPORTED ['rne']", bf16_rounding));
    }
    refuse_axis(ratio == 2 || ratio == 1, "ratio", ratio, "2, 1");
    refuse_axis(
        std::find(kSupportedRows.begin(), kSupportedRows.end(), rows) != kSupportedRows.end(),
        "rows",
        rows,
        "256, 512, 640, 1024");

    // Contract violations: ValueError.
    if (cfg.math_approx_mode) {
        throw std::invalid_argument(
            "ds41_kv_compressor: math_approx_mode must be False (precise exp / divide / rsqrt)");
    }
    const uint32_t n = rows / ratio;
    check_structure(p, norm_weight, cos, sin, n);
    if (valid < 0 || valid > static_cast<int64_t>(n)) {
        throw std::invalid_argument(
            fmt::format("ds41_kv_compressor: valid must be an int in [0, {}], got {}", n, valid));
    }
    if (!(eps > 0.0)) {
        throw std::invalid_argument(fmt::format("ds41_kv_compressor: eps must be > 0, got {}", eps));
    }
    // The Python packed eps with struct.pack("<f"), which raises OverflowError for a finite value that rounds to
    // an fp32 infinity; refused here before that conversion.
    TT_FATAL(
        !std::isinf(static_cast<float>(eps)) || std::isinf(eps),
        "ds41_kv_compressor: eps {} is too large for float32",
        eps);
    return Ds41KvCompressorParams{
        .ratio = ratio,
        .rows = rows,
        .valid = static_cast<uint32_t>(valid),
        .eps_bits = std::bit_cast<uint32_t>(static_cast<float>(eps)),
        .math_fidelity = cfg.math_fidelity,
    };
}

Ds41KvCompressorDeviceOperation::program_factory_t Ds41KvCompressorDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return Ds41KvCompressorProgramFactory{};
}

void Ds41KvCompressorDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    TT_FATAL(
        (attrs.ratio == 1 || attrs.ratio == 2) && attrs.ratio == tag_ratio(t.p) && attrs.rows == tag_rows(t.p),
        "ds41_kv_compressor: ratio {} / rows {} do not match p {}",
        attrs.ratio,
        attrs.rows,
        t.p.logical_shape());
    TT_FATAL(
        t.p.dtype() == DataType::FLOAT32 && t.p.layout() == Layout::TILE && is_dram_interleaved(t.p.memory_config()),
        "ds41_kv_compressor: p must be float32 TILE DRAM interleaved");
    check_structure(t.p, t.norm_weight, t.cos, t.sin, attrs.rows / attrs.ratio);
    TT_FATAL(
        attrs.valid <= attrs.rows / attrs.ratio,
        "ds41_kv_compressor: valid must be in [0, {}], got {}",
        attrs.rows / attrs.ratio,
        attrs.valid);
    check_outputs(attrs, t);
}

void Ds41KvCompressorDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    TT_FATAL(
        attrs.valid <= attrs.rows / attrs.ratio,
        "ds41_kv_compressor: valid must be in [0, {}], got {}",
        attrs.rows / attrs.ratio,
        attrs.valid);
    check_outputs(attrs, t);
}

ttsl::hash::hash_t Ds41KvCompressorDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // valid and eps_bits are left out: the factory's override_runtime_arguments re-applies both on every hit
    // (reader_common::VALID, writer_common::VALID, compute_common::EPS_BITS). Everything structural is here;
    // the output specs follow from these (a given output must equal them).
    return tt::tt_metal::operation::hash_operation<Ds41KvCompressorDeviceOperation>(
        attrs.ratio,
        attrs.rows,
        attrs.math_fidelity,
        t.p.tensor_spec(),
        t.norm_weight.tensor_spec(),
        t.cos.tensor_spec(),
        t.sin.tensor_spec());
}

Ds41KvCompressorDeviceOperation::spec_return_value_t Ds41KvCompressorDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& /*tensor_args*/) {
    const uint32_t n = attrs.rows / attrs.ratio;
    const TensorSpec latent(
        ttnn::Shape({1, 1, n, ::ds41_kv_compressor::D}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
    const TensorSpec records(
        ttnn::Shape({1, 1, n, ::ds41_kv_compressor::RECORD_BYTES}),
        TensorLayout(DataType::UINT8, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
    return {latent, records};
}

Ds41KvCompressorDeviceOperation::tensor_return_value_t Ds41KvCompressorDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto [latent_spec, records_spec] = compute_output_specs(attrs, t);
    Tensor latent =
        t.latent_output.has_value() ? *t.latent_output : ttnn::create_device_tensor(latent_spec, t.p.device());
    Tensor records =
        t.records_output.has_value() ? *t.records_output : ttnn::create_device_tensor(records_spec, t.p.device());
    return {std::move(latent), std::move(records)};
}

}  // namespace ttnn::operations::ds41_kv_compressor

namespace ttnn::prim {

ttnn::operations::ds41_kv_compressor::Ds41KvCompressorOutputs ds41_kv_compressor(
    const Tensor& p,
    const Tensor& norm_weight,
    const Tensor& cos,
    const Tensor& sin,
    const std::optional<Tensor>& latent_output,
    const std::optional<Tensor>& records_output,
    const ttnn::operations::ds41_kv_compressor::Ds41KvCompressorParams& params) {
    using OperationType = ttnn::operations::ds41_kv_compressor::Ds41KvCompressorDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params,
        OperationType::tensor_args_t{
            .p = p,
            .norm_weight = norm_weight,
            .cos = cos,
            .sin = sin,
            .latent_output = latent_output,
            .records_output = records_output});
}

}  // namespace ttnn::prim
