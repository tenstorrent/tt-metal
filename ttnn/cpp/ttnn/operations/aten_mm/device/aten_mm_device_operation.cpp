// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_mm_device_operation.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <string>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>

#include "ttnn/tensor/tensor_utils.hpp"
#include "aten_mm_sharded_program_factory.hpp"

namespace ttnn::operations::aten_mm {

using namespace tt::tt_metal;

namespace {

// (A_logical, B_logical) from the stored shapes and the flags.
std::vector<uint32_t> logical_dims(const Tensor& t, bool transpose) {
    const auto& shape = t.logical_shape();
    std::vector<uint32_t> dims(shape.cbegin(), shape.cend());
    if (transpose && dims.size() >= 2) {
        std::swap(dims[dims.size() - 1], dims[dims.size() - 2]);
    }
    return dims;
}

// Leading (batch) dims with leading 1s stripped.
std::vector<uint32_t> leading(const std::vector<uint32_t>& dims) {
    auto first = dims.begin();
    const auto last = dims.end() - 2;
    while (first != last && *first == 1) {
        ++first;
    }
    return {first, last};
}

// Python's tuple / list spelling of a shape.
std::string dims_str(const std::vector<uint32_t>& dims) {
    std::string s = "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        s += (i == 0 ? "" : ", ") + std::to_string(dims[i]);
    }
    return s + "]";
}

std::string lead_str(const std::vector<uint32_t>& dims) {
    return dims_str(std::vector<uint32_t>(dims.begin(), dims.end() - 2));
}

bool is_dram_interleaved(const MemoryConfig& mc) {
    return mc.buffer_type() == BufferType::DRAM && mc.memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

// A contract refusal (std::invalid_argument, Python ValueError). Called only once its check has failed, so the
// message is formatted then and never on a passing call (check_support runs on every call, cache hits included).
template <typename... Args>
[[noreturn]] void refuse(fmt::format_string<Args...> format, Args&&... args) {
    throw std::invalid_argument(fmt::format(format, std::forward<Args>(args)...));
}

void check_bias(const Tensor& bias, const Tensor& a, uint32_t n) {
    if (bias.dtype() != a.dtype() || bias.layout() != a.layout()) {
        refuse("aten_mm: bias must have A's dtype and layout, got {} / {}", bias.dtype(), bias.layout());
    }
    const auto& shape = bias.logical_shape();
    const bool shape_ok = (shape.rank() == 1 && shape[0] == n) || (shape.rank() == 2 && shape[0] == 1 && shape[1] == n);
    if (!shape_ok) {
        refuse("aten_mm: bias must have shape ({},) or (1, {}), got {}", n, n, shape);
    }
    if (!is_device_tensor(bias)) {
        refuse("aten_mm: bias must be on device");
    }
    if (!is_dram_interleaved(bias.memory_config())) {
        refuse("aten_mm: bias must be DRAM interleaved, got {}", bias.memory_config());
    }
}

// Output and an input share a buffer (a view included): refused, the kernels read A / B tiles other cores write.
void check_not_in_place(const AtenMmInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    const Buffer* out = t.output->buffer();
    auto aliases = [out](const Tensor& in) {
        const Buffer* buf = in.buffer();
        return buf->device() == out->device() &&
               buf->address() == out->address();  // smuggled-rta-ok: aliasing check, never a kernel argument
    };
    TT_FATAL(
        !aliases(t.a) && !aliases(t.b) && !(t.bias.has_value() && aliases(*t.bias)) &&
            !(t.residual.has_value() && aliases(*t.residual)),
        "aten_mm: output_tensor must not share memory with a, b, bias or residual (in place is not supported)");
}

void check_output(const AtenMmParams& attrs, const AtenMmInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    const TensorSpec expected = AtenMmDeviceOperation::compute_output_specs(attrs, t);
    const Tensor& out = *t.output;
    TT_FATAL(
        out.logical_shape() == expected.logical_shape(),
        "aten_mm: output_tensor shape {} does not match {}",
        out.logical_shape(),
        expected.logical_shape());
    TT_FATAL(
        out.dtype() == expected.data_type(),
        "aten_mm: output_tensor dtype {} does not match {}",
        out.dtype(),
        expected.data_type());
    TT_FATAL(
        out.layout() == expected.layout(),
        "aten_mm: output_tensor layout {} does not match {}",
        out.layout(),
        expected.layout());
    TT_FATAL(
        out.memory_config() == expected.memory_config(),
        "aten_mm: output_tensor memory_config {} does not match {}",
        out.memory_config(),
        expected.memory_config());
    TT_FATAL(
        out.tensor_spec() == expected, "aten_mm: output_tensor spec {} does not match {}", out.tensor_spec(), expected);
    TT_FATAL(out.device() == t.a.device(), "aten_mm: output_tensor must be on a's device");
    check_not_in_place(t);
}

// The sharded mode (A height-sharded in L1): core i of A's shard grid (in its shard orientation's order) owns rows
// [i * S, (i + 1) * S) of A folded to (M_total, K), M_total = A's leading dims x M, and of the residual and the output
// folded to (M_total, N), all three with shard height S on the same grid (the output is allocated so). Refused: a
// split that is not even (M_total != cores x S) or not whole tile-rows (S % 32), a shard narrower than the row (A's
// shard width != K, the residual's != N), K or N not whole tiles, transpose_a, a batched or block-float B, a float32
// A, an activation other than relu, a residual that is not sharded exactly like the output.
void check_sharded(
    const AtenMmParams& attrs,
    const AtenMmInputs& t,
    uint32_t m,
    uint32_t k,
    uint32_t n,
    bool batched_b,
    bool block_float_b) {
    const Tensor& a = t.a;
    const ShardSpec& spec = *a.memory_config().shard_spec();
    constexpr uint32_t tile = tt::constants::TILE_HEIGHT;
    if (attrs.transpose_a) {
        refuse("aten_mm: a height-sharded A cannot be transpose_a");
    }
    if (batched_b) {
        refuse("aten_mm: a height-sharded A needs an unbatched B (one weight for every row)");
    }
    if (a.dtype() != DataType::BFLOAT16 || block_float_b) {
        throw UnsupportedAxisValue(
            fmt::format("aten_mm: a height-sharded A needs bfloat16 A and B, got {} / {}", a.dtype(), t.b.dtype()));
    }
    if (attrs.activation != AtenMmActivation::NONE && attrs.activation != AtenMmActivation::RELU) {
        throw UnsupportedAxisValue(fmt::format(
            "aten_mm: a height-sharded A supports activation none or relu, got {}",
            static_cast<uint32_t>(attrs.activation)));
    }
    if (m % tile != 0 || k % tile != 0 || n % tile != 0) {
        refuse(
            "aten_mm: a height-sharded A needs M, K and N multiples of {}, got M = {}, K = {}, N = {}", tile, m, k, n);
    }
    const auto& a_shape = a.logical_shape();
    uint64_t m_total = m;
    for (size_t i = 0; i + 2 < a_shape.rank(); ++i) {
        m_total *= a_shape[i];
    }
    const uint32_t s = spec.shape[0];
    const uint64_t cores = spec.grid.num_cores();
    if (spec.shape[1] != k) {
        refuse("aten_mm: a height-sharded A's shard width must be K = {}, got {}", k, spec.shape[1]);
    }
    if (s == 0 || s % tile != 0 || m_total != cores * s) {
        refuse(
            "aten_mm: a height-sharded A needs an even split in whole tile-rows: {} rows over {} cores of {} rows "
            "(shard height a multiple of {}, cores x shard height = rows)",
            m_total,
            cores,
            s,
            tile);
    }
    if (t.residual.has_value()) {
        const MemoryConfig& rmc = t.residual->memory_config();
        const bool same = is_l1_height_sharded(rmc) && rmc.shard_spec()->grid == spec.grid &&
                          rmc.shard_spec()->orientation == spec.orientation && rmc.shard_spec()->shape[0] == s &&
                          rmc.shard_spec()->shape[1] == n;
        if (!same) {
            refuse(
                "aten_mm: with a height-sharded A the residual must be height-sharded in L1 on A's grid and "
                "orientation "
                "with shard shape [{}, {}], got {}",
                s,
                n,
                rmc);
        }
    }
}

}  // namespace

void check_support(const AtenMmParams& attrs, const AtenMmInputs& t, bool fp32_dest_acc_en) {
    const Tensor& a = t.a;
    const Tensor& b = t.b;
    if (a.logical_shape().rank() < 2 || b.logical_shape().rank() < 2) {
        refuse("aten_mm: a and b must have rank >= 2, got {} and {}", a.logical_shape(), b.logical_shape());
    }
    // A block-float B (a weight held in bfloat8_b / bfloat4_b, as tt-metal's models hold them) against a bfloat16 A:
    // the matrix unit unpacks B's blocks as it reads them. Only B as matmul reads it (not transposed; a transposed
    // block-float tile would need its shared exponents regrouped) and a tile-aligned K (no K padding in B's blocks).
    const bool block_float_b = is_block_float(b.dtype());
    if (a.dtype() != b.dtype() && !(block_float_b && a.dtype() == DataType::BFLOAT16)) {
        refuse("aten_mm: a and b must have the same dtype, got {} and {}", a.dtype(), b.dtype());
    }
    if (a.layout() != b.layout()) {
        refuse("aten_mm: a and b must have the same layout, got {} and {}", a.layout(), b.layout());
    }
    const std::vector<uint32_t> a_shape = logical_dims(a, attrs.transpose_a);
    const std::vector<uint32_t> b_shape = logical_dims(b, attrs.transpose_b);
    const uint32_t m = a_shape[a_shape.size() - 2];
    const uint32_t k_a = a_shape.back();
    const uint32_t k_b = b_shape[b_shape.size() - 2];
    const uint32_t n = b_shape.back();
    if (k_a != k_b) {
        refuse(
            "aten_mm: K of A ({}) != K of B ({}) (logical A {}, logical B {})",
            k_a,
            k_b,
            dims_str(a_shape),
            dims_str(b_shape));
    }
    const bool empty_lead = std::any_of(a_shape.begin(), a_shape.end() - 2, [](uint32_t d) { return d == 0; });
    if (m == 0 || k_a == 0 || n == 0 || empty_lead) {
        refuse(
            "aten_mm: empty operands are not allowed (logical A {}, logical B {})",
            dims_str(a_shape),
            dims_str(b_shape));
    }
    const bool batched = std::any_of(b_shape.begin(), b_shape.end() - 2, [](uint32_t d) { return d > 1; });
    if (batched && leading(b_shape) != leading(a_shape)) {
        refuse(
            "aten_mm: a batched B must have A's leading dims, got A {} and B {}", lead_str(a_shape), lead_str(b_shape));
    }
    // A is DRAM interleaved, or (the sharded mode) height-sharded in L1: check_sharded below. B is DRAM interleaved.
    const bool sharded = is_device_tensor(a) && is_l1_height_sharded(a.memory_config());
    for (const auto& [name, tensor] : {std::pair<const char*, const Tensor&>{"a", a}, {"b", b}}) {
        if (!is_device_tensor(tensor)) {
            refuse("aten_mm: {} must be on device", name);
        }
        if (!is_dram_interleaved(tensor.memory_config()) && !(sharded && &tensor == &a)) {
            refuse(
                "aten_mm: {} must be DRAM interleaved{}, got {}",
                name,
                &tensor == &a ? " or height-sharded in L1" : "",
                tensor.memory_config());
        }
    }
    if (!fp32_dest_acc_en) {
        refuse("aten_mm: fp32_dest_acc_en=False is not allowed (the op accumulates in float32)");
    }
    if (t.bias.has_value()) {
        check_bias(*t.bias, a, n);
    }

    if (a.dtype() != DataType::BFLOAT16 && a.dtype() != DataType::FLOAT32) {
        throw UnsupportedAxisValue(fmt::format("aten_mm: dtype={} not in SUPPORTED [BFLOAT16, FLOAT32]", a.dtype()));
    }
    if (a.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("aten_mm: layout={} not in SUPPORTED [TILE]", a.layout()));
    }
    if (t.residual.has_value()) {
        const Tensor& r = *t.residual;
        if (r.dtype() != a.dtype() || r.layout() != a.layout()) {
            refuse("aten_mm: residual must have A's dtype and layout, got {} / {}", r.dtype(), r.layout());
        }
        if (!is_device_tensor(r)) {
            refuse("aten_mm: residual must be on device");
        }
        if (!sharded && !is_dram_interleaved(r.memory_config())) {
            refuse("aten_mm: residual must be DRAM interleaved (as A is), got {}", r.memory_config());
        }
        const TensorSpec out_spec = AtenMmDeviceOperation::compute_output_specs(attrs, t);
        if (r.logical_shape() != out_spec.logical_shape()) {
            refuse(
                "aten_mm: residual must have the output's shape {}, got {}",
                out_spec.logical_shape(),
                r.logical_shape());
        }
        if (a.dtype() != DataType::BFLOAT16) {
            throw UnsupportedAxisValue(fmt::format(
                "aten_mm: a residual needs a bfloat16 A (the float32 kernels have no epilogue), got {}", a.dtype()));
        }
    }
    if (attrs.activation != AtenMmActivation::NONE && a.dtype() != DataType::BFLOAT16) {
        throw UnsupportedAxisValue(fmt::format(
            "aten_mm: activation={} needs a bfloat16 A (the float32 kernels have no epilogue), got {}",
            static_cast<uint32_t>(attrs.activation),
            a.dtype()));
    }
    if (block_float_b && attrs.transpose_b) {
        throw UnsupportedAxisValue(
            fmt::format("aten_mm: a {} B stored transposed (transpose_b) is not supported", b.dtype()));
    }
    if (block_float_b && k_a % tt::constants::TILE_WIDTH != 0) {
        throw UnsupportedAxisValue(fmt::format(
            "aten_mm: a {} B needs K a multiple of {}, got K = {}", b.dtype(), tt::constants::TILE_WIDTH, k_a));
    }
    if (sharded) {
        check_sharded(attrs, t, m, k_a, n, batched, block_float_b);
    }
}

AtenMmDeviceOperation::program_factory_t AtenMmDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    if (is_l1_height_sharded(tensor_args.a.memory_config())) {
        return AtenMmShardedProgramFactory{};
    }
    return AtenMmProgramFactory{};
}

void AtenMmDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // fp32_dest_acc_en is not an attribute: the entry checked the caller's config, the kernels always run fp32 DEST.
    check_support(attrs, t, /*fp32_dest_acc_en=*/true);
    TT_FATAL(t.b.device() == t.a.device(), "aten_mm: b must be on a's device");
    TT_FATAL(!t.bias.has_value() || t.bias->device() == t.a.device(), "aten_mm: bias must be on a's device");
    TT_FATAL(
        !t.residual.has_value() || t.residual->device() == t.a.device(), "aten_mm: residual must be on a's device");
    check_output(attrs, t);
}

void AtenMmDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t& attrs, const tensor_args_t& t) {
    check_output(attrs, t);
}

AtenMmDeviceOperation::spec_return_value_t AtenMmDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const std::vector<uint32_t> a_shape = logical_dims(t.a, attrs.transpose_a);
    const std::vector<uint32_t> b_shape = logical_dims(t.b, attrs.transpose_b);
    // torch.broadcast_shapes(A_lead, B_lead) + (M, N).
    const size_t a_lead = a_shape.size() - 2;
    const size_t b_lead = b_shape.size() - 2;
    const size_t rank = std::max(a_lead, b_lead);
    ttsl::SmallVector<uint32_t> dims(rank + 2, 1);
    for (size_t i = 0; i < rank; ++i) {
        const uint32_t x = i + a_lead >= rank ? a_shape[i + a_lead - rank] : 1;
        const uint32_t y = i + b_lead >= rank ? b_shape[i + b_lead - rank] : 1;
        dims[i] = std::max(x, y);
    }
    dims[rank] = a_shape[a_lead];
    dims[rank + 1] = b_shape.back();
    MemoryConfig mc = ttnn::DRAM_MEMORY_CONFIG;
    if (is_l1_height_sharded(t.a.memory_config())) {
        // The sharded mode: the output height-sharded like A (same grid, orientation and shard height), N wide.
        const ShardSpec& spec = *t.a.memory_config().shard_spec();
        const uint32_t n_pad = tt::round_up(b_shape.back(), tt::constants::TILE_WIDTH);
        mc = MemoryConfig(
            TensorMemoryLayout::HEIGHT_SHARDED,
            BufferType::L1,
            ShardSpec(spec.grid, {spec.shape[0], n_pad}, spec.orientation));
    }
    return TensorSpec(ttnn::Shape(dims), TensorLayout(t.a.dtype(), PageConfig(Layout::TILE), mc));
}

AtenMmDeviceOperation::tensor_return_value_t AtenMmDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.output.has_value()) {
        return *t.output;
    }
    return create_device_tensor(compute_output_specs(attrs, t), t.a.device());
}

}  // namespace ttnn::operations::aten_mm

namespace ttnn::prim {

Tensor aten_mm(
    const Tensor& a,
    const Tensor& b,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_mm::AtenMmParams& params,
    const std::optional<Tensor>& residual) {
    using OperationType = ttnn::operations::aten_mm::AtenMmDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.a = a, .b = b, .bias = bias, .output = output, .residual = residual});
}

}  // namespace ttnn::prim
