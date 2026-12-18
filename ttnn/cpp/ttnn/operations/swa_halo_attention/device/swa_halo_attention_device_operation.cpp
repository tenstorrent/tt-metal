// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "swa_halo_attention_device_operation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <tt-metalium/constants.hpp>
#include <tt_stl/span.hpp>

#include "kernels/swa_halo_attention_args.hpp"
#include "swa_halo_attention_planner.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::swa_halo_attention {

using namespace tt::tt_metal;

namespace {

constexpr std::string_view kName = "swa_halo_attention";
// The geometry the kernels are built for (the Python's _SUPPORTED_HEADS / _SUPPORTED_WINDOW).
constexpr uint32_t kSupportedQHeads = 16;
constexpr uint32_t kSupportedKvHeads = 2;
constexpr uint32_t kSupportedHeadDim = 192;
constexpr uint32_t kSupportedVHeadDim = 128;
constexpr uint32_t kSupportedWindow = 128;

// Keep the Python error format without allocating shape vectors on each cache hit.
auto list_str(ttsl::Span<const uint32_t> dims) { return fmt::join(dims, ", "); }

bool is_dram_interleaved(const Tensor& t) {
    const auto& mc = t.memory_config();
    return mc.buffer_type() == BufferType::DRAM && mc.memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

// ValueError of the Python; the message is formatted only when the check fails.
template <typename... Args>
void refuse_value(bool ok, fmt::format_string<Args...> message, Args&&... args) {
    if (!ok) {
        throw std::invalid_argument(fmt::format(message, std::forward<Args>(args)...));
    }
}

void check_axes(const SwaHaloAttentionParams& attrs, const SwaHaloAttentionInputs& t) {
    if (t.q.dtype() != DataType::BFLOAT16) {
        throw UnsupportedAxisValue(fmt::format("{}: dtype={} not in SUPPORTED [BFLOAT16]", kName, t.q.dtype()));
    }
    if (t.key_ring.dtype() != DataType::BFLOAT8_B) {
        throw UnsupportedAxisValue(
            fmt::format("{}: ring_dtype={} not in SUPPORTED [BFLOAT8_B]", kName, t.key_ring.dtype()));
    }
    if (!attrs.compute_kernel_config.fp32_dest_acc_en) {
        throw UnsupportedAxisValue(fmt::format("{}: fp32_dest_acc_en=False not in SUPPORTED [True]", kName));
    }
    if (t.kv.dtype() != t.q.dtype() || t.value_ring.dtype() != t.key_ring.dtype()) {
        throw UnsupportedAxisValue(fmt::format("{}: kv must match q's dtype and value_ring key_ring's", kName));
    }
}

// _check_contract: ValueError before any kernel runs, in the Python's order.
void check_contract(const SwaHaloAttentionParams& a, const SwaHaloAttentionInputs& t) {
    const auto qs = t.q.logical_shape().view();
    const auto kvs = t.kv.logical_shape().view();
    const auto krs = t.key_ring.logical_shape().view();
    const auto vrs = t.value_ring.logical_shape().view();
    // num_kv_heads >= 1 is checked before the modulo, as the Python's `or` short-circuits.
    refuse_value(
        a.num_kv_heads >= 1 && a.num_q_heads % a.num_kv_heads == 0,
        "{}: num_q_heads={} is not a multiple of num_kv_heads={}",
        kName,
        a.num_q_heads,
        a.num_kv_heads);
    refuse_value(
        qs.size() == 4 && qs[0] == 1 && qs[1] == a.num_q_heads && qs[3] == a.head_dim,
        "{}: q must be [1, {}, R, {}], got [{}]",
        kName,
        a.num_q_heads,
        a.head_dim,
        list_str(qs));
    const uint32_t rows = qs[2];
    const uint64_t kv_width = static_cast<uint64_t>(a.head_dim) + a.v_head_dim;
    refuse_value(
        kvs.size() == 4 && kvs[0] == 1 && kvs[1] == a.num_kv_heads && kvs[2] == rows && kvs[3] == kv_width,
        "{}: kv must be [1, {}, {}, {}], got [{}]",
        kName,
        a.num_kv_heads,
        rows,
        kv_width,
        list_str(kvs));
    refuse_value(
        krs.size() == 4 && krs[1] == a.num_kv_heads && krs[2] == a.window && krs[3] == a.head_dim,
        "{}: key_ring must be [slots, {}, {}, {}], got [{}]",
        kName,
        a.num_kv_heads,
        a.window,
        a.head_dim,
        list_str(krs));
    refuse_value(
        vrs.size() == 4 && vrs[1] == a.num_kv_heads && vrs[2] == a.window && vrs[3] == a.v_head_dim && vrs[0] == krs[0],
        "{}: value_ring must be [{}, {}, {}, {}], got [{}]",
        kName,
        krs[0],
        a.num_kv_heads,
        a.window,
        a.v_head_dim,
        list_str(vrs));
    const auto ss = t.sink.logical_shape().view();
    refuse_value(
        ss.size() == 4 && ss[0] == 1 && ss[1] == a.num_q_heads && ss[2] == 1 && ss[3] == 1,
        "{}: sink must be [1, {}, 1, 1], got [{}]",
        kName,
        a.num_q_heads,
        list_str(ss));
    const std::array<std::pair<std::string_view, const Tensor*>, 3> scalars{
        {{"slot", &t.slot}, {"start", &t.start}, {"end", &t.end}}};
    for (const auto& [nm, tensor] : scalars) {
        const auto dims = tensor->logical_shape().view();
        refuse_value(
            dims.size() == 4 && dims[0] == 1 && dims[1] == 1 && dims[2] == 1 && dims[3] == 1 &&
                tensor->dtype() == DataType::UINT32,
            "{}: {} must be a [1, 1, 1, 1] uint32 device scalar, got [{}] {}",
            kName,
            nm,
            list_str(dims),
            tensor->dtype());
    }
    // The public entry checks geometry before launch validates the input tensors.
    auto* mesh = t.q.device();
    refuse_value(mesh != nullptr, "{}: q must be an allocated device tensor", kName);
    const auto& mesh_shape = mesh->shape();
    const auto mesh_dims = mesh_shape.view();
    refuse_value(
        a.cluster_axis >= 0 && a.cluster_axis < static_cast<int64_t>(mesh_dims.size()),
        "{}: cluster_axis={} is not an axis of mesh [{}]",
        kName,
        a.cluster_axis,
        list_str(mesh_dims));
    const uint32_t sp = mesh_dims[static_cast<size_t>(a.cluster_axis)];
    refuse_value(
        sp == ::swa_halo_attention::SP,
        "{}: mesh axis {} must be {} chips long, got {}",
        kName,
        a.cluster_axis,
        ::swa_halo_attention::SP,
        sp);
    refuse_value(
        static_cast<uint64_t>(rows) * sp == a.chunk, "{}: R * SP = {} * {} != chunk={}", kName, rows, sp, a.chunk);
    refuse_value(a.num_links >= 1, "{}: num_links must be >= 1, got {}", kName, a.num_links);
    const std::array<std::pair<std::string_view, const Tensor*>, 3> streamed{
        {{"q", &t.q}, {"kv", &t.kv}, {"sink", &t.sink}}};
    for (const auto& [nm, tensor] : streamed) {
        refuse_value(
            is_dram_interleaved(*tensor) && tensor->layout() == Layout::TILE,
            "{}: {} must be TILE, DRAM interleaved",
            kName,
            nm);
    }
    const std::array<std::pair<std::string_view, const Tensor*>, 2> rings{
        {{"key_ring", &t.key_ring}, {"value_ring", &t.value_ring}}};
    for (const auto& [nm, tensor] : rings) {
        refuse_value(
            tensor->layout() == Layout::TILE && tensor->memory_config().buffer_type() == BufferType::DRAM,
            "{}: {} must be TILE in DRAM",
            kName,
            nm);
    }
    refuse_value(t.sink.dtype() == DataType::FLOAT32, "{}: sink must be float32, got {}", kName, t.sink.dtype());
}

void check_geometry(const SwaHaloAttentionParams& a, const SwaHaloAttentionInputs& t) {
    const bool heads_ok = a.num_q_heads == kSupportedQHeads && a.num_kv_heads == kSupportedKvHeads &&
                          a.head_dim == kSupportedHeadDim && a.v_head_dim == kSupportedVHeadDim;
    if (!heads_ok || a.window != kSupportedWindow || t.q.logical_shape()[2] % tt::constants::TILE_HEIGHT != 0) {
        throw UnsupportedAxisValue(fmt::format(
            "{}: kernels are built for {{'num_q_heads': {}, 'num_kv_heads': {}, 'head_dim': {}, 'v_head_dim': {}}}, "
            "window {}; got {{'num_q_heads': {}, 'num_kv_heads': {}, 'head_dim': {}, 'v_head_dim': {}}}, window {}",
            kName,
            kSupportedQHeads,
            kSupportedKvHeads,
            kSupportedHeadDim,
            kSupportedVHeadDim,
            kSupportedWindow,
            a.num_q_heads,
            a.num_kv_heads,
            a.head_dim,
            a.v_head_dim,
            a.window));
    }
}

// build_mesh_program_descriptor's ValueError when the grid cannot hold one worker per stream.
void check_grid(const SwaHaloAttentionParams& a, const SwaHaloAttentionInputs& t) {
    const CoreCoord grid = t.q.device()->compute_with_storage_grid_size();
    const planner::PlanInputs in{
        .grid = grid,
        .num_links = static_cast<uint32_t>(
            std::min<int64_t>(a.num_links, static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))),
        .num_q_heads = a.num_q_heads,
        .num_kv_heads = a.num_kv_heads,
        .q_rows_t = t.q.logical_shape()[2] / tt::constants::TILE_HEIGHT,
    };
    refuse_value(planner::raw_cores_per_stream(in) >= 1, "{}: grid {}x{} too small", kName, grid.x, grid.y);
}

// The Python planner packs both scale and its reciprocal into fp32 kernel arguments. A double just
// above FLT_MAX can round down to FLT_MAX. Check the converted value as struct.pack("<f", value) does.
void check_scale(const SwaHaloAttentionParams& a) {
    if (a.scale == 0.0) {
        throw ZeroScale("float division by zero");
    }
    for (const double value : {a.scale, 1.0 / a.scale}) {
        if (std::isfinite(value) && std::isinf(static_cast<float>(value))) {
            throw std::overflow_error("float too large to pack with f format");
        }
    }
}

// Every program is built on q's mesh from the other tensors' addresses: a tensor on another mesh (or on the host)
// would hand the kernels an address of memory this mesh does not own. Checked on every call (the key holds only specs).
void check_same_mesh(const SwaHaloAttentionInputs& t) {
    const std::array<std::pair<std::string_view, const Tensor*>, 7> others{{
        {"kv", &t.kv},
        {"key_ring", &t.key_ring},
        {"value_ring", &t.value_ring},
        {"sink", &t.sink},
        {"slot", &t.slot},
        {"start", &t.start},
        {"end", &t.end},
    }};
    for (const auto& [nm, tensor] : others) {
        TT_FATAL(tensor->device() == t.q.device(), "{}: {} must be on q's mesh device", kName, nm);
    }
}

bool shares_memory(const Tensor& a, const Tensor& b) {
    const Buffer* x = a.buffer();
    const Buffer* y = b.buffer();
    if (x->buffer_type() != y->buffer_type()) {
        return false;
    }
    const uint64_t x0 = x->address();
    const uint64_t y0 = y->address();
    return x0 < y0 + y->aligned_size_per_bank() && y0 < x0 + x->aligned_size_per_bank();
}

void validate_output(const SwaHaloAttentionParams& attrs, const SwaHaloAttentionInputs& t) {
    if (!t.output_tensor.has_value()) {
        return;
    }
    const Tensor& out = *t.output_tensor;
    const TensorSpec expected = SwaHaloAttentionDeviceOperation::compute_output_specs(attrs, t);
    const TensorSpec& given = out.tensor_spec();
    TT_FATAL(out.device() == t.q.device(), "{}: output_tensor must be on q's mesh device", kName);
    TT_FATAL(
        given.logical_shape() == expected.logical_shape(),
        "{}: output_tensor shape {} does not match {}",
        kName,
        given.logical_shape(),
        expected.logical_shape());
    TT_FATAL(
        given.data_type() == expected.data_type(),
        "{}: output_tensor dtype {} does not match {}",
        kName,
        given.data_type(),
        expected.data_type());
    TT_FATAL(
        given.layout() == expected.layout(),
        "{}: output_tensor layout {} does not match {}",
        kName,
        given.layout(),
        expected.layout());
    TT_FATAL(
        given.memory_config() == expected.memory_config(),
        "{}: output_tensor memory config {} does not match {}",
        kName,
        given.memory_config(),
        expected.memory_config());
    TT_FATAL(given == expected, "{}: output_tensor spec {} does not match {}", kName, given, expected);
    // Every core streams out tiles while other cores (and the peer chip) still read q and kv: no in-place output.
    const std::array<const Tensor*, 8> inputs{
        &t.q, &t.kv, &t.key_ring, &t.value_ring, &t.sink, &t.slot, &t.start, &t.end};
    for (const Tensor* input : inputs) {
        TT_FATAL(!shares_memory(out, *input), "{}: output_tensor must not share memory with an input", kName);
    }
}

}  // namespace

void check_support(const SwaHaloAttentionParams& attrs, const SwaHaloAttentionInputs& t) {
    check_axes(attrs, t);
    check_contract(attrs, t);
    check_geometry(attrs, t);
    check_grid(attrs, t);
    check_scale(attrs);
    check_same_mesh(t);
}

SwaHaloAttentionDeviceOperation::program_factory_t SwaHaloAttentionDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return SwaHaloAttentionMeshWorkloadFactory{};
}

void SwaHaloAttentionDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The public entry already checked the contract before launching; a direct prim caller has not.
    check_support(attrs, t);
    validate_output(attrs, t);
}

void SwaHaloAttentionDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    check_same_mesh(t);
    validate_output(attrs, t);
}

ttsl::hash::hash_t SwaHaloAttentionDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // Every attribute (scale, num_links, cluster_axis, fabric flavour, ablation, compute config) and every input spec
    // fixes the programs. The mesh shape fixes the coordinates and peers. The scratch and the ready semaphore are
    // owned by the cached workload, so no external identity enters the key.
    return tt::tt_metal::operation::hash_operation<SwaHaloAttentionDeviceOperation>(
        attrs,
        t.q.tensor_spec(),
        t.kv.tensor_spec(),
        t.key_ring.tensor_spec(),
        t.value_ring.tensor_spec(),
        t.sink.tensor_spec(),
        t.slot.tensor_spec(),
        t.start.tensor_spec(),
        t.end.tensor_spec(),
        t.q.device()->shape());
}

SwaHaloAttentionDeviceOperation::spec_return_value_t SwaHaloAttentionDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // ttnn.allocate_tensor_on_device([1, 1, rows, num_q_heads * v_head_dim], bfloat16, TILE, DRAM_MEMORY_CONFIG)
    const uint32_t rows = t.q.logical_shape()[2];
    return TensorSpec(
        ttnn::Shape({1, 1, rows, attrs.num_q_heads * attrs.v_head_dim}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

SwaHaloAttentionDeviceOperation::tensor_return_value_t SwaHaloAttentionDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.output_tensor.has_value()) {
        return *t.output_tensor;
    }
    return create_device_tensor(compute_output_specs(attrs, t), t.q.device());
}

}  // namespace ttnn::operations::swa_halo_attention

namespace ttnn::prim {

Tensor swa_halo_attention(
    const ttnn::operations::swa_halo_attention::SwaHaloAttentionParams& params,
    const ttnn::operations::swa_halo_attention::SwaHaloAttentionInputs& inputs) {
    using OperationType = ttnn::operations::swa_halo_attention::SwaHaloAttentionDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(params, inputs);
}

}  // namespace ttnn::prim
