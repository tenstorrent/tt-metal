// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "per_core_routed_expert_ffn_device_operation.hpp"

#include <initializer_list>
#include <utility>

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/operations/common/hash_without_rows.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

namespace {

// The reader reads each routing vector as page 0 of a row-major tensor: one row holding every entry.
// The circular buffers (sized from the pinned budget) must fit the L1 free at this launch.
void validate_l1(const PerCoreRoutedExpertFfnInputs& t) {
    const uint32_t cbs = PerCoreRoutedExpertFfnProgramFactory::cb_bytes(t);
    const uint32_t free = PerCoreRoutedExpertFfnProgramFactory::l1_free_bytes(t);
    TT_FATAL(
        cbs <= free,
        "per_core_routed_expert_moe: its circular buffers need {} B of L1, {} B are free below the live L1 buffers "
        "(more than the op's L1_RESERVE is allocated in L1)",
        cbs,
        free);
}

void validate_vector(const char* name, const ttnn::Tensor& v) {
    TT_FATAL(v.storage_type() == ttnn::StorageType::DEVICE, "{} must be on device", name);
    TT_FATAL(v.dtype() == tt::tt_metal::DataType::UINT32, "{} must be UINT32, got {}", name, v.dtype());
    TT_FATAL(v.layout() == tt::tt_metal::Layout::ROW_MAJOR, "{} must be ROW_MAJOR, got {}", name, v.layout());
    TT_FATAL(
        static_cast<uint64_t>(v.logical_shape()[-1]) == v.logical_shape().volume(),
        "{} must be a single row (leading dims 1), got shape {}",
        name,
        v.logical_shape());
}

}  // namespace

void PerCoreRoutedExpertFfnDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    TT_FATAL(t.x.storage_type() == ttnn::StorageType::DEVICE, "x must be on device");
    TT_FATAL(
        t.x.device()->arch() == tt::ARCH::BLACKHOLE,
        "per_core_routed_expert_moe is implemented for Blackhole only, got {}",
        t.x.device()->arch());
    TT_FATAL(t.x.dtype() == tt::tt_metal::DataType::BFLOAT16, "x must be BFLOAT16, got {}", t.x.dtype());

    const auto& gate_shape = t.gate_proj.padded_shape();
    // blocked [E, H / B, d, B]: each B-column hidden block of an expert contiguous (B a multiple of 64)
    TT_FATAL(
        gate_shape.rank() == 4,
        "gate_proj must be blocked [experts, hidden / block, d, block], got {}",
        t.gate_proj.logical_shape());
    const uint32_t num_experts = gate_shape[0];
    const uint32_t d = gate_shape[-2];
    const uint32_t block = gate_shape[3];
    const uint32_t hidden = gate_shape[1] * block;
    TT_FATAL(d % tt::constants::TILE_WIDTH == 0, "d ({}) must be a multiple of {}", d, tt::constants::TILE_WIDTH);
    // moe_pack_rows's layout: 2 KB pages of 1024 / d rows each
    TT_FATAL(
        t.x.layout() == tt::tt_metal::Layout::TILE && t.x.logical_shape()[-1] == tt::constants::TILE_WIDTH &&
            1024 % d == 0,
        "x must be moe_pack_rows's packed rows ([..., rows * d / 32, 32] TILE, d dividing 1024), got {} {} for d {}",
        t.x.layout(),
        t.x.logical_shape(),
        d);
    if (t.x_tail.has_value()) {
        const auto& tail = *t.x_tail;
        TT_FATAL(tail.storage_type() == ttnn::StorageType::DEVICE, "x_tail must be on device");
        TT_FATAL(
            tail.dtype() == t.x.dtype() && tail.layout() == t.x.layout() &&
                tail.logical_shape()[-1] == t.x.logical_shape()[-1],
            "x_tail ({} {} {}) must have x's dtype, layout and last dim ({} {} {})",
            tail.dtype(),
            tail.layout(),
            tail.logical_shape(),
            t.x.dtype(),
            t.x.layout(),
            t.x.logical_shape());
    }
    TT_FATAL(
        block % (2 * tt::constants::TILE_WIDTH) == 0,
        "the hidden block ({}) must be a multiple of {}",
        block,
        2 * tt::constants::TILE_WIDTH);
    TT_FATAL(
        t.up_proj.padded_shape() == gate_shape,
        "up_proj {} must match gate_proj {}",
        t.up_proj.padded_shape(),
        gate_shape);
    const auto& down_shape = t.down_proj.padded_shape();
    TT_FATAL(
        down_shape.rank() == 3 && down_shape[0] == num_experts && down_shape[1] == hidden && down_shape[2] == d,
        "down_proj must be [{}, {}, {}], got {}",
        num_experts,
        hidden,
        d,
        down_shape);
    for (const auto& [name, w] : std::initializer_list<std::pair<const char*, const ttnn::Tensor&>>{
             {"gate_proj", t.gate_proj}, {"up_proj", t.up_proj}, {"down_proj", t.down_proj}}) {
        TT_FATAL(w.storage_type() == ttnn::StorageType::DEVICE, "{} must be on device", name);
        TT_FATAL(w.layout() == tt::tt_metal::Layout::TILE, "{} must be TILE", name);
        TT_FATAL(w.dtype() == t.gate_proj.dtype(), "{} dtype {} must match gate_proj's", name, w.dtype());
        TT_FATAL(
            w.dtype() == tt::tt_metal::DataType::BFLOAT16 || w.dtype() == tt::tt_metal::DataType::BFLOAT8_B ||
                w.dtype() == tt::tt_metal::DataType::BFLOAT4_B,
            "{} must be BFLOAT16, BFLOAT8_B or BFLOAT4_B, got {}",
            name,
            w.dtype());
    }

    validate_vector("expert_token_counts", t.counts);
    validate_vector("expert_region_offsets", t.expert_region_offsets);
    validate_vector("global_expert_idx_table", t.global_expert_idx_table);
    validate_vector("x_row_index", t.x_row_index);
    TT_FATAL(
        t.expert_region_offsets.logical_shape()[-1] == t.counts.logical_shape()[-1],
        "expert_region_offsets ({}) and expert_token_counts ({}) must have one entry per global expert",
        t.expert_region_offsets.logical_shape()[-1],
        t.counts.logical_shape()[-1]);
    TT_FATAL(
        t.global_expert_idx_table.logical_shape()[-1] >= num_experts,
        "global_expert_idx_table ({} entries) must cover the {} local experts",
        t.global_expert_idx_table.logical_shape()[-1],
        num_experts);
    TT_FATAL(op.max_rows_per_expert > 0, "max_dispatched_tokens_per_expert must be > 0");
    validate_l1(t);
}

void PerCoreRoutedExpertFfnDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t&, const tensor_args_t& t) {
    validate_l1(t);
}

ttsl::hash::hash_t PerCoreRoutedExpertFfnDeviceOperation::compute_program_hash(
    const operation_attributes_t& op, const tensor_args_t& t) {
    // the unit size (pinned L1 budget, or the free L1 where that is less), not the free L1 itself; the rows of x,
    // x_tail and x_row_index are runtime words (get_dynamic_runtime_args)
    namespace common = ttnn::operations::common;
    return tt::tt_metal::operation::hash_operation<PerCoreRoutedExpertFfnDeviceOperation>(
        op,
        common::hash_spec_without_rows(t.x),
        t.gate_proj.tensor_spec(),
        t.up_proj.tensor_spec(),
        t.down_proj.tensor_spec(),
        t.counts.tensor_spec(),
        t.global_expert_idx_table.tensor_spec(),
        t.expert_region_offsets.tensor_spec(),
        common::hash_spec_without_rows(t.x_row_index, -1),
        common::hash_spec_without_rows(t.x_tail),
        PerCoreRoutedExpertFfnProgramFactory::unit_tiles(t));
}

std::vector<tt::tt_metal::DynamicRuntimeArg> PerCoreRoutedExpertFfnDeviceOperation::get_dynamic_runtime_args(
    const operation_attributes_t&,
    const tensor_args_t& t,
    const tensor_return_value_t&,
    const std::optional<ttnn::MeshCoordinate>&) {
    const auto grid = t.x.device()->compute_with_storage_grid_size();
    const uint32_t base = kExpertRowsArgBase + grid.x * grid.y;
    const auto words = expert_row_words(t);
    std::vector<tt::tt_metal::DynamicRuntimeArg> args;
    for (uint32_t w = 0; w < words.size(); ++w) {
        args.push_back({.kernel_idx = 0, .arg_idx = base + w, .value = words[w], .is_common = true});
    }
    return args;
}

PerCoreRoutedExpertFfnDeviceOperation::spec_return_value_t PerCoreRoutedExpertFfnDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({t.x_row_index.logical_shape()[-1], t.down_proj.logical_shape()[-1]}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR),
            tt::tt_metal::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM}));
}

PerCoreRoutedExpertFfnDeviceOperation::tensor_return_value_t
PerCoreRoutedExpertFfnDeviceOperation::create_output_tensors(const operation_attributes_t& op, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(op, t), t.x.device());
}

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn::prim {

ttnn::Tensor per_core_routed_expert_moe(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate_proj,
    const ttnn::Tensor& up_proj,
    const ttnn::Tensor& down_proj,
    const ttnn::Tensor& counts,
    const ttnn::Tensor& global_expert_idx_table,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& x_row_index,
    uint32_t max_rows_per_expert,
    ttnn::operations::experimental::moe_block::per_core_routed_expert::RoutedExpertActivation activation,
    tt::tt_metal::MathFidelity math_fidelity,
    const std::optional<ttnn::Tensor>& x_tail) {
    using OperationType =
        ttnn::operations::experimental::moe_block::per_core_routed_expert::PerCoreRoutedExpertFfnDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .max_rows_per_expert = max_rows_per_expert, .activation = activation, .math_fidelity = math_fidelity},
        OperationType::tensor_args_t{
            .x = x,
            .gate_proj = gate_proj,
            .up_proj = up_proj,
            .down_proj = down_proj,
            .counts = counts,
            .global_expert_idx_table = global_expert_idx_table,
            .expert_region_offsets = expert_region_offsets,
            .x_row_index = x_row_index,
            .x_tail = x_tail});
}

}  // namespace ttnn::prim
