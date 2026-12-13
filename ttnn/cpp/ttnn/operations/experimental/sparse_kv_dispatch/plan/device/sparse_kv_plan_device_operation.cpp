// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_kv_plan_device_operation.hpp"

#include <tt-metalium/utils/math.hpp>
#include "ttnn/operations/experimental/sparse_kv_dispatch/common/sparse_kv_dispatch_common.hpp"
#include "ttnn/operations/experimental/sparse_kv_dispatch/common/kernels/sparse_kv_plan_constants.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

// What the program hash leaves out, checked on every dispatch: buffers (their addresses are patched in) and the devices
// they live on.
void validate_runtime(const SparseKvPlanParams& attrs, const SparseKvPlanInputs& args) {
    TT_FATAL(
        !attrs.chunk_start.has_value() || *attrs.chunk_start < attrs.max_rows,
        "sparse_kv_plan chunk_start {} must be below max_rows {}",
        attrs.chunk_start.value_or(0),
        attrs.max_rows);
    const auto& idx = args.indices;
    TT_FATAL(
        idx.storage_type() == StorageType::DEVICE && idx.buffer() != nullptr &&
            idx.buffer()->buffer_type() == BufferType::DRAM,
        "indices must be allocated in DRAM");
    if (!args.chunk_start_tensor.has_value()) {
        return;
    }
    const auto& start = *args.chunk_start_tensor;
    TT_FATAL(
        start.storage_type() == StorageType::DEVICE && start.buffer() != nullptr && start.device() == idx.device(),
        "chunk_start must be allocated on the indices' device");
    // A chunk start sharing pages with the indices would read a top-k value as the start. Both are interleaved over
    // the DRAM banks: they overlap exactly when their per-bank ranges do.
    const auto* idx_buf = idx.buffer();
    const auto* start_buf = start.buffer();
    TT_FATAL(
        idx_buf->address() + idx_buf->aligned_size_per_bank() <= start_buf->address() ||
            start_buf->address() + start_buf->aligned_size_per_bank() <= idx_buf->address(),
        "chunk_start must not overlap the indices");
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

using namespace CMAKE_UNIQUE_NAMESPACE;

void SparseKvPlanDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    validate_runtime(attrs, args);
    const auto& idx = args.indices;
    TT_FATAL(idx.dtype() == DataType::UINT32 && idx.layout() == Layout::ROW_MAJOR, "indices must be UINT32 ROW_MAJOR");
    TT_FATAL(
        idx.padded_shape().rank() == 4 && idx.padded_shape()[0] == 1 && idx.padded_shape()[1] == 1,
        "indices must be [1, 1, rows, topk], got {}",
        idx.padded_shape());
    const uint32_t topk = idx.padded_shape()[3];
    TT_FATAL(topk % kPlanIdxAlign == 0, "sparse_kv_plan needs top-k {} to be a multiple of {}", topk, kPlanIdxAlign);
    // Every chip of the mesh owns a share of the cache.
    const uint32_t num_devices = idx.device()->shape().mesh_size();
    TT_FATAL(
        num_devices <= kPlanTableMaxDevices,
        "the plan table holds at most {} owners, got a {}-chip mesh",
        kPlanTableMaxDevices,
        num_devices);
    validate_stripe_chunk(attrs.stripe_chunk, attrs.max_rows);
    TT_FATAL(
        plan_word_ranks_fit(num_devices, attrs.stripe_chunk, attrs.max_rows),
        "sparse_kv_plan: stripe_chunk {} on {} chips overflows its 16-bit word ranks",
        attrs.stripe_chunk,
        num_devices);
    TT_FATAL(
        attrs.max_rows % kPlanChunkRows == 0,
        "sparse_kv_plan max_rows {} must be a multiple of {} (its reduce chunk)",
        attrs.max_rows,
        kPlanChunkRows);
    const uint32_t chunks = attrs.max_rows / kPlanChunkRows, cores = plan_cores(idx.device());
    TT_FATAL(
        cores >= idx.device()->shape().mesh_size(),
        "sparse_kv_plan needs a core per chip (core o builds owner o's slot), has {}",
        cores);
    TT_FATAL(
        tt::div_up(chunks, cores) <= kPlanMaxChunksPerCore,
        "sparse_kv_plan: {} chunks over {} cores exceed {} reduce chunks per core",
        chunks,
        cores,
        kPlanMaxChunksPerCore);
    TT_FATAL(
        !(attrs.chunk_start.has_value() && args.chunk_start_tensor.has_value()),
        "sparse_kv_plan takes chunk_start or chunk_start_tensor, not both");
    TT_FATAL(
        attrs.active_from == 0 || attrs.chunk_start.has_value() || args.chunk_start_tensor.has_value(),
        "sparse_kv_plan active_from needs chunk_start or chunk_start_tensor");
    if (args.chunk_start_tensor.has_value()) {
        const auto& start = *args.chunk_start_tensor;
        TT_FATAL(
            start.dtype() == DataType::UINT32 && start.logical_volume() == 1 &&
                start.memory_config().buffer_type() == BufferType::DRAM,
            "chunk_start must be a 1-element UINT32 DRAM tensor");
    }
}

void SparseKvPlanDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    validate_runtime(attrs, args);
}

ttsl::hash::hash_t SparseKvPlanDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    // A host chunk start is a runtime arg: only whether there is one, and in which form, shapes the program.
    return tt::tt_metal::operation::hash_operation<SparseKvPlanDeviceOperation>(
        attrs.stripe_chunk, attrs.max_rows, attrs.chunk_start.has_value(), attrs.active_from, attrs.table_only, args);
}

SparseKvPlanDeviceOperation::spec_return_value_t SparseKvPlanDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    const tt::tt_metal::TensorLayout rm(
        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{BufferType::DRAM});
    const uint32_t num_devices = args.indices.device()->shape().mesh_size();
    spec_return_value_t specs{tt::tt_metal::TensorSpec(
        Shape({1, 1, num_devices, inbox_slot_bytes(attrs.max_rows, attrs.stripe_chunk, num_devices) / 4}), rm)};
    if (!attrs.table_only) {
        specs.emplace_back(args.indices.logical_shape(), rm);
        specs.emplace_back(
            Shape({1, 1, 1 + attrs.max_rows / attrs.stripe_chunk, rank_table_page_words(attrs.stripe_chunk)}), rm);
    }
    return specs;
}

SparseKvPlanDeviceOperation::topology_return_value_t SparseKvPlanDeviceOperation::compute_output_topologies(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    // Each chip plans its own top-k: every output is per chip, like the indices.
    return topology_return_value_t(attrs.table_only ? 1 : 3, args.indices.tensor_topology());
}

SparseKvPlanDeviceOperation::tensor_return_value_t SparseKvPlanDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    auto specs = compute_output_specs(attrs, args);
    tensor_return_value_t outputs;
    for (const auto& spec : specs) {
        outputs.push_back(create_device_tensor(spec, args.indices.device()));
    }
    return outputs;
}

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch

namespace ttnn::prim {

std::vector<Tensor> sparse_kv_plan(
    const Tensor& indices,
    uint32_t stripe_chunk,
    uint32_t max_rows,
    std::optional<uint32_t> chunk_start,
    const std::optional<Tensor>& chunk_start_tensor,
    uint32_t active_from,
    bool table_only) {
    using Op = ttnn::operations::experimental::sparse_kv_dispatch::SparseKvPlanDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .stripe_chunk = stripe_chunk,
            .max_rows = max_rows,
            .chunk_start = chunk_start,
            .active_from = active_from,
            .table_only = table_only},
        Op::tensor_args_t{.indices = indices, .chunk_start_tensor = chunk_start_tensor});
}

}  // namespace ttnn::prim
