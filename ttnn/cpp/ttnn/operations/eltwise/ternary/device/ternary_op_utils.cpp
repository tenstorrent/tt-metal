// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ternary_op_utils.hpp"
#include <tt_stl/assert.hpp>

#include <fmt/core.h>
#include <fmt/format.h>
#include <unordered_map>

namespace ttnn::operations::ternary {

const std::optional<tt::tt_metal::ShardSpec>& get_shard_spec(const tt::tt_metal::TensorSpec& tensor_spec) {
    return tensor_spec.memory_config().shard_spec();
}

bool is_uneven(const tt::tt_metal::TensorSpec& t) {
    if (not t.memory_config().is_sharded()) {
        return false;
    }
    // An ND-sharded tensor has no 2D shard spec, so it cannot take the native L1 sharding path.
    if (not get_shard_spec(t).has_value()) {
        return true;
    }
    const auto& shape = t.padded_shape();
    const auto& shard = get_shard_spec(t)->shape;
    const auto rank = shape.rank();
    uint64_t volume_except_last = 1;
    for (int i = 0; i < static_cast<int>(rank) - 1; ++i) {
        volume_except_last *= shape[i];
    }
    return (volume_except_last % shard[0]) != 0 or (shape[-1] % shard[1]) != 0;
}

static bool has_empty_shards(const tt::tt_metal::TensorSpec& t, const tt::tt_metal::MemoryConfig& c) {
    using namespace tt::tt_metal;
    if (not c.shard_spec().has_value()) {
        return false;
    }
    const auto& shape = t.padded_shape();
    const auto& spec = *c.shard_spec();
    uint64_t volume_except_last = 1;
    for (int i = 0; i < static_cast<int>(shape.rank()) - 1; ++i) {
        volume_except_last *= shape[i];
    }
    const uint64_t shards_h = (volume_except_last + spec.shape[0] - 1) / spec.shape[0];
    const uint64_t shards_w = (shape[-1] + spec.shape[1] - 1) / spec.shape[1];
    uint64_t num_shards = shards_h * shards_w;
    if (c.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED) {
        num_shards = shards_h;
    } else if (c.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED) {
        num_shards = shards_w;
    }
    return num_shards < spec.grid.num_cores();
}

// Check based on input specs and output memory config (two tensors, same shape and memory config).
static bool is_native_L1_sharding(
    const tt::tt_metal::TensorSpec& a, const tt::tt_metal::TensorSpec& b, const tt::tt_metal::MemoryConfig& c) {
    using namespace tt::tt_metal;
    if (a.logical_shape() != b.logical_shape() || a.memory_config() != b.memory_config()) {
        return false;
    }
    if (is_uneven(a) || is_uneven(b)) {
        return false;
    }
    if (a.memory_config().buffer_type() == BufferType::DRAM || b.memory_config().buffer_type() == BufferType::DRAM ||
        c.buffer_type() == BufferType::DRAM) {
        return false;
    }
    // Check if output grid differs from input grids - if so, cannot use native sharding
    if (c.is_sharded() && c.shard_spec().has_value()) {
        const auto& out_grid = c.shard_spec()->grid;
        if (a.memory_config().is_sharded() && a.memory_config().shard_spec().has_value() &&
            a.memory_config().shard_spec()->grid != out_grid) {
            return false;
        }
        if (b.memory_config().is_sharded() && b.memory_config().shard_spec().has_value() &&
            b.memory_config().shard_spec()->grid != out_grid) {
            return false;
        }
    }
    if (a.memory_config().is_sharded() && a.memory_config().buffer_type() == BufferType::L1) {
        return true;
    }
    if (b.memory_config().is_sharded() && b.memory_config().buffer_type() == BufferType::L1) {
        return true;
    }
    if (c.is_sharded() && c.buffer_type() == BufferType::L1 && !has_empty_shards(a, c)) {
        return true;
    }
    return false;
}

bool is_native_L1_sharding(
    const tt::tt_metal::TensorSpec& predicate_spec,
    const std::optional<tt::tt_metal::TensorSpec>& true_spec,
    const std::optional<tt::tt_metal::TensorSpec>& false_spec,
    const tt::tt_metal::MemoryConfig& output_memory_config) {
    using namespace tt::tt_metal;
    if (!output_memory_config.is_sharded()) {
        return false;
    }
    // The native path writes 2D shards; an ND-sharded output without a 2D shard spec goes through TensorAccessor.
    if (!output_memory_config.shard_spec().has_value()) {
        return false;
    }
    // TST: predicate + false_spec
    if (!true_spec.has_value() && false_spec.has_value() && predicate_spec.memory_config().is_sharded()) {
        return is_native_L1_sharding(predicate_spec, *false_spec, output_memory_config);
    }
    // TTS: predicate + true_spec
    if (true_spec.has_value() && !false_spec.has_value() && predicate_spec.memory_config().is_sharded()) {
        return is_native_L1_sharding(predicate_spec, *true_spec, output_memory_config);
    }
    // TTT: all three specs present (identical shape and memory config)
    if (true_spec.has_value() && false_spec.has_value() &&
        predicate_spec.logical_shape() == true_spec->logical_shape() &&
        predicate_spec.logical_shape() == false_spec->logical_shape() &&
        predicate_spec.memory_config() == true_spec->memory_config() &&
        predicate_spec.memory_config() == false_spec->memory_config()) {
        if (is_uneven(predicate_spec) || is_uneven(*true_spec) || is_uneven(*false_spec)) {
            return false;
        }
        if (predicate_spec.memory_config().buffer_type() == BufferType::DRAM ||
            true_spec->memory_config().buffer_type() == BufferType::DRAM ||
            false_spec->memory_config().buffer_type() == BufferType::DRAM ||
            output_memory_config.buffer_type() == BufferType::DRAM) {
            return false;
        }
        // Check if output grid differs from input grids - if so, cannot use native sharding
        if (output_memory_config.shard_spec().has_value()) {
            const auto& out_grid = output_memory_config.shard_spec()->grid;
            if (predicate_spec.memory_config().is_sharded() &&
                predicate_spec.memory_config().shard_spec().has_value() &&
                predicate_spec.memory_config().shard_spec()->grid != out_grid) {
                return false;
            }
            if (true_spec->memory_config().is_sharded() && true_spec->memory_config().shard_spec().has_value() &&
                true_spec->memory_config().shard_spec()->grid != out_grid) {
                return false;
            }
            if (false_spec->memory_config().is_sharded() && false_spec->memory_config().shard_spec().has_value() &&
                false_spec->memory_config().shard_spec()->grid != out_grid) {
                return false;
            }
        }
        if (predicate_spec.memory_config().is_sharded() &&
            predicate_spec.memory_config().buffer_type() == BufferType::L1) {
            return true;
        }
        if (true_spec->memory_config().is_sharded() && true_spec->memory_config().buffer_type() == BufferType::L1) {
            return true;
        }
        if (false_spec->memory_config().is_sharded() && false_spec->memory_config().buffer_type() == BufferType::L1) {
            return true;
        }
        if (output_memory_config.buffer_type() == BufferType::L1 &&
            !has_empty_shards(predicate_spec, output_memory_config)) {
            return true;
        }
    }
    return false;
}

// Composite key for kernel lookup
struct KernelLookupKey {
    TernaryOpType op_type;
    TernaryVariant variant;
    TernaryBroadcastType broadcast_type;

    bool operator==(const KernelLookupKey& other) const {
        return op_type == other.op_type && variant == other.variant && broadcast_type == other.broadcast_type;
    }
};

// Hash function for KernelLookupKey
struct KernelLookupKeyHash {
    std::size_t operator()(const KernelLookupKey& key) const {
        // TernaryOpType (0-N) << 8 | TernaryVariant (0-3) << 4 | TernaryBroadcastType (0-7)
        return (static_cast<size_t>(key.op_type) << 8) | (static_cast<size_t>(key.variant) << 4) |
               static_cast<size_t>(key.broadcast_type);
    }
};

// Kernel configuration entry
struct KernelConfigEntry {
    KernelName reader_kernel;
    KernelName compute_kernel;
    KernelName writer_kernel;
};

// Common kernel configuration map for all ternary operations
// WHERE and LERP will use the same kernel structure, just with different compute defines
static const std::unordered_map<KernelLookupKey, KernelConfigEntry, KernelLookupKeyHash> kernel_config_map = {
    // TTT configurations for WHERE
    {{TernaryOpType::WHERE, TernaryVariant::TTT, TernaryBroadcastType::COL_BCAST},
     {KernelName::ReaderColBcastTTT, KernelName::ComputeBcastTTT, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::WHERE, TernaryVariant::TTT, TernaryBroadcastType::OUTER_BCAST},
     {KernelName::ReaderOuterBcastTTT, KernelName::ComputeNoBcastTTT, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::WHERE, TernaryVariant::TTT, TernaryBroadcastType::ROW_BCAST},
     {KernelName::ReaderRowBcastTTT, KernelName::ComputeNoBcastTTT, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::WHERE, TernaryVariant::TTT, TernaryBroadcastType::SCALAR_BCAST},
     {KernelName::ReaderScalarBcastTTT, KernelName::ComputeBcastTTT, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::WHERE, TernaryVariant::TTT, TernaryBroadcastType::NONE},
     {KernelName::ReaderNoBcastTTT, KernelName::ComputeNoBcastTTT, KernelName::WriterNoBcastTernary}},
    // TTT ROW_COL_BCAST for WHERE
    {{TernaryOpType::WHERE, TernaryVariant::TTT, TernaryBroadcastType::ROW_COL_BCAST},
     {KernelName::ReaderRowColBcastTTT, KernelName::ComputeBcastTTT, KernelName::WriterNoBcastTernary}},

    // TTS configurations for WHERE
    {{TernaryOpType::WHERE, TernaryVariant::TTS, TernaryBroadcastType::COL_BCAST},
     {KernelName::ReaderColBcastTTS, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::WHERE, TernaryVariant::TTS, TernaryBroadcastType::ROW_BCAST},
     {KernelName::ReaderRowBcastTTS, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::WHERE, TernaryVariant::TTS, TernaryBroadcastType::OUTER_BCAST},
     {KernelName::ReaderOuterBcastTTS, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::WHERE, TernaryVariant::TTS, TernaryBroadcastType::SCALAR_A_BCAST},
     {KernelName::ReaderScalarBcastTTS, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::WHERE, TernaryVariant::TTS, TernaryBroadcastType::SCALAR_B_BCAST},
     {KernelName::ReaderScalarBcastTTS, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::WHERE, TernaryVariant::TTS, TernaryBroadcastType::NONE},
     {KernelName::ReaderNoBcastTTS, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    // TTS ROW_COL_BCAST for WHERE
    {{TernaryOpType::WHERE, TernaryVariant::TTS, TernaryBroadcastType::ROW_COL_BCAST},
     {KernelName::ReaderRowColBcastTTS, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},

    // TST configurations for WHERE
    {{TernaryOpType::WHERE, TernaryVariant::TST, TernaryBroadcastType::COL_BCAST},
     {KernelName::ReaderColBcastTST, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::WHERE, TernaryVariant::TST, TernaryBroadcastType::ROW_BCAST},
     {KernelName::ReaderRowBcastTST, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::WHERE, TernaryVariant::TST, TernaryBroadcastType::OUTER_BCAST},
     {KernelName::ReaderOuterBcastTST, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::WHERE, TernaryVariant::TST, TernaryBroadcastType::SCALAR_A_BCAST},
     {KernelName::ReaderScalarBcastTST, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::WHERE, TernaryVariant::TST, TernaryBroadcastType::SCALAR_B_BCAST},
     {KernelName::ReaderScalarBcastTST, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::WHERE, TernaryVariant::TST, TernaryBroadcastType::NONE},
     {KernelName::ReaderNoBcastTST, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    // TST ROW_COL_BCAST for WHERE
    {{TernaryOpType::WHERE, TernaryVariant::TST, TernaryBroadcastType::ROW_COL_BCAST},
     {KernelName::ReaderRowColBcastTST, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},

    // TTT configurations for LERP - same kernels, different compute operation
    {{TernaryOpType::LERP, TernaryVariant::TTT, TernaryBroadcastType::COL_BCAST},
     {KernelName::ReaderColBcastTTT, KernelName::ComputeBcastTTT, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::LERP, TernaryVariant::TTT, TernaryBroadcastType::OUTER_BCAST},
     {KernelName::ReaderOuterBcastTTT, KernelName::ComputeNoBcastTTT, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::LERP, TernaryVariant::TTT, TernaryBroadcastType::ROW_BCAST},
     {KernelName::ReaderRowBcastTTT, KernelName::ComputeNoBcastTTT, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::LERP, TernaryVariant::TTT, TernaryBroadcastType::SCALAR_BCAST},
     {KernelName::ReaderScalarBcastTTT, KernelName::ComputeBcastTTT, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::LERP, TernaryVariant::TTT, TernaryBroadcastType::NONE},
     {KernelName::ReaderNoBcastTTT, KernelName::ComputeNoBcastTTT, KernelName::WriterNoBcastTernary}},
    // TTT ROW_COL_BCAST for LERP
    {{TernaryOpType::LERP, TernaryVariant::TTT, TernaryBroadcastType::ROW_COL_BCAST},
     {KernelName::ReaderRowColBcastTTT, KernelName::ComputeBcastTTT, KernelName::WriterNoBcastTernary}},

    // TTT configurations for ADDCMUL (shared addc_ops kernels)
    {{TernaryOpType::ADDCMUL, TernaryVariant::TTT, TernaryBroadcastType::NONE},
     {KernelName::ReaderNoBcastTTT, KernelName::ComputeNoBcastAddcOp, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::ADDCMUL, TernaryVariant::TTT, TernaryBroadcastType::OUTER_BCAST},
     {KernelName::ReaderOuterBcastTTT, KernelName::ComputeNoBcastAddcOp, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::ADDCMUL, TernaryVariant::TTT, TernaryBroadcastType::ROW_BCAST},
     {KernelName::ReaderRowBcastTTT, KernelName::ComputeNoBcastAddcOp, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::ADDCMUL, TernaryVariant::TTT, TernaryBroadcastType::SCALAR_BCAST},
     {KernelName::ReaderScalarBcastTTT, KernelName::ComputeBcastAddcOp, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::ADDCMUL, TernaryVariant::TTT, TernaryBroadcastType::COL_BCAST},
     {KernelName::ReaderColBcastTTT, KernelName::ComputeBcastAddcOp, KernelName::WriterNoBcastTernary}},
    // TTT ROW_COL_BCAST for ADDCMUL
    {{TernaryOpType::ADDCMUL, TernaryVariant::TTT, TernaryBroadcastType::ROW_COL_BCAST},
     {KernelName::ReaderRowColBcastTTT, KernelName::ComputeBcastAddcOp, KernelName::WriterNoBcastTernary}},

    // TTT configurations for ADDCDIV (shared addc_ops kernels)
    {{TernaryOpType::ADDCDIV, TernaryVariant::TTT, TernaryBroadcastType::NONE},
     {KernelName::ReaderNoBcastTTT, KernelName::ComputeNoBcastAddcOp, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::ADDCDIV, TernaryVariant::TTT, TernaryBroadcastType::OUTER_BCAST},
     {KernelName::ReaderOuterBcastTTT, KernelName::ComputeNoBcastAddcOp, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::ADDCDIV, TernaryVariant::TTT, TernaryBroadcastType::ROW_BCAST},
     {KernelName::ReaderRowBcastTTT, KernelName::ComputeNoBcastAddcOp, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::ADDCDIV, TernaryVariant::TTT, TernaryBroadcastType::SCALAR_BCAST},
     {KernelName::ReaderScalarBcastTTT, KernelName::ComputeBcastAddcOp, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::ADDCDIV, TernaryVariant::TTT, TernaryBroadcastType::COL_BCAST},
     {KernelName::ReaderColBcastTTT, KernelName::ComputeBcastAddcOp, KernelName::WriterNoBcastTernary}},
    // TTT ROW_COL_BCAST for ADDCDIV
    {{TernaryOpType::ADDCDIV, TernaryVariant::TTT, TernaryBroadcastType::ROW_COL_BCAST},
     {KernelName::ReaderRowColBcastTTT, KernelName::ComputeBcastAddcOp, KernelName::WriterNoBcastTernary}},

    // TTT configurations for SNAKE_BETA (reader handles H/outer bcast; compute is always NoBcast).
    {{TernaryOpType::SNAKE_BETA, TernaryVariant::TTT, TernaryBroadcastType::NONE},
     {KernelName::ReaderNoBcastTTT, KernelName::ComputeNoBcastTTT, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::SNAKE_BETA, TernaryVariant::TTT, TernaryBroadcastType::ROW_BCAST},
     {KernelName::ReaderRowBcastTTT, KernelName::ComputeNoBcastTTT, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::SNAKE_BETA, TernaryVariant::TTT, TernaryBroadcastType::OUTER_BCAST},
     {KernelName::ReaderOuterBcastTTT, KernelName::ComputeNoBcastTTT, KernelName::WriterNoBcastTernary}},

    // TTT configurations for MAC - same kernels as LERP, different compute operation
    {{TernaryOpType::MAC, TernaryVariant::TTT, TernaryBroadcastType::COL_BCAST},
     {KernelName::ReaderColBcastTTT, KernelName::ComputeBcastTTT, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::MAC, TernaryVariant::TTT, TernaryBroadcastType::OUTER_BCAST},
     {KernelName::ReaderOuterBcastTTT, KernelName::ComputeNoBcastTTT, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::MAC, TernaryVariant::TTT, TernaryBroadcastType::ROW_BCAST},
     {KernelName::ReaderRowBcastTTT, KernelName::ComputeNoBcastTTT, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::MAC, TernaryVariant::TTT, TernaryBroadcastType::SCALAR_BCAST},
     {KernelName::ReaderScalarBcastTTT, KernelName::ComputeBcastTTT, KernelName::WriterNoBcastTernary}},
    {{TernaryOpType::MAC, TernaryVariant::TTT, TernaryBroadcastType::NONE},
     {KernelName::ReaderNoBcastTTT, KernelName::ComputeNoBcastTTT, KernelName::WriterNoBcastTernary}},
    // TTT ROW_COL_BCAST for MAC
    {{TernaryOpType::MAC, TernaryVariant::TTT, TernaryBroadcastType::ROW_COL_BCAST},
     {KernelName::ReaderRowColBcastTTT, KernelName::ComputeBcastTTT, KernelName::WriterNoBcastTernary}},

    // TTS configurations for MAC (a * b + scalar) - reuse same kernels as WHERE/LERP TTS
    {{TernaryOpType::MAC, TernaryVariant::TTS, TernaryBroadcastType::COL_BCAST},
     {KernelName::ReaderColBcastTTS, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::MAC, TernaryVariant::TTS, TernaryBroadcastType::ROW_BCAST},
     {KernelName::ReaderRowBcastTTS, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::MAC, TernaryVariant::TTS, TernaryBroadcastType::OUTER_BCAST},
     {KernelName::ReaderOuterBcastTTS, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::MAC, TernaryVariant::TTS, TernaryBroadcastType::SCALAR_A_BCAST},
     {KernelName::ReaderScalarBcastTTS, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::MAC, TernaryVariant::TTS, TernaryBroadcastType::SCALAR_B_BCAST},
     {KernelName::ReaderScalarBcastTTS, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::MAC, TernaryVariant::TTS, TernaryBroadcastType::NONE},
     {KernelName::ReaderNoBcastTTS, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::MAC, TernaryVariant::TTS, TernaryBroadcastType::ROW_COL_BCAST},
     {KernelName::ReaderRowColBcastTTS, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},

    // TST configurations for MAC (a * scalar + c) - reuse same kernels as WHERE/LERP TST
    {{TernaryOpType::MAC, TernaryVariant::TST, TernaryBroadcastType::COL_BCAST},
     {KernelName::ReaderColBcastTST, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::MAC, TernaryVariant::TST, TernaryBroadcastType::ROW_BCAST},
     {KernelName::ReaderRowBcastTST, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::MAC, TernaryVariant::TST, TernaryBroadcastType::OUTER_BCAST},
     {KernelName::ReaderOuterBcastTST, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::MAC, TernaryVariant::TST, TernaryBroadcastType::SCALAR_A_BCAST},
     {KernelName::ReaderScalarBcastTST, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::MAC, TernaryVariant::TST, TernaryBroadcastType::SCALAR_B_BCAST},
     {KernelName::ReaderScalarBcastTST, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::MAC, TernaryVariant::TST, TernaryBroadcastType::NONE},
     {KernelName::ReaderNoBcastTST, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::MAC, TernaryVariant::TST, TernaryBroadcastType::ROW_COL_BCAST},
     {KernelName::ReaderRowColBcastTST, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},

    // TTS configurations for LERP
    {{TernaryOpType::LERP, TernaryVariant::TTS, TernaryBroadcastType::COL_BCAST},
     {KernelName::ReaderColBcastTTS, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::LERP, TernaryVariant::TTS, TernaryBroadcastType::ROW_BCAST},
     {KernelName::ReaderRowBcastTTS, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::LERP, TernaryVariant::TTS, TernaryBroadcastType::OUTER_BCAST},
     {KernelName::ReaderOuterBcastTTS, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::LERP, TernaryVariant::TTS, TernaryBroadcastType::SCALAR_A_BCAST},
     {KernelName::ReaderScalarBcastTTS, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::LERP, TernaryVariant::TTS, TernaryBroadcastType::SCALAR_B_BCAST},
     {KernelName::ReaderScalarBcastTTS, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},
    {{TernaryOpType::LERP, TernaryVariant::TTS, TernaryBroadcastType::NONE},
     {KernelName::ReaderNoBcastTTS, KernelName::ComputeNoBcastTTS_TST, KernelName::WriterNoBcast}},
    // TTS ROW_COL_BCAST for LERP
    {{TernaryOpType::LERP, TernaryVariant::TTS, TernaryBroadcastType::ROW_COL_BCAST},
     {KernelName::ReaderRowColBcastTTS, KernelName::ComputeBcastTTS_TST, KernelName::WriterNoBcast}},

};

TernaryKernelConfig::TernaryKernelConfig(
    TernaryOpType op_type, TernaryVariant ternary_variant, TernaryBroadcastType broadcast_type) {
    // Check for unsupported TSS variant
    if (ternary_variant == TernaryVariant::TSS) {
        TT_FATAL(false, "TSS variant is yet to be moved into Ternary Device Operation");
    }

    // Find matching configuration using O(1) hash map lookup
    KernelLookupKey key{op_type, ternary_variant, broadcast_type};
    auto it = kernel_config_map.find(key);
    if (it != kernel_config_map.end()) {
        reader_kernel = it->second.reader_kernel;
        compute_kernel = it->second.compute_kernel;
        writer_kernel = it->second.writer_kernel;
        return;
    }

    TT_FATAL(false, "Invalid ternary operation type, variant or broadcast type combination");
}

std::string get_kernel_file_path(KernelName kernel_name, bool is_fpu) {
    constexpr std::string_view root = "ttnn/cpp/ttnn/operations/eltwise/ternary/device/kernels";
    constexpr std::string_view dataflow = "{}/dataflow/{}";
    constexpr std::string_view compute = "{}/compute/{}";
    switch (kernel_name) {
        case KernelName::ReaderNoBcastTTT:
        case KernelName::ReaderOuterBcastTTT:
            return fmt::format(dataflow, root, "ternary_reader_nosubtilebcast_ttt.cpp");
        case KernelName::ReaderNoBcastTST:
        case KernelName::ReaderNoBcastTTS: return fmt::format(dataflow, root, "ternary_reader_nobcast_tst_tts.cpp");
        case KernelName::ReaderOuterBcastTTS:
        case KernelName::ReaderOuterBcastTST: return fmt::format(dataflow, root, "tst_tts_reader_outer_bcast.cpp");
        case KernelName::ReaderScalarBcastTTS:
        case KernelName::ReaderScalarBcastTST: return fmt::format(dataflow, root, "tst_tts_reader_scalar_bcast.cpp");
        case KernelName::ReaderScalarBcastTTT: return fmt::format(dataflow, root, "ternary_reader_scalar_ttt.cpp");
        case KernelName::ReaderColBcastTTT: return fmt::format(dataflow, root, "ternary_reader_colbcast_ttt.cpp");
        case KernelName::ReaderColBcastTTS:
        case KernelName::ReaderColBcastTST: return fmt::format(dataflow, root, "tts_tst_reader_col_bcast.cpp");
        case KernelName::ReaderRowBcastTTT: return fmt::format(dataflow, root, "ternary_reader_rowbcast_ttt.cpp");
        case KernelName::ReaderRowBcastTST:
        case KernelName::ReaderRowBcastTTS: return fmt::format(dataflow, root, "tts_tst_reader_row_bcast.cpp");
        case KernelName::ReaderRowColBcastTTT:
            return fmt::format(dataflow, root, "ternary_reader_row_col_bcast_ttt.cpp");
        case KernelName::ReaderRowColBcastTTS:
        case KernelName::ReaderRowColBcastTST: return fmt::format(dataflow, root, "tts_tst_reader_row_col_bcast.cpp");
        case KernelName::WriterNoBcastTernary:
        case KernelName::WriterNoBcast:
        case KernelName::WriterColBcastTTT: return fmt::format(dataflow, root, "ternary_writer_nobcast.cpp");
        case KernelName::ComputeNoBcastTTT: return fmt::format(compute, root, "ternary_sfpu_no_bcast_ttt.cpp");
        case KernelName::ComputeBcastTTT: return fmt::format(compute, root, "ternary_sfpu_col_scalar_bcast_ttt.cpp");
        case KernelName::ComputeRowBcastTTT: return fmt::format(compute, root, "ternary_sfpu_row_bcast_ttt.cpp");
        case KernelName::ComputeBcastTTS_TST:
            return fmt::format(compute, root, "ternary_sfpu_col_scalar_bcast_tts_tst.cpp");
        case KernelName::ComputeNoBcastTTS_TST: return fmt::format(compute, root, "ternary_sfpu_no_bcast_tts_tst.cpp");
        case KernelName::ComputeNoBcastAddcOp: return fmt::format(compute, root, "ternary_addc_ops_sfpu.cpp");
        case KernelName::ComputeBcastAddcOp: return fmt::format(compute, root, "ternary_addc_ops_sfpu_bcast.cpp");
        case KernelName::ComputeRowBcastAddcOp:
            return fmt::format(
                compute, root, is_fpu ? "ternary_addc_ops_fpu_rowbcast.cpp" : "ternary_addc_ops_sfpu.cpp");
        default: __builtin_unreachable();
    }
}

std::string override_addcmul_compute_kernel(KernelName kernel_name) {
    constexpr std::string_view root = "ttnn/cpp/ttnn/operations/eltwise/ternary/device/kernels";
    constexpr std::string_view compute = "{}/compute/{}";
    switch (kernel_name) {
        case KernelName::ComputeNoBcastAddcOp: return fmt::format(compute, root, "ternary_addcmul_int_sfpu.cpp");
        case KernelName::ComputeBcastAddcOp:
        case KernelName::ComputeRowBcastAddcOp: return fmt::format(compute, root, "ternary_addcmul_int_sfpu_bcast.cpp");
        default: __builtin_unreachable();
    }
}

std::map<std::string, std::string> get_addcmul_int_kernel_defines(DataType dtype) {
    TT_FATAL(
        dtype == DataType::INT32 || dtype == DataType::UINT32,
        "get_addcmul_int_kernel_defines: expected INT32 or UINT32, got {}",
        dtype);
    std::string fmt = (dtype == DataType::UINT32) ? "DataFormat::UInt32" : "DataFormat::Int32";
    return {{"ADDCMUL_DATA_FORMAT", fmt}};
}

inline uint32_t pack_scalar_runtime_arg_float(const float scalar, const DataType dtype) {
    if (dtype == DataType::INT32) {
        // float → int32 (truncate towards zero) → reinterpret bits as uint32.
        // bit_cast preserves the two's complement bit-pattern without any value conversion.
        //   6.0f  → static_cast<int32_t> →  6         → bit_cast → 0x00000006
        //  -6.0f  → static_cast<int32_t> → -6         → bit_cast → 0xFFFFFFFA
        return std::bit_cast<uint32_t>(static_cast<int32_t>(scalar));
    }
    if (dtype == DataType::UINT32) {
        // float → int64 → uint32 (mod 2^32).
        // A direct float → uint32 cast is UB in C++ for negative values, so we route
        // through int64 (which can represent all float values in the int32 range) and
        // then narrow to uint32 (C++ guarantees this is mod 2^32, always well-defined).
        //   6.0f  → static_cast<int64_t> →  6LL → static_cast<uint32_t> → 0x00000006
        //  -6.0f  → static_cast<int64_t> → -6LL → static_cast<uint32_t> → 0xFFFFFFFA
        return static_cast<uint32_t>(static_cast<int64_t>(scalar));
    }
    return std::bit_cast<uint32_t>(scalar);
}

uint32_t pack_scalar_runtime_arg(const ScalarVariant scalar, const DataType dtype) {
    return std::visit(
        [dtype](auto&& v) -> uint32_t {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, float>) {
                return pack_scalar_runtime_arg_float(v, dtype);
            } else {
                static_assert(std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t>);
                if (dtype == DataType::INT32 || dtype == DataType::UINT32) {
                    return std::bit_cast<uint32_t>(v);
                }
                return std::bit_cast<uint32_t>(static_cast<float>(v));
            }
        },
        scalar);
}

std::map<std::string, std::string> make_dataflow_defines(
    const DataType dtype, const DataType b_dtype, std::optional<DataType> c_dtype) {
    std::map<std::string, std::string> defines;
    // Dataflow defines for fill/broadcast compatibility
    if (dtype == DataType::FLOAT32) {
        defines["FILL_TILE_WITH_FIRST_COLUMN"] = "fill_tile_with_first_column";
        defines["FILL_TILE_WITH_FIRST_ROW"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT"] = "fill_tile_with_first_element<float>";
        defines["FILL_WITH_VALUE_FLOAT"] = "fill_with_val<1024, float>";
    } else if (dtype == DataType::INT32) {
        defines["FILL_TILE_WITH_FIRST_COLUMN"] = "fill_tile_with_first_column";
        defines["FILL_TILE_WITH_FIRST_ROW"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT"] = "fill_tile_with_first_element<int32_t>";
        defines["FILL_WITH_VALUE"] = "fill_with_val<1024, int32_t>";
    } else if (dtype == DataType::UINT32) {
        defines["FILL_TILE_WITH_FIRST_COLUMN"] = "fill_tile_with_first_column";
        defines["FILL_TILE_WITH_FIRST_ROW"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT"] = "fill_tile_with_first_element<uint32_t>";
        defines["FILL_WITH_VALUE"] = "fill_with_val<1024, uint32_t>";
    } else if (dtype == DataType::UINT8 || dtype == DataType::INT8) {
        defines["FILL_TILE_WITH_FIRST_COLUMN"] = "fill_tile_with_first_column_uint8";
        defines["FILL_TILE_WITH_FIRST_ROW"] = "fill_tile_with_first_row_uint8";
        defines["FILL_TILE_WITH_FIRST_ELEMENT"] = "fill_tile_with_first_element_uint8";
        defines["FILL_WITH_VALUE"] = "fill_with_val_bfloat16";
    } else if (dtype == DataType::BFLOAT8_B) {
        defines["FILL_TILE_WITH_FIRST_COLUMN"] = "fill_tile_with_first_column_bfp8";
        defines["FILL_TILE_WITH_FIRST_ROW"] = "fill_tile_with_first_row_bfp8";
        defines["FILL_TILE_WITH_FIRST_ELEMENT"] = "fill_tile_with_first_element_bfp8";
        defines["FILL_WITH_VALUE"] = "fill_with_val_bfloat16";
    } else if (dtype == DataType::BFLOAT4_B) {
        defines["FILL_TILE_WITH_FIRST_COLUMN"] = "fill_tile_with_first_column_bfp4";
        defines["FILL_TILE_WITH_FIRST_ROW"] = "fill_tile_with_first_row_bfp4";
        defines["FILL_TILE_WITH_FIRST_ELEMENT"] = "fill_tile_with_first_element_bfp4";
        defines["FILL_WITH_VALUE"] = "fill_with_val_bfloat16";
    } else {
        defines["FILL_TILE_WITH_FIRST_COLUMN"] = "fill_tile_with_first_column_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ROW"] = "fill_tile_with_first_row_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ELEMENT"] = "fill_tile_with_first_element_bfloat16";
        defines["FILL_WITH_VALUE"] = "fill_with_val_bfloat16";
    }

    // Add defines for second tensor (true tensor)
    if (b_dtype == DataType::FLOAT32) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element<float>";
        defines["FILL_WITH_VALUE_FLOAT_B"] = "fill_with_val<1024, float>";
    } else if (b_dtype == DataType::INT32) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element<int32_t>";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val<1024, int32_t>";
    } else if (b_dtype == DataType::UINT32) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element<uint32_t>";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val<1024, uint32_t>";
    } else if (b_dtype == DataType::UINT8 || b_dtype == DataType::INT8) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column_uint8";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row_uint8";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element_uint8";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val_bfloat16";
    } else if (b_dtype == DataType::BFLOAT8_B) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column_bfp8";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row_bfp8";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element_bfp8";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val_bfloat16";
    } else if (b_dtype == DataType::BFLOAT4_B) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column_bfp4";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row_bfp4";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element_bfp4";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val_bfloat16";
    } else {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element_bfloat16";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val_bfloat16";
    }
    // For TTT variant, Add defines for third tensor (false tensor)
    if (c_dtype.has_value()) {
        if (c_dtype == DataType::FLOAT32) {
            defines["FILL_TILE_WITH_FIRST_COLUMN_C"] = "fill_tile_with_first_column";
            defines["FILL_TILE_WITH_FIRST_ROW_C"] = "fill_tile_with_first_row";
            defines["FILL_TILE_WITH_FIRST_ELEMENT_C"] = "fill_tile_with_first_element<float>";
            defines["FILL_WITH_VALUE_FLOAT_C"] = "fill_with_val<1024, float>";
        } else if (c_dtype == DataType::INT32) {
            defines["FILL_TILE_WITH_FIRST_COLUMN_C"] = "fill_tile_with_first_column";
            defines["FILL_TILE_WITH_FIRST_ROW_C"] = "fill_tile_with_first_row";
            defines["FILL_TILE_WITH_FIRST_ELEMENT_C"] = "fill_tile_with_first_element<int32_t>";
            defines["FILL_WITH_VALUE_C"] = "fill_with_val<1024, int32_t>";
        } else if (c_dtype == DataType::UINT32) {
            defines["FILL_TILE_WITH_FIRST_COLUMN_C"] = "fill_tile_with_first_column";
            defines["FILL_TILE_WITH_FIRST_ROW_C"] = "fill_tile_with_first_row";
            defines["FILL_TILE_WITH_FIRST_ELEMENT_C"] = "fill_tile_with_first_element<uint32_t>";
            defines["FILL_WITH_VALUE_C"] = "fill_with_val<1024, uint32_t>";
        } else if (c_dtype == DataType::UINT8 || c_dtype == DataType::INT8) {
            defines["FILL_TILE_WITH_FIRST_COLUMN_C"] = "fill_tile_with_first_column_uint8";
            defines["FILL_TILE_WITH_FIRST_ROW_C"] = "fill_tile_with_first_row_uint8";
            defines["FILL_TILE_WITH_FIRST_ELEMENT_C"] = "fill_tile_with_first_element_uint8";
            defines["FILL_WITH_VALUE_C"] = "fill_with_val_bfloat16";
        } else if (c_dtype == DataType::BFLOAT8_B) {
            defines["FILL_TILE_WITH_FIRST_COLUMN_C"] = "fill_tile_with_first_column_bfp8";
            defines["FILL_TILE_WITH_FIRST_ROW_C"] = "fill_tile_with_first_row_bfp8";
            defines["FILL_TILE_WITH_FIRST_ELEMENT_C"] = "fill_tile_with_first_element_bfp8";
            defines["FILL_WITH_VALUE_C"] = "fill_with_val_bfloat16";
        } else if (c_dtype == DataType::BFLOAT4_B) {
            defines["FILL_TILE_WITH_FIRST_COLUMN_C"] = "fill_tile_with_first_column_bfp4";
            defines["FILL_TILE_WITH_FIRST_ROW_C"] = "fill_tile_with_first_row_bfp4";
            defines["FILL_TILE_WITH_FIRST_ELEMENT_C"] = "fill_tile_with_first_element_bfp4";
            defines["FILL_WITH_VALUE_C"] = "fill_with_val_bfloat16";
        } else {
            defines["FILL_TILE_WITH_FIRST_COLUMN_C"] = "fill_tile_with_first_column_bfloat16";
            defines["FILL_TILE_WITH_FIRST_ROW_C"] = "fill_tile_with_first_row_bfloat16";
            defines["FILL_TILE_WITH_FIRST_ELEMENT_C"] = "fill_tile_with_first_element_bfloat16";
            defines["FILL_WITH_VALUE_C"] = "fill_with_val_bfloat16";
        }
    }

    return defines;
}

std::map<std::string, std::string> get_compute_defines(
    TernaryOpType op_type, DataType dtype, const bool fast_interpolate) {
    std::map<std::string, std::string> defines;

    switch (op_type) {
        case TernaryOpType::WHERE:
            defines["TERNARY_SFPU_OP_INIT"] = "where_tile_init";
            if (dtype == DataType::FLOAT32) {
                defines["TERNARY_SFPU_OP_FUNC"] = "where_tile<DataFormat::Float32>";
            } else if (dtype == DataType::INT32) {
                defines["TERNARY_SFPU_OP_FUNC"] = "where_tile<DataFormat::Int32>";
            } else if (dtype == DataType::UINT32) {
                defines["TERNARY_SFPU_OP_FUNC"] = "where_tile<DataFormat::UInt32>";
            } else {
                defines["TERNARY_SFPU_OP_FUNC"] = "where_tile<DataFormat::Float16_b>";
            }
            break;
        case TernaryOpType::LERP:
            if (fast_interpolate) {
                defines["TERNARY_SFPU_OP_INIT"] = "lerp_tile_init<true>";
                defines["TERNARY_SFPU_OP_FUNC"] = (dtype == DataType::FLOAT32)
                                                      ? "lerp_tile<DataFormat::Float32, DST_ACCUM_MODE, true>"
                                                      : "lerp_tile<DataFormat::Float16_b, DST_ACCUM_MODE, true>";
            } else {
                defines["TERNARY_SFPU_OP_INIT"] = "lerp_tile_init";
                defines["TERNARY_SFPU_OP_FUNC"] = (dtype == DataType::FLOAT32) ? "lerp_tile<DataFormat::Float32>"
                                                                               : "lerp_tile<DataFormat::Float16_b>";
            }
            break;
        case TernaryOpType::ADDCMUL:
            defines["TERNARY_SFPU_OP_INIT"] = "addcmul_tile_init";
            defines["TERNARY_SFPU_OP_FUNC"] = (dtype == DataType::FLOAT32) ? "addcmul_tile<DataFormat::Float32>"
                                                                           : "addcmul_tile<DataFormat::Float16_b>";
            break;
        case TernaryOpType::ADDCDIV:
            defines["TERNARY_SFPU_OP_INIT"] = "addcdiv_tile_init";
            defines["TERNARY_SFPU_OP_FUNC"] = (dtype == DataType::FLOAT32) ? "addcdiv_tile<DataFormat::Float32>"
                                                                           : "addcdiv_tile<DataFormat::Float16_b>";
            break;
        case TernaryOpType::SNAKE_BETA:
            defines["TERNARY_SFPU_OP_INIT"] = "snake_beta_tile_init";
            defines["TERNARY_SFPU_OP_FUNC"] = (dtype == DataType::FLOAT32) ? "snake_beta_tile<DataFormat::Float32>"
                                                                           : "snake_beta_tile<DataFormat::Float16_b>";
            break;
        case TernaryOpType::MAC:
            defines["TERNARY_SFPU_OP_INIT"] = (dtype == DataType::FLOAT32) ? "mac_tile_init<DataFormat::Float32>"
                                                                          : "mac_tile_init<DataFormat::Float16_b>";
            defines["TERNARY_SFPU_OP_FUNC"] =
                (dtype == DataType::FLOAT32) ? "mac_tile<DataFormat::Float32>" : "mac_tile<DataFormat::Float16_b>";
            break;
        default: TT_FATAL(false, "Unsupported ternary operation type");
    }

    return defines;
}

namespace {

// Size a broadcast dimension takes: the extent that is not 1, which may be 0.
// Taking the max instead would turn an empty dimension broadcast against 1 into 1.
template <typename... Dims>
uint32_t broadcast_dim(Dims... dims) {
    uint32_t out = 1;
    ((out = (dims != 1) ? static_cast<uint32_t>(dims) : out), ...);
    return out;
}

}  // namespace

// 2-tensor broadcast compatibility (used by both TTS and TST variants)
// For TTS: checks predicate vs true tensor (false is scalar)
// For TST: checks predicate vs false tensor (true is scalar)
TernaryBroadcastType get_broadcast_type(const ttnn::Shape& predicate_shape, const ttnn::Shape& tensor_shape) {
    // Check for exact match
    if (predicate_shape == tensor_shape) {
        return TernaryBroadcastType::NONE;
    }

    bool same_width = (predicate_shape[-1] == tensor_shape[-1]);
    bool same_height = (predicate_shape[-2] == tensor_shape[-2]);

    log_debug(
        tt::LogOp,
        "2-tensor broadcast detection - predicate shape: {}, tensor shape: {}",
        predicate_shape,
        tensor_shape);
    log_debug(tt::LogOp, "same_width: {}, same_height: {}", same_width, same_height);

    // Check for outer broadcast first: if last two dimensions match exactly,
    // it's outer broadcast (broadcasting in dimensions beyond -2)
    if (same_height && same_width) {
        log_debug(tt::LogOp, "Detected OUTER_BCAST for 2-tensor case");
        return TernaryBroadcastType::OUTER_BCAST;
    }

    // Multi-dimensional ROW and COL broadcast is not supported for now
    if (!same_height && !same_width) {
        // Get last dimension sizes
        auto pred_w = predicate_shape[-1];
        auto b_w = tensor_shape[-1];

        auto pred_h = predicate_shape[-2];  // height (second-to-last dimension)
        auto b_h = tensor_shape[-2];

        auto bcast_h = broadcast_dim(pred_h, b_h);
        auto bcast_w = broadcast_dim(pred_w, b_w);
        bool pred_row_bcast = (pred_h == 1 && bcast_h != 1);
        bool b_row_bcast = (b_h == 1 && bcast_h != 1);
        bool pred_col_bcast = (pred_w == 1 && bcast_w != 1);
        bool b_col_bcast = (b_w == 1 && bcast_w != 1);

        if (b_row_bcast && b_col_bcast) {
            return TernaryBroadcastType::SCALAR_B_BCAST;
        }

        if (pred_row_bcast && pred_col_bcast) {
            return TernaryBroadcastType::SCALAR_A_BCAST;
        }

        bool is_pred_row = (pred_row_bcast && !pred_col_bcast);
        bool is_pred_col = (!pred_row_bcast && pred_col_bcast);
        bool is_b_row = (b_row_bcast && !b_col_bcast);
        bool is_b_col = (!b_row_bcast && b_col_bcast);
        bool is_pred_full = (pred_h == bcast_h && pred_w == bcast_w);
        bool is_b_full = (b_h == bcast_h && b_w == bcast_w);

        bool pred_ok = is_pred_row || is_pred_col || is_pred_full;
        bool b_ok = is_b_row || is_b_col || is_b_full;

        if (pred_ok && b_ok) {
            return TernaryBroadcastType::ROW_COL_BCAST;
        }

        return TernaryBroadcastType::INVALID_BCAST;
    }

    // Get dimension sizes
    auto pred_w = predicate_shape[-1];
    auto tensor_w = tensor_shape[-1];
    auto pred_h = predicate_shape[-2];
    auto tensor_h = tensor_shape[-2];

    if (!same_width) {
        // Check for column broadcast patterns (width dimension differs, heights same)
        auto bcast_w = broadcast_dim(pred_w, tensor_w);
        bool pred_col_broadcasted = (pred_w == 1 && bcast_w != 1);
        bool tensor_col_broadcasted = (tensor_w == 1 && bcast_w != 1);

        // Column broadcast case: at least one tensor is broadcasting in width and heights are same
        if ((pred_col_broadcasted || tensor_col_broadcasted) && same_height) {
            // TTS and TST support column broadcast
            log_debug(tt::LogOp, "2-tensor case detected column broadcast");
            return TernaryBroadcastType::COL_BCAST;
        }
    }

    // Check for row broadcast patterns (height dimension differs)
    if (!same_height) {
        // Check for row broadcast patterns: at least one tensor is broadcasting in height and widths are same
        auto bcast_h = broadcast_dim(pred_h, tensor_h);
        bool pred_row_broadcasted = (pred_h == 1 && bcast_h != 1);
        bool tensor_row_broadcasted = (tensor_h == 1 && bcast_h != 1);

        log_debug(
            tt::LogOp,
            "2-tensor row broadcast check: pred_h={}, tensor_h={}, same_width={}, pred_row_broadcasted={}, "
            "tensor_row_broadcasted={}",
            pred_h,
            tensor_h,
            same_width,
            pred_row_broadcasted,
            tensor_row_broadcasted);

        // Row broadcast case: at least one tensor is broadcasting in height and widths are same
        if ((pred_row_broadcasted || tensor_row_broadcasted) && same_width) {
            // TTS and TST now support row broadcast
            log_debug(tt::LogOp, "2-tensor row broadcast detected for TTS/TST");
            return TernaryBroadcastType::ROW_BCAST;
        }
    }

    // If we reach here, no valid broadcast pattern was found
    return TernaryBroadcastType::INVALID_BCAST;
}

TernaryBroadcastType get_broadcast_type(
    const ttnn::Shape& predicate_shape, const ttnn::Shape& true_shape, const ttnn::Shape& false_shape) {
    // Check for column broadcast pattern:
    // Examples: (1,1,32,32), (1,1,32,1), (1,1,32,32) or (1,1,32,1), (1,1,32,1), (1,1,32,32)
    // Column broadcast means one or more tensors have last dimension = 1 while at least one has full width
    if ((predicate_shape == true_shape) && (predicate_shape == false_shape)) {
        return TernaryBroadcastType::NONE;
    }

    bool same_width = (predicate_shape[-1] == true_shape[-1]) && (predicate_shape[-1] == false_shape[-1]);
    bool same_height = (predicate_shape[-2] == true_shape[-2]) && (predicate_shape[-2] == false_shape[-2]);

    // Check for outer broadcast: same height and width
    if (same_height && same_width) {
        return TernaryBroadcastType::OUTER_BCAST;
    }

    // Multi-dimensional mixed ROW and COL broadcast (i.e., cases where both height and width require broadcasting in
    // different tensors)
    if (!same_height && !same_width) {
        // Get last dimension sizes
        auto pred_w = predicate_shape[-1];
        auto true_w = true_shape[-1];
        auto false_w = false_shape[-1];

        auto pred_h = predicate_shape[-2];
        auto true_h = true_shape[-2];
        auto false_h = false_shape[-2];

        auto bcast_h = broadcast_dim(pred_h, true_h, false_h);
        auto bcast_w = broadcast_dim(pred_w, true_w, false_w);

        bool pred_row_bcast = (pred_h == 1 && bcast_h != 1);
        bool true_row_bcast = (true_h == 1 && bcast_h != 1);
        bool false_row_bcast = (false_h == 1 && bcast_h != 1);

        bool pred_col_bcast = (pred_w == 1 && bcast_w != 1);
        bool true_col_bcast = (true_w == 1 && bcast_w != 1);
        bool false_col_bcast = (false_w == 1 && bcast_w != 1);

        bool is_pred_scalar = (pred_row_bcast && pred_col_bcast);
        bool is_true_scalar = (true_row_bcast && true_col_bcast);
        bool is_false_scalar = (false_row_bcast && false_col_bcast);

        bool is_pred_non_bcast = (pred_h == bcast_h && pred_w == bcast_w);
        bool is_true_non_bcast = (true_h == bcast_h && true_w == bcast_w);
        bool is_false_non_bcast = (false_h == bcast_h && false_w == bcast_w);

        if ((is_pred_scalar || is_pred_non_bcast) && (is_true_scalar || is_true_non_bcast) &&
            (is_false_scalar || is_false_non_bcast)) {
            return TernaryBroadcastType::SCALAR_BCAST;
        }

        // Mixed row+col broadcast: each tensor is one of scalar(1,1), row(1,W), col(H,1), or full(H,W)
        bool is_pred_row = (pred_row_bcast && !pred_col_bcast);
        bool is_pred_col = (!pred_row_bcast && pred_col_bcast);
        bool is_true_row = (true_row_bcast && !true_col_bcast);
        bool is_true_col = (!true_row_bcast && true_col_bcast);
        bool is_false_row = (false_row_bcast && !false_col_bcast);
        bool is_false_col = (!false_row_bcast && false_col_bcast);

        bool pred_valid = is_pred_scalar || is_pred_non_bcast || is_pred_row || is_pred_col;
        bool true_valid = is_true_scalar || is_true_non_bcast || is_true_row || is_true_col;
        bool false_valid = is_false_scalar || is_false_non_bcast || is_false_row || is_false_col;

        if (pred_valid && true_valid && false_valid) {
            return TernaryBroadcastType::ROW_COL_BCAST;
        }

        return TernaryBroadcastType::INVALID_BCAST;
    }

    // Get last dimension sizes
    auto pred_w = predicate_shape[-1];
    auto true_w = true_shape[-1];
    auto false_w = false_shape[-1];

    auto pred_h = predicate_shape[-2];  // height (second-to-last dimension)
    auto true_h = true_shape[-2];
    auto false_h = false_shape[-2];

    if (!same_height) {
        // Check for row broadcast patterns first (height dimension differs)
        auto bcast_h = broadcast_dim(pred_h, true_h, false_h);
        bool pred_row_broadcasted = (pred_h == 1 && bcast_h != 1);
        bool true_row_broadcasted = (true_h == 1 && bcast_h != 1);
        bool false_row_broadcasted = (false_h == 1 && bcast_h != 1);

        // Row broadcast case: at least one tensor is broadcasting in height and widths are same
        if ((pred_row_broadcasted || true_row_broadcasted || false_row_broadcasted) &&
            (pred_w == true_w && pred_w == false_w)) {
            return TernaryBroadcastType::ROW_BCAST;
        }
    }

    if (!same_width) {
        // Check for column broadcast patterns (width dimension differs, heights same)
        auto bcast_w = broadcast_dim(pred_w, true_w, false_w);
        bool pred_col_broadcasted = (pred_w == 1 && bcast_w != 1);
        bool true_col_broadcasted = (true_w == 1 && bcast_w != 1);
        bool false_col_broadcasted = (false_w == 1 && bcast_w != 1);

        // Column broadcast case: at least one tensor is broadcasting in width and heights are same
        if ((pred_col_broadcasted || true_col_broadcasted || false_col_broadcasted) &&
            (pred_h == true_h && pred_h == false_h)) {
            return TernaryBroadcastType::COL_BCAST;
        }
    }

    return TernaryBroadcastType::INVALID_BCAST;
}

ttnn::Shape compute_broadcasted_output_ternary(
    const ttnn::Shape& a_shape, const ttnn::Shape& b_shape, const ttnn::Shape& c_shape) {
    const int rank_a = a_shape.rank();
    const int rank_b = b_shape.rank();
    const int rank_c = c_shape.rank();
    const int largest_rank = std::max({rank_a, rank_b, rank_c});

    ttsl::SmallVector<uint32_t> output_shape(largest_rank, 1);

    for (int i = -1; i >= -largest_rank; --i) {
        auto dim_a = (i >= -rank_a) ? a_shape[i] : 1;
        auto dim_b = (i >= -rank_b) ? b_shape[i] : 1;
        auto dim_c = (i >= -rank_c) ? c_shape[i] : 1;

        const uint32_t out_dim = broadcast_dim(dim_a, dim_b, dim_c);
        const bool compatible =
            (dim_a == 1 || dim_a == out_dim) && (dim_b == 1 || dim_b == out_dim) && (dim_c == 1 || dim_c == out_dim);

        TT_FATAL(
            compatible,
            "Broadcasting rule violation at dimension index {} (output rank {}), dim a: {}, dim b: {}, dim c: {}",
            i,
            largest_rank,
            dim_a,
            dim_b,
            dim_c);

        if (i <= -7) {
            TT_FATAL(
                dim_a == dim_b && dim_b == dim_c,
                "Broadcasting rule violation for rank >= 7 at dimension index {} (output rank {}). "
                "Broadcast is supported up to rank 6. dim a: {}, dim b: {}, dim c: {}",
                i,
                largest_rank,
                dim_a,
                dim_b,
                dim_c);
        }

        output_shape[i + largest_rank] = out_dim;
    }
    return ttnn::Shape(output_shape);
}

tt::tt_metal::ShardSpec adjust_to_shape(
    const tt::tt_metal::ShardSpec& shard_spec, const ttnn::Shape& from_shape, const ttnn::Shape& to_shape) {
    auto ret = shard_spec;

    // Calculate volume of all dimensions EXCEPT the last (width)
    // This is the "collapsed height" for sharding purposes
    uint32_t from_volume_except_width = 1;
    uint32_t to_volume_except_width = 1;

    // Each shape over its own rank: the two can differ in rank, and a shared left-aligned loop would
    // fold the shorter shape's width into its height volume.
    for (int i = 0; i < static_cast<int>(from_shape.rank()) - 1; ++i) {
        from_volume_except_width *= from_shape[i];
    }
    for (int i = 0; i < static_cast<int>(to_shape.rank()) - 1; ++i) {
        to_volume_except_width *= to_shape[i];
    }

    // Get width dimensions
    uint32_t from_width = from_shape[-1];
    uint32_t to_width = to_shape[-1];

    // Adjust shard shape based on full volume ratios
    TT_FATAL(from_volume_except_width > 0, "Invalid from_shape: volume is zero");
    TT_FATAL(from_width > 0, "Invalid from_shape: width dimension is zero");
    ret.shape[0] = std::max((ret.shape[0] * to_volume_except_width) / from_volume_except_width, 32u);
    ret.shape[1] = std::max((ret.shape[1] * to_width) / from_width, 32u);
    return ret;
}

tt::tt_metal::MemoryConfig compute_mem_config_actual(
    const Tensor& input_tensor, const ttnn::Shape& output_logical_shape) {
    // An ND_SHARDED config has no 2D shard spec to adjust; its nd_shard_spec applies to any shape as is.
    if (!input_tensor.memory_config().shard_spec().has_value()) {
        return input_tensor.memory_config();
    }
    const auto& padded_a_shape = input_tensor.padded_shape();
    const auto& padded_out_shape =
        input_tensor.tensor_spec().tensor_layout().compute_padded_shape(output_logical_shape);
    auto adjusted_shard_spec =
        adjust_to_shape(*input_tensor.memory_config().shard_spec(), padded_a_shape, padded_out_shape);
    return tt::tt_metal::MemoryConfig(
        input_tensor.memory_config().memory_layout(), input_tensor.memory_config().buffer_type(), adjusted_shard_spec);
}

}  // namespace ttnn::operations::ternary
