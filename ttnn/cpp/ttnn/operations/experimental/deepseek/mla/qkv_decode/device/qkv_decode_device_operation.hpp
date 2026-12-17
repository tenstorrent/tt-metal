// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include <variant>

#include "ttnn/distributed/types.hpp"

#include "ttnn/tensor/tensor.hpp"
#include "qkv_decode_device_operation_types.hpp"

namespace ttnn::operations::experimental::deepseek::mla::qkv_decode {

// A weight held L1 WIDTH_SHARDED over the op's whole grid, each core's shard the tiles that core multiplies, in the
// order its compute reads them (w_qkv_a, w_q_b, w_uk; see the factory's core roles). The core's circular buffer is
// placed on its shard, so the weight is neither read nor copied:
//   w_q_b  [q_lora, n_cores * t_q * 32]: [w_q_b | idx_wq_b], zero-padded; core i's shard its t_q q tiles
//          [i * t_q, (i + 1) * t_q) (t_q = ceil(q + indexer query tiles / n_cores)). idx_wq_b is then not read.
//   w_uk   [1, 1, nope, n_cores * t_a * 32]: W_uk_cat zero-padded; core i's shard its t_a q_lat tiles.
//   w_qkv_a (one phase-1 column per core) [rows, n_cores * 32]: core i's shard its column's K range [k0, k1) in rows
//          [0, k1 - k0) -- with qkv_a_split and K split ks ways, core c * ks + s holds rows [s * k_piece, ...) of the
//          chip's column c (rows = k_piece * 32; the chip's slice is ceil(row tiles / ring) columns).
inline bool is_core_sharded_weight(const Tensor& t) {
    return t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr &&
           t.buffer()->buffer_type() == tt::tt_metal::BufferType::L1 &&
           t.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED;
}

struct QkvDecodeDeviceOperation {
    using operation_attributes_t = qkv_decode::operation_attributes_t;
    using tensor_args_t = qkv_decode::tensor_args_t;
    using spec_return_value_t = qkv_decode::spec_return_value_t;
    using tensor_return_value_t = qkv_decode::tensor_return_value_t;

    // One program per chip coordinate: the fused indexer's fabric gather (idx_gather) depends on the chip's ring
    // position and fabric neighbours, and needs a cross-chip semaphore; without it every chip runs the same program.
    struct WorkloadFactory {
        static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const ttnn::MeshCoordinateRangeSet& tensor_coords);
    };
    using program_factory_t = std::variant<WorkloadFactory>;
    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return WorkloadFactory{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::experimental::deepseek::mla::qkv_decode
