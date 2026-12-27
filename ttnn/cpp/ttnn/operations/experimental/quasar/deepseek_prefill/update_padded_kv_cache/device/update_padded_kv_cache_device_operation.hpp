// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::quasar::deepseek_prefill::update_padded_kv_cache {

struct UpdatePaddedKvCacheDeviceOperation {
    struct operation_attributes_t {
        // Cache slot is linearized as users-outer, layers-inner:
        //   batch_idx = slot_idx * num_layers + layer_idx
        // layer_idx is hashed (structural): it takes only num_layers distinct values, so one cached
        // program per layer is reused across users and chunks.
        //
        // `slot_idx` and `kv_actual_global` are the per-call values for the SCALAR path (used only
        // when `tensor_args.slot_idx`/`kv_actual_global` are empty). They are common runtime args
        // patched on cache hits, so they stay out of the program hash. On the METADATA path they are
        // unused (left 0) and the writer kernel reads them on-device from the per-element metadata
        // tensors instead — keeping the per-request values off the host dispatch path so the op is
        // traceable.
        uint32_t slot_idx;          // scalar path only
        uint32_t kv_actual_global;  // scalar path only
        uint32_t layer_idx;
        uint32_t num_layers;
        // Named mesh axis for the legacy SP cache, or nullopt when sequence shards span the
        // complete 2D mesh in canonical row-major coordinate order.
        std::optional<uint32_t> cluster_axis;
        // Optional write clamp, SCALAR path only (the metadata path uses the tensor below): the end of
        // this chunk's real tokens. Set, only the page-rows holding them are written, so a chunk whose
        // pad window runs past the cache end is legal. Presence is hashed; the value is a runtime arg.
        std::optional<uint32_t> valid_global;
        // KV dedup: second axis to also shard the cache across. The input stays TP-replicated and each chip
        // persists only its own 1/tp window; the axes linearize to one block-cyclic axis of size sp*tp.
        std::optional<uint32_t> tp_axis;
        // Input row window (tokens, multiples of 32): write rows [input_row_offset, input_row_offset +
        // input_rows) of every head of `input`, as if that slice were the input. Lets a batched prefill
        // step write each request's KV from the stacked input without a slice. input_rows is hashed; the
        // offset is a runtime arg. nullopt input_rows = every row from the offset on.
        uint32_t input_row_offset = 0;
        std::optional<uint32_t> input_rows;
    };

    struct tensor_args_t {
        const Tensor& cache;
        const Tensor& input;
        // Optional, present together on the METADATA path: two 1-element uint32 DRAM tensors,
        // replicated across the mesh ([1,1,1,1], ROW_MAJOR). `slot_idx` holds the user slot;
        // `kv_actual_global` holds the prior valid global KV length in tokens (tile-aligned). The
        // writer kernel reads element [0] of each on-device (traceable path). When both are empty, the
        // op uses the scalar `slot_idx`/`kv_actual_global` attributes instead.
        std::optional<Tensor> slot_idx;
        std::optional<Tensor> kv_actual_global;
        // Optional, METADATA path only: 1-element uint32 valid_global (= actual_end). Same clamp.
        std::optional<Tensor> valid_global;
        // Optional tiled BF16 RoPE input: fuse packing and untilization into the row-major cache write.
        std::optional<Tensor> rope;
        // Optional FP32 scales: selects mixed-field ROW_MAJOR FP8 packing.
        std::optional<Tensor> scales;
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using topology_return_value_t = std::vector<tt::tt_metal::TensorTopology>;

    // One program per range; each device's linear_coord is a per-device run arg. A cache hit refreshes every
    // tensor binding and the per-call common runtime args: the slot_idx/kv_actual_global/valid_global scalars
    // (scalar path) and the input row window's offset.
    struct MeshWorkloadFactory {
        static constexpr bool uses_per_device_run_args = true;
        static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
            const operation_attributes_t& args,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& output,
            const ttnn::MeshCoordinateRangeSet& tensor_coords);

        static ttnn::device_operation::RangeRunArgs override_runtime_arguments(
            const operation_attributes_t& args,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& output,
            const ttnn::MeshCoordinateRange& range);
    };

    using program_factory_t = std::variant<MeshWorkloadFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static topology_return_value_t compute_output_topologies(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::update_padded_kv_cache

namespace ttnn::prim::qsr {

// Unified primitive. The tensor operands select the path: both set -> traceable on-device read
// (slot_idx/kv_actual_global scalars ignored, pass 0); both empty -> scalar path using the
// slot_idx/kv_actual_global scalars.
ttnn::Tensor update_padded_kv_cache(
    const ttnn::Tensor& cache,
    const ttnn::Tensor& input,
    const std::optional<ttnn::Tensor>& slot_idx_tensor,
    const std::optional<ttnn::Tensor>& kv_actual_global_tensor,
    uint32_t slot_idx,
    uint32_t kv_actual_global,
    uint32_t layer_idx,
    uint32_t num_layers,
    std::optional<uint32_t> cluster_axis,
    const std::optional<ttnn::Tensor>& valid_global_tensor = std::nullopt,
    std::optional<uint32_t> valid_global = std::nullopt,
    std::optional<uint32_t> tp_axis = std::nullopt,
    const std::optional<ttnn::Tensor>& rope = std::nullopt,
    const std::optional<ttnn::Tensor>& scales = std::nullopt,
    uint32_t input_row_offset = 0,
    std::optional<uint32_t> input_rows = std::nullopt);

}  // namespace ttnn::prim::qsr
