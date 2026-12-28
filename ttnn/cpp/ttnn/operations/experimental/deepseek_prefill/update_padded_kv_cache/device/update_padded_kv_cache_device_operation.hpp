// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/mesh_device_operation_adapter.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache {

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
        // The cores the program may run on (every worker core when unset): a sub-device's, beside other work.
        std::optional<tt::tt_metal::CoreRangeSet> sub_core_grids;
        // BF16 keys clamped and rounded to BFP4 (hashed).
        std::optional<float> key_limit;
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
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using topology_return_value_t = std::vector<tt::tt_metal::TensorTopology>;

    struct ProgramFactory {
        static tt::tt_metal::ProgramDescriptor create_descriptor(
            const operation_attributes_t& args,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& output,
            const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
    };

    // Minimal operation-shaped helper so the descriptor factory can be adapted into a mesh workload.
    struct DescriptorAdapterOperation {
        using operation_attributes_t = UpdatePaddedKvCacheDeviceOperation::operation_attributes_t;
        using tensor_args_t = UpdatePaddedKvCacheDeviceOperation::tensor_args_t;
        using spec_return_value_t = UpdatePaddedKvCacheDeviceOperation::spec_return_value_t;
        using tensor_return_value_t = UpdatePaddedKvCacheDeviceOperation::tensor_return_value_t;
    };

    // Wraps the ProgramDescriptor factory so the default adapter patches buffer bindings on cache
    // hits, and override_runtime_arguments additionally patches the per-call common runtime args the
    // buffer-binding fast path would leave stale: the slot_idx/kv_actual_global tensors' raw DRAM
    // addresses (metadata path) or slot_idx/kv_actual_global scalars (scalar path).
    struct MeshWorkloadFactory {
        using descriptor_adapter_t = ttnn::device_operation::MeshDeviceOperationAdapter<
            DescriptorAdapterOperation>::DescriptorMeshWorkloadAdapter<ProgramFactory>;
        using cached_mesh_workload_t = typename descriptor_adapter_t::cached_mesh_workload_t;

        static cached_mesh_workload_t create_mesh_workload(
            const operation_attributes_t& args,
            const ttnn::MeshCoordinateRangeSet& tensor_coords,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& output);

        static void override_runtime_arguments(
            cached_mesh_workload_t& cached_workload,
            const operation_attributes_t& args,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& output);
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

struct WriteSlidingWindowKvCacheDeviceOperation {
    struct operation_attributes_t {
        uint32_t slot_idx;          // scalar path only
        uint32_t kv_actual_global;  // scalar path only
        uint32_t valid_global;      // scalar path only
        uint32_t layer_idx;
        uint32_t num_layers;
        uint32_t sp_factor;
    };

    struct tensor_args_t {
        const Tensor& cache;
        const Tensor& input;
        // Optional, all three present together on the METADATA (traceable) path.
        std::optional<Tensor> slot_idx;
        std::optional<Tensor> kv_actual_global;
        std::optional<Tensor> valid_global;
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using topology_return_value_t = std::vector<tt::tt_metal::TensorTopology>;

    struct ProgramFactory {
        static tt::tt_metal::ProgramDescriptor create_descriptor(
            const operation_attributes_t& args,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& output,
            const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
    };

    struct DescriptorAdapterOperation {
        using operation_attributes_t = WriteSlidingWindowKvCacheDeviceOperation::operation_attributes_t;
        using tensor_args_t = WriteSlidingWindowKvCacheDeviceOperation::tensor_args_t;
        using spec_return_value_t = WriteSlidingWindowKvCacheDeviceOperation::spec_return_value_t;
        using tensor_return_value_t = WriteSlidingWindowKvCacheDeviceOperation::tensor_return_value_t;
    };

    struct MeshWorkloadFactory {
        using descriptor_adapter_t = ttnn::device_operation::MeshDeviceOperationAdapter<
            DescriptorAdapterOperation>::DescriptorMeshWorkloadAdapter<ProgramFactory>;
        using cached_mesh_workload_t = typename descriptor_adapter_t::cached_mesh_workload_t;

        static cached_mesh_workload_t create_mesh_workload(
            const operation_attributes_t& args,
            const ttnn::MeshCoordinateRangeSet& tensor_coords,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& output);

        static void override_runtime_arguments(
            cached_mesh_workload_t& cached_workload,
            const operation_attributes_t& args,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& output);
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

}  // namespace ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache

namespace ttnn::prim {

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
    uint32_t input_row_offset = 0,
    std::optional<uint32_t> input_rows = std::nullopt,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids = std::nullopt,
    std::optional<float> key_limit = std::nullopt);

ttnn::Tensor write_sliding_window_kv_cache(
    const ttnn::Tensor& cache,
    const ttnn::Tensor& input,
    const std::optional<ttnn::Tensor>& slot_idx_tensor,
    const std::optional<ttnn::Tensor>& kv_actual_global_tensor,
    const std::optional<ttnn::Tensor>& valid_global_tensor,
    uint32_t slot_idx,
    uint32_t kv_actual_global,
    uint32_t valid_global,
    uint32_t layer_idx,
    uint32_t num_layers,
    uint32_t sp_factor);

}  // namespace ttnn::prim
