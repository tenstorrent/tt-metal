// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operations/transformer/sdpa/device/sparse_sdpa_msa_device_operation_types.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/core.hpp"
#include <optional>
#include <variant>
#include <vector>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/experimental/program_descriptor_patching.hpp>
#include "ttnn/distributed/types.hpp"

namespace ttnn::prim {

struct SparseSDPAMsaOperation {
    using operation_attributes_t = SparseSDPAMsaParams;
    using tensor_args_t = SparseSDPAMsaInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct SparseSDPAMsaProgramFactory {
        // The MeshCoordinate overload opts this op into per-coordinate program creation, so each device bakes
        // its own causal geometry (see compute_causal_geometry). Without it the mesh adapter builds one
        // program for the whole device range and every rank shares rank 0's offset.
        static tt::tt_metal::ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs,
            const tensor_args_t& t,
            tensor_return_value_t& output,
            const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);

        // Cache-hit re-apply of all per-dispatch state (buffer addresses, per-core K/V offsets, group strides,
        // causal chunk_start), since the hash excludes interleaved K/V T and cache_batch_idx. See the .cpp.
        static void override_runtime_arguments(
            tt::tt_metal::Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& t,
            tensor_return_value_t& tensor_return_value,
            const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
    };

    using program_factory_t = std::variant<SparseSDPAMsaProgramFactory>;

    // Runtime-arg slots, named so create_descriptor's emplace order and override_runtime_arguments'
    // in-place writes reference the same symbols instead of agreeing on bare positions.
    enum ReaderArg : uint32_t {
        kReaderQAddr,
        kReaderKAddr,
        kReaderVAddr,
        kReaderIdxAddr,
        kReaderWorkStart,
        kReaderWorkCount,
        kReaderKBatchOffset,
        kReaderVBatchOffset,
        kReaderKGroupStride,
        kReaderVGroupStride,
        kReaderChunkStart,
        kReaderStraddleRow,
        kReaderStraddleJump,
        kReaderArgCount,
    };
    enum WriterArg : uint32_t {
        kWriterOutAddr,
        kWriterWorkStart,
        kWriterWorkCount,
        kWriterKAddr,
        kWriterVAddr,
        kWriterKBatchOffset,
        kWriterVBatchOffset,
        kWriterKGroupStride,
        kWriterVGroupStride,
        kWriterArgCount,
    };
    enum ComputeArg : uint32_t { kComputeWorkStart, kComputeWorkCount, kComputeArgCount };

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // Re-checks invariants excluded from the program hash, such as interleaved K/V length and cache_batch_idx.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    // Per-device causal geometry, in rows: the global position of this device's query row 0, plus the
    // straddle (query rows >= straddle_row sit straddle_jump positions further along; jump 0 = none).
    struct CausalGeometry {
        uint32_t chunk_start = 0;
        uint32_t straddle_row = 0;
        uint32_t straddle_jump = 0;
    };
    // Block-cyclic cache + cluster_axis (the SP-sharded chunked-prefill cache read): the rotation-exact
    // geometry of the update_padded_kv_cache writer, shared with indexer_score so the diagonal-block mask and
    // the indexer's selection agree on every query's position, including mid-slab (non-chunk-aligned) starts.
    // Otherwise the linear chunk_start_idx + rank*S along cluster_axis (rank from the coordinate; 0 on a single
    // device). All zeros when non-causal.
    static CausalGeometry compute_causal_geometry(
        const operation_attributes_t& attrs,
        const tensor_args_t& t,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);

    // Work split plus every scalar compute_program_hash excludes: interleaved K/V T and batch slots, n_kv,
    // cache_batch_idx, chunk_start_idx/cluster_axis. Single-sourced so create_descriptor (miss-bake) and
    // override_runtime_arguments (hit-patch) write the same values and cannot drift.
    struct DispatchArgs {
        tt::tt_metal::CoreCoord grid;  // per-core arg order: core i == {i % grid.x, i / grid.x}
        uint32_t num_cores = 0;
        uint32_t base_work = 0;  // total_work = S * n_kv over num_cores; the first `extra` cores take one more
        uint32_t extra = 0;
        uint32_t k_batch_tile_offset = 0;
        uint32_t v_batch_tile_offset = 0;
        uint32_t k_group_tile_stride = 0;
        uint32_t v_group_tile_stride = 0;
        CausalGeometry causal;
    };
    static DispatchArgs compute_dispatch_args(
        const operation_attributes_t& attrs,
        const tensor_args_t& t,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);

    // Kernel geometry every circular-buffer size and compile-time argument derives from; computed once per call
    // and passed to recipe_layout / resolve_kv_cache_slots so the hash and the factory see the same values.
    struct Geometry {
        uint32_t H_logical = 0, H = 0, S = 0, topk = 0, n_kv = 0, d = 0, v_dim = 0;
        uint32_t DHt = 0, vDHt = 0, Skt = 0, Sqt = 0, k_tiles_per_block = 0, v_tiles_per_block = 0;
        uint32_t k_tile_bytes = 0, v_tile_bytes = 0, q_row_bytes = 0, idx_row_bytes = 0;
        tt::DataFormat k_df = tt::DataFormat::Invalid, v_df = tt::DataFormat::Invalid;
        tt::DataFormat q_rm_df = tt::DataFormat::Invalid, q_in_df = tt::DataFormat::Invalid;
        tt::DataFormat out_df = tt::DataFormat::Invalid;
        bool q_is_fp8 = false;
    };
    static Geometry derive_kernel_geometry(const operation_attributes_t& attrs, const tensor_args_t& t);

    // The recipe layout of a call (sparse_sdpa_msa_program_factory.cpp): the recipe compute CBs
    // (recipe_compute_program) with the K / V CBs holding one block each, or the block cache's slots, the dataflow CBs
    // (sparse_sdpa_msa_common.hpp recipe_cb), and the recipe compute kernel (named arguments, defines, config). The
    // cache sizing budgets against it.
    static tt::tt_metal::ProgramDescriptor recipe_layout(
        const operation_attributes_t& attrs, const tensor_args_t& t, const Geometry& g, uint32_t kv_cache_slots);
    // Q tile rows compute processes per token: the head tiles, padded where the recipe needs an even count.
    static uint32_t compute_q_tiles(const operation_attributes_t& attrs, const Geometry& g);
    // Bytes of a message-CB page holding `words` u32: CB FIFO pointers count 16-byte words and the NoC lands the
    // records on L1-aligned addresses, so a page is rounded up to the larger of the two.
    static uint32_t message_page_bytes(uint32_t words, uint32_t l1_alignment);

    // Sizes the block cache from the current L1; sparse_sdpa_msa() calls it once per invocation. Off returns the
    // zero plan without deriving the geometry.
    static uint32_t resolve_kv_cache_slots(const operation_attributes_t& attrs, const tensor_args_t& t);
};

Tensor sparse_sdpa_msa(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& indices,
    float scale,
    uint32_t block_size,
    transformer::SDPAPrecision precision,
    std::optional<uint32_t> cache_batch_idx = std::nullopt,
    std::optional<uint32_t> chunk_start_idx = std::nullopt,
    std::optional<uint32_t> cluster_axis = std::nullopt,
    std::optional<BlockCyclicLayout> block_cyclic = std::nullopt,
    bool enable_kv_block_cache = false);

}  // namespace ttnn::prim
