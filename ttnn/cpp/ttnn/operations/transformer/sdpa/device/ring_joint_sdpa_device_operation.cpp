// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_device_operation.hpp"
#include "ttnn/operations/common/hash_without_rows.hpp"
#include "ttnn/operations/transformer/sdpa/device/recipe/sdpa_recipe_program.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/device_operation.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <variant>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/device.hpp"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/mesh_ring_plan.hpp"
#include "ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/ring_attention_all_gather_async_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/ring_joint_chain_layout.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/ring_mla_geometry.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/sliding_window_work_plan.hpp"
#include "ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_device_operation_types.hpp"
#include "ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_program_factory.hpp"
#include "ttnn/operations/transformer/sdpa/device/sdpa_perf_model.hpp"
#include "ttnn/tensor/types.hpp"

using namespace tt::tt_metal;

namespace ttnn::prim {

using namespace experimental::ccl;

namespace {

namespace ring_joint = ttnn::operations::transformer::sdpa::ring_joint;

uint32_t sliding_halo_token_count(uint32_t sliding_window_size, uint32_t k_chunk_size) {
    return ring_joint::chunked_sliding_halo_tile_rows(
               sliding_window_size, tt::constants::TILE_HEIGHT, k_chunk_size / tt::constants::TILE_HEIGHT) *
           tt::constants::TILE_HEIGHT;
}

bool is_replicated_across_complete_mesh(const Tensor& tensor) {
    const auto& topology = tensor.tensor_topology();
    const auto& distribution_shape = topology.distribution_shape();
    const auto& placements = topology.placements();
    return tensor.device() != nullptr && distribution_shape.mesh_size() == tensor.device()->shape().mesh_size() &&
           placements.size() == distribution_shape.dims() &&
           std::all_of(placements.begin(), placements.end(), [](const auto& placement) {
               return std::holds_alternative<tt::tt_metal::distributed::MeshMapperConfig::Replicate>(placement);
           });
}

// Chunked causal prefill does not have the same valid-pair geometry as a full causal
// Sq x Sk attention window. A new Q chunk attends to all prior K/V tokens as a full
// rectangle, then attends to its own chunk causally as a triangle:
//
//   valid_pairs_global = q_chunk * prefix_k + q_chunk * (q_chunk + 1) / 2
//
// Ring-joint shards Q rows across the ring, while every shard still sees the same
// global K prefix, so each device models 1 / ring_size of the global valid pairs.
// The generic SDPA causal model uses Sq * Sk / 2, which undercounts late chunked
// prefill chunks where most work is the prefix rectangle.
int compute_chunked_causal_sdpa_ideal_cycles(
    uint32_t batch_size,
    uint32_t num_heads_q,
    uint32_t q_global,
    uint32_t prefix_k_global,
    uint32_t ring_size,
    uint32_t DH,
    uint32_t DV,
    tt::tt_metal::MathFidelity math_fidelity,
    int num_cores) {
    if (ring_size == 0 || num_cores <= 0 || q_global == 0) {
        return 0;
    }

    const double q = static_cast<double>(q_global);
    const double prefix_k = static_cast<double>(prefix_k_global);
    const double valid_pairs_per_device = (q * prefix_k + (q * (q + 1.0) / 2.0)) / static_cast<double>(ring_size);
    return operations::transformer::sdpa::compute_sdpa_ideal_cycles_for_valid_pairs(
        batch_size, num_heads_q, valid_pairs_per_device, DH, DV, math_fidelity, num_cores);
}

int compute_sliding_window_sdpa_ideal_cycles(
    uint32_t batch_size,
    uint32_t num_heads_q,
    uint32_t q_rows_per_device,
    uint32_t ring_size,
    uint32_t q_global_start,
    uint32_t window_size,
    uint32_t DH,
    uint32_t DV,
    tt::tt_metal::MathFidelity math_fidelity,
    int num_cores) {
    if (ring_size == 0 || num_cores <= 0 || q_rows_per_device == 0 || window_size == 0) {
        return 0;
    }

    const uint64_t global_q_rows = static_cast<uint64_t>(q_rows_per_device) * ring_size;
    const auto valid_pair_prefix = [window_size](uint64_t q_end) -> double {
        const uint64_t ramp_rows = std::min<uint64_t>(q_end, window_size);
        const double ramp_pairs = static_cast<double>(ramp_rows) * static_cast<double>(ramp_rows + 1) / 2.0;
        const double steady_pairs = static_cast<double>(q_end - ramp_rows) * static_cast<double>(window_size);
        return ramp_pairs + steady_pairs;
    };
    const double valid_pairs_global =
        valid_pair_prefix(static_cast<uint64_t>(q_global_start) + global_q_rows) - valid_pair_prefix(q_global_start);
    const double valid_pairs_per_device = valid_pairs_global / static_cast<double>(ring_size);
    return operations::transformer::sdpa::compute_sdpa_ideal_cycles_for_valid_pairs(
        batch_size, num_heads_q, valid_pairs_per_device, DH, DV, math_fidelity, num_cores);
}

void validate_ring_joint_all_gather_on_program_cache_miss(
    const ttnn::experimental::prim::RingAttentionAllGatherAsyncParams& operation_attributes,
    const ttnn::experimental::prim::RingAttentionAllGatherAsyncInputs& tensor_args,
    // Single-slot gather writes one cache slot to gathered slot 0, so allow a batch-1 output.
    bool allow_single_slot_output,
    std::optional<uint32_t> compact_gather_dim_minimum) {
    const auto& input_tensors = tensor_args.input_tensor;
    TT_FATAL(
        !input_tensors.empty(), "Error, Input tensor size should be greater than 0 but has {}", input_tensors.size());
    TT_FATAL(input_tensors[0].is_allocated(), "Input tensor 0 must be allocated in buffers on device");

    const auto dtype = input_tensors[0].dtype();
    const auto page_size = input_tensors[0].mesh_buffer().page_size();
    for (size_t i = 0; i < input_tensors.size(); ++i) {
        const auto& input_tensor = input_tensors[i];

        TT_FATAL(input_tensor.layout() == Layout::TILE, "Input tensor {} must be tiled", i);
        TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Input tensor {} must be on device", i);
        TT_FATAL(input_tensor.is_allocated(), "Input tensor {} must be allocated in buffers on device", i);
        TT_FATAL(
            input_tensor.dtype() == dtype,
            "All input tensors must have the same dtype. Input tensor {} has dtype {} but expected {}",
            i,
            input_tensor.dtype(),
            dtype);
        TT_FATAL(
            input_tensor.mesh_buffer().page_size() == page_size,
            "All input tensors must have the same page size. Input tensor {} has page size {} but expected {}",
            i,
            input_tensor.mesh_buffer().page_size(),
            page_size);
    }

    TT_FATAL(
        operation_attributes.num_links > 0,
        "Error, num_links should be more than 0 but has {}",
        operation_attributes.num_links);

    const auto& output_tensors = tensor_args.persistent_output_buffer;
    if (!output_tensors.empty()) {
        TT_FATAL(
            output_tensors.size() == input_tensors.size(),
            "Number of output tensors ({}) must match number of input tensors ({})",
            output_tensors.size(),
            input_tensors.size());

        for (size_t i = 0; i < output_tensors.size(); ++i) {
            TT_FATAL(output_tensors[i].has_value(), "RingJointSDPA requires persistent all-gather output tensor {}", i);
            const auto& output_tensor = output_tensors[i].value();

            TT_FATAL(output_tensor.layout() == Layout::TILE, "Output tensor {} must be tiled", i);
            TT_FATAL(output_tensor.storage_type() == StorageType::DEVICE, "Output tensor {} must be on device", i);
            TT_FATAL(output_tensor.is_allocated(), "Output tensor {} must be allocated in buffers on device", i);
            TT_FATAL(
                output_tensor.dtype() == dtype,
                "Output tensor {} dtype should match input tensors but has {}",
                i,
                output_tensor.dtype());
            TT_FATAL(
                output_tensor.mesh_buffer().page_size() == page_size,
                "Output tensor {} page size should match input tensors but has {}",
                i,
                output_tensor.mesh_buffer().page_size());
            TT_FATAL(
                output_tensor.memory_config() == operation_attributes.output_mem_config,
                "Output tensor {} memory config should match output_mem_config",
                i);

            auto output_shape = output_tensor.logical_shape();
            auto expected_output_shape = input_tensors[i].logical_shape();
            expected_output_shape[operation_attributes.dim] *= operation_attributes.ring_size;
            for (int d = 0; d < static_cast<int>(output_shape.rank()); ++d) {
                if (d == operation_attributes.dim) {
                    const uint32_t minimum =
                        compact_gather_dim_minimum.value_or(static_cast<uint32_t>(expected_output_shape[d]));
                    TT_FATAL(
                        output_shape[d] >= minimum,
                        "Output tensor {} gather dim {} too small: got {}, expected >= {}",
                        i,
                        d,
                        output_shape[d],
                        minimum);
                } else if (allow_single_slot_output && d == 0) {
                    // Single-slot gather targets gathered slot 0: batch-1 expected, full-batch also ok.
                    TT_FATAL(
                        output_shape[d] == 1 || output_shape[d] == expected_output_shape[d],
                        "Output tensor {} batch dim must be 1 (single-slot gather) or {}: got {}",
                        i,
                        expected_output_shape[d],
                        output_shape[d]);
                } else {
                    TT_FATAL(
                        output_shape[d] == expected_output_shape[d],
                        "Output tensor {} non-gather dim {} mismatch: got {}, expected {}",
                        i,
                        d,
                        output_shape[d],
                        expected_output_shape[d]);
                }
            }
        }
    }
}

void validate_metadata_tensors(const RingJointSDPAInputs& tensor_args, uint32_t kv_stripe_split) {
    TT_FATAL(
        tensor_args.slot_id.has_value() == tensor_args.kv_actual_isl.has_value(),
        "metadata tensors slot_id and kv_actual_isl_tensor must be supplied together, or neither supplied");

    TT_FATAL(
        !tensor_args.has_kv_valid_end() || tensor_args.kv_pad_from_metadata(kv_stripe_split),
        "kv_valid_end_tensor requires the slot_id / kv_actual_isl metadata path with chunked-shaped prefill "
        "(Q.seq < K.seq or kv_stripe_split > 1)");

    if (!tensor_args.slot_id.has_value()) {
        return;
    }

    const auto validate_metadata_tensor = [&tensor_args](const Tensor& tensor, const char* name) {
        TT_FATAL(tensor.storage_type() == StorageType::DEVICE, "{} must be on device", name);
        TT_FATAL(tensor.is_allocated(), "{} must be allocated on device", name);
        TT_FATAL(tensor.device() == tensor_args.input_q.device(), "{} must be on the same device as Q", name);
        TT_FATAL(tensor.dtype() == DataType::UINT32, "{} must have UINT32 dtype", name);
        TT_FATAL(tensor.layout() == Layout::ROW_MAJOR, "{} must use ROW_MAJOR layout", name);
        TT_FATAL(tensor.logical_volume() == 1, "{} must contain exactly one element", name);
        TT_FATAL(
            tensor.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM, "{} must be stored in DRAM", name);
    };

    validate_metadata_tensor(tensor_args.slot_id.value(), "slot_id");
    validate_metadata_tensor(tensor_args.kv_actual_isl.value(), "kv_actual_isl_tensor");
    if (tensor_args.has_kv_valid_end()) {
        validate_metadata_tensor(tensor_args.kv_valid_end.value(), "kv_valid_end_tensor");
    }
}

// Everything the program hash does not key, so it runs on every dispatch (miss and hit): the host scalars
// kv_cache_batch_idx / logical_n / kv_actual_isl, the host/tensor exclusivity, and the (user, layer) fold bounds.
void validate_runtime_patched_scalars(const RingJointSDPAParams& args, const RingJointSDPAInputs& tensor_args) {
    // With both forms present the host logical_n would still bound the all-gather (min with the on-device length)
    // while SDPA reads the tensor's length, so a shorter host value leaves SDPA reading pages never gathered.
    TT_FATAL(
        !(tensor_args.has_metadata() && (args.kv_cache_batch_idx.has_value() || args.kv_actual_isl.has_value())),
        "metadata tensors replace the host kv_cache_batch_idx / kv_actual_isl; pass one form, not both");
    if (indexed_kv_cache_active(args, tensor_args)) {
        // The cache batch, slot * kv_cache_num_layers + kv_cache_layer_idx on both paths, is used as a DRAM offset;
        // the two host factors are bounded here, slot_id[0] is clamped on device.
        const auto K_cache_batch = tensor_args.input_k.logical_shape()[0];
        const auto V_cache_batch =
            tensor_args.input_v.has_value() ? tensor_args.input_v->logical_shape()[0] : K_cache_batch;
        TT_FATAL(args.kv_cache_num_layers > 0, "kv_cache_num_layers must be greater than zero");
        TT_FATAL(
            args.kv_cache_layer_idx < args.kv_cache_num_layers,
            "kv_cache_layer_idx={} must be less than kv_cache_num_layers={}",
            args.kv_cache_layer_idx,
            args.kv_cache_num_layers);
        TT_FATAL(
            K_cache_batch % args.kv_cache_num_layers == 0 && V_cache_batch % args.kv_cache_num_layers == 0,
            "KV cache batch (K={}, V={}) must be divisible by kv_cache_num_layers={}",
            K_cache_batch,
            V_cache_batch,
            args.kv_cache_num_layers);
        if (args.has_indexed_kv_cache()) {
            const auto cache_batch_idx = args.cache_batch_idx().value();
            TT_FATAL(
                cache_batch_idx < K_cache_batch && cache_batch_idx < V_cache_batch,
                "cache batch {} (kv_cache_batch_idx={} * kv_cache_num_layers={} + kv_cache_layer_idx={}) is outside "
                "the KV cache batch (K={}, V={})",
                cache_batch_idx,
                args.kv_cache_batch_idx.value(),
                args.kv_cache_num_layers,
                args.kv_cache_layer_idx,
                K_cache_batch,
                V_cache_batch);
        }
    }

    if (args.kv_stripe_split > 1) {
        const uint64_t capacity = static_cast<uint64_t>(tensor_args.local_kv_seq_len()) * args.ring_size;
        TT_FATAL(
            args.logical_n <= capacity,
            "logical_n must not exceed input KV capacity (local KV seq * ring_size). Got logical_n={}, capacity={}",
            args.logical_n,
            capacity);
        if (!kv_pad_rotation_active(args, tensor_args)) {
            const uint64_t chunk = static_cast<uint64_t>(tensor_args.input_q.logical_shape()[2]) * args.q_ring_size();
            TT_FATAL(
                args.logical_n >= chunk && args.logical_n % chunk == 0,
                "Split KV without actual ISL requires logical_n to be a positive multiple of the Q chunk "
                "(local Q seq * Q shard count). Got logical_n={}, chunk={}",
                args.logical_n,
                chunk);
        }
    }

    if (args.has_kv_pad_rotation()) {
        const auto N_local_q = tensor_args.input_q.logical_shape()[2];
        const auto N_local_kv = tensor_args.local_kv_seq_len();
        const auto kv_actual_isl = args.kv_actual_isl.value();
        TT_FATAL(
            args.logical_n >= kv_actual_isl,
            "logical_n must be >= kv_actual_isl. Got logical_n={}, kv_actual_isl={}",
            args.logical_n,
            kv_actual_isl);
        const auto new_actual_isl = args.logical_n - kv_actual_isl;
        const auto chunk_capacity = N_local_q * args.q_ring_size();
        const auto cache_capacity = N_local_kv * args.ring_size;
        TT_FATAL(
            kv_actual_isl % tt::constants::TILE_HEIGHT == 0 && new_actual_isl % tt::constants::TILE_HEIGHT == 0,
            "KV-pad-aware rotation currently requires tile-aligned lengths. Got kv_actual_isl={}, "
            "new_actual_isl={} (logical_n - kv_actual_isl), TILE_HEIGHT={}",
            kv_actual_isl,
            new_actual_isl,
            tt::constants::TILE_HEIGHT);
        TT_FATAL(
            new_actual_isl > 0,
            "KV-pad-aware rotation requires at least one valid token in the current chunk. Got kv_actual_isl={}, "
            "logical_n={}",
            kv_actual_isl,
            args.logical_n);
        if (args.circular_kv_cache) {
            // Circular sliding KV: logical_n legitimately exceeds the physical capacity — the cache
            // keeps only the newest chunk-group slabs (chunk group g in local slab g % n_slabs).
            // Whole slabs are already required by the rotation checks; the per-dispatch alignment
            // (logical_n on a ring-group boundary, one group per chunk) by the chunked sliding block.
            TT_FATAL(
                tensor_args.kv_slab_count() >= 2,
                "circular_kv_cache needs >= 2 slabs (current chunk + predecessor window slab). Got {}",
                tensor_args.kv_slab_count());
        } else {
            TT_FATAL(
                args.logical_n <= cache_capacity,
                "KV-pad-aware rotation logical_n exceeds physical K/V cache capacity. Got logical_n={}, "
                "cache capacity={}",
                args.logical_n,
                cache_capacity);
        }
        TT_FATAL(
            new_actual_isl <= chunk_capacity,
            "KV-pad-aware rotation expects current valid Q to fit in one fixed chunk. Got new_actual_isl={}, "
            "chunk capacity={}",
            new_actual_isl,
            chunk_capacity);
    }

    if (args.has_sliding_window() && tensor_args.is_chunked(args.kv_stripe_split) &&
        (!kv_pad_rotation_active(args, tensor_args) || args.circular_kv_cache)) {
        const auto q_group_size = tensor_args.input_q.logical_shape()[2] * args.ring_size;
        // One complete group is enough: at logical_n == q_group_size device 0 clips its
        // window at token 0 and devices 1..R-1 consume predecessors within that group.
        // Below one group build_sliding_q_work_plan is empty, so the reader would not push
        // Q and compute would wait forever.
        TT_FATAL(
            args.logical_n >= q_group_size,
            "Chunked sliding attention requires at least one complete Q group. Got logical_n={}, group size={}",
            args.logical_n,
            q_group_size);
        TT_FATAL(
            args.logical_n % q_group_size == 0,
            "Chunked sliding attention requires logical_n to end on a complete ring-group boundary. Got "
            "logical_n={}, group size={}",
            args.logical_n,
            q_group_size);
        if (args.has_kv_pad_rotation()) {
            TT_FATAL(
                args.logical_n - args.kv_actual_isl.value() == q_group_size,
                "Chunked sliding KV-pad rotation requires the new Q chunk to fill exactly one ring group");
        }
    }
    if (args.has_sliding_window() && kv_pad_rotation_active(args, tensor_args)) {
        const uint32_t local = tensor_args.input_q.logical_shape()[2];
        // Live metadata is checked against the halo capacity by every device consumer.
        const bool needs_two =
            args.has_kv_pad_rotation() &&
            ring_joint::chunked_q_wraps(args.kv_actual_isl.value(), args.logical_n, local, args.ring_size);
        const uint32_t halo = sliding_halo_token_count(args.sliding_window_size.value(), args.get_k_chunk_size());
        TT_FATAL(
            tensor_args.gathered_k.logical_shape()[2] >= halo * (needs_two ? 2 : 1),
            "Sliding attention requires one predecessor-halo slot, or two when scalar Q wraps");
    }
}

// The feature set dynamic_local_n serves: non-chunked MHA or grouped GQA with a separate V, causal only when
// unbalanced, and nothing that bakes the length into host-built structure. Scalar and presence checks only, so it
// runs on every cache hit too.
void validate_dynamic_local_n(const RingJointSDPAParams& args, const RingJointSDPAInputs& tensor_args) {
    const bool has_joint_tensors =
        tensor_args.joint_q.has_value() || tensor_args.joint_k.has_value() || tensor_args.joint_v.has_value();
    TT_FATAL(
        tensor_args.has_logical_n_tensor(),
        "dynamic_local_n requires logical_n as a device tensor (the kernels derive the masks from it)");
    // Balanced causal compiles the zigzag parity and the straddle chunk per length.
    TT_FATAL(!args.is_balanced && !args.is_cross, "dynamic_local_n does not support balanced or cross attention");
    TT_FATAL(!has_joint_tensors, "dynamic_local_n does not support joint tensors");
    TT_FATAL(!args.v_heads_in_row, "dynamic_local_n is not supported with v_heads_in_row");
    TT_FATAL(
        tensor_args.input_v.has_value() && !tensor_args.has_latent_v() && !tensor_args.attention_sink.has_value(),
        "dynamic_local_n requires a separate V tensor and no attention sink");
    TT_FATAL(
        args.kv_stripe_split == 1 && !args.has_sliding_window() && !tensor_args.has_metadata() &&
            !args.has_kv_pad_rotation() && !args.has_indexed_kv_cache() && !args.circular_kv_cache &&
            !tensor_args.has_kv_valid_end() && !tensor_args.has_logical_l_tensor(),
        "dynamic_local_n is incompatible with split KV, sliding windows, the metadata path, KV-pad rotation, "
        "indexed KV caches, kv_valid_end and logical_l");
    TT_FATAL(
        !args.program_config.has_value() ||
            (args.program_config->k_splits <= 1 && !args.program_config->segmented_accumulation),
        "dynamic_local_n does not support K splits or segmented accumulation");
    const auto& q_shape = tensor_args.input_q.logical_shape();
    const auto& k_shape = tensor_args.input_k.logical_shape();
    const auto& v_shape = tensor_args.input_v->logical_shape();
    TT_FATAL(
        (q_shape[1] == k_shape[1] && k_shape[1] == v_shape[1]) ||
            ring_joint::is_gqa_grouped_kv_head_mode(/*v_shares_k_buffer=*/false, q_shape[1], k_shape[1], v_shape[1]),
        "dynamic_local_n requires MHA or grouped GQA head counts. Got Q: {}, K: {}, V: {}",
        q_shape[1],
        k_shape[1],
        v_shape[1]);
    // The per-chip length word and the output allocation both follow the logical rows, so rows padded beyond
    // them would be computed and written past the output.
    TT_FATAL(
        q_shape[2] == tensor_args.input_q.padded_shape()[2] && k_shape[2] == tensor_args.input_k.padded_shape()[2] &&
            v_shape[2] == tensor_args.input_v->padded_shape()[2],
        "dynamic_local_n requires Q/K/V without padding beyond the logical sequence length. Got logical/padded Q: "
        "{}/{}, K: {}/{}, V: {}/{}",
        q_shape[2],
        tensor_args.input_q.padded_shape()[2],
        k_shape[2],
        tensor_args.input_k.padded_shape()[2],
        v_shape[2],
        tensor_args.input_v->padded_shape()[2]);
    // One K head per chip: MHA selects the shared-K batch chain, host-built per length and not rebuilt on a hit.
    // One-head GQA builds no chain under dynamic_local_n but is untested, so it is refused too.
    TT_FATAL(
        tensor_args.gathered_k.logical_shape()[1] > 1,
        "dynamic_local_n requires more than one K head per chip. Got {}",
        tensor_args.gathered_k.logical_shape()[1]);
    TT_FATAL(
        tensor_args.input_q.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
            tensor_args.input_k.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
            tensor_args.input_v->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
            tensor_args.gathered_k.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "dynamic_local_n requires interleaved Q/K/V and gathered buffers");
}

std::optional<tt::tt_metal::TensorSpec> optional_spec(const std::optional<Tensor>& tensor) {
    return tensor.has_value() ? std::optional<tt::tt_metal::TensorSpec>{tensor->tensor_spec()} : std::nullopt;
}

// Fills the chunk sizes the caller left to the op (0) before the program-cache lookup, on the caller's grid; an
// explicit chunk size is kept. Calls with both chunk sizes explicit return at once.
void resolve_ring_joint_blocking(RingJointSDPAParams& args, const RingJointSDPAInputs& tensors) {
    namespace recipes = ttnn::operations::transformer::sdpa::detail;
    if (!args.program_config.has_value() || !recipes::recipe_blocking_requested(args.program_config)) {
        return;
    }
    auto& config = *args.program_config;
    if (args.has_sliding_window()) {
        // Chunked sliding attention builds Q64/Q128 with K128 only.
        const uint32_t q_rows = tensors.input_q.logical_shape()[2];
        config.q_chunk_size = config.q_chunk_size != 0 ? config.q_chunk_size : (q_rows % 128 == 0 ? 128 : 64);
        config.k_chunk_size = config.k_chunk_size != 0 ? config.k_chunk_size : 128;
        return;
    }
    // The key holds what the resolve reads. Free L1 is left out, as it is out of the program hash: querying it on a
    // mesh costs more than the whole resolve (the factory checks the fit when it builds the program).
    const auto rows = [](const std::optional<Tensor>& t) { return t.has_value() ? t->padded_shape()[2] : 0u; };
    // dynamic_local_n: the gathered buffer's capacity bounds the per-chip length, so the blocking serves every length
    // the program does.
    const uint32_t capacity_rows = tensors.gathered_k.padded_shape()[2] / static_cast<uint32_t>(args.ring_size);
    const uint32_t q_rows = args.dynamic_local_n ? capacity_rows : tensors.input_q.padded_shape()[2];
    const uint32_t k_rows = args.dynamic_local_n ? capacity_rows : tensors.input_k.padded_shape()[2];
    const uint32_t joint_q_rows = rows(tensors.joint_q);
    const uint32_t joint_k_rows =
        tensors.gathered_joint_k.has_value() ? rows(tensors.gathered_joint_k) : rows(tensors.joint_k);
    const uint32_t v_head_dim = tensors.v_head_dim(args.latent_v_head_dim, args.v_heads_in_row);
    // Shard-frame causal (chunked prefill masks in the sequence frame instead; the factory's kernel_is_causal).
    const bool ring_causal = args.is_causal && !(tensors.is_chunked(args.kv_stripe_split) && !args.is_cross);
    const auto& q_shape = tensors.input_q.padded_shape();
    const auto key = ttsl::hash::hash_objects_with_default_seed(
        tensors.input_q.device()->id(),
        args.precision,
        args.scale,
        config,
        args.is_balanced,
        args.ring_size,
        q_shape[0],
        q_shape[1],
        q_shape[3],
        q_rows,
        k_rows,
        joint_q_rows,
        joint_k_rows,
        v_head_dim,
        tensors.v_shares_k_buffer(),
        ring_causal,
        tensors.input_q.dtype(),
        tensors.gathered_k.dtype());
    const auto resolution = recipes::memoized_recipe_resolution(key, [&] {
        const auto policy = recipes::resolve_recipe_policy(
            tensors.input_q, tensors.gathered_k, args.precision, args.scale, args.program_config);
        recipes::RecipeResolution r;
        r.program_config = recipes::resolve_ring_recipe_blocking(
            policy,
            tensors.input_q,
            q_rows,
            k_rows,
            joint_q_rows,
            joint_k_rows,
            static_cast<uint32_t>(args.ring_size),
            v_head_dim,
            tensors.v_shares_k_buffer(),
            ring_causal,
            args.is_balanced,
            args.is_balanced ? q_rows / 2 : 0,
            config);
        return r;
    });
    args.program_config = resolution.program_config;
}

}  // namespace

void RingJointSDPADeviceOperation::validate_on_program_cache_miss(
    const RingJointSDPAParams& args, const RingJointSDPAInputs& tensor_args) {
    const auto& input_tensor_q = tensor_args.input_q;
    const auto& gathered_input_tensor_k = tensor_args.gathered_k;

    validate_metadata_tensors(tensor_args, args.kv_stripe_split);

    // The sliding-window halo and the per-device slab checks below divide by the chunk sizes.
    TT_FATAL(
        args.get_q_chunk_size() > 0 && args.get_q_chunk_size() % tt::constants::TILE_WIDTH == 0,
        "q_chunk_size must be a positive multiple of TILE_SIZE. Got q_chunk_size: {}, TILE_SIZE: {}",
        args.get_q_chunk_size(),
        tt::constants::TILE_WIDTH);
    TT_FATAL(
        args.get_k_chunk_size() > 0 && args.get_k_chunk_size() % tt::constants::TILE_WIDTH == 0,
        "k_chunk_size must be a positive multiple of TILE_SIZE. Got k_chunk_size: {}, TILE_SIZE: {}",
        args.get_k_chunk_size(),
        tt::constants::TILE_WIDTH);

    TT_FATAL(
        !args.sliding_window_size.has_value() || args.has_sliding_window(),
        "RingJointSDPA sliding_window_size must be greater than zero when provided");
    if (args.output_concat_heads) {
        // the concat-heads output: plain self-attention only (the joint output and the metadata / cache paths
        // keep the head-major layout)
        TT_FATAL(!tensor_args.joint_q.has_value(), "RingJointSDPA output_concat_heads: no joint inputs");
        TT_FATAL(
            plain_self_attention(args, tensor_args),
            "RingJointSDPA output_concat_heads: self-attention only, not with the sliding-window or KV-cache paths, an "
            "attention sink or a K / V dtype other than Q's");
        TT_FATAL(args.latent_v_head_dim == 0, "RingJointSDPA output_concat_heads: not with a latent V head dim");
        const auto& q_shape = tensor_args.input_q.logical_shape();
        TT_FATAL(
            !args.is_causal && !args.is_balanced && q_shape[1] == tensor_args.input_k.logical_shape()[1] &&
                q_shape[1] == tensor_args.v_num_heads(args.v_heads_in_row),
            "RingJointSDPA output_concat_heads: non-causal, unbalanced MHA only");
        // v_heads_in_row checks its own head dim, after its V shape
        TT_FATAL(
            args.v_heads_in_row ||
                tensor_args.v_head_dim(args.latent_v_head_dim, false) % tt::constants::TILE_WIDTH == 0,
            "RingJointSDPA output_concat_heads: the V head dim must be a multiple of {}",
            tt::constants::TILE_WIDTH);
    }
    if (args.v_heads_in_row) {
        // V as [B, 1, N_local, NHK * vDH]: plain MHA self-attention with its own V (the reader's head offset)
        TT_FATAL(tensor_args.input_v.has_value(), "RingJointSDPA v_heads_in_row: needs a V tensor");
        TT_FATAL(!tensor_args.joint_q.has_value(), "RingJointSDPA v_heads_in_row: no joint inputs");
        TT_FATAL(
            plain_self_attention(args, tensor_args),
            "RingJointSDPA v_heads_in_row: self-attention only, not with the sliding-window or KV-cache paths, an "
            "attention sink or a K / V dtype other than Q's");
        TT_FATAL(!args.is_causal && !args.is_balanced, "RingJointSDPA v_heads_in_row: non-causal, unbalanced only");
        const auto& q_shape = tensor_args.input_q.logical_shape();
        const auto& k_shape = tensor_args.input_k.logical_shape();
        const auto& v_shape = tensor_args.input_v->logical_shape();
        TT_FATAL(
            q_shape[1] == k_shape[1] && v_shape[1] == 1 && v_shape[3] == k_shape[1] * k_shape[3] &&
                v_shape[2] == k_shape[2],
            "RingJointSDPA v_heads_in_row: V must be [B, 1, N, NH * DH] for Q / K [B, NH, N, DH] (MHA). Got Q heads "
            "{}, K heads {} x {} over {} rows, V heads {} x {} over {} rows",
            q_shape[1],
            k_shape[1],
            k_shape[3],
            k_shape[2],
            v_shape[1],
            v_shape[3],
            v_shape[2]);
        TT_FATAL(
            k_shape[3] % tt::constants::TILE_WIDTH == 0,
            "RingJointSDPA v_heads_in_row: the head dim must be a multiple of {}, got {}",
            tt::constants::TILE_WIDTH,
            k_shape[3]);
        TT_FATAL(
            tensor_args.gathered_v.has_value() && tensor_args.gathered_v->logical_shape()[1] == 1 &&
                tensor_args.gathered_v->logical_shape()[3] == v_shape[3],
            "RingJointSDPA v_heads_in_row: the gathered V buffer must have V's [B, 1, *, NH * DH] layout");
    }
    const auto& ag = args.all_gather_operation_attributes;
    if (ag.full_mesh) {
        TT_FATAL(!ag.cluster_axis.has_value(), "Full-mesh RingJointSDPA must not carry a cluster axis");
        // Linear here is a full-mesh open path: same walk, no closing edge.
        TT_FATAL(
            ag.topology == ttnn::ccl::Topology::Ring || ag.topology == ttnn::ccl::Topology::Linear,
            "Full-mesh RingJointSDPA requires Ring or Linear topology");
        TT_FATAL(!args.has_sliding_window(), "Full-mesh RingJointSDPA does not support sliding-window mode");
        TT_FATAL(
            ag.mesh_rows > 1 && ag.mesh_cols > 1 && ag.ring_size == ag.mesh_rows * ag.mesh_cols,
            "Invalid full-mesh RingJointSDPA geometry: rows={}, cols={}, ring_size={}",
            ag.mesh_rows,
            ag.mesh_cols,
            ag.ring_size);
        const auto live_shape = input_tensor_q.device()->shape();
        TT_FATAL(
            live_shape.dims() == 2 && live_shape[0] == ag.mesh_rows && live_shape[1] == ag.mesh_cols,
            "Full-mesh RingJointSDPA mapping {}x{} does not match live mesh {}",
            ag.mesh_rows,
            ag.mesh_cols,
            live_shape);
        TT_FATAL(
            ttnn::operations::ccl::common::has_row_major_mesh_coordinates(input_tensor_q) &&
                ttnn::operations::ccl::common::has_row_major_mesh_coordinates(tensor_args.input_k) &&
                ttnn::operations::ccl::common::has_row_major_mesh_coordinates(gathered_input_tensor_k),
            "Full-mesh RingJointSDPA requires row-major mesh coordinates for Q, local K/V, and gathered K/V");
        const uint32_t q_seq_shards = ttnn::operations::ccl::common::tensor_dim_shard_factor(input_tensor_q, 2);
        const uint32_t kv_seq_shards =
            ttnn::operations::ccl::common::tensor_dim_shard_factor(tensor_args.input_k, ag.dim);
        TT_FATAL(
            q_seq_shards * args.kv_stripe_split == ag.ring_size && kv_seq_shards == ag.ring_size,
            "Full-mesh RingJointSDPA requires K/V sequence sharded across all {} mesh devices and Q sequence sharded "
            "{} ways (KV/Q shard ratio {}). Got {} Q and {} K/V sequence shards",
            ag.ring_size,
            ag.ring_size / args.kv_stripe_split,
            args.kv_stripe_split,
            q_seq_shards,
            kv_seq_shards);
        TT_FATAL(
            is_replicated_across_complete_mesh(gathered_input_tensor_k),
            "Full-mesh RingJointSDPA requires the persistent gathered K/V buffer replicated across the mesh");
    }

    const bool has_input_v = tensor_args.input_v.has_value();
    const bool has_gathered_v = tensor_args.gathered_v.has_value();
    const bool has_latent_v = tensor_args.has_latent_v();
    const bool has_joint_tensors =
        tensor_args.joint_q.has_value() || tensor_args.joint_k.has_value() || tensor_args.joint_v.has_value();
    TT_FATAL(
        tensor_args.joint_q.has_value() == has_joint_tensors && tensor_args.joint_k.has_value() == has_joint_tensors &&
            tensor_args.joint_v.has_value() == has_joint_tensors,
        "Joint tensors must be provided all together or omitted altogether");
    TT_FATAL(
        tensor_args.slot_id.has_value() == tensor_args.kv_actual_isl.has_value(),
        "metadata tensors slot_id and kv_actual_isl must be supplied together, or neither supplied");

    // Kernels read element 0 as a raw 32-bit word. Check dtype, on-device, and volume 1;
    // the live length value is the caller's contract.
    for (const auto& [logical_tensor, name] : {
             std::pair{&tensor_args.logical_n_tensor, "logical_n"},
             std::pair{&tensor_args.logical_l_tensor, "logical_l"},
         }) {
        if (!logical_tensor->has_value()) {
            continue;
        }
        const auto& t = logical_tensor->value();
        TT_FATAL(
            t.dtype() == DataType::UINT32 || t.dtype() == DataType::INT32,
            "{} tensor must be UINT32 or INT32 (the kernels read element 0 as a raw 32-bit word). Got {}",
            name,
            t.dtype());
        TT_FATAL(t.storage_type() == StorageType::DEVICE, "{} tensor must be on device", name);
        TT_FATAL(t.is_allocated(), "{} tensor must be allocated on device", name);
        TT_FATAL(
            t.logical_volume() == 1,
            "{} tensor must hold exactly one value (the kernels read page 0, element 0). Got volume {}",
            name,
            t.logical_volume());
    }
    if (tensor_args.has_logical_n_tensor()) {
        // These bake logical_n into host-computed structure (KV-pad Q mapping, sliding halo plan, chunked
        // q_start_idx) and already have their own trace-safe transport via the metadata path.
        TT_FATAL(
            !args.has_kv_pad_rotation() && !tensor_args.has_metadata(),
            "logical_n as a tensor is incompatible with the kv_actual_isl / metadata KV-pad rotation path, "
            "which derives logical_n itself");
        TT_FATAL(!args.has_sliding_window(), "logical_n as a tensor is incompatible with sliding-window attention");
        TT_FATAL(
            !tensor_args.is_chunked(args.kv_stripe_split),
            "logical_n as a tensor is incompatible with chunked-shaped prefill (Q.seq < K.seq); use the "
            "kv_actual_isl metadata path there");
    }
    TT_FATAL(
        !tensor_args.has_kv_valid_end() || !args.has_sliding_window(),
        "kv_valid_end_tensor is incompatible with sliding-window attention");
    if (args.dynamic_local_n) {
        validate_dynamic_local_n(args, tensor_args);
    }
    if (tensor_args.has_logical_l_tensor()) {
        // The placeholder is the padded ring total (per-shard L * ring_size), which selects the
        // sharded-joint path; a replicated joint pins logical_l == L by shape and has nothing to vary.
        TT_FATAL(
            tensor_args.joint_is_sharded(),
            "logical_l as a tensor requires the sharded-joint path (joint tensors present and ring_size > 1)");
        // The kernels' kv_pad_from_metadata branch takes precedence and would ignore the live joint tail
        // (mirrors the logical_n restriction above).
        TT_FATAL(
            !tensor_args.has_metadata(),
            "logical_l as a tensor is incompatible with the slot_id / kv_actual_isl metadata path");
    }

    if (tensor_args.attention_sink.has_value()) {
        const auto& attention_sink = tensor_args.attention_sink.value();
        // The sink enters once, in the final normalization, so it does not depend on the mask.
        TT_FATAL(!args.is_cross, "RingJointSDPA attention_sink is not supported for cross attention");
        TT_FATAL(!has_joint_tensors, "RingJointSDPA attention_sink does not support joint attention tensors");
        TT_FATAL(!has_latent_v, "RingJointSDPA attention_sink does not support latent-V / Ring-MLA attention");
        TT_FATAL(attention_sink.storage_type() == StorageType::DEVICE, "Attention sink tensor must be on device");
        TT_FATAL(attention_sink.is_allocated(), "Attention sink tensor must be allocated on device");
        TT_FATAL(
            input_tensor_q.device() == attention_sink.device(),
            "Attention sink must be on the same mesh device as Q/K/V");
        TT_FATAL(attention_sink.layout() == Layout::TILE, "Attention sink must be tilized");
        TT_FATAL(attention_sink.dtype() == DataType::BFLOAT16, "GPT-OSS attention sink must be BF16");
        TT_FATAL(
            attention_sink.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM,
            "Attention sink must be in DRAM");

        const auto& sink_shape = attention_sink.logical_shape();
        const auto& q_shape = input_tensor_q.logical_shape();
        TT_FATAL(sink_shape.rank() == 4, "Attention sink must have rank 4, got rank {}", sink_shape.rank());
        TT_FATAL(sink_shape[0] == 1, "Attention sink batch dimension must be 1, got {}", sink_shape[0]);
        TT_FATAL(
            sink_shape[1] == q_shape[1],
            "Attention sink local num_heads must match Q. Got sink: {}, Q: {}",
            sink_shape[1],
            q_shape[1]);
        TT_FATAL(sink_shape[2] == 1, "Attention sink sequence dimension must be 1, got {}", sink_shape[2]);
        TT_FATAL(sink_shape[3] == 1, "Attention sink hidden dimension must be 1, got {}", sink_shape[3]);
    }

    std::vector<Tensor> sdpa_input_tensors = {input_tensor_q, gathered_input_tensor_k};
    if (has_gathered_v) {
        sdpa_input_tensors.push_back(tensor_args.gathered_v.value());
    }
    if (has_joint_tensors) {
        sdpa_input_tensors.push_back(tensor_args.joint_q.value());
        sdpa_input_tensors.push_back(tensor_args.joint_k.value());
        sdpa_input_tensors.push_back(tensor_args.joint_v.value());
    }

    std::optional<uint32_t> compact_gather_dim_minimum;
    if (args.has_sliding_window()) {
        compact_gather_dim_minimum =
            sliding_halo_token_count(args.sliding_window_size.value(), args.get_k_chunk_size());
    }
    validate_ring_joint_all_gather_on_program_cache_miss(
        args.all_gather_operation_attributes,
        args.all_gather_tensor_args,
        indexed_kv_cache_active(args, tensor_args),
        compact_gather_dim_minimum);

    // Check that SDPA coregrid does not overlap with AllGather coregrid
    TT_FATAL(args.program_config.has_value(), "Program config must be provided");
    const auto strategy = args.all_gather_operation_attributes.core_allocation_strategy;
    if (strategy == ttnn::ccl::CoreAllocationStrategy::COL_MAJOR) {
        TT_FATAL(
            args.ccl_core_grid_offset.x >= args.program_config.value().compute_with_storage_grid_size.x,
            "SDPA coregrid overlaps with AllGather coregrid (column-major)");
    } else {
        TT_FATAL(
            args.ccl_core_grid_offset.y >= args.program_config.value().compute_with_storage_grid_size.y,
            "SDPA coregrid overlaps with AllGather coregrid (row-major)");
    }
    if (const auto x0 = args.program_config->ccl_row_sdpa_start_x) {
        const CoreCoord grid = args.program_config->compute_with_storage_grid_size;
        const auto& ag = args.all_gather_operation_attributes;
        auto* const device = input_tensor_q.device();
        TT_FATAL(
            strategy == ttnn::ccl::CoreAllocationStrategy::ROW_MAJOR && args.ccl_core_grid_offset.y == grid.y,
            "ccl_row_sdpa_start_x needs the all-gather on the row right below the SDPA grid (row-major, "
            "ccl_core_grid_offset.y == {}), got offset {}",
            grid.y,
            args.ccl_core_grid_offset);
        TT_FATAL(*x0 < grid.x, "ccl_row_sdpa_start_x={} needs a start column < grid.x {}", *x0, grid.x);
        const CoreRangeSet worker_cores = device->worker_cores(
            tt::tt_metal::HalProgrammableCoreType::TENSIX,
            ag.sub_device_id.value_or(device->get_sub_device_ids().at(0)));
        const CoreRange ccl_row_cores({*x0, grid.y}, {grid.x - 1, grid.y});
        TT_FATAL(
            worker_cores.contains(ccl_row_cores),
            "ccl_row_sdpa_start_x={}: the CCL-row cores {} are not all worker cores of the op's sub-device",
            *x0,
            ccl_row_cores);
        // The fused all-gather's cores, picked as its program factory picks them
        const CoreRangeSet all_gather_cores = std::get<0>(ttnn::ccl::choose_worker_cores(
            ag.num_links,
            ttnn::ring_attention_all_gather_async_detail::kRingDirectionCount,
            device,
            ag.sub_device_id,
            args.ccl_core_grid_offset,
            std::nullopt,
            strategy));
        TT_FATAL(
            !all_gather_cores.intersects(ccl_row_cores),
            "ccl_row_sdpa_start_x={}: the CCL-row cores {} overlap the all-gather cores {}",
            *x0,
            ccl_row_cores,
            all_gather_cores);
    }

    // Validate joint strategy is 'rear'
    TT_FATAL(args.joint_strategy == "rear", "Joint strategy must be 'rear'. Got: {}", args.joint_strategy);

    // Get shapes
    const auto& q_shape = input_tensor_q.logical_shape();
    const auto& k_shape = gathered_input_tensor_k.logical_shape();
    const auto v_shape = has_gathered_v ? tensor_args.gathered_v->logical_shape() : k_shape;
    const auto joint_q_shape = has_joint_tensors ? tensor_args.joint_q.value().logical_shape() : q_shape;
    const auto joint_k_shape = has_joint_tensors ? tensor_args.joint_k.value().logical_shape() : q_shape;
    const auto joint_v_shape = has_joint_tensors ? tensor_args.joint_v.value().logical_shape() : q_shape;
    const bool has_indexed_kv_cache = indexed_kv_cache_active(args, tensor_args);
    const uint32_t NVH = tensor_args.v_num_heads(args.v_heads_in_row);
    const uint32_t VDH = tensor_args.v_head_dim(args.latent_v_head_dim, args.v_heads_in_row);
    if (args.program_config->ccl_row_sdpa_start_x.has_value()) {
        TT_FATAL(
            !args.is_causal && !args.is_balanced && !has_joint_tensors,
            "ccl_row_sdpa_start_x supports non-causal, unbalanced attention without joint inputs only");
        const bool gqa_grouped_kv =
            ring_joint::is_gqa_grouped_kv_head_mode(tensor_args.v_shares_k_buffer(), q_shape[1], k_shape[1], NVH);
        TT_FATAL(
            args.program_config->k_splits == 1 && !gqa_grouped_kv &&
                !ring_joint::uses_shared_k_batch_chain(gqa_grouped_kv, k_shape[1]) && !args.has_sliding_window(),
            "ccl_row_sdpa_start_x supports neither K split, the row-wide (GQA / shared-K) multicast paths nor a "
            "sliding window (its halo exchange takes more CCL row cores)");
        // Its cache-hit test moves the buffers but changes no runtime scalar on the CCL row's cores
        TT_FATAL(
            !args.dynamic_local_n && plain_self_attention(args, tensor_args),
            "ccl_row_sdpa_start_x does not support dynamic_local_n, cross attention, the KV-cache paths, an attention "
            "sink or a K / V dtype other than Q's");
    }

    // Chunked-prefill (`tensor_args.is_chunked(args.kv_stripe_split)`): Q is shorter than the per-device K shard
    // (latest slab against a growing K cache). Chunk 0 has equal shapes and uses the regular
    // is_causal=True path.
    const bool is_chunked = tensor_args.is_chunked(args.kv_stripe_split);

    const auto dtype = input_tensor_q.dtype();
    if ((!args.is_causal && !is_chunked) || args.is_cross) {
        // Each input CB has its own data format, so bf16 Q with bf8 K / V works here as on the causal path.
        const bool bf8_kv = !args.is_cross && !has_joint_tensors && dtype == DataType::BFLOAT16 &&
                            gathered_input_tensor_k.dtype() == DataType::BFLOAT8_B;
        for (size_t i = 0; i < sdpa_input_tensors.size(); ++i) {
            const DataType expected = (i > 0 && bf8_kv) ? DataType::BFLOAT8_B : dtype;
            TT_FATAL(
                sdpa_input_tensors[i].dtype() == expected,
                "All tensors must have the same dtype (or bf16 Q with bf8 K / V). Expected {}, got {}",
                expected,
                sdpa_input_tensors[i].dtype());
        }
    }

    // Validate storage types and buffers
    for (const auto& tensor : sdpa_input_tensors) {
        TT_FATAL(tensor.storage_type() == StorageType::DEVICE, "Operands to Joint SDPA need to be on device");
        TT_FATAL(tensor.is_allocated(), "Operands to Joint SDPA need to be allocated in buffers on device");
        TT_FATAL(tensor.layout() == Layout::TILE, "Inputs to Joint SDPA must be tilized");
        TT_FATAL(
            tensor.dtype() == DataType::BFLOAT16 || tensor.dtype() == DataType::BFLOAT8_B ||
                tensor.dtype() == DataType::BFLOAT4_B,
            "Inputs to Joint SDPA must be BF16 or BF8 or BF4");
        TT_FATAL(
            tensor.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM,
            "Operands to Joint SDPA need to be in DRAM");
    }

    // The precision recipe: a supported scale, tile-aligned chunks with a Q chunk of at most 1024 rows, and V no wider
    // than Q. The joint K/V share the spatial K/V circular buffers, so they take the spatial types.
    namespace recipes = ttnn::operations::transformer::sdpa::detail;
    recipes::resolve_recipe_policy(
        input_tensor_q, gathered_input_tensor_k, args.precision, args.scale, args.program_config);
    recipes::validate_recipe_geometry(
        recipes::RecipeOp::Ring, args.get_q_chunk_size(), args.get_k_chunk_size(), q_shape[3]);
    TT_FATAL(
        VDH % tt::constants::TILE_WIDTH == 0 && VDH <= q_shape[3],
        "RingJointSDPA requires a tile-aligned V head dim of at most Q's ({}), got {}",
        q_shape[3],
        VDH);
    if (has_joint_tensors) {
        TT_FATAL(
            tensor_args.joint_k->dtype() == gathered_input_tensor_k.dtype() &&
                tensor_args.joint_v->dtype() ==
                    (has_gathered_v ? tensor_args.gathered_v->dtype() : gathered_input_tensor_k.dtype()),
            "RingJointSDPA joint K/V must have the spatial K/V dtypes, got joint K {} / V {} for K {}",
            tensor_args.joint_k->dtype(),
            tensor_args.joint_v->dtype(),
            gathered_input_tensor_k.dtype());
    }

    // Validate input shapes match
    const auto B = q_shape[0];
    const auto NQH = q_shape[1];
    const auto NKH = k_shape[1];
    TT_FATAL(NQH > 0 && NKH > 0, "Q and K num_heads must be greater than 0. Got Q: {}, K: {}", NQH, NKH);
    const auto N_local_q = q_shape[2];
    const auto N_local_kv = tensor_args.local_kv_seq_len();
    const auto gathered_buffer_n = k_shape[2];
    const auto N_global =
        (args.has_sliding_window() || args.kv_stripe_split > 1) ? N_local_kv * args.ring_size : gathered_buffer_n;
    const auto L = has_joint_tensors ? joint_q_shape[2] : 0;
    const auto DH = q_shape[3];
    const uint32_t v_local_seq =
        has_input_v ? static_cast<uint32_t>(tensor_args.input_v->logical_shape()[2]) : N_local_kv;

    auto q_chunk_size = args.get_q_chunk_size();
    auto k_chunk_size = args.get_k_chunk_size();
    const bool has_kv_pad_rotation = kv_pad_rotation_active(args, tensor_args);

    if (ag.full_mesh) {
        // The legacy layout fills the gathered buffer exactly; a stripe split or dynamic_local_n (the buffer is
        // the capacity) only needs it to fit, on the miss and on every hit alike.
        TT_FATAL(
            (args.kv_stripe_split > 1 || args.dynamic_local_n) ? gathered_buffer_n >= N_local_kv * args.ring_size
                                                               : gathered_buffer_n == N_local_kv * args.ring_size,
            "Full-mesh RingJointSDPA gathered sequence extent must cover local extent times ring size "
            "(equal for the legacy layout); got {} vs "
            "{} * {}",
            gathered_buffer_n,
            N_local_kv,
            args.ring_size);
    }

    if (args.has_sliding_window()) {
        const uint32_t window_size = args.sliding_window_size.value();
        const bool supported_q_chunk = q_chunk_size == 64 || q_chunk_size == 128;
        const bool supported_k_chunk = k_chunk_size == 128;
        // These are the only ring sizes the chunked sliding halo is tested on. Extend the test matrix
        // (and sliding_max_halo_hops) before widening this allowlist.
        TT_FATAL(
            args.ring_size == 4 || args.ring_size == 8,
            "Chunked sliding attention supports the SP4 production ring or SP8 test ring, got SP{}",
            args.ring_size);
        TT_FATAL(
            B == 1 || (B == 2 && args.ring_size == 8),
            "Chunked sliding attention supports batch 1 or the SP8 batch-2 surrogate, got B={} SP{}",
            B,
            args.ring_size);
        TT_FATAL(
            NKH == tensor_args.v_num_heads(args.v_heads_in_row),
            "Chunked sliding attention requires matching K and V head counts, got K={} V={}",
            NKH,
            tensor_args.v_num_heads(args.v_heads_in_row));
        TT_FATAL(
            NKH > 0 && NQH % NKH == 0,
            "Chunked sliding attention requires Q heads to be a multiple of KV heads (GQA), got {}Q:{}K",
            NQH,
            NKH);
        TT_FATAL(
            DH == tensor_args.v_head_dim(args.latent_v_head_dim, args.v_heads_in_row),
            "Chunked sliding attention requires matching Q/V head dimension, got Q={} V={}",
            DH,
            tensor_args.v_head_dim(args.latent_v_head_dim, args.v_heads_in_row));
        TT_FATAL(
            DH % tt::constants::TILE_WIDTH == 0,
            "Chunked sliding attention requires a tile-aligned head dimension, got {}",
            DH);
        TT_FATAL(has_input_v && has_gathered_v && !has_latent_v, "Chunked sliding attention requires separate K and V");
        TT_FATAL(
            input_tensor_q.dtype() == DataType::BFLOAT16 && tensor_args.input_k.dtype() == DataType::BFLOAT8_B &&
                tensor_args.input_v->dtype() == DataType::BFLOAT8_B &&
                gathered_input_tensor_k.dtype() == DataType::BFLOAT8_B &&
                tensor_args.gathered_v->dtype() == DataType::BFLOAT8_B,
            "Chunked sliding attention requires BF16 Q and BFP8_B K/V");
        TT_FATAL(
            gathered_buffer_n < N_local_kv * args.ring_size,
            "Chunked sliding attention requires a compact halo buffer, got gathered rows {} for {} global rows",
            gathered_buffer_n,
            N_local_kv * args.ring_size);
        TT_FATAL(
            supported_q_chunk && supported_k_chunk,
            "Chunked sliding attention supports Q chunks 64/128 and K chunk 128, got Q={} K={}",
            q_chunk_size,
            k_chunk_size);
        TT_FATAL(args.is_causal, "Ring sliding-window attention is currently causal-only");
        TT_FATAL(is_chunked, "Ring sliding-window attention requires chunked prefill");
        TT_FATAL(!args.is_balanced, "Chunked ring sliding-window attention requires is_balanced=false");
        TT_FATAL(!args.is_cross, "Ring sliding-window attention does not support cross attention");
        TT_FATAL(L == 0, "Ring sliding-window attention does not support joint tokens");
        const uint32_t halo_tokens = sliding_halo_token_count(window_size, k_chunk_size);
        TT_FATAL(halo_tokens > 0, "Chunked sliding attention requires sliding_window_size > 1, got {}", window_size);
        TT_FATAL(
            N_local_q % q_chunk_size == 0,
            "q_chunk_size must divide the per-device Q slab for chunked sliding attention");
        TT_FATAL(
            N_local_q % k_chunk_size == 0,
            "k_chunk_size must divide the per-device Q slab for chunked sliding attention");
        // A halo wider than the per-device Q slab is delivered by several hops around the CP ring,
        // one slab tail each (sliding_window_work_plan.hpp), and cannot span more than the ring.
        const uint32_t halo_hops = ring_joint::chunked_sliding_halo_hop_count(
            halo_tokens / tt::constants::TILE_HEIGHT, N_local_q / tt::constants::TILE_HEIGHT);
        TT_FATAL(
            halo_hops <= args.ring_size,
            "Chunked sliding halo {} (window {}) needs {} hops over the per-device Q slab {}, more than the SP{} ring",
            halo_tokens,
            window_size,
            halo_hops,
            N_local_q,
            args.ring_size);
        // The work plan returns an EMPTY plan past its fixed range count; reject that here instead
        // of computing no attention.
        TT_FATAL(
            halo_hops <= ring_joint::sliding_max_halo_hops,
            "Chunked sliding halo needs {} hops; at most {} are supported",
            halo_hops,
            ring_joint::sliding_max_halo_hops);
    }

    if (args.circular_kv_cache) {
        // Bounded circular sliding KV cache: only the chunked sliding-window read path knows how to
        // wrap local slab addressing (sliding_window_work_plan.hpp). Everything else keeps absolute
        // slab-major addressing and would read garbage from a wrapped cache.
        TT_FATAL(
            args.has_sliding_window() && is_chunked, "circular_kv_cache requires chunked sliding-window attention");
        // Metadata halo addressing supports only unbounded caches.
        TT_FATAL(!tensor_args.has_metadata(), "circular_kv_cache does not support the trace-safe metadata path");
        TT_FATAL(
            has_kv_pad_rotation,
            "circular_kv_cache requires kv_actual_isl (KV-pad rotation): the wrap position is "
            "derived from the true absolute logical_n/kv_actual_isl");
        // The slab-count check lives in validate_runtime_patched_scalars (hash-invariant shapes).
    }

    TT_FATAL(!(L != 0 && args.is_causal), "Causality is enabled only for ring attention");

    TT_FATAL(
        args.logical_n > 0,
        "Logical sequence length must be > 0; kernels derive last-valid-tile = logical_nt - 1 and would underflow.");

    TT_FATAL(
        N_local_q <= static_cast<uint64_t>(N_local_kv) * args.kv_stripe_split,
        "Per-device Q seq length must be <= per-device K/V seq length times kv_stripe_split. Equal: full-prefill "
        "path. Less: chunked-prefill path. Greater is undefined. Got N_local_q={}, N_local_kv={}, kv_stripe_split={}",
        N_local_q,
        N_local_kv,
        args.kv_stripe_split);

    if (args.kv_stripe_split > 1) {
        const ring_joint::RingMLAGeometry geometry{
            args.q_ring_size(),
            static_cast<uint32_t>(args.ring_size),
            N_local_q / tt::constants::TILE_HEIGHT,
            N_local_kv / tt::constants::TILE_HEIGHT};
        TT_FATAL(geometry.valid(), "Split KV requires tile-aligned whole KV regions and non-overflowing capacity");
        TT_FATAL(
            args.is_causal && !args.is_balanced && !args.is_cross && !args.has_sliding_window() &&
                !args.circular_kv_cache && !has_joint_tensors,
            "Split KV supports only unbalanced dense causal chunked attention without joint, sliding or circular "
            "cache. Got is_causal={}, is_balanced={}, is_cross={}, sliding_window={}, circular_kv_cache={}, "
            "joint={}",
            args.is_causal,
            args.is_balanced,
            args.is_cross,
            args.has_sliding_window(),
            args.circular_kv_cache,
            has_joint_tensors);
    }

    TT_FATAL(
        !is_chunked || args.is_causal || args.is_cross,
        "Chunked-shaped prefill (N_local_q < N_local_kv) must be causal (incremental prefill) or cross "
        "(is_cross=True, non-causal short-Q/long-K). Got N_local_q={}, N_local_kv={}, is_causal={}, is_cross={}",
        N_local_q,
        N_local_kv,
        args.is_causal,
        args.is_cross);

    // Cross is the non-causal short-Q/long-K/V path: requires is_chunked, excludes is_causal and
    // balanced (causal-only) zigzag.
    if (args.is_cross) {
        TT_FATAL(
            is_chunked,
            "is_cross requires per-device Q seq length < K/V seq length; use the full-prefill non-causal "
            "path for equal lengths. Got N_local_q={}, N_local_kv={}",
            N_local_q,
            N_local_kv);
        TT_FATAL(
            !args.is_causal, "is_cross and is_causal are mutually exclusive (cross attention applies no triangle)");
        TT_FATAL(!args.is_balanced, "is_cross is non-causal; balanced zigzag load-balancing is causal-only");
    }

    // Value checks for the runtime-patched scalars (kv_cache_batch_idx, logical_n, kv_actual_isl).
    // Also invoked on every program-cache hit, where these values vary but the rest is hash-pinned.
    validate_runtime_patched_scalars(args, tensor_args);

    if (has_kv_pad_rotation) {
        // Hash-keyed shape/flag preconditions; the value checks live in validate_runtime_patched_scalars.
        TT_FATAL(
            is_chunked,
            "KV-pad rotation (host kv_actual_isl or metadata) requires chunked-prefill input (Q.seq < K.seq). "
            "Got N_local_q={}, N_local_kv={}",
            N_local_q,
            N_local_kv);
        TT_FATAL(
            args.is_causal,
            "KV-pad rotation (host kv_actual_isl or metadata) is causal-only. Got is_causal={}",
            args.is_causal);
        TT_FATAL(
            !args.is_balanced,
            "KV-pad rotation (host kv_actual_isl or metadata) does not support balanced zigzag distribution. Pass "
            "is_balanced=false.");
        TT_FATAL(
            L == 0,
            "KV-pad-aware rotation currently supports ring attention without joint tokens. Got joint length L={}",
            L);
        TT_FATAL(
            N_local_kv % (N_local_q / args.kv_stripe_split) == 0,
            "KV-pad-aware rotation expects K/V local sequence length to be an integer number of KV regions (Q slab / "
            "stripe split). "
            "Got N_local_kv={}, N_local_q={}, kv_stripe_split={}",
            N_local_kv,
            N_local_q,
            args.kv_stripe_split);
    }

    TT_FATAL(
        !(args.is_balanced && (N_local_q / 2) % q_chunk_size != 0),
        "q_chunk_size must divide half of local q seq_len in balanced case");

    TT_FATAL(
        has_input_v == has_gathered_v,
        "input_tensor_v and persistent_output_buffer_v must both be provided for tensor-V mode, or both omitted for "
        "latent-V mode");
    TT_FATAL(VDH > 0, "V head dimension must be provided and non-zero");
    if (has_latent_v) {
        TT_FATAL(NKH == 1, "Latent-V mode currently supports one shared KV head. Got K/V heads: {}", NKH);
        TT_FATAL(
            NVH == NKH,
            "Latent-V mode reads V from K's rows, so V head count must match K head count. Got V: {}, K: {}",
            NVH,
            NKH);
        if (tensor_args.has_packed_kv()) {
            TT_FATAL(
                VDH <= k_shape[3] && k_shape[3] % tt::constants::TILE_WIDTH == 0 &&
                    tensor_args.input_k.logical_shape()[3] == k_shape[3],
                "Packed KV (K rows wider than Q) reads V as K's last V-head-dim columns, so V must fit in the row and "
                "the gathered K must have K's row width. Got K: {}, gathered K: {}, V: {}",
                tensor_args.input_k.logical_shape()[3],
                k_shape[3],
                VDH);
        } else {
            TT_FATAL(
                VDH < DH,
                "Latent-V mode reads V from K's strict prefix, so V head dim must be < K head dim. Got V: {}, K: {}",
                VDH,
                DH);
        }
        TT_FATAL(
            VDH % tt::constants::TILE_WIDTH == 0,
            "Latent-V head dim must be tile aligned. Got V: {}, tile width: {}",
            VDH,
            tt::constants::TILE_WIDTH);
    }

    if (has_indexed_kv_cache) {
        const auto K_cache_batch = tensor_args.input_k.logical_shape()[0];
        const auto V_cache_batch = has_input_v ? tensor_args.input_v->logical_shape()[0] : K_cache_batch;
        TT_FATAL(
            B == 1,
            "kv_cache_batch_idx currently selects one shared K/V cache slot for the whole query batch; indexed K/V "
            "cache "
            "mode requires Q batch size 1. Got Q batch size {}",
            B);
        // kv_cache_batch_idx bounds are value checks → validate_runtime_patched_scalars (runs on hits too).
        // Single-slot gather writes cache slot kv_cache_batch_idx to gathered slot 0: a batch-1 buffer
        // is the efficient shape; a full-batch buffer is also accepted (only slot 0 is used).
        TT_FATAL(
            k_shape[0] == 1 || k_shape[0] == K_cache_batch,
            "Gathered K batch must be 1 (single-slot gather) or match input K cache batch {}. Got gathered K: {}",
            K_cache_batch,
            k_shape[0]);
        TT_FATAL(
            v_shape[0] == 1 || v_shape[0] == V_cache_batch,
            "Gathered V batch must be 1 (single-slot gather) or match input V cache batch {}. Got gathered V: {}",
            V_cache_batch,
            v_shape[0]);
    } else {
        TT_FATAL(k_shape[0] == B, "K batch size must match Q. Got Q: {}, K: {}", B, k_shape[0]);
        TT_FATAL(v_shape[0] == B, "V batch size must match Q. Got Q: {}, V: {}", B, v_shape[0]);
    }
    if (has_joint_tensors) {
        TT_FATAL(
            joint_q_shape[0] == B && joint_k_shape[0] == B && joint_v_shape[0] == B,
            "Batch sizes must match. Got Q: {}, joint_Q: {}, joint_K: {}, joint_V: {}",
            B,
            joint_q_shape[0],
            joint_k_shape[0],
            joint_v_shape[0]);
    }

    // Chunked-prefill targets MLA (K head dim == Q != V) — use is_causal's relaxed K-only check.
    // Cross is full attention (V head dim must equal Q), so it takes the strict check.
    if ((!args.is_causal && !is_chunked) || args.is_cross) {
        TT_FATAL(
            k_shape[3] == DH && VDH == DH, "Head dimensions must match. Got Q: {}, K: {}, V: {}", DH, k_shape[3], VDH);
        if (has_joint_tensors) {
            TT_FATAL(
                joint_q_shape[3] == DH && joint_k_shape[3] == DH && joint_v_shape[3] == DH,
                "Joint head dimensions must match Q. Got Q: {}, joint_Q: {}, joint_K: {}, joint_V: {}",
                DH,
                joint_q_shape[3],
                joint_k_shape[3],
                joint_v_shape[3]);
        }
    } else {
        if (!tensor_args.has_packed_kv()) {
            TT_FATAL(k_shape[3] == DH, "Q/K head dimensions must match. Got Q: {}, K: {}", DH, k_shape[3]);
        }
        if (has_joint_tensors) {
            TT_FATAL(
                joint_k_shape[3] == DH,
                "Q/joint_K head dimensions must match. Got Q: {}, joint_K: {}",
                DH,
                joint_k_shape[3]);
        }
    }

    // Bounded circular sliding KV keeps only the newest slabs, so logical_n legitimately exceeds
    // the physical global extent; its geometry is checked in validate_runtime_patched_scalars.
    TT_FATAL(
        args.circular_kv_cache || args.logical_n <= N_global,
        "Logical sequence length must be less than or equal to global sequence length. Got logical sequence length: "
        "{}, global sequence length: {}",
        args.logical_n,
        N_global);

    if (has_joint_tensors) {
        TT_FATAL(
            joint_k_shape[2] == L && joint_v_shape[2] == L,
            "Joint sequence length must match. Got joint_K: {}, joint_V: {}",
            joint_k_shape[2],
            joint_v_shape[2]);
    }

    // Sharded-joint path validation
    if (tensor_args.joint_is_sharded()) {
        // Defensive guard: must be true by construction in the prim, but assert before any deref.
        TT_FATAL(
            tensor_args.gathered_joint_k.has_value() && tensor_args.gathered_joint_v.has_value(),
            "sharded joint path requires resolved gathered joint K/V buffers");

        // L here is the per-device joint shard length (joint_q_shape[2]); the padded total across
        // the ring is L * ring_size. The true (unpadded) joint token count is args.logical_l, which
        // may be smaller than the padded total when the joint prompt leaves pad rows on the global
        // tail. This mirrors how the spatial path keeps logical_n <= the padded gathered N_global.
        const uint32_t padded_L = L * args.ring_size;
        TT_FATAL(args.logical_l > 0, "logical_l must be provided and > 0 for the sharded-joint path");
        TT_FATAL(
            L % tt::constants::TILE_HEIGHT == 0,
            "joint shard seq ({}) must be tile-aligned (TILE_HEIGHT={})",
            L,
            tt::constants::TILE_HEIGHT);
        TT_FATAL(
            args.logical_l <= padded_L,
            "logical_l ({}) must be <= the padded joint length (per-shard {} * ring_size {} = {})",
            args.logical_l,
            L,
            args.ring_size,
            padded_L);
        TT_FATAL(
            tensor_args.gathered_joint_k->logical_shape()[2] == padded_L,
            "gathered joint K seq ({}) must equal the padded joint length ({})",
            tensor_args.gathered_joint_k->logical_shape()[2],
            padded_L);
        TT_FATAL(
            tensor_args.gathered_joint_v->logical_shape()[2] == padded_L,
            "gathered joint V seq ({}) must equal the padded joint length ({})",
            tensor_args.gathered_joint_v->logical_shape()[2],
            padded_L);

        // Mode incompatibilities: none of these combinations are reasoned about for sharded-joint.
        TT_FATAL(!args.is_causal, "sharded joint is incompatible with is_causal");
        TT_FATAL(!args.is_balanced, "sharded joint is incompatible with is_balanced (zigzag)");
        TT_FATAL(!args.is_cross, "sharded joint is incompatible with is_cross");
        TT_FATAL(
            !has_indexed_kv_cache,
            "sharded joint is incompatible with indexed KV cache (host kv_cache_batch_idx or metadata)");
        TT_FATAL(
            !has_kv_pad_rotation,
            "sharded joint is incompatible with KV-pad rotation (host kv_actual_isl or metadata)");

        // Page-size parity: joint K/V are appended to the same fused all-gather list as spatial K/V.
        // The AG validator enforces uniform page size; assert explicitly for a clear error on divergence.
        TT_FATAL(
            tensor_args.joint_k->mesh_buffer().page_size() == tensor_args.input_k.mesh_buffer().page_size(),
            "joint K page size ({}) must match spatial K page size ({}) for fused all-gather",
            tensor_args.joint_k->mesh_buffer().page_size(),
            tensor_args.input_k.mesh_buffer().page_size());
    } else if (args.logical_l > 0 && has_joint_tensors && L != args.logical_l) {
        TT_FATAL(
            false,
            "joint per-device seq ({}) must equal logical_l (replicated) or logical_l/ring_size (sharded). "
            "logical_l={}, ring_size={}",
            L,
            args.logical_l,
            args.ring_size);
    }

    TT_FATAL(
        N_global >= N_local_kv * args.ring_size,
        "Gathered K seq length must be >= per-device K shard times ring size. Got N_global: {}, N_local_kv: {}, "
        "ring_size: {}",
        N_global,
        N_local_kv,
        args.ring_size);
    TT_FATAL(
        k_shape[2] == v_shape[2],
        "K sequence length must be equal to V sequence length. Got K: {}, V: {}",
        k_shape[2],
        v_shape[2]);

    if (!has_latent_v) {
        const bool tensor_mha = (NQH == NKH) && (NKH == NVH);
        const bool tensor_separate_v_shared_k = (NKH == 1) && (NVH == NQH);
        const bool tensor_gqa_grouped_kv =
            ring_joint::is_gqa_grouped_kv_head_mode(/*v_shares_k_buffer=*/false, NQH, NKH, NVH);

        TT_FATAL(
            tensor_mha || tensor_separate_v_shared_k || tensor_gqa_grouped_kv,
            "Unsupported tensor-V head relationship. Expected MHA (NQH == NKH == NVH), separate-V shared-K "
            "(NKH == 1 && NVH == NQH), or GQA (NKH == NVH < NQH && NQH % NKH == 0). Got NQH: {}, "
            "NKH: {}, NVH: {}",
            NQH,
            NKH,
            NVH);
        TT_FATAL(
            !has_joint_tensors || !tensor_gqa_grouped_kv,
            "Ring joint SDPA GQA with joint tensors is unsupported. Got NQH: {}, NKH: {}, NVH: {}",
            NQH,
            NKH,
            NVH);
    } else {
        TT_FATAL(
            NKH == NVH || NKH == 1,
            "K num_heads must be equal to V num_heads or 1 in latent-V mode. Got K: {}, V: {}",
            NKH,
            NVH);
    }

    TT_FATAL(
        N_local_q % tt::constants::TILE_HEIGHT == 0,
        "Per-device Q seq length must be divisible by TILE_HEIGHT. Got N_local_q: {}, TILE_HEIGHT: {}",
        N_local_q,
        tt::constants::TILE_HEIGHT);
    TT_FATAL(
        N_local_kv % tt::constants::TILE_HEIGHT == 0,
        "Per-device K/V seq length must be divisible by TILE_HEIGHT. Got N_local_kv: {}, TILE_HEIGHT: {}",
        N_local_kv,
        tt::constants::TILE_HEIGHT);
    TT_FATAL(
        v_local_seq == N_local_kv,
        "V local seq length must match K local seq length. Got V: {}, K: {}",
        v_local_seq,
        N_local_kv);

    // Validate padding: Only the sequence dimension may be padded
    auto validate_padding = [](const Tensor& tensor) {
        const auto& logical_shape = tensor.logical_shape();
        const auto& padded_shape = tensor.padded_shape();
        TT_FATAL(logical_shape[0] == padded_shape[0], "Padding is not supported on the batch dimension");
        TT_FATAL(logical_shape[1] == padded_shape[1], "Padding is not supported on the num_heads dimension");
        TT_FATAL(logical_shape[3] == padded_shape[3], "Padding is not supported on the head_dim dimension");
    };

    for (const auto& tensor : sdpa_input_tensors) {
        validate_padding(tensor);
    }
}

void RingJointSDPADeviceOperation::validate_on_program_cache_hit(
    const RingJointSDPAParams& args, const RingJointSDPAInputs& tensor_args) {
    validate_metadata_tensors(tensor_args, args.kv_stripe_split);
    validate_runtime_patched_scalars(args, tensor_args);
    if (args.dynamic_local_n) {
        // The hash dropped the per-chip length: re-check the feature set and what the length bounds.
        validate_dynamic_local_n(args, tensor_args);
        const auto N_local_q = tensor_args.input_q.logical_shape()[2];
        const auto N_local_kv = tensor_args.local_kv_seq_len();
        const auto capacity = tensor_args.gathered_k.logical_shape()[2];
        TT_FATAL(
            N_local_q % tt::constants::TILE_HEIGHT == 0 && N_local_q == N_local_kv &&
                N_local_kv == tensor_args.input_v->logical_shape()[2],
            "dynamic_local_n: per-chip Q/K/V seq lengths must be equal multiples of {}. Got Q: {}, K: {}, V: {}",
            tt::constants::TILE_HEIGHT,
            N_local_q,
            N_local_kv,
            tensor_args.input_v->logical_shape()[2]);
        TT_FATAL(
            static_cast<uint64_t>(N_local_kv) * args.ring_size <= capacity &&
                (!tensor_args.gathered_v.has_value() || tensor_args.gathered_v->logical_shape()[2] == capacity),
            "dynamic_local_n: per-chip K/V seq {} x ring {} exceeds the gathered buffer capacity {}",
            N_local_kv,
            args.ring_size,
            capacity);
    }
}

RingJointSDPAResultSpec RingJointSDPADeviceOperation::compute_output_specs(
    const RingJointSDPAParams& args, const RingJointSDPAInputs& tensor_args) {
    const auto& input = tensor_args.input_q;
    const bool has_joint_tensors = tensor_args.joint_q.has_value();
    const auto v_head_dim = tensor_args.v_head_dim(args.latent_v_head_dim, args.v_heads_in_row);
    auto joint_output_shape = input.logical_shape();
    joint_output_shape[2] = 0;
    joint_output_shape[3] = v_head_dim;
    uint32_t joint_padded_seq = 0;
    if (has_joint_tensors) {
        joint_output_shape = tensor_args.joint_q.value().logical_shape();
        joint_output_shape[3] = v_head_dim;
        joint_padded_seq = tensor_args.joint_q.value().padded_shape()[2];
    }

    auto stats_shape = input.logical_shape();
    stats_shape[3] = 1;
    // 2× the sequence length: first half stores running max, second half stores running sum.
    // Used as DRAM scratch for multi-Q-chunk deferred norm round-trips between ring iterations.
    stats_shape[2] = (input.padded_shape()[2] + joint_padded_seq) * 2;

    auto out_shape = input.logical_shape();
    // head dim as v head dim
    out_shape[3] = v_head_dim;
    if (args.output_concat_heads) {  // [B, 1, N_local, NH * vDH]
        out_shape[3] = v_head_dim * input.logical_shape()[1];
        out_shape[1] = 1;
    }

    return {
        tt::tt_metal::TensorSpec(
            out_shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), args.output_memory_config)),
        tt::tt_metal::TensorSpec(
            joint_output_shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), args.output_memory_config)),
        tt::tt_metal::TensorSpec(
            stats_shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), args.output_memory_config))};
}

RingJointSDPAResult RingJointSDPADeviceOperation::create_output_tensors(
    const RingJointSDPAParams& args, const RingJointSDPAInputs& tensor_args) {
    auto output_specs = compute_output_specs(args, tensor_args);
    return {
        create_device_tensor(output_specs[RING_JOINT_SDPA_OUTPUT_IDX], tensor_args.input_q.device()),
        create_device_tensor(output_specs[RING_JOINT_SDPA_JOINT_OUTPUT_IDX], tensor_args.input_q.device()),
        create_device_tensor(output_specs[RING_JOINT_SDPA_STATS_OUTPUT_IDX], tensor_args.input_q.device()),
    };
}

ttsl::hash::hash_t RingJointSDPADeviceOperation::compute_program_hash(
    const RingJointSDPAParams& args, const RingJointSDPAInputs& tensor_args) {
    // Under KV-pad rotation the kernels take the length from kv_actual_isl (host-patched or read on-device), so
    // logical_n leaves the key and one program serves every length. The dynamic path does the same with its
    // logical_n tensor; the static path keeps logical_n in the key (and compiled in) as before.
    const bool kv_pad_rotation_enabled = kv_pad_rotation_active(args, tensor_args);
    const auto cache_key_logical_n =
        (kv_pad_rotation_enabled || (args.dynamic_local_n && tensor_args.has_logical_n_tensor())) ? 0 : args.logical_n;

    if (args.dynamic_local_n) {
        // Q/K/V enter without their row count; the gathered buffers keep their full spec (their capacity sizes
        // the CBs). The presence bits key the kernel build like the static branch.
        using ttnn::operations::common::hash_spec_without_rows;
        return tt::tt_metal::operation::hash_operation<RingJointSDPADeviceOperation>(
            args.dynamic_local_n,
            hash_spec_without_rows(tensor_args.input_q),
            hash_spec_without_rows(tensor_args.input_k),
            hash_spec_without_rows(tensor_args.input_v),
            tensor_args.gathered_k.tensor_spec(),
            tensor_args.gathered_v.has_value()
                ? std::optional<tt::tt_metal::TensorSpec>(tensor_args.gathered_v->tensor_spec())
                : std::nullopt,
            tensor_args.logical_n_tensor.has_value()
                ? std::optional<tt::tt_metal::TensorSpec>(tensor_args.logical_n_tensor->tensor_spec())
                : std::nullopt,
            args.joint_strategy,
            args.scale,
            args.is_causal,
            args.is_balanced,
            args.is_cross,
            args.logical_l,
            args.ring_size,
            args.kv_stripe_split,
            args.precision,
            args.program_config,
            args.ccl_core_grid_offset,
            args.sliding_window_size,
            args.all_gather_operation_attributes,
            args.dynamic_local_n,
            tensor_args.joint_q.has_value(),
            tensor_args.joint_is_sharded(),
            tensor_args.attention_sink.has_value(),
            tensor_args.has_metadata(),
            tensor_args.has_logical_l_tensor(),
            tensor_args.has_kv_valid_end(),
            tensor_args.has_latent_v(),
            args.kv_cache_batch_idx.has_value(),
            args.has_kv_pad_rotation(),
            args.circular_kv_cache,
            args.latent_v_head_dim,
            args.output_concat_heads,
            args.v_heads_in_row);
    }

    std::vector<Tensor> input_tensors = {tensor_args.input_q, tensor_args.input_k};
    if (tensor_args.input_v.has_value()) {
        input_tensors.emplace_back(tensor_args.input_v.value());
    }
    if (tensor_args.joint_q.has_value()) {
        input_tensors.emplace_back(tensor_args.joint_q.value());
        input_tensors.emplace_back(tensor_args.joint_k.value());
    }
    if (tensor_args.joint_v.has_value()) {
        input_tensors.emplace_back(tensor_args.joint_v.value());
    }
    input_tensors.emplace_back(tensor_args.gathered_k);
    if (tensor_args.gathered_v.has_value()) {
        input_tensors.emplace_back(tensor_args.gathered_v.value());
    }
    if (tensor_args.attention_sink.has_value()) {
        input_tensors.emplace_back(tensor_args.attention_sink.value());
    }

    return tt::tt_metal::operation::hash_operation<RingJointSDPADeviceOperation>(
        input_tensors,
        args.joint_strategy,
        args.scale,
        args.is_causal,
        args.is_balanced,
        args.is_cross,
        cache_key_logical_n,
        args.logical_l,
        tensor_args.joint_is_sharded(),
        args.ring_size,
        args.kv_stripe_split,
        args.output_concat_heads,
        args.v_heads_in_row,
        args.precision,
        args.program_config,
        args.ccl_core_grid_offset,
        args.kv_cache_batch_idx.has_value(),
        kv_pad_rotation_enabled,
        tensor_args.has_metadata(),
        // The metadata, logical_n / logical_l and kv_valid_end tensors' accessors are baked into compile-time args,
        // and presence changes how the kernels compile, so each is keyed by its optional spec. Only the spec is keyed,
        // never the value; the numeric attrs above hash as stable placeholders.
        optional_spec(tensor_args.slot_id),
        optional_spec(tensor_args.kv_actual_isl),
        optional_spec(tensor_args.logical_n_tensor),
        optional_spec(tensor_args.logical_l_tensor),
        optional_spec(tensor_args.kv_valid_end),
        // The layer fold is baked into kernel runtime args only on the metadata path; the host path re-patches
        // the folded index per dispatch, so keying the factors there would only multiply programs per layer.
        tensor_args.has_metadata() ? args.kv_cache_num_layers : 0u,
        tensor_args.has_metadata() ? args.kv_cache_layer_idx : 0u,
        args.circular_kv_cache,
        tensor_args.has_latent_v(),
        tensor_args.v_num_heads(args.v_heads_in_row),
        tensor_args.v_head_dim(args.latent_v_head_dim, args.v_heads_in_row),
        args.sliding_window_size,
        args.all_gather_operation_attributes,
        args.all_gather_tensor_args);
}

tt::tt_metal::operation::OpPerformanceModelGeneral<Tensors> RingJointSDPADeviceOperation::create_op_performance_model(
    const RingJointSDPAParams& args, const RingJointSDPAInputs& tensor_args, RingJointSDPAResult& output_tensors) {
    Tensors input_tensors = {tensor_args.input_q, tensor_args.input_k};
    if (tensor_args.input_v.has_value()) {
        input_tensors.emplace_back(tensor_args.input_v.value());
    }
    if (tensor_args.joint_q.has_value()) {
        input_tensors.emplace_back(tensor_args.joint_q.value());
        input_tensors.emplace_back(tensor_args.joint_k.value());
    }
    if (tensor_args.joint_v.has_value()) {
        input_tensors.emplace_back(tensor_args.joint_v.value());
    }
    input_tensors.emplace_back(tensor_args.gathered_k);
    if (tensor_args.gathered_v.has_value()) {
        input_tensors.emplace_back(tensor_args.gathered_v.value());
    }
    if (tensor_args.attention_sink.has_value()) {
        input_tensors.emplace_back(tensor_args.attention_sink.value());
    }

    auto& output_tensor = output_tensors[RING_JOINT_SDPA_OUTPUT_IDX];
    auto arch = output_tensor.storage_type() == StorageType::DEVICE ? output_tensor.device()->arch()
                                                                    : ttnn::GetDefaultDevice()->arch();

    if (arch != tt::ARCH::WORMHOLE_B0 && arch != tt::ARCH::BLACKHOLE) {
        log_warning(tt::LogOp, "RingJointSDPA perf model does not support arch '{}'", enchantum::to_string(arch));
        return operation::OpPerformanceModelGeneral<Tensors>(input_tensors, output_tensors, 0);
    }

    const auto& q_shape = tensor_args.input_q.logical_shape();
    const auto& gathered_k_shape = tensor_args.gathered_k.logical_shape();

    CoreCoord grid = args.program_config.has_value() ? args.program_config->compute_with_storage_grid_size
                                                     : output_tensor.device()->compute_with_storage_grid_size();
    // QK^T and softmax @ V dominate the modeled cycles: the recipe's matmul fidelity.
    const tt::tt_metal::MathFidelity fidelity = ttnn::operations::transformer::sdpa::detail::recipe_math_fidelity(
        args.precision, tensor_args.gathered_k.dtype());

    const uint32_t B = q_shape[0];
    const uint32_t NQH = q_shape[1];
    const uint32_t N_local = q_shape[2];
    // Under dynamic_local_n the gathered buffer is the capacity; the work is the live length.
    const uint32_t N_global = args.dynamic_local_n ? N_local * args.ring_size : gathered_k_shape[2];
    const bool has_joint_tensors =
        tensor_args.joint_q.has_value() || tensor_args.joint_k.has_value() || tensor_args.joint_v.has_value();
    const uint32_t L = tensor_args.joint_q.has_value() ? tensor_args.joint_q.value().logical_shape()[2] : 0;
    const uint32_t DH = q_shape[3];
    const uint32_t DV = tensor_args.v_head_dim(args.latent_v_head_dim, args.v_heads_in_row);

    if (args.has_sliding_window() && !has_joint_tensors) {
        const uint32_t q_chunks = tt::div_up(N_local, args.get_q_chunk_size());
        const uint32_t scheduled_q_work = B * NQH * q_chunks;
        const uint32_t active_cores = std::min<uint32_t>(grid.x * grid.y, scheduled_q_work);
        const uint32_t q_global_start =
            static_cast<uint32_t>(args.logical_n) - N_local * static_cast<uint32_t>(args.ring_size);
        int ideal_cycles = compute_sliding_window_sdpa_ideal_cycles(
            B,
            NQH,
            N_local,
            static_cast<uint32_t>(args.ring_size),
            q_global_start,
            args.sliding_window_size.value(),
            DH,
            DV,
            fidelity,
            active_cores);
        return operation::OpPerformanceModelGeneral<Tensors>(input_tensors, output_tensors, ideal_cycles);
    }

    if (args.is_causal && args.has_kv_pad_rotation() && !has_joint_tensors) {
        const uint32_t logical_n = static_cast<uint32_t>(args.logical_n);
        const uint32_t prefix_k = args.kv_actual_isl.value();
        const uint32_t new_q_global = logical_n - prefix_k;
        const uint32_t ring_size = static_cast<uint32_t>(args.ring_size);
        int ideal_cycles = compute_chunked_causal_sdpa_ideal_cycles(
            B, NQH, new_q_global, prefix_k, ring_size, DH, DV, fidelity, grid.x * grid.y);
        return operation::OpPerformanceModelGeneral<Tensors>(input_tensors, output_tensors, ideal_cycles);
    }

    // RingJointSDPA: local Q and joint Q attend to (gathered K + joint K)
    // Total Q dimension: N_local + L, Total K dimension: N_global + L
    const uint32_t cat_Sq = N_local + L;
    const uint32_t cat_Sk = N_global + L;

    // Single attention pass over concatenated dimensions
    int ideal_cycles = operations::transformer::sdpa::compute_sdpa_ideal_cycles(
        B, NQH, cat_Sq, cat_Sk, DH, DV, args.is_causal, fidelity, grid.x * grid.y);

    return operation::OpPerformanceModelGeneral<Tensors>(input_tensors, output_tensors, ideal_cycles);
}

RingJointSDPAResult ring_joint_scaled_dot_product_attention(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const std::optional<ttnn::Tensor>& input_tensor_v,
    const std::optional<ttnn::Tensor>& joint_tensor_q,
    const std::optional<ttnn::Tensor>& joint_tensor_k,
    const std::optional<ttnn::Tensor>& joint_tensor_v,
    ttnn::Tensor& persistent_output_buffer_k,
    const std::optional<ttnn::Tensor>& persistent_output_buffer_v,
    const std::optional<ttnn::Tensor>& persistent_output_buffer_joint_k,
    const std::optional<ttnn::Tensor>& persistent_output_buffer_joint_v,
    const std::string& joint_strategy,
    const std::size_t logical_n,
    const std::size_t logical_l,
    ttnn::operations::transformer::SDPAProgramConfig program_config,
    const int32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const uint32_t num_links,
    const std::optional<uint32_t> cluster_axis,
    const ttnn::MeshDevice& mesh_device,
    const ttnn::ccl::Topology topology,
    const CoreCoord ccl_core_grid_offset,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    const bool is_causal,
    const bool is_balanced,
    const bool is_cross,
    const std::optional<float> scale,
    const ttnn::ccl::CoreAllocationStrategy core_allocation_strategy,
    const std::optional<uint32_t> kv_cache_batch_idx,
    const std::optional<uint32_t> kv_actual_isl,
    const std::optional<uint32_t> latent_v_head_dim,
    const std::optional<ttnn::Tensor>& attention_sink,
    const std::optional<ttnn::Tensor>& slot_id,
    const std::optional<ttnn::Tensor>& kv_actual_isl_tensor,
    const uint32_t kv_cache_num_layers,
    const uint32_t kv_cache_layer_idx,
    const std::optional<uint32_t> sliding_window_size,
    const bool circular_kv_cache,
    const std::optional<ttnn::Tensor>& logical_n_tensor,
    const std::optional<ttnn::Tensor>& logical_l_tensor,
    const std::optional<ttnn::Tensor>& kv_valid_end_tensor,
    const bool dynamic_local_n,
    bool output_concat_heads,
    bool v_heads_in_row,
    const std::optional<ttnn::operations::transformer::SDPAPrecision> precision) {
    using OperationType = ttnn::prim::RingJointSDPADeviceOperation;

    log_debug(
        tt::LogOp,
        "Launching RingJointSDPA with core_allocation_strategy {}",
        enchantum::to_string(core_allocation_strategy));

    /**
     * Create RingAttentionAllGatherAsync struct.
     * It will be a member of the RingJointScaledDotProductAttention struct.
     */
    const auto& mesh_view = mesh_device.get_view();
    TT_FATAL(
        mesh_view.is_mesh_2d(),
        "all-gather invoked with cluster_axis API without 2D mesh, which is currently unsupported");
    int32_t rank = input_tensor_k.logical_shape().rank();
    int32_t gather_dim = (dim < 0) ? rank + dim : dim;

    TT_FATAL(
        gather_dim >= -rank && gather_dim <= rank - 1,
        "Dimension input should be in between -{} and {}, but has {}",
        rank,
        rank - 1,
        dim);

    const bool full_mesh = !cluster_axis.has_value();
    const auto& mesh_shape = mesh_device.shape();
    std::size_t num_devices =
        full_mesh ? mesh_shape.mesh_size() : (*cluster_axis == 0 ? mesh_view.num_rows() : mesh_view.num_cols());
    // A full-mesh route (snake_orientation, closure, route_plan_hash) is filled in by the program factory on a
    // program-cache miss; here they stay at their defaults.
    ttnn::ccl::snake_ring::Orientation snake_orientation = ttnn::ccl::snake_ring::Orientation::Row;
    uint32_t mesh_rows = 0;
    uint32_t mesh_cols = 0;
    std::optional<uint64_t> route_plan_hash;
    ttnn::ccl::Topology resolved_topology = topology;
    uint32_t resolved_kv_stripe_split = 1;
    // Split KV numbers its KV stripes SP-major: row-major over the mesh with Q's sequence on axis 0,
    // column-major with it on axis 1 (the 4x4 prefill stages, SP on the 4-wide ring axis).
    bool column_major_ranks = false;
    if (full_mesh) {
        TT_FATAL(
            topology == ttnn::ccl::Topology::Ring || topology == ttnn::ccl::Topology::Linear,
            "ring_mla cluster_axis=None requires Ring or Linear topology");
        TT_FATAL(
            ttnn::operations::ccl::common::has_row_major_mesh_coordinates(input_tensor_q) &&
                ttnn::operations::ccl::common::has_row_major_mesh_coordinates(input_tensor_k) &&
                ttnn::operations::ccl::common::has_row_major_mesh_coordinates(persistent_output_buffer_k),
            "ring_mla cluster_axis=None requires row-major mesh coordinates for Q, KV, and the persistent buffer");
        const uint32_t q_shards = ttnn::operations::ccl::common::tensor_dim_shard_factor(input_tensor_q, 2);
        const uint32_t kv_shards = ttnn::operations::ccl::common::tensor_dim_shard_factor(input_tensor_k, gather_dim);
        TT_FATAL(
            kv_shards == num_devices,
            "Full-mesh ring MLA requires KV sequence shards on every device (dim {}); got {} shards on {} devices",
            gather_dim,
            kv_shards,
            num_devices);
        TT_FATAL(
            q_shards > 0 && kv_shards % q_shards == 0,
            "KV shard count must be divisible by Q sequence shard count; got {} KV and {} Q shards",
            kv_shards,
            q_shards);
        resolved_kv_stripe_split = kv_shards / q_shards;
        if (resolved_kv_stripe_split > 1) {
            const auto& placements = input_tensor_q.tensor_topology().placements();
            const uint32_t dims = input_tensor_q.logical_shape().rank();
            const auto q_sequence_on = [&](uint32_t axis) {
                return ttnn::operations::ccl::common::placement_shards_tensor_dim(placements[axis], 2, dims) &&
                       !ttnn::operations::ccl::common::placement_shards_tensor_dim(placements[1 - axis], 2, dims) &&
                       q_shards == mesh_shape[axis] && resolved_kv_stripe_split == mesh_shape[1 - axis];
            };
            TT_FATAL(
                placements.size() == 2 && (q_sequence_on(0) || q_sequence_on(1)),
                "Split KV requires Q sequence sharded only on one mesh axis and the extra KV stripes on the other. "
                "Got {} Q shards, mesh shape {}, KV/Q shard ratio {}",
                q_shards,
                mesh_shape,
                resolved_kv_stripe_split);
            column_major_ranks = !q_sequence_on(0);
            const uint32_t q_slab = input_tensor_q.logical_shape()[2];
            TT_FATAL(
                q_slab % (resolved_kv_stripe_split * tt::constants::TILE_HEIGHT) == 0,
                "Q slab must divide into tile-aligned KV regions");
        }
        TT_FATAL(
            is_replicated_across_complete_mesh(persistent_output_buffer_k),
            "ring_mla cluster_axis=None requires the persistent gathered-KV buffer to be replicated across the "
            "complete mesh");

        const auto fabric_config = tt::tt_fabric::GetFabricConfig(mesh_device);
        // A full mesh is gathered as one snake across both axes, which only a 2D fabric can route.
        TT_FATAL(
            tt::tt_fabric::is_2d_fabric_config(fabric_config),
            "ring_mla cluster_axis=None requires a 2D fabric config (FABRIC_2D or FABRIC_2D_TORUS_X/Y/XY), got {}",
            fabric_config);
        TT_FATAL(
            mesh_shape.dims() == 2 && mesh_shape.mesh_size() <= std::numeric_limits<uint32_t>::digits,
            "ring_mla supports a 2D mesh of at most {} full-mesh ranks, got {}",
            std::numeric_limits<uint32_t>::digits,
            mesh_shape);
        // The route is proved on a program-cache miss (prove_full_mesh_route in the program factory), not here,
        // where it would walk the fabric control plane on every call. It decides closure (Ring or Linear); the
        // caller's topology only asked for a full-mesh gather, so it is not kept and Ring and Linear share a program.
        resolved_topology = ttnn::ccl::Topology::Ring;
        mesh_rows = mesh_shape[0];
        mesh_cols = mesh_shape[1];
    } else {
        TT_FATAL(
            *cluster_axis < mesh_shape.dims(),
            "ring_mla cluster_axis must be an in-range mesh axis or None; got {} for mesh {}",
            *cluster_axis,
            mesh_shape);
    }

    auto all_gather_operation_attributes = ttnn::experimental::prim::RingAttentionAllGatherAsyncParams{
        gather_dim,
        num_links,
        num_devices,
        persistent_output_buffer_k.memory_config(),
        resolved_topology,
        multi_device_global_semaphore,
        subdevice_id,
        cluster_axis,
        core_allocation_strategy,
        full_mesh,
        snake_orientation,
        mesh_rows,
        mesh_cols,
        route_plan_hash,
        column_major_ranks};
    std::vector<Tensor> all_gather_input_tensors = {input_tensor_k};
    std::vector<std::optional<Tensor>> all_gather_output_tensors = {persistent_output_buffer_k};
    if (input_tensor_v.has_value()) {
        TT_FATAL(
            persistent_output_buffer_v.has_value(),
            "persistent_output_buffer_v must be provided when input_tensor_v is provided");
        TT_FATAL(
            !latent_v_head_dim.has_value(),
            "latent_v_head_dim is only valid when input_tensor_v is omitted for latent-V mode");
        all_gather_input_tensors.push_back(input_tensor_v.value());
        all_gather_output_tensors.push_back(persistent_output_buffer_v);
    } else {
        TT_FATAL(
            !persistent_output_buffer_v.has_value(),
            "persistent_output_buffer_v must be omitted when input_tensor_v is omitted for latent-V mode");
        TT_FATAL(latent_v_head_dim.has_value(), "latent_v_head_dim must be provided when input_tensor_v is omitted");
        TT_FATAL(
            !joint_tensor_q.has_value() && !joint_tensor_k.has_value() && !joint_tensor_v.has_value(),
            "joint tensors must be omitted when input_tensor_v is omitted for latent-V mode");
    }

    // Detect sharded-joint path: each device holds a per-device joint shard (padded, tile-aligned),
    // smaller than the true joint length. On the replicated path each device holds the full joint,
    // so joint_seq == logical_l. The padded total gathered across the ring is joint_seq * num_devices,
    // which may exceed the true logical_l when the prompt leaves pad rows on the global tail.
    const std::size_t joint_seq =
        joint_tensor_k.has_value() ? static_cast<std::size_t>(joint_tensor_k->logical_shape()[2]) : 0;
    const bool joint_is_sharded = (logical_l > 0) && (joint_seq > 0) && (joint_seq < logical_l);

    // For the sharded-joint path: allocate gather scratch buffers before building the AG list,
    // because all_gather_output_tensors must contain real tensors (nullopt is a fatal error).
    std::optional<Tensor> resolved_gathered_joint_k;
    std::optional<Tensor> resolved_gathered_joint_v;
    if (joint_is_sharded) {
        TT_FATAL(
            joint_tensor_k.has_value() && joint_tensor_v.has_value(),
            "Joint K and V must be provided for the sharded-joint path");
        // The gather concatenates one padded shard from each device, so the scratch buffer is sized
        // to the padded total (joint_seq * num_devices), not the true logical_l. Extra tail rows are
        // pad tokens that the kernels mask/skip.
        const auto& jk = joint_tensor_k.value();
        auto jk_shape = jk.logical_shape();
        jk_shape[2] = static_cast<uint32_t>(joint_seq * num_devices);
        resolved_gathered_joint_k =
            persistent_output_buffer_joint_k.has_value()
                ? persistent_output_buffer_joint_k.value()
                : create_device_tensor(
                      TensorSpec(jk_shape, TensorLayout(jk.dtype(), PageConfig(Layout::TILE), jk.memory_config())),
                      jk.device());

        const auto& jv = joint_tensor_v.value();
        auto jv_shape = jv.logical_shape();
        jv_shape[2] = static_cast<uint32_t>(joint_seq * num_devices);
        resolved_gathered_joint_v =
            persistent_output_buffer_joint_v.has_value()
                ? persistent_output_buffer_joint_v.value()
                : create_device_tensor(
                      TensorSpec(jv_shape, TensorLayout(jv.dtype(), PageConfig(Layout::TILE), jv.memory_config())),
                      jv.device());

        all_gather_input_tensors.push_back(joint_tensor_k.value());
        all_gather_output_tensors.push_back(resolved_gathered_joint_k);
        all_gather_input_tensors.push_back(joint_tensor_v.value());
        all_gather_output_tensors.push_back(resolved_gathered_joint_v);
    }

    auto all_gather_tensor_args = ttnn::experimental::prim::RingAttentionAllGatherAsyncInputs{
        std::move(all_gather_input_tensors), std::move(all_gather_output_tensors)};

    auto operation_attributes = OperationType::operation_attributes_t(
        joint_strategy,
        scale,
        is_causal,
        is_balanced,
        is_cross,
        logical_n,
        logical_l,
        num_devices,
        tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG,
        std::move(program_config),
        std::move(all_gather_operation_attributes),
        std::move(all_gather_tensor_args),
        ccl_core_grid_offset,
        kv_cache_batch_idx,
        kv_actual_isl,
        latent_v_head_dim.value_or(0),
        kv_cache_num_layers,
        kv_cache_layer_idx,
        sliding_window_size,
        circular_kv_cache,
        resolved_kv_stripe_split,
        dynamic_local_n,
        output_concat_heads,
        v_heads_in_row,
        precision.value_or(ttnn::operations::transformer::SDPAPrecision::STANDARD));

    auto tensor_args = OperationType::tensor_args_t{
        .input_q = input_tensor_q,
        .input_k = input_tensor_k,
        .input_v = input_tensor_v,
        .joint_q = joint_tensor_q,
        .joint_k = joint_tensor_k,
        .joint_v = joint_tensor_v,
        .gathered_k = persistent_output_buffer_k,
        .gathered_v = persistent_output_buffer_v,
        .attention_sink = attention_sink,
        // Declaration order in RingJointSDPAInputs: gathered_joint_k/v precede slot_id/kv_actual_isl,
        // and C++20 requires designated initializers in declaration order.
        .gathered_joint_k = resolved_gathered_joint_k,
        .gathered_joint_v = resolved_gathered_joint_v,
        .slot_id = slot_id,
        .kv_actual_isl = kv_actual_isl_tensor,
        .logical_n_tensor = logical_n_tensor,
        .logical_l_tensor = logical_l_tensor,
        .kv_valid_end = kv_valid_end_tensor};

    resolve_ring_joint_blocking(operation_attributes, tensor_args);
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
