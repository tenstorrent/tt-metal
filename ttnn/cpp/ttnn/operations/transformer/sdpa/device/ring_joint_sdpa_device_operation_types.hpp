// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <optional>
#include <tuple>
#include <utility>

#include "ttnn/core.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/ring_attention_all_gather_async_device_operation_types.hpp"
#include "ttnn/operations/transformer/sdpa_config.hpp"
#include "ttnn/operations/transformer/sdpa/device/ring_fusion.hpp"

namespace ttnn::prim {

struct RingJointSDPAParams {
    std::string joint_strategy;
    std::optional<float> scale;
    bool is_causal = false;
    bool is_balanced = false;
    bool is_cross = false;
    std::size_t logical_n = 0;
    std::size_t logical_l = 0;
    std::size_t ring_size = 0;
    tt::tt_metal::MemoryConfig output_memory_config;
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config;
    experimental::prim::RingAttentionAllGatherAsyncParams all_gather_operation_attributes;
    experimental::prim::RingAttentionAllGatherAsyncInputs all_gather_tensor_args;
    CoreCoord ccl_core_grid_offset;
    std::optional<std::uint32_t> kv_cache_batch_idx = std::nullopt;
    std::optional<std::uint32_t> kv_actual_isl = std::nullopt;
    uint32_t latent_v_head_dim = 0;
    uint32_t kv_cache_num_layers = 1;
    uint32_t kv_cache_layer_idx = 0;
    std::optional<uint32_t> sliding_window_size = std::nullopt;
    // Circular (bounded) sliding KV cache: the local K/V shard is a circular buffer of whole
    // Q-sized slabs (chunk group g lives in local slab g % n_slabs; the writer wraps host-side).
    // The slab count is DERIVED on-device from the cache/Q geometry (N_local_kv / N_local_q) —
    // callers only opt in. false = unbounded cache (byte-identical to the pre-existing behavior).
    // Requires chunked sliding + kv_actual_isl.
    bool circular_kv_cache = false;
    // Internal structural ratio, derived from Q/KV sequence distributions.
    uint32_t kv_stripe_split = 1;
    // The per-chip padded length N_local is a runtime quantity: the hash ignores it and the kernels take it
    // from one common runtime word. Supported feature set: validate_dynamic_local_n.
    bool dynamic_local_n = false;
    // false: output [B, NH, N_local, vDH]. true: the writer packs the heads side by side, output
    // [B, 1, N_local, NH * vDH] (what nlp_concat_heads makes of the false layout); non-causal, unbalanced MHA
    // self-attention only, tile-aligned vDH
    bool output_concat_heads = false;
    // false: V is [B, NHK, N_local, vDH]. true: V arrives as [B, 1, N_local, NHK * vDH], the heads side by side in
    // each row (the QKV projection's v chunk, no head split); the reader takes head h's columns
    // [h * vDHt, (h + 1) * vDHt). Non-causal, unbalanced MHA self-attention only, tile-aligned vDH
    bool v_heads_in_row = false;
    // The precision recipe (device/recipe/sdpa_precision_policy.hpp) that owns the numerics; STANDARD unless the
    // caller names one.
    ttnn::operations::transformer::SDPAPrecision precision = ttnn::operations::transformer::SDPAPrecision::STANDARD;

    // We need a constructor, because all_gather_struct is not default initializable.
    RingJointSDPAParams(
        std::string joint_strategy,
        std::optional<float> scale,
        bool is_causal,
        bool is_balanced,
        bool is_cross,
        std::size_t logical_n,
        std::size_t logical_l,
        std::size_t ring_size,
        tt::tt_metal::MemoryConfig output_memory_config,
        std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config,
        experimental::prim::RingAttentionAllGatherAsyncParams all_gather_operation_attributes,
        experimental::prim::RingAttentionAllGatherAsyncInputs all_gather_tensor_args,
        CoreCoord ccl_core_grid_offset,
        std::optional<std::uint32_t> kv_cache_batch_idx = std::nullopt,
        std::optional<std::uint32_t> kv_actual_isl = std::nullopt,
        uint32_t latent_v_head_dim = 0,
        uint32_t kv_cache_num_layers = 1,
        uint32_t kv_cache_layer_idx = 0,
        std::optional<uint32_t> sliding_window_size = std::nullopt,
        bool circular_kv_cache = false,
        uint32_t kv_stripe_split = 1,
        bool dynamic_local_n = false,
        bool output_concat_heads = false,
        bool v_heads_in_row = false,
        ttnn::operations::transformer::SDPAPrecision precision = ttnn::operations::transformer::SDPAPrecision::STANDARD) :
        joint_strategy(std::move(joint_strategy)),
        scale(scale),
        is_causal(is_causal),
        is_balanced(is_balanced),
        is_cross(is_cross),
        logical_n(logical_n),
        logical_l(logical_l),
        ring_size(ring_size),
        output_memory_config(std::move(output_memory_config)),
        program_config(std::move(program_config)),
        all_gather_operation_attributes(std::move(all_gather_operation_attributes)),
        all_gather_tensor_args(std::move(all_gather_tensor_args)),
        ccl_core_grid_offset(ccl_core_grid_offset),
        kv_cache_batch_idx(kv_cache_batch_idx),
        kv_actual_isl(kv_actual_isl),
        latent_v_head_dim(latent_v_head_dim),
        kv_cache_num_layers(kv_cache_num_layers),
        kv_cache_layer_idx(kv_cache_layer_idx),
        sliding_window_size(sliding_window_size),
        circular_kv_cache(circular_kv_cache),
        kv_stripe_split(kv_stripe_split),
        dynamic_local_n(dynamic_local_n),
        output_concat_heads(output_concat_heads),
        v_heads_in_row(v_heads_in_row),
        precision(precision) {}

    std::uint32_t get_q_chunk_size() const { return program_config.has_value() ? program_config->q_chunk_size : 32; }

    std::uint32_t get_k_chunk_size() const { return program_config.has_value() ? program_config->k_chunk_size : 32; }

    bool has_indexed_kv_cache() const { return kv_cache_batch_idx.has_value(); }

    // Host-path cache batch: the same (user, layer) fold the readers apply to slot_id[0]. Identity with the defaults.
    std::optional<std::uint32_t> cache_batch_idx() const {
        return kv_cache_batch_idx.has_value()
                   ? std::optional<std::uint32_t>(*kv_cache_batch_idx * kv_cache_num_layers + kv_cache_layer_idx)
                   : std::nullopt;
    }

    bool has_kv_pad_rotation() const { return kv_actual_isl.has_value(); }

    uint32_t q_ring_size() const { return static_cast<uint32_t>(ring_size) / kv_stripe_split; }

    bool has_sliding_window() const { return sliding_window_size.value_or(0) > 0; }

    static constexpr auto attribute_names = std::forward_as_tuple(
        "joint_strategy",
        "scale",
        "is_causal",
        "is_balanced",
        "is_cross",
        "logical_n",
        "logical_l",
        "ring_size",
        "precision",
        "program_config",
        "ccl_core_grid_offset",
        "has_kv_cache_batch_idx",
        "host_kv_pad_rotation",
        "latent_v_head_dim",
        "sliding_window_size",
        "circular_kv_cache",
        "kv_stripe_split",
        "dynamic_local_n",
        "all_gather_operation_attributes",
        "all_gather_tensor_args",
        "output_concat_heads",
        "v_heads_in_row");
    auto attribute_values() const {
        return std::make_tuple(
            std::cref(joint_strategy),
            std::cref(scale),
            std::cref(is_causal),
            std::cref(is_balanced),
            std::cref(is_cross),
            // Reflection only; the program hash is computed explicitly (kv_pad_rotation_active needs the tensors).
            std::cref(logical_n),
            std::cref(logical_l),
            std::cref(ring_size),
            std::cref(precision),
            std::cref(program_config),
            std::cref(ccl_core_grid_offset),
            kv_cache_batch_idx.has_value(),
            has_kv_pad_rotation(),
            std::cref(latent_v_head_dim),
            std::cref(sliding_window_size),
            std::cref(circular_kv_cache),
            std::cref(kv_stripe_split),
            std::cref(dynamic_local_n),
            std::cref(all_gather_operation_attributes),
            std::cref(all_gather_tensor_args),
            std::cref(output_concat_heads),
            std::cref(v_heads_in_row));
    }
};

struct RingJointSDPAInputs {
    Tensor input_q;
    Tensor input_k;
    std::optional<Tensor> input_v;
    std::optional<Tensor> joint_q;
    std::optional<Tensor> joint_k;
    std::optional<Tensor> joint_v;
    Tensor gathered_k;
    std::optional<Tensor> gathered_v;
    std::optional<Tensor> attention_sink;

    // Populated on the sharded-joint path only; nullopt on the replicated path.
    // Invariant: joint_is_sharded() <=> gathered_joint_k.has_value()
    std::optional<Tensor> gathered_joint_k;
    std::optional<Tensor> gathered_joint_v;

    // Trace-safe metadata path (both or neither): 1-element uint32 DRAM tensors the kernels read at start, slot_id[0]
    // the cache-user slot and kv_actual_isl[0] the prior valid global KV length, so one captured program replays
    // across chunks and users. Contract: ring_joint_scaled_dot_product_attention docstring (sdpa_nanobind.cpp).
    std::optional<Tensor> slot_id;
    std::optional<Tensor> kv_actual_isl;

    // Trace-safe transport for logical_n / logical_l (opt-in, independent of the metadata path above):
    // single-valued uint32/int32 device tensors read on-device each dispatch. When set, the matching
    // RingJointSDPAParams scalar is a worst-case capacity placeholder (the padded ring total), so every
    // host-side derivation stays valid and the kernels narrow it per dispatch.
    std::optional<Tensor> logical_n_tensor;
    std::optional<Tensor> logical_l_tensor;

    // Global real-token count (metadata path only); attention stops at the tile holding the last real token.
    std::optional<Tensor> kv_valid_end;

    bool has_metadata() const { return slot_id.has_value() && kv_actual_isl.has_value(); }

    bool has_logical_n_tensor() const { return logical_n_tensor.has_value(); }

    bool has_logical_l_tensor() const { return logical_l_tensor.has_value(); }

    bool has_kv_valid_end() const { return kv_valid_end.has_value(); }

    // Chunked-prefill is signalled implicitly by Q being shorter than the per-device K shard:
    // Q is the latest slab, K is the populated prefix from chunk 0 through the current chunk.
    uint32_t local_kv_seq_len() const { return static_cast<uint32_t>(input_k.logical_shape()[2]); }

    // Split KV is block-cyclic from depth one, even when local K is shorter than Q.
    bool is_chunked(uint32_t kv_stripe_split = 1) const {
        return kv_stripe_split > 1 || input_q.logical_shape()[2] < local_kv_seq_len();
    }

    // The metadata path derives KV-pad rotation on-device only for chunked prefill.
    bool kv_pad_from_metadata(uint32_t kv_stripe_split = 1) const {
        return has_metadata() && is_chunked(kv_stripe_split);
    }

    // Circular sliding KV: Q-sized chunk slabs per device in the K/V cache (validation requires
    // whole slabs, and at least two of them, before this is read).
    uint32_t kv_slab_count() const { return local_kv_seq_len() / static_cast<uint32_t>(input_q.logical_shape()[2]); }

    // Latent V: V is omitted and read from K's rows (a prefix of K, or its last vDHt columns when packed).
    bool has_latent_v() const { return !input_v.has_value(); }

    // Packed latent V: K rows are wider than Q's head dim; QK reads K's first DH columns and V its last VDH columns.
    bool has_packed_kv() const { return has_latent_v() && input_k.logical_shape()[3] > input_q.logical_shape()[3]; }

    // Latent V copied from the K chunk in L1.
    bool v_shares_k_buffer() const { return has_latent_v() && !has_packed_kv(); }

    // v_heads_in_row: V is [B, 1, N, NHK * vDH] (RingJointSDPAParams::v_heads_in_row)
    uint32_t v_num_heads(bool v_heads_in_row) const {
        return input_v.has_value() && !v_heads_in_row ? static_cast<uint32_t>(input_v->logical_shape()[1])
                                                      : static_cast<uint32_t>(input_k.logical_shape()[1]);
    }

    uint32_t v_head_dim(uint32_t latent_v_head_dim, bool v_heads_in_row) const {
        if (!input_v.has_value()) {
            return latent_v_head_dim;
        }
        const auto v_width = static_cast<uint32_t>(input_v->logical_shape()[3]);
        return v_heads_in_row ? v_width / static_cast<uint32_t>(input_k.logical_shape()[1]) : v_width;
    }

    // True iff the joint/prompt set is sequence-sharded (L/P per device).
    // Derived from buffer presence so the flag and the buffer cannot drift out of sync.
    bool joint_is_sharded() const { return gathered_joint_k.has_value(); }
};

// KV-pad rotation: the host passes kv_actual_isl, or the chunked metadata path derives it on-device. Program hash,
// compile-time zeroing and validation all go through this rule so they cannot disagree. The all-gather bound
// (compute_gather_valid_Ht) is the deliberate exception: it needs a host length, so it is host-path only.
inline bool kv_pad_rotation_active(const RingJointSDPAParams& args, const RingJointSDPAInputs& tensor_args) {
    return args.has_kv_pad_rotation() || tensor_args.kv_pad_from_metadata(args.kv_stripe_split);
}

// Single-slot indexed KV cache: the host passes kv_cache_batch_idx, or the metadata path supplies the slot on-device.
inline bool indexed_kv_cache_active(const RingJointSDPAParams& args, const RingJointSDPAInputs& tensor_args) {
    return args.has_indexed_kv_cache() || tensor_args.has_metadata();
}

// Self-attention with no sliding window, KV-cache path (chunked prefill, indexed cache, KV-pad rotation), attention
// sink or K / V dtype other than Q's. kv_valid_end needs the metadata path
// (validate_metadata_tensors), so indexed_kv_cache_active covers it.
inline bool plain_self_attention(const RingJointSDPAParams& args, const RingJointSDPAInputs& tensor_args) {
    const auto dtype = tensor_args.input_q.dtype();
    const auto same_dtype = [dtype](const std::optional<Tensor>& t) { return !t.has_value() || t->dtype() == dtype; };
    return !args.is_cross && !args.has_sliding_window() && !tensor_args.is_chunked(args.kv_stripe_split) &&
           !indexed_kv_cache_active(args, tensor_args) && !kv_pad_rotation_active(args, tensor_args) &&
           !tensor_args.attention_sink.has_value() && tensor_args.input_k.dtype() == dtype &&
           tensor_args.gathered_k.dtype() == dtype && same_dtype(tensor_args.input_v) &&
           same_dtype(tensor_args.gathered_v);
}

// Index constants for RingJointSDPAResult vector
constexpr size_t RING_JOINT_SDPA_OUTPUT_IDX = 0;
constexpr size_t RING_JOINT_SDPA_JOINT_OUTPUT_IDX = 1;
constexpr size_t RING_JOINT_SDPA_STATS_OUTPUT_IDX = 2;

// RingJointSDPAResult is a vector of 3 tensors: [output, joint_output, stats_output]
using RingJointSDPAResult = Tensors;

// RingJointSDPAResultSpec is a vector of 3 TensorSpecs: [output, joint_output, stats_output]
using RingJointSDPAResultSpec = std::vector<tt::tt_metal::TensorSpec>;

// The recipe state checkpoints of cores with several Q chunks (recipe_state_layout.hpp): a DRAM buffer the cached
// program owns (allocated on the program-cache miss), not a per-call output.
tt::tt_metal::TensorSpec ring_joint_state_spec(const RingJointSDPAParams& args, const RingJointSDPAInputs& tensor_args);

}  // namespace ttnn::prim
