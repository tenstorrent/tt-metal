// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_attention_sdpa.hpp"

#include <functional>
#include <mutex>
#include <tt-logger/tt-logger.hpp>
#include <vector>

#include "autograd/auto_context.hpp"
#include "autograd/graph_utils.hpp"
#include "metal/common/const_utils.hpp"
#include "metal/ops/ring_sdpa_bw/ring_sdpa_bw.hpp"
#include "metal/ops/ring_sdpa_fw/ring_sdpa_fw.hpp"
#include "ops/distributed/ring_attention_utils.hpp"
#include "ops/scaled_dot_product_attention.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include "ttnn_fixed/distributed/ttnn_ops.hpp"

namespace ttml::ops::distributed {

namespace {

using ttml::metal::AttentionMaskType;
using ttml::metal::ops::RingLoadBalancing;

constexpr auto kRingFwDirection = ttml::metal::ops::ring_sdpa_fw::RingDirection::Backward;
constexpr auto kRingBwDirection = ttml::metal::ops::ring_sdpa_bw::RingDirection::Backward;
constexpr auto kFp32 = ttnn::DataType::FLOAT32;

struct RingSpec {
    uint32_t ring_size = 0U;
    uint32_t cp_axis = 0U;
};

struct RingTensors {
    autograd::TensorPtr query;
    autograd::TensorPtr key;
    autograd::TensorPtr value;
    autograd::TensorPtr out;
};

// FP32 running output and logsumexp.
struct ForwardAccum {
    ttnn::Tensor output;
    ttnn::Tensor lse;
};

struct RingGrads {
    ttnn::Tensor query;
    ttnn::Tensor key;
    ttnn::Tensor value;
};

// K/V handles kept from the forward for the backward pass.
struct RingKV {
    ttnn::Tensor k_current;
    ttnn::Tensor v_current;
    std::vector<ttnn::Tensor> k_steps;
    std::vector<ttnn::Tensor> v_steps;
};

struct RingSaved {
    RingTensors tensors;
    ttnn::Tensor lse;
    RingKV kv;
    RingSpec ring;
    AttentionMaskType mask_type = AttentionMaskType::Causal;
    core::distributed::CpSharding cp_sharding = core::distributed::CpSharding::Contiguous;
};

// Step 0 attends to the device's own K/V, so every device writes every row of output and intermediates.
// The running output is FP32: the online-softmax rescaling rewrites the whole accumulator every ring step, so a
// bf16 accumulator compounds ~ring_size rounding errors into the saved O. Backward consumes that O in
// u = rowsum(dO * O), where the softmax-backward cancellation in (dP - u) amplifies the error enough to push dK
// outside test tolerance.
ForwardAccum forward_step0(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const RingSpec& ring,
    AttentionMaskType mask_type,
    const ttnn::Tensor& output,
    const ttnn::Tensor& intermediates) {
    ttml::metal::ring_sdpa_fw(
        {.query = query, .key = key, .value = value, .output = output, .intermediates = intermediates},
        ring.ring_size,
        ring.cp_axis,
        /*step=*/0U,
        mask_type,
        kRingFwDirection);
    return {
        .output = ttnn::typecast(output, kFp32),
        .lse = slice_seq(intermediates, 0U, query.logical_shape()[2], /*width=*/1U)};
}

// Shifts full K/V around the ring for steps 1..ring_size-1 and invokes on_step(step, k, v).
RingKV forward_ring_steps(
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const RingSpec& ring,
    const bool reuse_forward_kv,
    const auto& on_step) {
    using ttnn_fixed::distributed::RingShiftDirection;
    RingKV kv{
        .k_current = key,
        .v_current = value,
        .k_steps = std::vector<ttnn::Tensor>(reuse_forward_kv ? ring.ring_size : 0U),
        .v_steps = std::vector<ttnn::Tensor>(reuse_forward_kv ? ring.ring_size : 0U)};
    for (uint32_t step = 1U; step < ring.ring_size; ++step) {
        kv.k_current = ttnn_fixed::distributed::ring_shift(kv.k_current, ring.cp_axis, RingShiftDirection::Backward);
        kv.v_current = ttnn_fixed::distributed::ring_shift(kv.v_current, ring.cp_axis, RingShiftDirection::Backward);
        if (reuse_forward_kv) {
            kv.k_steps[step] = kv.k_current;
            kv.v_steps[step] = kv.v_current;
        }
        on_step(step, kv.k_current, kv.v_current);
    }
    if (reuse_forward_kv) {
        kv.k_current = ttnn::Tensor();
        kv.v_current = ttnn::Tensor();
    }
    return kv;
}

// Walks ring steps ring_size-1..1 in reverse, invoking on_step(step, k, v, accum) and shifting dK/dV (and K/V when not
// saved from forward). Summing the bf16 kernel outputs in FP32 avoids rounding the full running magnitude every step.
RingGrads backward_ring_steps(const RingSaved& saved, const auto& on_step) {
    using ttnn_fixed::distributed::RingShiftDirection;
    RingGrads accum{
        .query = ttnn::zeros_like(saved.tensors.query->get_value(), kFp32),
        .key = ttnn::zeros_like(saved.tensors.key->get_value(), kFp32),
        .value = ttnn::zeros_like(saved.tensors.value->get_value(), kFp32)};
    const uint32_t cp_axis = saved.ring.cp_axis;
    ttnn::Tensor k_current = saved.kv.k_current;
    ttnn::Tensor v_current = saved.kv.v_current;
    for (uint32_t step = saved.ring.ring_size - 1U; step >= 1U; --step) {
        const ttnn::Tensor& k = saved.kv.k_steps.empty() ? k_current : saved.kv.k_steps[step];
        const ttnn::Tensor& v = saved.kv.v_steps.empty() ? v_current : saved.kv.v_steps[step];
        on_step(step, k, v, accum);

        if (saved.kv.k_steps.empty() && step > 1U) {
            k_current = ttnn_fixed::distributed::ring_shift(k_current, cp_axis, RingShiftDirection::Forward);
            v_current = ttnn_fixed::distributed::ring_shift(v_current, cp_axis, RingShiftDirection::Forward);
        }
        accum.key = ttnn_fixed::distributed::ring_shift(accum.key, cp_axis, RingShiftDirection::Forward);
        accum.value = ttnn_fixed::distributed::ring_shift(accum.value, cp_axis, RingShiftDirection::Forward);
    }
    return accum;
}

// Step 0 runs over the full local sequence, so it writes every grad row on every device.
RingGrads ring_backward_step0(
    const RingTensors& tensors,
    const ttnn::Tensor& global_intermediates,
    const RingSpec& ring,
    AttentionMaskType mask_type) {
    const ttnn::Tensor& query = tensors.query->get_value();
    const ttnn::Tensor& key = tensors.key->get_value();
    const ttnn::Tensor& value = tensors.value->get_value();
    RingGrads grads{.query = ttnn::empty_like(query), .key = ttnn::empty_like(key), .value = ttnn::empty_like(value)};
    ttml::metal::ring_sdpa_bw(
        {.grad_output = tensors.out->get_grad(),
         .attn_output = tensors.out->get_value(),
         .query = query,
         .key = key,
         .value = value,
         .intermediates = global_intermediates,
         .grad_query = grads.query,
         .grad_key = grads.key,
         .grad_value = grads.value},
        ring.ring_size,
        ring.cp_axis,
        /*step=*/0U,
        mask_type,
        kRingBwDirection);
    return grads;
}

// Adds step 0's grads to the FP32 sum of the other steps' and rounds once to each input's dtype.
void apply_ring_grads(const RingTensors& tensors, const RingGrads& accum, const RingGrads& step0) {
    tensors.query->add_grad(
        ttnn::typecast(ttnn::add(accum.query, ttnn::typecast(step0.query, kFp32)), tensors.query->get_value().dtype()));
    tensors.key->add_grad(
        ttnn::typecast(ttnn::add(accum.key, ttnn::typecast(step0.key, kFp32)), tensors.key->get_value().dtype()));
    tensors.value->add_grad(
        ttnn::typecast(ttnn::add(accum.value, ttnn::typecast(step0.value, kFp32)), tensors.value->get_value().dtype()));
}

RingGrads contiguous_backward_ring_steps(const RingSaved& saved, const ttnn::Tensor& global_intermediates) {
    const ttnn::Tensor& query = saved.tensors.query->get_value();
    const ttnn::Tensor& key = saved.tensors.key->get_value();
    const ttnn::Tensor& value = saved.tensors.value->get_value();
    const RingGrads zero{
        .query = ttnn::zeros_like(query), .key = ttnn::zeros_like(key), .value = ttnn::zeros_like(value)};
    const RingGrads step_grads{
        .query = ttnn::empty_like(query), .key = ttnn::empty_like(key), .value = ttnn::empty_like(value)};

    return backward_ring_steps(
        saved, [&](uint32_t step, const ttnn::Tensor& k, const ttnn::Tensor& v, RingGrads& accum) {
            // Devices the causal schedule skips at this step do not run the kernels, so their step grads must be zero.
            ttnn::copy(zero.query, step_grads.query);
            ttnn::copy(zero.key, step_grads.key);
            ttnn::copy(zero.value, step_grads.value);
            ttml::metal::ring_sdpa_bw(
                {.grad_output = saved.tensors.out->get_grad(),
                 .attn_output = saved.tensors.out->get_value(),
                 .query = query,
                 .key = k,
                 .value = v,
                 .intermediates = global_intermediates,
                 .grad_query = step_grads.query,
                 .grad_key = step_grads.key,
                 .grad_value = step_grads.value},
                saved.ring.ring_size,
                saved.ring.cp_axis,
                step,
                saved.mask_type,
                kRingBwDirection);
            accum.query = ttnn::add(accum.query, ttnn::typecast(step_grads.query, kFp32));
            accum.key = ttnn::add(accum.key, ttnn::typecast(step_grads.key, kFp32));
            accum.value = ttnn::add(accum.value, ttnn::typecast(step_grads.value, kFp32));
        });
}

RingGrads zigzag_backward_ring_steps(const RingSaved& saved, const ttnn::Tensor& global_intermediates) {
    static_assert(
        kRingBwDirection == ttml::metal::ops::ring_sdpa_bw::RingDirection::Backward,
        "Zig-zag backward relies on Backward ring direction so chunk 0 runs before chunk 1");
    const ttnn::Tensor& query = saved.tensors.query->get_value();
    const ttnn::Tensor& key = saved.tensors.key->get_value();
    const ttnn::Tensor& value = saved.tensors.value->get_value();
    const ttnn::Tensor zero_query = ttnn::zeros_like(query);
    // Steps run N-1..1, so every device runs chunk 0 (writes dQ[0:S), dK/dV[0:half)) before switching to chunk 1
    // (writes dQ[half:S), dK/dV[0:S)). Initializing dK/dV to zero once keeps [half:S) zero during chunk 0 and never
    // needs a per-step reset; dQ needs a reset before later steps so stale chunk-0 [0:half) values do not leak into
    // chunk 1.
    const RingGrads step_grads{
        .query = ttnn::zeros_like(query), .key = ttnn::zeros_like(key), .value = ttnn::zeros_like(value)};

    return backward_ring_steps(
        saved, [&](uint32_t step, const ttnn::Tensor& k, const ttnn::Tensor& v, RingGrads& accum) {
            if (step < saved.ring.ring_size - 1U) {
                ttnn::copy(zero_query, step_grads.query);
            }
            ttml::metal::ring_sdpa_bw(
                {.grad_output = saved.tensors.out->get_grad(),
                 .attn_output = saved.tensors.out->get_value(),
                 .query = query,
                 .key = k,
                 .value = v,
                 .intermediates = global_intermediates,
                 .grad_query = step_grads.query,
                 .grad_key = step_grads.key,
                 .grad_value = step_grads.value},
                saved.ring.ring_size,
                saved.ring.cp_axis,
                step,
                AttentionMaskType::Causal,
                kRingBwDirection,
                RingLoadBalancing::ZigZag);
            // binary_ng promotes bf16 step grads to FP32 in Dest when adding into the FP32 accumulators.
            accum.query = ttnn::add(accum.query, step_grads.query);
            accum.key = ttnn::add(accum.key, step_grads.key);
            accum.value = ttnn::add(accum.value, step_grads.value);
        });
}

void ring_backward(const RingSaved& saved) {
    const ttnn::Tensor global_intermediates = pad_lse_to_intermediates_layout(saved.lse);
    const RingGrads accum = saved.cp_sharding == core::distributed::CpSharding::ZigZag
                                ? zigzag_backward_ring_steps(saved, global_intermediates)
                                : contiguous_backward_ring_steps(saved, global_intermediates);
    const RingGrads step0 = ring_backward_step0(saved.tensors, global_intermediates, saved.ring, saved.mask_type);
    apply_ring_grads(saved.tensors, accum, step0);
}

autograd::TensorPtr finish_ring_attention(
    const autograd::TensorPtr& query,
    const autograd::TensorPtr& key,
    const autograd::TensorPtr& value,
    ForwardAccum accum,
    RingKV kv,
    const RingSpec& ring,
    const AttentionMaskType mask_type,
    const core::distributed::CpSharding cp_sharding) {
    auto out = autograd::create_tensor(ttnn::typecast(accum.output, query->get_value().dtype()));
    autograd::GradFunction grad_fn = [saved = RingSaved{
                                          .tensors = {.query = query, .key = key, .value = value, .out = out},
                                          .lse = std::move(accum.lse),
                                          .kv = std::move(kv),
                                          .ring = ring,
                                          .mask_type = mask_type,
                                          .cp_sharding = cp_sharding}]() { ring_backward(saved); };
    out->set_node(autograd::add_backward_node(std::move(grad_fn), out, query, key, value));
    return out;
}

autograd::TensorPtr ring_attention_sdpa_forward(
    const autograd::TensorPtr& query,
    const autograd::TensorPtr& key,
    const autograd::TensorPtr& value,
    const RingSpec& ring,
    const AttentionMaskType mask_type,
    const bool reuse_forward_kv,
    const core::distributed::CpSharding cp_sharding) {
    static_assert(
        kRingFwDirection == ttml::metal::ops::ring_sdpa_fw::RingDirection::Backward,
        "Copy-free forward assumes Backward ring direction so skipped / chunk-1 steps precede full-sequence steps");
    const auto& query_tensor = query->get_value();
    const uint32_t seq_len_local = query_tensor.logical_shape()[2];
    const bool is_zigzag = cp_sharding == core::distributed::CpSharding::ZigZag;
    if (is_zigzag) {
        TT_FATAL(
            seq_len_local % (2U * tt::constants::TILE_HEIGHT) == 0U,
            "Zig-zag ring attention splits the local sequence ({} tokens) into two halves, so it must be a multiple of "
            "{}",
            seq_len_local,
            2U * tt::constants::TILE_HEIGHT);
    }

    ttnn::Tensor output_tensor = ttnn::empty_like(query_tensor);
    ForwardAccum accum = forward_step0(
        query_tensor,
        key->get_value(),
        value->get_value(),
        ring,
        mask_type,
        output_tensor,
        make_intermediates(query_tensor, seq_len_local));

    // With Backward ring direction, every device runs skipped / chunk-1 steps first and full-sequence steps second.
    // Starting intermediate_tensor at -inf once (while output_tensor holds step 0's finite values) keeps untouched
    // rows at weight 0 in online_softmax_merge with zero per-step copies.
    const ttnn::Tensor intermediate_tensor = make_no_contrib_intermediates(query_tensor, seq_len_local);
    const RingLoadBalancing load_balancing = is_zigzag ? RingLoadBalancing::ZigZag : RingLoadBalancing::None;

    RingKV kv = forward_ring_steps(
        key->get_value(),
        value->get_value(),
        ring,
        reuse_forward_kv,
        [&](uint32_t step, const ttnn::Tensor& k, const ttnn::Tensor& v) {
            ttml::metal::ring_sdpa_fw(
                {.query = query_tensor,
                 .key = k,
                 .value = v,
                 .output = output_tensor,
                 .intermediates = intermediate_tensor},
                ring.ring_size,
                ring.cp_axis,
                step,
                mask_type,
                kRingFwDirection,
                load_balancing);
            online_softmax_merge(accum.output, accum.lse, output_tensor, intermediate_tensor);
        });

    return finish_ring_attention(query, key, value, std::move(accum), std::move(kv), ring, mask_type, cp_sharding);
}

void warn_once_if_unbalanced(const RingSpec& ring, AttentionMaskType mask_type) {
    if (mask_type != AttentionMaskType::Causal || ring.ring_size < 2U) {
        return;
    }
    static std::once_flag warned;
    std::call_once(warned, [] {
        log_warning(
            tt::LogAlways,
            "Causal ring attention with contiguous CP sharding: the last device in the ring does the most work and the "
            "others wait. Zig-zag CP sharding (ContextParallelConfig::sharding) balances it and is faster at long "
            "local sequences; at short ones, where the pass is host-bound, contiguous can be faster.");
    });
}

}  // namespace

namespace detail {

autograd::TensorPtr ring_attention_sdpa(
    const autograd::TensorPtr& query,
    const autograd::TensorPtr& key,
    const autograd::TensorPtr& value,
    const std::optional<autograd::TensorPtr>& mask,
    const AttentionMaskType mask_type,
    const std::optional<bool> reuse_forward_kv_requested,
    const core::distributed::CpSharding cp_sharding) {
    if (!autograd::ctx().is_parallelism_context_initialized() ||
        !autograd::ctx().get_parallelism_context().is_cp_enabled()) {
        return ttml::ops::scaled_dot_product_attention(query, key, value, mask);
    }

    const auto& pctx = autograd::ctx().get_parallelism_context();
    const RingSpec ring{.ring_size = pctx.get_cp_size(), .cp_axis = pctx.get_cp_axis().value()};
    const bool reuse_forward_kv = reuse_forward_kv_requested.value_or(pctx.get_cp_config().reuse_forward_kv) &&
                                  autograd::ctx().get_gradient_mode() == autograd::GradMode::ENABLED &&
                                  autograd::any_requires_grad(query, key, value);
    TT_FATAL(query->get_value().device() != nullptr, "Query tensor must be on a mesh device for ring attention");
    TT_FATAL(
        !mask.has_value(),
        "Non-causal mask is not supported in CP mode for now, pass nullopt if you want to use causal mask");
    TT_FATAL(
        mask_type != AttentionMaskType::Arbitrary,
        "Arbitrary attention mask is not supported in CP mode, use None or Causal");

    switch (cp_sharding) {
        case core::distributed::CpSharding::Contiguous:
            warn_once_if_unbalanced(ring, mask_type);
            return ring_attention_sdpa_forward(
                query, key, value, ring, mask_type, reuse_forward_kv, core::distributed::CpSharding::Contiguous);
        case core::distributed::CpSharding::ZigZag:
            TT_FATAL(
                mask_type == AttentionMaskType::Causal,
                "Zig-zag CP sharding balances causal attention; use contiguous CP sharding without a causal mask");
            return ring_attention_sdpa_forward(
                query,
                key,
                value,
                ring,
                AttentionMaskType::Causal,
                reuse_forward_kv,
                core::distributed::CpSharding::ZigZag);
    }
    TT_THROW("Unknown CP sharding");
}

}  // namespace detail

autograd::TensorPtr ring_attention_sdpa(
    const autograd::TensorPtr& query,
    const autograd::TensorPtr& key,
    const autograd::TensorPtr& value,
    const std::optional<autograd::TensorPtr>& mask,
    const AttentionMaskType mask_type,
    const std::optional<bool> reuse_forward_kv) {
    auto& ctx = autograd::ctx();
    const auto sharding = ctx.is_parallelism_context_initialized() && ctx.get_parallelism_context().is_cp_enabled()
                              ? ctx.get_parallelism_context().get_cp_config().sharding
                              : core::distributed::CpSharding::Contiguous;
    return detail::ring_attention_sdpa(query, key, value, mask, mask_type, reuse_forward_kv, sharding);
}

}  // namespace ttml::ops::distributed
