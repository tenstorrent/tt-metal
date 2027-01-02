// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <span>
#include <string>
#include <ttnn/distributed/distributed_tensor.hpp>

#include "autograd/autocast_tensor.hpp"
#include "autograd/tensor.hpp"
#include "metal/ops/chunk_gated_delta_rule_bw/chunk_gated_delta_rule_bw.hpp"
#include "metal/ops/moe_group/moe_group.hpp"
#include "metal/ops/moe_ungroup/moe_ungroup.hpp"
#include "metal/ops/rmsnorm_bw/rmsnorm_bw.hpp"
#include "metal/ops/rmsnorm_fw/rmsnorm_fw.hpp"
#include "metal/ops/softmax_backward/softmax_backward.hpp"
#include "metal/ops/swiglu_elemwise_bw/swiglu_elemwise_bw.hpp"
#include "metal/ops/swiglu_packed_bw/swiglu_packed_bw.hpp"
#include "metal/ops/swiglu_packed_fw/swiglu_packed_fw.hpp"
#include "metal/ops/swigluoai_elemwise_fw/swigluoai_elemwise_fw.hpp"
#include "nb_export_enum.hpp"
#include "nb_fwd.hpp"
#include "ops/binary_ops.hpp"
#include "ops/chunk_gated_delta_rule_composite.hpp"
#include "ops/chunk_gated_delta_rule_op.hpp"
#include "ops/concat_slice_op.hpp"
#include "ops/conv3d_op.hpp"
#include "ops/distributed/comm_ops.hpp"
#include "ops/distributed/losses.hpp"
#include "ops/distributed/ring_attention_sdpa.hpp"
#include "ops/dropout_op.hpp"
#include "ops/embedding_op.hpp"
#include "ops/layernorm_op.hpp"
#include "ops/linear_op.hpp"
#include "ops/losses.hpp"
#include "ops/matmul_op.hpp"
#include "ops/mla_kv_assemble_op.hpp"
#include "ops/mla_q_rope.hpp"
#include "ops/moe_ffn_swiglu_op.hpp"
#include "ops/moe_group_op.hpp"
#include "ops/moe_ungroup_op.hpp"
#include "ops/multi_head_utils.hpp"
#include "ops/polynorm_op.hpp"
#include "ops/qkv_causal_conv1d_silu_op.hpp"
#include "ops/rand_op.hpp"
#include "ops/randn_op.hpp"
#include "ops/reshape_op.hpp"
#include "ops/rmsnorm_op.hpp"
#include "ops/rope_op.hpp"
#include "ops/sampling_op.hpp"
#include "ops/scaled_dot_product_attention.hpp"
#include "ops/swiglu_op.hpp"
#include "ops/swiglu_packed_op.hpp"
#include "ops/unary_ops.hpp"

namespace ttml::nanobind::ops {
using namespace ttml::ops;

void py_module_types(nb::module_& m) {
    ttml::nanobind::util::export_enum<ReduceType>(m);

    m.def_submodule("binary");
    m.def_submodule("chunk_gated_delta_rule");
    m.def_submodule("conv");
    m.def_submodule("distributed");
    m.def_submodule("dropout");
    m.def_submodule("embedding");
    m.def_submodule("layernorm");
    m.def_submodule("linear");
    m.def_submodule("loss");

    {
        auto py_rope = m.def_submodule("rope");
        nb::class_<ttml::ops::RopeScalingParams>(py_rope, "RopeScalingParams");
        nb::class_<ttml::ops::RotaryEmbeddingParams>(py_rope, "RotaryEmbeddingParams");
        nb::class_<ttml::ops::RotaryEmbeddingPositions>(py_rope, "RotaryEmbeddingPositions");
    }

    m.def_submodule("matmul");
    m.def_submodule("mla");
    {
        auto py_moe = m.def_submodule("moe");
        nb::class_<ttml::ops::MoEGroupOutputs>(py_moe, "MoEGroupOutputs");
    }
    m.def_submodule("multi_head_utils");
    m.def_submodule("attention");
    m.def_submodule("reshape");
    m.def_submodule("rmsnorm");
    m.def_submodule("sample");
    m.def_submodule("swiglu");
    m.def_submodule("swiglu_packed");
    m.def_submodule("unary");
    m.def_submodule("metal");
}

void py_module(nb::module_& m) {
    {
        auto py_binary = static_cast<nb::module_>(m.attr("binary"));
        py_binary.def(
            "add",
            static_cast<autograd::TensorPtr (*)(const autograd::TensorPtr&, const ttnn::Tensor&)>(&ops::operator+),
            nb::arg("a"),
            nb::arg("b"));
        py_binary.def(
            "add",
            static_cast<autograd::TensorPtr (*)(const autograd::TensorPtr&, const autograd::AutocastTensor&)>(
                &ops::operator+),
            nb::arg("a"),
            nb::arg("b"));
        py_binary.def(
            "add",
            static_cast<autograd::TensorPtr (*)(const autograd::TensorPtr&, const autograd::TensorPtr&)>(
                &ops::operator+),
            nb::arg("a"),
            nb::arg("b"));
        py_binary.def(
            "mul",
            static_cast<autograd::TensorPtr (*)(const autograd::TensorPtr&, const autograd::TensorPtr&)>(
                &ops::operator*),
            nb::arg("a"),
            nb::arg("b"));
        py_binary.def(
            "mul",
            static_cast<autograd::TensorPtr (*)(const autograd::TensorPtr&, float)>(ops::operator*),
            nb::arg("a"),
            nb::arg("b"));
        py_binary.def(
            "sub",
            static_cast<autograd::TensorPtr (*)(const autograd::TensorPtr&, const autograd::TensorPtr&)>(
                &ttml::ops::operator-),
            nb::arg("a"),
            nb::arg("b"));
        py_binary.def(
            "div",
            static_cast<autograd::TensorPtr (*)(const autograd::TensorPtr&, const autograd::TensorPtr&)>(
                &ttml::ops::operator/),
            nb::arg("a"),
            nb::arg("b"));
        py_binary.def("min", &ttml::ops::min, nb::arg("a"), nb::arg("b"));
        py_binary.def("max", &ttml::ops::max, nb::arg("a"), nb::arg("b"));
    }

    {
        auto py_conv = static_cast<nb::module_>(m.attr("conv"));
        py_conv.def(
            "qkv_causal_conv1d_silu",
            &ttml::ops::qkv_causal_conv1d_silu,
            nb::arg("input"),
            nb::arg("history"),
            nb::arg("tap0"),
            nb::arg("tap1"),
            nb::arg("tap2"),
            nb::arg("tap3"),
            nb::arg("q_width"),
            nb::arg("k_width"),
            nb::arg("v_width"),
            nb::arg("channel_chunk_size") = 0,
            "Fused causal depthwise conv1d (4 taps) + SiLU over the packed [q|k|v] channels, with the fused backward.\n"
            "input:   [1, T, Q+K+V] or [1, 1, T, Q+K+V] TILE bf16 (autograd).\n"
            "history: [1, 3, Q+K+V] or [1, 1, 3, Q+K+V], the three rows before the sequence; no gradient.\n"
            "tap0..3: logical volume Q+K+V each (autograd; frozen taps skip the tap-gradient work).\n"
            "Returns (q, k, v) with widths Q, K, V and the input's rank.");
        py_conv.def(
            "conv3d",
            [](const autograd::TensorPtr& input,
               const autograd::TensorPtr& weight,
               std::optional<autograd::TensorPtr> bias,
               const ttml::ops::Conv3dDims& stride,
               const ttml::ops::Conv3dDims& padding,
               const ttml::ops::Conv3dDims& dilation) -> autograd::TensorPtr {
                return ttml::ops::conv3d(input, weight, bias.value_or(nullptr), stride, padding, dilation);
            },
            nb::arg("input"),
            nb::arg("weight"),
            nb::arg("bias") = nb::none(),
            nb::arg("stride") = ttml::ops::Conv3dDims{1, 1, 1},
            nb::arg("padding") = ttml::ops::Conv3dDims{0, 0, 0},
            nb::arg("dilation") = ttml::ops::Conv3dDims{1, 1, 1},
            "Dense, zero-padded 3D convolution with autograd for input, weight and optional bias.\n"
            "input:  [N, D, H, W, C_in] channels-last (not PyTorch's NCDHW); float, on device. Float tensors are\n"
            "        read at autograd's bf16 precision, so float32 parameters are computed in bf16.\n"
            "weight: [C_out, C_in, kD, kH, kW] (PyTorch layout).\n"
            "bias:   any shape with volume C_out and last dim C_out, or None.\n"
            "Returns [N, D_out, H_out, W_out, C_out] in the input's layout; gradients come back in the layout of\n"
            "the tensor they belong to.\n"
            "Constraints (ValueError): stride, dilation >= 1; padded input >= effective kernel on every spatial\n"
            "axis. C_in and C_out are zero padded to the kernel's channel blocks on device and sliced back.");
    }

    {
        auto py_distributed = static_cast<nb::module_>(m.attr("distributed"));
        py_distributed.def(
            "all_reduce",
            &ttml::ops::distributed::all_reduce,
            nb::arg("tensor"),
            nb::arg("noop_backward") = false,
            nb::arg("cluster_axis") = nb::none());
        py_distributed.def(
            "reduce_scatter",
            &ttml::ops::distributed::reduce_scatter,
            nb::arg("tensor"),
            nb::arg("dim"),
            nb::arg("cluster_axis") = nb::none());
        py_distributed.def(
            "scatter",
            &ttml::ops::distributed::scatter,
            nb::arg("tensor"),
            nb::arg("dim"),
            nb::arg("cluster_axis") = nb::none());
        nb::enum_<ttml::ops::distributed::GradOutputType>(py_distributed, "GradOutputType")
            .value("REPLICATED", ttml::ops::distributed::GradOutputType::REPLICATED)
            .value("SHARDED", ttml::ops::distributed::GradOutputType::SHARDED);
        py_distributed.def(
            "all_gather",
            &ttml::ops::distributed::all_gather,
            nb::arg("tensor"),
            nb::arg("dim"),
            nb::arg("cluster_axis") = nb::none(),
            nb::arg("grad_output_type") = ttml::ops::distributed::GradOutputType::SHARDED);
        py_distributed.def(
            "broadcast", &ttml::ops::distributed::broadcast, nb::arg("tensor"), nb::arg("cluster_axis") = nb::none());
        py_distributed.def(
            "vocab_parallel_cross_entropy_loss",
            &ttml::ops::distributed::vocab_parallel_cross_entropy_loss,
            nb::arg("logits"),
            nb::arg("targets"),
            nb::arg("cluster_axis") = nb::none(),
            nb::arg("reduce") = ReduceType::MEAN);
        py_distributed.def(
            "ring_attention_sdpa",
            [](const autograd::TensorPtr& query,
               const autograd::TensorPtr& key,
               const autograd::TensorPtr& value,
               const std::optional<autograd::TensorPtr>& mask,
               std::optional<bool> reuse_forward_kv) {
                return ttml::ops::distributed::ring_attention_sdpa(
                    query, key, value, mask, ttml::metal::AttentionMaskType::Causal, reuse_forward_kv);
            },
            nb::arg("query"),
            nb::arg("key"),
            nb::arg("value"),
            nb::arg("mask") = nb::none(),
            nb::arg("reuse_forward_kv") = nb::none(),
            "Causal attention over (B, H, S_local, D) shards of the sequence on the CP axis, K/V going around the "
            "ring. Without CP it is scaled_dot_product_attention(query, key, value, mask). Under CP the mask must be "
            "None; the sharding comes from the parallelism context and reuse_forward_kv defaults to its setting.");
    }

    {
        auto py_dropout = static_cast<nb::module_>(m.attr("dropout"));
        py_dropout.def("dropout", &ttml::ops::dropout, nb::arg("tensor"), nb::arg("probability"));
    }

    {
        auto py_embedding = static_cast<nb::module_>(m.attr("embedding"));
        py_embedding.def("embedding", &ttml::ops::embedding_op, nb::arg("tensor"), nb::arg("weight"));
    }

    {
        auto py_layernorm = static_cast<nb::module_>(m.attr("layernorm"));
        py_layernorm.def(
            "layernorm", &ttml::ops::layernorm, nb::arg("tensor"), nb::arg("gamma"), nb::arg("beta") = nb::none());
        py_layernorm.def(
            "composite_layernorm",
            &ttml::ops::composite_layernorm,
            nb::arg("tensor"),
            nb::arg("gamma"),
            nb::arg("beta") = nb::none());
    }

    {
        auto py_linear = static_cast<nb::module_>(m.attr("linear"));
        // Overload with optional bias (None support)
        py_linear.def(
            "linear",
            [](const autograd::TensorPtr& tensor,
               const autograd::TensorPtr& weight,
               std::optional<const autograd::TensorPtr> bias) -> autograd::TensorPtr {
                return ttml::ops::linear_op(tensor, weight, bias.value_or(nullptr));
            },
            nb::arg("tensor"),
            nb::arg("weight"),
            nb::arg("bias") = nb::none());
        py_linear.def(
            "sharded_weight_linear",
            [](const autograd::TensorPtr& tensor,
               const autograd::TensorPtr& weight,
               std::optional<const autograd::TensorPtr> bias,
               std::optional<uint32_t> cluster_axis,
               int32_t dim,
               std::optional<ttnn::DataType> reduce_dtype) -> autograd::TensorPtr {
                return ttml::ops::sharded_weight_linear_op(
                    tensor, weight, bias.value_or(nullptr), cluster_axis, dim, reduce_dtype);
            },
            nb::arg("tensor"),
            nb::arg("weight"),
            nb::arg("bias") = nb::none(),
            nb::arg("cluster_axis") = nb::none(),
            nb::arg("dim") = -2,
            nb::arg("reduce_dtype") = nb::none(),
            "Linear on a weight that every device holds only its stripe of, along dim -2 (the output features) or "
            "dim -1 (the input features): the stripes are gathered over fabric while the matmul runs. The backward "
            "does the same for the activation's grad and reduce-scatters the weight's grad back to stripes, averaged "
            "over the ring. If the weight tensor holds the gathered value by then, it is the plain linear backward.");
        py_linear.def(
            "all_gather_linear",
            [](const autograd::TensorPtr& tensor,
               const autograd::TensorPtr& weight,
               std::optional<const autograd::TensorPtr> bias,
               std::optional<uint32_t> cluster_axis) -> autograd::TensorPtr {
                return ttml::ops::all_gather_linear_op(tensor, weight, bias.value_or(nullptr), cluster_axis);
            },
            nb::arg("tensor"),
            nb::arg("weight"),
            nb::arg("bias") = nb::none(),
            nb::arg("cluster_axis") = nb::none(),
            "Linear on a tensor that every device holds only its stripe of along the rows (the sequence): the rows "
            "are gathered over fabric while the matmul runs. The backward sums the activation's grad over the axis "
            "and scatters it back along the rows inside its matmul. Where the fused ops cannot run it is the plain "
            "linear on all_gather.");
        py_linear.def(
            "reduce_scatter_linear",
            &ttml::ops::reduce_scatter_linear_op,
            nb::arg("tensor"),
            nb::arg("weight"),
            nb::arg("cluster_axis") = nb::none(),
            "Linear whose partial products are summed over the axis, every device keeping its stripe "
            "of the rows (the sequence): the reduce-scatter runs while the matmul does. The backward gathers the "
            "output's grad inside the matmul of the activation's grad and reads it again for the weight's grad. "
            "Where the fused ops cannot run it is reduce_scatter on the plain linear.");
        py_linear.def(
            "ttnn_linear_backward",
            &ttml::ops::ttnn_linear_backward,
            nb::arg("tensor"),
            nb::arg("weight"),
            nb::arg("bias"),
            nb::arg("out"));
        py_linear.def(
            "moreh_linear_backward",
            &ttml::ops::moreh_linear_backward,
            nb::arg("tensor"),
            nb::arg("weight"),
            nb::arg("bias"),
            nb::arg("out"));
    }

    {
        auto py_loss = static_cast<nb::module_>(m.attr("loss"));
        py_loss.def(
            "cross_entropy_loss",
            &ttml::ops::cross_entropy_loss,
            nb::arg("prediction"),
            nb::arg("target"),
            nb::arg("reduce") = ReduceType::MEAN);
        py_loss.def(
            "mse_loss",
            &ttml::ops::mse_loss,
            nb::arg("prediction"),
            nb::arg("target"),
            nb::arg("reduce") = ReduceType::MEAN);
        py_loss.def(
            "nll_loss",
            &ttml::ops::nll_loss,
            nb::arg("prediction"),
            nb::arg("target"),
            nb::arg("reduce") = ReduceType::MEAN);
    }

    {
        auto py_matmul = static_cast<nb::module_>(m.attr("matmul"));
        py_matmul.def(
            "matmul_op",
            &ttml::ops::matmul_op,
            nb::arg("a"),
            nb::arg("b"),
            nb::arg("transpose_a") = false,
            nb::arg("transpose_b") = false);
    }

    {
        auto py_moe = static_cast<nb::module_>(m.attr("moe"));
        auto py_moe_group_outputs = static_cast<nb::class_<ttml::ops::MoEGroupOutputs>>(py_moe.attr("MoEGroupOutputs"));
        py_moe_group_outputs.def_ro("grouped", &ttml::ops::MoEGroupOutputs::grouped);
        py_moe_group_outputs.def_ro("grouped_scores", &ttml::ops::MoEGroupOutputs::grouped_scores);
        py_moe_group_outputs.def_ro("k_slot", &ttml::ops::MoEGroupOutputs::k_slot);
        py_moe_group_outputs.def_ro("counts", &ttml::ops::MoEGroupOutputs::counts);
        py_moe_group_outputs.def_ro("offsets", &ttml::ops::MoEGroupOutputs::offsets);
        py_moe_group_outputs.def_ro("plan", &ttml::ops::MoEGroupOutputs::plan);

        py_moe.def(
            "moe_group_op",
            &ttml::ops::moe_group_op,
            nb::arg("dispatched"),
            nb::arg("metadata"),
            nb::arg("scores"),
            nb::arg("local_expert_ids"),
            nb::arg("e_local"),
            nb::arg("k"),
            "Autograd wrapper around metal::moe_group. Forward gathers tokens by\n"
            "local expert and per-token routing weights into grouped layout.\n"
            "Backward uses metal::moe_ungroup to scatter d(grouped) back to\n"
            "d(dispatched) (H = hidden_dim) and d(grouped_scores) back to\n"
            "d(scores) (H = K, via K-wide one-hot expansion of k_slot).");

        py_moe.def(
            "moe_ungroup_op",
            &ttml::ops::moe_ungroup_op,
            nb::arg("expert_out"),
            nb::arg("grouped_scores"),
            nb::arg("metadata"),
            nb::arg("local_expert_ids"),
            nb::arg("plan"),
            nb::arg("offsets"),
            nb::arg("e_local"),
            nb::arg("k"),
            nb::arg("d"),
            nb::arg("b"),
            nb::arg("s"),
            "Autograd wrapper around metal::moe_ungroup. Forward scatters expert\n"
            "outputs back to dense [D,B,S,H], fused with the per-token weight\n"
            "scaling baked into grouped_scores. Backward gathers d(ungrouped)\n"
            "via metal::moe_group, multiplies by grouped_scores to produce\n"
            "d(expert_out), and reduces expert_out * grad_grouped along H to\n"
            "produce d(grouped_scores).");

        py_moe.def(
            "moe_ffn_swiglu_fw",
            [](const ttml::autograd::TensorPtr& grouped,
               const ttnn::Tensor& offsets,
               const std::vector<ttml::autograd::TensorPtr>& w_gate,
               const std::vector<ttml::autograd::TensorPtr>& w_up,
               const std::vector<ttml::autograd::TensorPtr>& w_down,
               const std::string& activation,
               const float alpha,
               const float limit) {
                return ttml::ops::moe_ffn_swiglu_fw(
                    grouped,
                    offsets,
                    w_gate,
                    w_up,
                    w_down,
                    ttml::metal::glu_activation_from_name(activation, alpha, limit));
            },
            nb::arg("grouped"),
            nb::arg("offsets"),
            nb::arg("w_gate"),
            nb::arg("w_up"),
            nb::arg("w_down"),
            nb::arg("activation") = "silu",
            nb::arg("alpha") = ttml::metal::kSwigluOaiDefaultAlpha,
            nb::arg("limit") = ttml::metal::kSwigluOaiDefaultLimit,
            "Per-expert gated FFN on grouped layout. For each local expert e:\n"
            "  Y_e = act(X_e @ W_gate_e, X_e @ W_up_e) @ W_down_e\n"
            "where X_e = grouped[offsets[e] : offsets[e+1], :] and act is \"silu\" (SiLU(gate) * up) or\n"
            "\"swigluoai\" ((clamp(up, -limit, limit) + 1) * g * sigmoid(alpha * g), g = min(gate, limit));\n"
            "alpha and limit are read for \"swigluoai\" only.\n"
            "Returns Y [1, 1, T_cap, H] with autograd through grouped and the\n"
            "per-expert weight lists.");
    }

    {
        auto py_multi_head_utils = static_cast<nb::module_>(m.attr("multi_head_utils"));
        py_multi_head_utils.def(
            "heads_creation",
            &ttml::ops::heads_creation,
            nb::arg("qkv"),
            nb::arg("num_heads"),
            nb::arg("num_groups") = nb::none());
        py_multi_head_utils.def(
            "split_heads",
            &ttml::ops::split_heads,
            nb::arg("x"),
            nb::arg("num_heads"),
            "Split a single separately-projected tensor into heads.\n"
            "(B, 1, S, num_heads * head_dim) -> (B, num_heads, S, head_dim).\n"
            "head_dim must be a multiple of 32. The input must not be sharded.");
        py_multi_head_utils.def("heads_fusion", &ttml::ops::heads_fusion, nb::arg("x"));
        py_multi_head_utils.def(
            "grouped_heads_creation",
            &ttml::ops::grouped_heads_creation,
            nb::arg("qs"),
            nb::arg("kvs"),
            nb::arg("num_heads"),
            nb::arg("num_groups"));
    }

    {
        auto py_mla = static_cast<nb::module_>(m.attr("mla"));
        py_mla.def(
            "kv_assemble",
            &ttml::ops::mla_kv_assemble,
            nb::arg("kv_up"),
            nb::arg("k_pe"),
            nb::arg("n_heads"),
            nb::arg("qk_nope_dim"),
            nb::arg("qk_rope_dim"),
            nb::arg("v_dim"),
            "Fused MLA KV assembly: demuxes kv_up and broadcasts k_pe into head-major K/V.\n"
            "Q head-split + RoPE is handled by rope.mla_q_rope.");
    }

    {
        auto py_attention = static_cast<nb::module_>(m.attr("attention"));
        // Overload 1: mask as ttml.autograd.Tensor (or None)
        py_attention.def(
            "scaled_dot_product_attention",
            [](const autograd::TensorPtr& query,
               const autograd::TensorPtr& key,
               const autograd::TensorPtr& value,
               const std::optional<autograd::TensorPtr>& mask) -> autograd::TensorPtr {
                return ttml::ops::scaled_dot_product_attention(query, key, value, mask);
            },
            nb::arg("query"),
            nb::arg("key"),
            nb::arg("value"),
            nb::arg("mask") = std::nullopt);
        // Overload 2: mask as ttnn.Tensor (or None) - wrap it in autograd::Tensor
        // ttnn.Tensor wraps ttnn::Tensor, so we accept that type
        py_attention.def(
            "scaled_dot_product_attention",
            [](const autograd::TensorPtr& query,
               const autograd::TensorPtr& key,
               const autograd::TensorPtr& value,
               const std::optional<ttnn::Tensor>& mask) -> autograd::TensorPtr {
                std::optional<autograd::TensorPtr> mask_ptr = std::nullopt;
                if (mask.has_value()) {
                    mask_ptr = autograd::create_tensor(mask.value(), false);
                }
                return ttml::ops::scaled_dot_product_attention(query, key, value, mask_ptr);
            },
            nb::arg("query"),
            nb::arg("key"),
            nb::arg("value"),
            nb::arg("mask") = std::nullopt);

        py_attention.def(
            "scaled_dot_product_attention_composite",
            [](const autograd::TensorPtr& query,
               const autograd::TensorPtr& key,
               const autograd::TensorPtr& value,
               const std::optional<autograd::TensorPtr>& mask) -> autograd::TensorPtr {
                return ttml::ops::scaled_dot_product_attention_composite(query, key, value, mask);
            },
            nb::arg("query"),
            nb::arg("key"),
            nb::arg("value"),
            nb::arg("mask").none());
    }

    {
        auto py_rope = static_cast<nb::module_>(m.attr("rope"));
        py_rope.def(
            "rope",
            nb::overload_cast<const autograd::TensorPtr&, const ttml::ops::RotaryEmbeddingParams&, const uint32_t>(
                &ttml::ops::rope),
            nb::arg("input"),
            nb::arg("rope_params"),
            nb::arg("token_position") = 0,
            "RoPE for input rows at positions token_position, token_position + 1, ... "
            "Throws if any of them is >= rope_params.sequence_length.");
        py_rope.def(
            "rope",
            nb::overload_cast<
                const autograd::TensorPtr&,
                const ttml::ops::RotaryEmbeddingParams&,
                const ttml::ops::RotaryEmbeddingPositions&>(&ttml::ops::rope),
            nb::arg("input"),
            nb::arg("rope_params"),
            nb::arg("rope_positions"),
            "RoPE with per-row positions. rope_positions: [B, S] UINT32 ROW_MAJOR. "
            "Every id must be < rope_params.sequence_length; this is not checked on device.");
        py_rope.def(
            "mla_q_rope",
            &ttml::ops::mla_q_rope,
            nb::arg("q_pre"),
            nb::arg("rope_params"),
            nb::arg("qk_nope_dim"),
            nb::arg("qk_rope_dim"),
            "MLA Q RoPE + head-split with autograd: packed q_pre -> head-major q_roped "
            "(backward uses neg cos/sin and packs dq_pre).\n"
            "q_pre: [B, 1, S, n_heads * (qk_nope_dim + qk_rope_dim)] TILE bf16. "
            "Requires qk_rope_dim <= 128.");
        py_rope.def(
            "gen_freqs",
            &ttml::ops::gen_freqs,
            nb::arg("head_dim"),
            nb::arg("sequence_length"),
            nb::arg("theta"),
            nb::arg("rope_scaling_params"),
            nb::arg("mesh_mapper") = nullptr);
        py_rope.def(
            "build_rope_params",
            &ttml::ops::build_rope_params,
            nb::arg("sequence_length"),
            nb::arg("head_dim"),
            nb::arg("theta") = 10000.0F,
            nb::arg("rope_scaling_params") = RopeScalingParams{},
            nb::arg("rotary_dim") = nb::none(),
            nb::arg("inv_freq") = nb::none(),
            "Builds the RoPE tables for positions [0, sequence_length). rotary_dim: the number of leading channels of "
            "each head that rotate (default head_dim); the other channels pass through unchanged. inv_freq: "
            "rotary_dim // 2 finite pair frequencies (e.g. YaRN) used instead of the ones derived from theta; "
            "attention "
            "scaling such as YaRN's attention_factor is the caller's to apply.");
        py_rope.def(
            "validate_rope_input_and_params",
            &ttml::ops::validate_rope_input_and_params,
            nb::arg("input"),
            nb::arg("rope_params"));
        {
            auto py_rope_scaling_params =
                static_cast<nb::class_<ttml::ops::RopeScalingParams>>(py_rope.attr("RopeScalingParams"));
            py_rope_scaling_params.def(nb::init<>());
            py_rope_scaling_params.def_rw(
                "original_context_length", &ttml::ops::RopeScalingParams::original_context_length);
            py_rope_scaling_params.def_rw("scaling_factor", &ttml::ops::RopeScalingParams::scaling_factor);
            py_rope_scaling_params.def_rw("high_freq_factor", &ttml::ops::RopeScalingParams::high_freq_factor);
            py_rope_scaling_params.def_rw("low_freq_factor", &ttml::ops::RopeScalingParams::low_freq_factor);
        }
        {
            auto py_rotary_embedding_params =
                static_cast<nb::class_<ttml::ops::RotaryEmbeddingParams>>(py_rope.attr("RotaryEmbeddingParams"));
            py_rotary_embedding_params.def(nb::init<>());
            py_rotary_embedding_params.def_rw("cos_cache", &ttml::ops::RotaryEmbeddingParams::cos_cache);
            py_rotary_embedding_params.def_rw("sin_cache", &ttml::ops::RotaryEmbeddingParams::sin_cache);
            py_rotary_embedding_params.def_rw("neg_cos_cache", &ttml::ops::RotaryEmbeddingParams::neg_cos_cache);
            py_rotary_embedding_params.def_rw("neg_sin_cache", &ttml::ops::RotaryEmbeddingParams::neg_sin_cache);
            py_rotary_embedding_params.def_rw("trans_mat", &ttml::ops::RotaryEmbeddingParams::trans_mat);
            py_rotary_embedding_params.def_rw("sequence_length", &ttml::ops::RotaryEmbeddingParams::sequence_length);
            py_rotary_embedding_params.def_rw("head_dim", &ttml::ops::RotaryEmbeddingParams::head_dim);
            py_rotary_embedding_params.def_rw("rotary_dim", &ttml::ops::RotaryEmbeddingParams::rotary_dim);
            py_rotary_embedding_params.def_rw("theta", &ttml::ops::RotaryEmbeddingParams::theta);
            py_rotary_embedding_params.def_rw(
                "rope_scaling_params", &ttml::ops::RotaryEmbeddingParams::rope_scaling_params);
        }
        {
            auto py_rope_positions =
                static_cast<nb::class_<ttml::ops::RotaryEmbeddingPositions>>(py_rope.attr("RotaryEmbeddingPositions"));
            py_rope_positions.def(nb::init<autograd::TensorPtr>(), nb::arg("ids"));
            py_rope_positions.def("update", &ttml::ops::RotaryEmbeddingPositions::update, nb::arg("ids"));
            py_rope_positions.def("get_ids", &ttml::ops::RotaryEmbeddingPositions::get_ids);
        }
    }

    {
        auto py_reshape = static_cast<nb::module_>(m.attr("reshape"));
        // Wrapper to convert Python list to std::span
        py_reshape.def(
            "reshape",
            [](const autograd::TensorPtr& tensor, const std::vector<int32_t>& shape) -> autograd::TensorPtr {
                // Convert int32_t vector to uint32_t span
                std::vector<uint32_t> shape_uint32(shape.begin(), shape.end());
                return ttml::ops::reshape(tensor, std::span<uint32_t>(shape_uint32));
            },
            nb::arg("tensor"),
            nb::arg("shape"));
        py_reshape.def(
            "concat",
            &ttml::ops::concat,
            nb::arg("tensors"),
            nb::arg("dim"),
            "Concatenate tensors of matching rank (>= 1) along dim (negative dim counts from the end); backward "
            "slices the gradient back to each input that requires grad. On a device mesh, concat works per shard: a "
            "Shard(dim) result keeps its Shard(dim) label, so gathering yields per-shard interleaving "
            "([A_0|B_0|A_1|B_1...]); gather first for a global concat along a sharded dim.");
        py_reshape.def(
            "slice",
            &ttml::ops::slice,
            nb::arg("tensor"),
            nb::arg("dim"),
            nb::arg("start"),
            nb::arg("end"),
            "Elements [start, end) of a tensor (rank >= 1) along dim (negative dim counts from the end; negative "
            "start/end are not supported and raise ValueError); backward zero-pads the gradient back to the input's "
            "shape. On a device mesh, slice works per shard: a Shard(dim) result keeps its Shard(dim) label, so "
            "gathering yields per-shard interleaving; gather first for a global slice along a sharded dim.");
        py_reshape.def(
            "split",
            &ttml::ops::split,
            nb::arg("tensor"),
            nb::arg("sizes"),
            nb::arg("dim") = 0,
            "Split a tensor (rank >= 1) into contiguous chunks of positive `sizes` along `dim` (negative dim counts "
            "from the end; sizes must sum to shape[dim], raising ValueError otherwise). Backward reconstructs the "
            "input gradient with a single concat (filling zeros for any unused chunk). On a device mesh, split works "
            "per shard and keeps the Shard(dim) label; gather first for a global split along a sharded dim.");
    }

    {
        auto py_cgdr = static_cast<nb::module_>(m.attr("chunk_gated_delta_rule"));
        py_cgdr.def(
            "chunk_gated_delta_rule_fw_composite",
            [](const ttnn::Tensor& q,
               const ttnn::Tensor& k,
               const ttnn::Tensor& v,
               const ttnn::Tensor& g,
               const ttnn::Tensor& beta,
               uint32_t key_head_dim,
               const std::optional<ttnn::Tensor>& initial_state,
               uint32_t chunk_size,
               std::optional<float> scale,
               tt::tt_metal::DataType output_dtype,
               bool return_intermediates) {
                auto r = ttml::ops::chunk_gated_delta_rule_fw_composite(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    key_head_dim,
                    initial_state,
                    chunk_size,
                    scale,
                    output_dtype,
                    return_intermediates);
                return std::make_tuple(r.output, r.final_state, r.h, r.v_new, r.a);
            },
            nb::arg("q"),
            nb::arg("k"),
            nb::arg("v"),
            nb::arg("g"),
            nb::arg("beta"),
            nb::arg("key_head_dim"),
            nb::arg("initial_state") = nb::none(),
            nb::arg("chunk_size") = 64U,
            nb::arg("scale") = nb::none(),
            nb::arg("output_dtype") = tt::tt_metal::DataType::FLOAT32,
            nb::arg("return_intermediates") = true,
            "Chunked gated delta rule forward from existing ttnn ops, with the intermediates the backward needs.\n"
            "q, k [B,1,T,HK*K] bf16 (L2-normalized along K); v [B,1,T,HV*V] bf16; g, beta [B,1,T,HV];\n"
            "initial_state [B,HV,K,V] fp32 (optional).\n"
            "Returns (o [B*HV,1,T,V], final_state [B,HV,K,V], h [B*HV,NC,K,V], v_new [B*HV,1,T,V],\n"
            "A [B*HV,1,T,C]).  All fp32 except o, which is output_dtype (float32 or bfloat16).\n"
            "With return_intermediates=False the h, v_new and A entries are None.");
        py_cgdr.def(
            "chunk_gated_delta_rule",
            &ttml::ops::chunk_gated_delta_rule,
            nb::arg("q"),
            nb::arg("k"),
            nb::arg("v"),
            nb::arg("g"),
            nb::arg("beta"),
            nb::arg("key_head_dim"),
            nb::arg("chunk_size") = 64U,
            nb::arg("scale") = nb::none(),
            nb::arg("initial_state") = nb::none(),
            "Chunked gated delta rule with a fused backward.\n"
            "q, k [B,1,T,HK*K] (L2-normalized); v [B,1,T,HV*V]; g, beta [B,1,T,HV];\n"
            "q, k, v BFLOAT16; g, beta BFLOAT16 or FLOAT32;\n"
            "initial_state [B,HV,K,V] (optional).\n"
            "Returns the head-major output [B*HV,1,T,V].");
    }
    {
        auto py_rmsnorm = static_cast<nb::module_>(m.attr("rmsnorm"));
        py_rmsnorm.def("rmsnorm", &ttml::ops::rmsnorm, nb::arg("tensor"), nb::arg("gamma"), nb::arg("epsilon"));
        py_rmsnorm.def(
            "rmsnorm_composite",
            &ttml::ops::rmsnorm_composite,
            nb::arg("tensor"),
            nb::arg("gamma"),
            nb::arg("epsilon"));
        py_rmsnorm.def(
            "gated_rmsnorm",
            &ttml::ops::gated_rmsnorm,
            nb::arg("input"),
            nb::arg("gate"),
            nb::arg("gamma"),
            nb::arg("epsilon") = 1e-6F,
            "Per-head gated RMSNorm: input head-major [B*H,1,T,V] (bf16 or fp32), gate head-merged [B,1,T,H*V], "
            "gamma [1,1,1,V] -> rmsnorm over V * gamma * silu(gate), [B,1,T,H*V]. Skips dL/dgamma when gamma is "
            "frozen.");
    }

    m.def(
        "rand",
        [](const ttnn::Shape& shape,
           float a,
           float b,
           std::optional<uint32_t> seed,
           tt::tt_metal::DataType dtype,
           tt::tt_metal::Layout layout,
           ttnn::distributed::TensorToMesh* mesh_mapper) {
            std::optional<tt::tt_metal::distributed::MeshMapperConfig> cfg;
            if (mesh_mapper != nullptr) {
                cfg = mesh_mapper->config();
            }
            return ttml::ops::rand(shape, a, b, seed, dtype, layout, cfg);
        },
        nb::arg("shape"),
        nb::arg("a") = 0.0f,
        nb::arg("b") = 1.0f,
        nb::kw_only(),
        nb::arg("seed") = std::nullopt,
        nb::arg("dtype") = tt::tt_metal::DataType::BFLOAT16,
        nb::arg("layout") = tt::tt_metal::Layout::TILE,
        nb::arg("mesh_mapper") = nullptr);

    m.def(
        "randn",
        [](const ttnn::Shape& shape,
           float mean,
           float std,
           std::optional<uint32_t> seed,
           tt::tt_metal::DataType dtype,
           tt::tt_metal::Layout layout,
           ttnn::distributed::TensorToMesh* mesh_mapper) {
            std::optional<tt::tt_metal::distributed::MeshMapperConfig> cfg;
            if (mesh_mapper != nullptr) {
                cfg = mesh_mapper->config();
            }
            return ttml::ops::randn(shape, mean, std, seed, dtype, layout, cfg);
        },
        nb::arg("shape"),
        nb::arg("mean") = 0.0f,
        nb::arg("std") = 1.0f,
        nb::kw_only(),
        nb::arg("seed") = std::nullopt,
        nb::arg("dtype") = tt::tt_metal::DataType::BFLOAT16,
        nb::arg("layout") = tt::tt_metal::Layout::TILE,
        nb::arg("mesh_mapper") = nullptr);

    {
        auto py_sample = static_cast<nb::module_>(m.attr("sample"));
        // `seed_axes` (optional): the mesh axes across which the caller wants DISTINCT per-device
        // noise -- i.e. the axes over which the logits/batch are sharded (data-distinct). Axes not
        // listed are seeded identically (replicated). The CALLER owns this decision: only pass axes
        // whose devices hold different data (dp / fsdp), and NEVER a replicated axis (tp).
        //  seed_axes=None (default): every device draws the same noise (original single-seed behavior).
        py_sample.def(
            "sample_op",
            &ttml::ops::sample_op,
            nb::arg("logits"),
            nb::arg("temperature"),
            nb::arg("seed"),
            nb::arg("logits_mask") = nb::none(),
            nb::arg("seed_axes") = nb::none(),
            // `positions` (optional): a [B, 1, 1, 1] UINT32 ROW_MAJOR tensor, one token position per
            // batch row, sharded with the SAME mapper as the batch. Prefill should pass the index of
            // each sequence's last real prompt token; the op then samples only those rows and
            // returns [B, 1, 1, 1]. Passing a plain list now raises TypeError -- deliberately loud,
            // since a silently ignored list would sample every row instead.
            nb::arg("positions") = nb::none());
    }

    {
        auto py_swiglu = static_cast<nb::module_>(m.attr("swiglu"));
        py_swiglu.def(
            "swiglu",
            &ttml::ops::swiglu,
            nb::arg("tensor"),
            nb::arg("w1"),
            nb::arg("w2"),
            nb::arg("w3"),
            nb::arg("dropout_prob") = 0.0F);
    }

    {
        auto py_swiglu_packed = static_cast<nb::module_>(m.attr("swiglu_packed"));
        py_swiglu_packed.def(
            "swiglu_packed",
            &ttml::ops::swiglu_packed,
            nb::arg("packed"),
            "Packed-SwiGLU gating: `packed` [.., R, 2*I] (gate|up) -> h = silu(gate) * up "
            "[.., R, I].");
    }

    {
        auto py_unary = static_cast<nb::module_>(m.attr("unary"));
        py_unary.def("relu", &ttml::ops::relu, nb::arg("tensor"));
        py_unary.def(
            "gelu",
            &ttml::ops::gelu,
            nb::arg("tensor"),
            nb::kw_only(),
            nb::arg("variant") = GeluVariant::ACCURATE,
            "GELU activation. `variant` takes a ttnn.GeluVariant. Unlike ttnn, the FastLut variant is\n"
            "not supported.");
        py_unary.def("silu", &ttml::ops::silu, nb::arg("tensor"));
        py_unary.def("exp", &ttml::ops::exp, nb::arg("tensor"));
        py_unary.def("clip", &ttml::ops::clip, nb::arg("tensor"), nb::arg("lo"), nb::arg("hi"));
        py_unary.def(
            "polynorm3",
            [](const ttml::autograd::TensorPtr& tensor,
               const ttml::autograd::TensorPtr& weight,
               const ttml::autograd::TensorPtr& bias,
               const float epsilon,
               const bool fused_forward,
               const bool fused_backward) {
                const auto forward_variant = fused_forward
                                                 ? ttml::ops::PolyNorm3ForwardVariant::Fused
                                                 : ttml::ops::PolyNorm3ForwardVariant::CompositeComparisonOnly;
                const auto backward_variant = fused_backward
                                                  ? ttml::ops::PolyNorm3BackwardVariant::Fused
                                                  : ttml::ops::PolyNorm3BackwardVariant::CompositeComparisonOnly;
                return ttml::ops::polynorm3(tensor, weight, bias, epsilon, forward_variant, backward_variant);
            },
            nb::arg("tensor"),
            nb::arg("weight"),
            nb::arg("bias"),
            nb::arg("epsilon") = 1e-5F,
            nb::kw_only(),
            nb::arg("fused_forward") = true,
            nb::arg("fused_backward") = true);
        py_unary.def("mean", &ttml::ops::mean, nb::arg("tensor"));
        // py_unary.def("sum", &ttml::ops::sum,
        //              nb::arg("tensor"));
        py_unary.def("broadcast_batch", &ttml::ops::broadcast_batch, nb::arg("tensor"), nb::arg("new_batch_dim"));
        py_unary.def("log_softmax", &ttml::ops::log_softmax, nb::arg("tensor"), nb::arg("dim"));
    }

    {
        auto py_metal = static_cast<nb::module_>(m.attr("metal"));
        py_metal.def(
            "chunk_gated_delta_rule_bw",
            [](const ttnn::Tensor& q,
               const ttnn::Tensor& k,
               const ttnn::Tensor& v,
               const ttnn::Tensor& g,
               const ttnn::Tensor& beta,
               const ttnn::Tensor& d_out,
               const ttnn::Tensor& h,
               const ttnn::Tensor& v_new,
               const ttnn::Tensor& a,
               uint32_t key_head_dim,
               const std::optional<ttnn::Tensor>& initial_state,
               const std::optional<ttnn::Tensor>& d_final_state,
               uint32_t chunk_size,
               std::optional<float> scale) {
                return ttml::metal::chunk_gated_delta_rule_bw(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    d_out,
                    h,
                    v_new,
                    a,
                    key_head_dim,
                    initial_state,
                    d_final_state,
                    chunk_size,
                    scale);
            },
            nb::arg("q"),
            nb::arg("k"),
            nb::arg("v"),
            nb::arg("g"),
            nb::arg("beta"),
            nb::arg("d_out"),
            nb::arg("h"),
            nb::arg("v_new"),
            nb::arg("a"),
            nb::arg("key_head_dim"),
            nb::arg("initial_state") = nb::none(),
            nb::arg("d_final_state") = nb::none(),
            nb::arg("chunk_size") = 64U,
            nb::arg("scale") = nb::none(),
            "Chunked gated delta rule backward on flat layouts.\n"
            "q, k [B,1,T,HK*K]; v [B,1,T,HV*V]; g, beta [B,1,T,HV];\n"
            "d_out [B,1,T,HV*V] or head-major [B*HV,1,T,V];\n"
            "h, v_new, a: the saved intermediates of chunk_gated_delta_rule_fw_composite (required);\n"
            "a is the forward's UT inverse, which the backward reads instead of recomputing;\n"
            "initial_state, d_final_state [B,HV,K,V] (optional; initial_state only enables dh0).\n"
            "Returns [dq, dk, dv, dg, dbeta, dh0]; dh0 is None without initial_state.");
        py_metal.def(
            "moe_group",
            &ttml::metal::moe_group,
            nb::arg("dispatched"),
            nb::arg("metadata"),
            nb::arg("scores"),
            nb::arg("local_expert_ids"),
            nb::arg("e_local"),
            nb::arg("k"),
            "Group dispatched tokens by local expert.\n"
            "Returns (grouped         [1,1,T_cap,H]   TILE bf16,\n"
            "         grouped_scores  [1,1,1,T_cap]   ROW_MAJOR bf16,\n"
            "         k_slot          [1,1,1,T_cap]   ROW_MAJOR uint16,\n"
            "         counts          [1,1,1,E_local] uint32,\n"
            "         offsets         [1,1,1,E_local+1] uint32,\n"
            "         plan            [1,1,1,T_cap]   uint32).\n"
            "grouped_scores[i] = scores[plan[i], k_slot[i]]; both are 0/SENTINEL\n"
            "in pad slots.");
        py_metal.def(
            "moe_ungroup",
            &ttml::metal::moe_ungroup,
            nb::arg("expert_out"),
            nb::arg("plan"),
            nb::arg("offsets"),
            nb::arg("grouped_scores"),
            nb::arg("e_local"),
            nb::arg("d"),
            nb::arg("b"),
            nb::arg("s"),
            "Ungroup expert outputs back to dense [D,B,S,H] ROW_MAJOR bf16,\n"
            "fused with per-token weight scaling. expert_out is the FFN\n"
            "output in moe_group's grouped layout; plan/offsets/grouped_scores\n"
            "are direct outputs of moe_group (grouped_scores already encodes\n"
            "scores[plan[i], k_slot] per row). Returns ungrouped [D,B,S,H].");
        py_metal.def(
            "swiglu_packed_fw",
            &ttml::metal::swiglu_packed_fw,
            nb::arg("packed"),
            nb::arg("preallocated_output") = nb::none(),
            "Fused packed-SwiGLU forward: packed [.., R, 2*I] = [gate|up] -> h = silu(gate)*up "
            "[.., R, I].");
        py_metal.def(
            "swiglu_packed_bw",
            &ttml::metal::swiglu_packed_bw,
            nb::arg("packed"),
            nb::arg("dL_dh"),
            nb::arg("preallocated_dL_dpacked") = nb::none(),
            "Backward of swiglu_packed_fw: (packed [gate|up], dL_dh [.., R, I]) -> "
            "dL/dpacked [.., R, 2*I] = [dgate|dup].");
        py_metal.def(
            "swigluoai_elemwise_fw",
            &ttml::metal::swigluoai_elemwise_fw,
            nb::arg("gate"),
            nb::arg("up"),
            nb::arg("alpha") = ttml::metal::kSwigluOaiDefaultAlpha,
            nb::arg("limit") = ttml::metal::kSwigluOaiDefaultLimit,
            nb::arg("preallocated_output") = nb::none(),
            "swigluoai activation of two tensors of one shape: h = (clamp(up, -limit, limit) + 1) * g * "
            "sigmoid(alpha * g), g = min(gate, limit).");
        py_metal.def(
            "swiglu_elemwise_bw",
            [](const ttnn::Tensor& gate,
               const ttnn::Tensor& up,
               const ttnn::Tensor& dL_dh,
               const std::string& activation,
               const float alpha,
               const float limit) {
                const auto result = ttml::metal::swiglu_elemwise_bw(
                    gate, up, dL_dh, ttml::metal::glu_activation_from_name(activation, alpha, limit));
                return std::vector<ttnn::Tensor>{result.dgate, result.dup};
            },
            nb::arg("gate"),
            nb::arg("up"),
            nb::arg("dL_dh"),
            nb::arg("activation") = "silu",
            nb::arg("alpha") = ttml::metal::kSwigluOaiDefaultAlpha,
            nb::arg("limit") = ttml::metal::kSwigluOaiDefaultLimit,
            "Gradients of h = act(gate, up) for the upstream gradient dL_dh -> [dL/dgate, dL/dup], for act \"silu\" "
            "or \"swigluoai\". alpha and limit are read for \"swigluoai\" only.");
        py_metal.def(
            "rmsnorm_fw",
            &ttml::metal::rmsnorm_fw,
            nb::arg("input"),
            nb::arg("gamma"),
            nb::arg("return_intermediates") = true,
            nb::arg("epsilon") = 1e-6F,
            nb::arg("gate") = nb::none(),
            "RMSNorm forward -> [output, rms or None]. With `gate`, output = rmsnorm(input) * gamma * silu(gate) for "
            "a head-major input [B*H,1,T,V] and a head-merged gate [B,1,T,H*V], which the output takes.");
        py_metal.def(
            "rmsnorm_bw",
            [](const ttnn::Tensor& input,
               const ttnn::Tensor& gamma,
               const ttnn::Tensor& rms,
               const ttnn::Tensor& dL_dout,
               bool compute_dgamma,
               const std::optional<ttnn::Tensor>& gate,
               bool compute_da) {
                return ttml::metal::rmsnorm_bw(
                    input, gamma, rms, dL_dout, gate, {.input = compute_da, .gamma = compute_dgamma});
            },
            nb::arg("input"),
            nb::arg("gamma"),
            nb::arg("rms"),
            nb::arg("dL_dout"),
            nb::arg("compute_dgamma") = true,
            nb::arg("gate") = nb::none(),
            nb::arg("compute_da") = true,
            "Backward of rmsnorm_fw -> [dL/dinput or None, dL/dgamma [1,1,1,V] or None, dL/dgate or None].");
        py_metal.def(
            "softmax_backward",
            [](const ttnn::Tensor& softmax_output,
               const ttnn::Tensor& grad,
               int32_t dim,
               const std::optional<ttnn::Tensor>& preallocated_output) {
                return ttml::metal::softmax_backward(
                    softmax_output, grad, dim, /*sub_core_grids=*/std::nullopt, preallocated_output);
            },
            nb::arg("softmax_output"),
            nb::arg("grad"),
            nb::arg("dim"),
            nb::arg("preallocated_output") = nb::none(),
            "Softmax backward along dim: softmax_output * (grad - sum(softmax_output * grad, dim)). BFLOAT16, FLOAT32 "
            "or BFLOAT8_B; written into preallocated_output when given.");
    }
}

}  // namespace ttml::nanobind::ops
