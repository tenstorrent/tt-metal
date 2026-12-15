// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "conv1d_nanobind.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <variant>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>

#include <tt-metalium/constants.hpp>
#include "ttnn-nanobind/decorators.hpp"
#include "ttnn-nanobind/bind_function.hpp"

#include "conv1d.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::conv::conv1d {

void bind_conv1d(nb::module_& mod) {
    const auto* doc = R"doc(
        Applies a 1D convolution over an input signal composed of several input planes. Implemented as a 2D Convolution of input height 1 and input width as input_length.

        Args:
            input_tensor (ttnn.Tensor): The input tensor. This must be in the format [N, H, W, C]. It can be on host or device.
            weight_tensor (ttnn.Tensor): The weight tensor. The weights can be passed in the same format as PyTorch, [out_channels, in_channels, kernel_height, kernel_width].
            device (ttnn.MeshDevice): The device to use.
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            batch_size (int): Batch size.
            input_length (int): Length of the input signal.
            kernel_size (int): Size of the convolving kernel.
            stride (int): Stride of the cross-correlation.
            padding (int or tuple[int, int]): Zero-padding added to both sides of the input. pad_length or [pad_left, pad_right].
            dilation (int): Spacing between kernel elements.
            groups (int): Number of blocked connections from input channels to output channels.

        Keyword Args:
            bias_tensor (ttnn.Tensor, optional): Optional bias tensor. Default: None
            dtype (ttnn.DataType, optional): The data type of the input tensor. Default: None (will use the same dtype as input_tensor).
            conv_config (ttnn.Conv2dConfig, optional): Configuration for convolution. Default: None
            compute_config (ttnn.DeviceComputeKernelConfig, optional): Configuration for compute kernel. Default: None
            memory_config (ttnn.MemoryConfig, optional): Output Tensor's Memory Configuration. Default: None
            slice_config (ttnn.Conv2dSliceConfig, optional): Configuration for slicing the input & output tensors in DRAM along the input_length (width) dimension. Use slice_type=Conv2dDRAMSliceWidth with num_slices=0 to auto-determine the number of slices, or num_slices=N to slice manually. DRAM_HEIGHT slicing is not supported because the conv1d height is always 1. If None, slicing is auto-routed by input location: inputs already in L1 run fully in L1, while DRAM/host inputs are auto width-sliced through DRAM. Default: None
            return_output_dim (bool, optional): If true, the op also returns the length of the output tensor. Default: False
            return_weights_and_bias (bool, optional): If true, the op also returns the preprocessed weight and bias on device. Default: False

        Returns:
            The output tensor, output length, and the preprocessed weights and bias.

            - ttnn.Tensor: The output tensor, when return_output_dim = False and return_weights_and_bias = False
            - tuple[ttnn.Tensor, int]: The output tensor, and its length, if return_output_dim = True
            - tuple[ttnn.Tensor, tuple[ttnn.Tensor, ttnn.Tensor]]: The output tensor, and its weights and biases, if return_weights_and_bias = True
            - tuple[ttnn.Tensor, int, tuple[ttnn.Tensor, ttnn.Tensor]]: The output tensor, its length, and its weights and biases, if return_output_dim = True and return_weights_and_bias = True
        )doc";

    ttnn::bind_function<"conv1d">(
        mod,
        doc,
        &ttnn::conv1d,
        nb::kw_only(),
        nb::arg("input_tensor"),
        nb::arg("weight_tensor"),
        nb::arg("device"),
        nb::arg("in_channels"),
        nb::arg("out_channels"),
        nb::arg("batch_size"),
        nb::arg("input_length"),
        nb::arg("kernel_size"),
        nb::arg("stride") = 1,
        nb::arg("padding") = 0,
        nb::arg("dilation") = 1,
        nb::arg("groups") = 1,
        nb::arg("dtype") = nb::none(),
        nb::arg("bias_tensor") = nb::none(),
        nb::arg("conv_config") = nb::none(),
        nb::arg("compute_config") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("slice_config") = nb::none(),
        nb::arg("return_output_dim") = false,
        nb::arg("return_weights_and_bias") = false);

    ttnn::bind_function<"fused_glu_dwconv1d_silu">(
        mod,
        "Fused GLU + row_mask + depthwise Conv1d (k=9, pad=4) + SiLU for Conformer conv sublayer.",
        &ttnn::fused_glu_dwconv1d_silu,
        nb::arg("a"),
        nb::arg("b"),
        nb::arg("row_mask"),
        nb::arg("dw_w"),
        nb::arg("dw_b"),
        nb::arg("shift_mats"),
        nb::kw_only(),
        nb::arg("output_dtype") = nb::none(),
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"fused_subsampler_conv0_dw0">(
        mod,
        "Fused Subsampler conv0(3x3 s2) + SiLU + mask0 + dw0(3x3 s2) + mask1 directly from ROW_MAJOR mel.",
        &ttnn::fused_subsampler_conv0_dw0,
        nb::arg("mel"),
        nb::arg("w0_b0"),
        nb::arg("dw0_w"),
        nb::arg("dw0_b"),
        nb::arg("dw_shift_mats"),
        nb::arg("sub_lens"),
        nb::kw_only(),
        nb::arg("output_dtype") = nb::none(),
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"fused_subsampler_dw1">(
        mod,
        "Fused Subsampler mask1 + dw1(3x3 s2) + mask2 over [B, 896, 32, 256] TILE -> [B, 1, 7168, 256] TILE.",
        &ttnn::fused_subsampler_dw1,
        nb::arg("x_in"),
        nb::arg("dw1_w"),
        nb::arg("dw1_b"),
        nb::arg("dw1_shift_mats"),
        nb::arg("sub_lens"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"fused_qkv_split_norm_rope">(
        mod,
        "Fused QKV head split + QK RMSNorm + Interleaved Llama RoPE returning (qr, kr, v). If k_in is provided, qkv=q_in [B,H,Tp,hd] and V is skipped.",
        &ttnn::fused_qkv_split_norm_rope,
        nb::arg("qkv"),
        nb::arg("q_norm_w"),
        nb::arg("k_norm_w"),
        nb::arg("cos"),
        nb::arg("sin"),
        nb::arg("trans_mat"),
        nb::kw_only(),
        nb::arg("num_heads") = 8,
        nb::arg("eps") = 1e-5f,
        nb::arg("output_dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("k_in") = nb::none());

    ttnn::bind_function<"fused_rmsnorm">(
        mod,
        "Single-pass L1 FP32 RMSNorm with direct BFP8 or BF16 output.",
        &ttnn::fused_rmsnorm,
        nb::arg("x"),
        nb::arg("weight"),
        nb::kw_only(),
        nb::arg("eps") = 1e-5f,
        nb::arg("output_dtype") = nb::none(),
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"fused_cross_kv_norm_fill">(
        mod,
        "Fused Cross-KV split + K-RMSNorm + BFP8 paged cache fill directly into k_pool and v_pool.",
        &ttnn::fused_cross_kv_norm_fill,
        nb::arg("ckv"),
        nb::arg("k_norm_w"),
        nb::arg("bidx"),
        nb::arg("k_pool"),
        nb::arg("v_pool"),
        nb::kw_only(),
        nb::arg("num_heads") = 8,
        nb::arg("eps") = 1e-5f,
        nb::arg("blocks_per_chunk") = 0);

    ttnn::bind_function<"fused_dec_concat_heads">(
        mod,
        "Fused Decoder concat heads [1, B_dec, H, hd] L1 TILE -> [1, 1, B_dec, H*hd] L1 TILE.",
        &ttnn::fused_dec_concat_heads,
        nb::arg("x"),
        nb::kw_only(),
        nb::arg("num_heads") = 8,
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"fused_dec_tiled_argmax">(
        mod,
        "Fused Decoder tiled argmax [1, 1, B_dec, V] TILE BF16 -> out_tok [1, 1, B_dec] uint32 in-place.",
        &ttnn::fused_dec_tiled_argmax,
        nb::arg("logits"),
        nb::arg("out_tok"));

    ttnn::bind_function<"fused_dec_self_qkv_norm_rope">(
        mod,
        "Fused Decoder Self-Attn QKV head gather + Q/K RMSNorm + Llama RoPE (+ optional direct KV-pool write).",
        &ttnn::fused_dec_self_qkv_norm_rope,
        nb::arg("q_lin"),
        nb::arg("k_lin"),
        nb::arg("v_lin"),
        nb::arg("q_norm_w"),
        nb::arg("k_norm_w"),
        nb::arg("pos_i32"),
        nb::arg("cos_tab"),
        nb::arg("sin_tab"),
        nb::arg("trans_mat"),
        nb::arg("q_mem"),
        nb::kw_only(),
        nb::arg("num_heads") = 8,
        nb::arg("num_kv_heads") = 4,
        nb::arg("eps") = 1e-5f,
        nb::arg("k_pool") = nb::none(),
        nb::arg("v_pool") = nb::none(),
        nb::arg("blocks_per_user") = 0,
        nb::arg("slot_idx") = nb::none());

    ttnn::bind_function<"fused_dec_cross_q_norm">(
        mod,
        "Fused Decoder Cross-Attn Q head gather + RMSNorm -> HEIGHT-sharded cq_s.",
        &ttnn::fused_dec_cross_q_norm,
        nb::arg("cq_lin"),
        nb::arg("cq_norm_w"),
        nb::arg("q_mem"),
        nb::kw_only(),
        nb::arg("num_heads") = 8,
        nb::arg("eps") = 1e-5f);

    ttnn::bind_function<"fused_subsampler_repack">(
        mod,
        "Fused Subsampler tiled repack [B, 1, Tp*16, 256] -> [B, 1, Tp, 4096] with valid-len zeroing.",
        &ttnn::fused_subsampler_repack,
        nb::arg("x"),
        nb::arg("sub_lens"),
        nb::kw_only(),
        nb::arg("Tp") = 448,
        nb::arg("memory_config") = nb::none());

    ttnn::bind_function<"fused_dec_cross_sdpa">(
        mod,
        "Fused Decoder Cross-Attention SDPA with dual-NOC parallel K/V streaming (zero page table!).",
        &ttnn::fused_dec_cross_sdpa,
        nb::arg("q"),
        nb::arg("k_pool"),
        nb::arg("v_pool"),
        nb::arg("slot_idx"),
        nb::arg("valid_pos"),
        nb::kw_only(),
        nb::arg("blocks_per_chunk") = 14,
        nb::arg("scale") = 0.08838834764831845f,
        nb::arg("memory_config") = nb::none());
}
}  // namespace ttnn::operations::conv::conv1d
