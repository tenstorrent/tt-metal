// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "conv3d_nanobind.hpp"

#include <array>
#include <cstdint>
#include <optional>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "conv3d.hpp"
#include "ttnn/operations/experimental/conv3d/prepare_conv3d_weights.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>

namespace ttnn::operations::experimental::conv3d::detail {

void bind_conv3d(nb::module_& mod) {
    ttnn::bind_function<"conv3d", "ttnn.experimental.">(
        mod,
        R"doc(
        Applies a 3D convolution over an input made of several input planes, with the input in [N, D, H, W, C] order
        and on the device.

        Keyword Args:
            input_tensor (ttnn.Tensor): the input, in [N, D, H, W, C] format in ROW_MAJOR layout on the device. C must be a multiple of the weights' channel alignment, 32 by default: pad the channels with zeros up to it.
            weight_tensor (ttnn.Tensor): the weights, in the input's data type: either in [out_channels, in_channels // groups, kernel_depth, kernel_height, kernel_width] format on the host, which the op prepares on `device`; or prepared on the device by ``ttnn.experimental.prepare_conv3d_weights`` with the same `groups` and the same `C_in_block` and `alignment` as `config`.
            device (ttnn.MeshDevice, optional): the device to prepare host weights on; needed when `weight_tensor` is on the host. Defaults to `None`.
            bias_tensor (ttnn.Tensor, optional): the bias, in [1, out_channels] format in TILE layout and in the input's data type. Defaults to `None`.
            config (ttnn.Conv3dConfig, optional): the blocking and core grid of the convolution. Defaults to `None`, which uses blocks of one output element in depth, height and width and 32 output channels, the smallest input-channel block, and the device's whole compute grid.
            dtype (ttnn.DataType): the data type of the output: the input's data type.
            output_channels (int): the number of output channels.
            kernel_size (tuple[int, int, int]): the kernel depth, height and width.
            stride (tuple[int, int, int], optional): the stride along the depth, height and width. Defaults to `(1, 1, 1)`.
            padding (tuple[int, int, int], optional): the padding added on both sides of the depth, height and width. Defaults to `(0, 0, 0)`.
            dilation (tuple[int, int, int], optional): the spacing between kernel elements along the depth, height and width. Defaults to `(1, 1, 1)`.
            padding_mode (str, optional): ``"zeros"`` pads with zeros, ``"replicate"`` repeats the edge values. Defaults to `"zeros"`.
            groups (int, optional): the number of groups the input and output channels are split into; both must be divisible by it. Defaults to `1`.
            memory_config (ttnn.MemoryConfig, optional): the memory configuration of the output. Defaults to `None`, which gives a DRAM interleaved output.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): the compute kernel configuration. Defaults to `None`, which uses HiFi2 math fidelity without an FP32 destination accumulator.
            halo_buffer (ttnn.Tensor, optional): the neighboring rows and columns of an input split spatially across devices, used in place of zero padding at the split. Leave it `None` for an input on one device. Defaults to `None`.
            logical_h_mask (int, optional): with `pad_offset_tensor`, the first row of the whole input, split spatially across devices, from which input rows read as zeros. Defaults to `0`, which masks no rows.
            logical_w_mask (int, optional): with `pad_offset_tensor`, the first column of the whole input, split spatially across devices, from which input columns read as zeros. Defaults to `0`, which masks no columns.
            pad_offset_tensor (ttnn.Tensor, optional): a ``UINT32`` tensor holding this device's [height, width] start in an input split spatially across devices, for `logical_h_mask` and `logical_w_mask`. Defaults to `None`.
            output_pad_h (int, optional): rows added above and below the output's height, which the op leaves unwritten. Defaults to `0`.
            output_pad_w (int, optional): columns added left and right of the output's width, which the op leaves unwritten. Defaults to `0`.
            weight_lo_tensor (ttnn.Tensor, optional): Required with ``config.enable_fp32_operand_split``: the residual ``W_lo = W - bf16(W)``. Split ``W`` into ``W_hi = bf16(W)`` and ``W_lo`` **before** preparation and pass both through ``prepare_conv3d_weights`` with identical ``groups``, ``alignment`` and ``C_in_block`` (or pass both raw, rank-5, and let this op prepare them). The kernel splits the fp32 activation into ``bf16(x)`` and its residual and accumulates ``x_hi*W_hi + x_hi*W_lo + x_lo*W_hi`` (dropping ``x_lo*W_lo``) in one fp32 pass; needs ``fp32_dest_acc_en``. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output, in [N, output_depth, output_height, output_width, out_channels] format in ROW_MAJOR layout.

        Note:
            Supported input dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16, FLOAT32
                 - ROW_MAJOR

        Memory Support:
            - Interleaved: DRAM and L1
            - Sharded: HEIGHT_SHARDED in L1; HEIGHT_SHARDED in DRAM
            - Output: DRAM interleaved, or `memory_config`
        )doc",
        &ttnn::experimental::conv3d,
        nb::kw_only(),
        nb::arg("input_tensor"),
        nb::arg("weight_tensor"),
        nb::arg("device") = nb::none(),
        nb::arg("bias_tensor") = nb::none(),
        nb::arg("config") = nb::none(),
        nb::arg("dtype"),
        nb::arg("output_channels"),
        nb::arg("kernel_size"),
        nb::arg("stride") = std::array<uint32_t, 3>{1, 1, 1},
        nb::arg("padding") = std::array<uint32_t, 3>{0, 0, 0},
        nb::arg("dilation") = std::array<uint32_t, 3>{1, 1, 1},
        nb::arg("padding_mode") = "zeros",
        nb::arg("groups") = 1,
        nb::arg("memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("halo_buffer") = nb::none(),
        nb::arg("logical_h_mask") = 0u,
        nb::arg("logical_w_mask") = 0u,
        nb::arg("pad_offset_tensor") = nb::none(),
        nb::arg("output_pad_h") = 0u,
        nb::arg("output_pad_w") = 0u,
        nb::arg("weight_lo_tensor") = nb::none());

    // Register to ttnn.experimental namespace
    ttnn::bind_function<"prepare_conv3d_weights", "ttnn.experimental.">(
        mod,
        R"doc(Prepare conv3d weights for TTNN execution.

        For ``Conv3dConfig.enable_fp32_operand_split``, split the fp32 weight **before** preparing it:
        ``W_hi = W.to(bfloat16).to(float32)`` and ``W_lo = W - W_hi``, then prepare each with this function using
        identical ``groups``, ``C_in_block`` and ``alignment`` and pass them as ``weight_tensor`` /
        ``weight_lo_tensor``. Splitting after preparation, or preparing the two with different arguments, silently
        pairs mismatched rows.)doc",
        &ttnn::operations::experimental::conv3d::prepare_conv3d_weights,
        nb::kw_only(),
        nb::arg("weight_tensor"),
        nb::arg("groups") = 1u,
        // 0 == use the default minimal valid block (default_c_in_block), the same value conv3d
        // defaults to, so the prepared weight and the conv compute agree on K-row blocking and
        // stay within L1. A mismatch silently reorders rows (issues #42146, #47316).
        nb::arg("C_in_block") = 0u,
        nb::arg("alignment") = 32u,
        nb::arg("device") = nb::none());

    auto py_conv3d_config = nb::class_<ttnn::experimental::prim::Conv3dConfig>(
                                mod,
                                "Conv3dConfig",
                                R"doc(
                            Configuration for the Conv3D operation.
                            )doc")
                                .def(nb::init<>())
                                .def(
                                    nb::init<
                                        DataType,
                                        Layout,
                                        uint32_t,
                                        uint32_t,
                                        uint32_t,
                                        uint32_t,
                                        uint32_t,
                                        std::array<uint32_t, 3>,
                                        uint32_t,
                                        CoreCoord,
                                        bool>(),
                                    nb::kw_only(),
                                    nb::arg("weights_dtype") = DataType::BFLOAT16,
                                    nb::arg("output_layout") = Layout::ROW_MAJOR,
                                    nb::arg("T_out_block") = 1,
                                    nb::arg("W_out_block") = 1,
                                    nb::arg("H_out_block") = 1,
                                    nb::arg("C_out_block") = 0,
                                    nb::arg("C_in_block") = 0,
                                    nb::arg("dilation") = std::array<uint32_t, 3>{1, 1, 1},
                                    nb::arg("alignment") = 32,
                                    nb::arg("compute_with_storage_grid_size") = nb::cast(CoreCoord{1, 1}),
                                    nb::arg("enable_fp32_operand_split") = false);

    py_conv3d_config.def_rw("weights_dtype", &ttnn::experimental::prim::Conv3dConfig::weights_dtype, "");
    py_conv3d_config.def_rw("output_layout", &ttnn::experimental::prim::Conv3dConfig::output_layout, "");
    py_conv3d_config.def_rw("T_out_block", &ttnn::experimental::prim::Conv3dConfig::T_out_block, "");
    py_conv3d_config.def_rw("W_out_block", &ttnn::experimental::prim::Conv3dConfig::W_out_block, "");
    py_conv3d_config.def_rw("H_out_block", &ttnn::experimental::prim::Conv3dConfig::H_out_block, "");
    py_conv3d_config.def_rw("C_out_block", &ttnn::experimental::prim::Conv3dConfig::C_out_block, "");
    py_conv3d_config.def_rw("alignment", &ttnn::experimental::prim::Conv3dConfig::alignment, "");
    py_conv3d_config.def_rw("C_in_block", &ttnn::experimental::prim::Conv3dConfig::C_in_block, "");
    py_conv3d_config.def_rw("dilation", &ttnn::experimental::prim::Conv3dConfig::dilation, "");
    py_conv3d_config.def_rw(
        "compute_with_storage_grid_size", &ttnn::experimental::prim::Conv3dConfig::compute_with_storage_grid_size, "");
    py_conv3d_config.def_rw(
        "enable_fp32_operand_split",
        &ttnn::experimental::prim::Conv3dConfig::enable_fp32_operand_split,
        "FP32-only precision mode: splits the fp32 activation into bf16(x) and its residual and accumulates "
        "x_hi*W_hi + x_hi*W_lo + x_lo*W_hi in one pass (x_lo*W_lo is dropped). Requires float32 input, "
        "``weight_lo_tensor`` (the residual W - bf16(W), prepared with the same prepare_conv3d_weights arguments as "
        "the weight) and ``compute_kernel_config.fp32_dest_acc_en``. Costs three matmul products per block.");

    py_conv3d_config.def(
        "__repr__", [](const ttnn::experimental::prim::Conv3dConfig& config) { return fmt::format("{}", config); });
}

}  // namespace ttnn::operations::experimental::conv3d::detail
