// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "conv2d_nanobind.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/decorators.hpp"
#include "ttnn-nanobind/export_enum.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/conv2d.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/conv2d_force.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_neo_channels.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_padgrid.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_supported.hpp"
#include <nanobind/stl/tuple.h>
#include "ttnn/operations/conv/conv2d/conv2d_utils.hpp"
#include "ttnn/operations/conv/conv2d/device/conv2d_device_operation_types.hpp"
#include "ttnn/operations/conv/conv2d/prepare_conv2d_weights.hpp"
#include "ttnn/operations/sliding_window/sliding_window_nanobind.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"

namespace ttnn::operations::experimental::quasar::detail {

namespace {

// Verification entries, bound with a plain def rather than ttnn::bind_function (which would republish them as ttnn.*
// operations): the two paths of the route forced, and the route's decision for a call.
void bind_conv2d_route(nb::module_& mod) {
    mod.def(
        "conv2d_force_native",
        &ttnn::operations::experimental::quasar::detail::conv2d_force_native,
        nb::kw_only(),
        nb::arg("input_tensor"),
        nb::arg("weight_tensor"),
        nb::arg("device"),
        nb::arg("in_channels"),
        nb::arg("out_channels"),
        nb::arg("batch_size"),
        nb::arg("input_height"),
        nb::arg("input_width"),
        nb::arg("kernel_size"),
        nb::arg("stride") = nb::cast(std::array<uint32_t, 2>{1, 1}),
        nb::arg("padding") = nb::cast(std::array<uint32_t, 2>{0, 0}),
        nb::arg("dilation") = nb::cast(std::array<uint32_t, 2>{1, 1}),
        nb::arg("groups") = 1,
        nb::arg("dtype") = nb::none(),
        nb::arg("bias_tensor") = nb::none(),
        nb::arg("conv_config") = nb::none(),
        nb::arg("compute_config") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("slice_config") = nb::none(),
        nb::arg("return_output_dim") = false,
        nb::arg("return_weights_and_bias") = false,
        R"doc(
            Verification only: runs the native conv2d whatever the route would choose. Not part of the ttnn API; use
            ttnn.experimental.quasar.conv2d, which selects an implementation on its own. Arguments as conv2d's.
        )doc");

    mod.def(
        "conv2d_force_codegen",
        &ttnn::operations::experimental::quasar::detail::conv2d_force_codegen,
        nb::kw_only(),
        nb::arg("input_tensor"),
        nb::arg("weight_tensor"),
        nb::arg("device"),
        nb::arg("in_channels"),
        nb::arg("out_channels"),
        nb::arg("batch_size"),
        nb::arg("input_height"),
        nb::arg("input_width"),
        nb::arg("kernel_size"),
        nb::arg("stride") = nb::cast(std::array<uint32_t, 2>{1, 1}),
        nb::arg("padding") = nb::cast(std::array<uint32_t, 2>{0, 0}),
        nb::arg("dilation") = nb::cast(std::array<uint32_t, 2>{1, 1}),
        nb::arg("groups") = 1,
        nb::arg("dtype") = nb::none(),
        nb::arg("bias_tensor") = nb::none(),
        nb::arg("conv_config") = nb::none(),
        nb::arg("compute_config") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("slice_config") = nb::none(),
        nb::arg("return_output_dim") = false,
        nb::arg("return_weights_and_bias") = false,
        R"doc(
            Verification only: runs the codegen conv2d, raising for a call outside its scope rather than falling back
            to the native op, and ignoring the perf demotions. Not part of the ttnn API. Arguments as conv2d's.
        )doc");

    mod.def(
        "conv2d_codegen_route",
        [](const ttnn::Tensor& input_tensor,
           const ttnn::Tensor& weight_tensor,
           MeshDevice* device,
           uint32_t in_channels,
           uint32_t out_channels,
           uint32_t batch_size,
           uint32_t input_height,
           uint32_t input_width,
           std::array<uint32_t, 2> kernel_size,
           std::array<uint32_t, 2> stride,
           std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> padding,
           std::array<uint32_t, 2> dilation,
           uint32_t groups,
           const std::optional<const DataType>& dtype,
           const std::optional<const ttnn::Tensor>& bias_tensor,
           const std::optional<const Conv2dConfig>& conv_config,
           const std::optional<const DeviceComputeKernelConfig>& compute_config,
           const std::optional<const MemoryConfig>& memory_config,
           const std::optional<const Conv2dSliceConfig>& slice_config) {
            namespace cg = ttnn::operations::experimental::quasar::conv2d_codegen;
            const auto call = cg::make_call(
                input_tensor,
                weight_tensor,
                device,
                in_channels,
                out_channels,
                batch_size,
                input_height,
                input_width,
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
                dtype,
                bias_tensor,
                conv_config,
                compute_config,
                memory_config,
                slice_config);
            nb::dict result;
            const bool arch = cg::supported_arch(call);
            result["arch"] = arch;
            result["execution_controls"] = cg::supported_execution_controls(call);
            const std::string refusal = cg::scope_refusal(call);
            result["scope_refusal"] = refusal;
            result["demoted"] = cg::is_demoted(call);
            nb::object design = nb::none();
            if (refusal.empty() && arch) {
                const auto native_memory = cg::native_output_memory_config(call);
                result["native_output_memory_config"] =
                    native_memory.has_value() ? nb::cast(*native_memory) : nb::object(nb::none());
                const auto choice = cg::plan_of_call(call);
                result["plan_refusal"] = choice.refusal;
                if (choice.plan) {
                    const auto& plan = *choice.plan;
                    design = nb::str(cg::plan_kind_name(plan.kind));
                    result["g_m"] = plan.g_m;
                    result["g_n"] = plan.g_n;
                    result["rounds_per_group"] = plan.rounds_per_group;
                    result["m_b"] = plan.m_b;
                    result["out_dram"] = plan.out_dram;
                    result["weight_mcast"] = plan.weight_mcast;
                    result["taps_regime"] = plan.geo.taps_regime;
                    result["spans_regime"] = plan.geo.spans_regime;
                    result["host_upload"] = plan.geo.host_upload == cg::HostUpload::L1Shards ? "l1_shards"
                                            : plan.geo.host_upload == cg::HostUpload::Dram   ? "dram"
                                                                                             : "";
                    result["in_shard_rows"] = plan.geo.in_shard_rows;
                    result["static_l1_bytes"] = plan.static_bytes();
                    result["output_through_writer"] = plan.out_through_writer();
                    if (plan.kind == cg::PlanKind::Base) {
                        result["window_in_place"] = plan.window_in_place();
                        result["group_rows"] = plan.group_rows_dealt;
                        result["pass_rows"] = plan.pass_rows();
                        result["n_sub"] = plan.n_sub();
                    }
                    if (plan.kind == cg::PlanKind::Pad) {
                        result["wp"] = plan.wp;
                        result["grid_cores"] = plan.grid_cores;
                        result["group_rows"] = plan.group_rows_pad;
                        result["stair"] = plan.stair;
                        if (plan.stair) {
                            result["stair_len"] = plan.stair_len();
                            result["stair_passes"] = plan.stair_passes();
                            result["blocks"] = plan.blocks;
                            if (plan.blocks) {
                                const auto deal = *plan.block_deal();
                                result["block_rows"] = deal.rows;
                                result["block_late_rows"] = deal.late_rows;
                                result["block_late_round"] = deal.late_round;
                            }
                        }
                        const auto regimes = cg::pad_regimes_of_call(call, plan);
                        result["head_wave"] = regimes.head_wave;
                        result["row_pass"] = plan.geo.in_untilize;
                    }
                    if (plan.kind == cg::PlanKind::Planes) {
                        const bool head = plan.planes_head();
                        result["wave"] = head ? "head" : "pipe";
                        result["head_share_rows"] = head ? plan.head_rows() : std::vector<cg::i64>{};
                        result["wmc_shares"] = plan.wmc_shares();
                        result["wmc_bias_inject"] = plan.wmc_bias_inject();
                        result["head_bias_rows"] = head && plan.geo.has_bias && cg::head_bias_rows(plan);
                        result["neo_rows"] = plan.planes_neo_rows();
                        result["neo_passes"] = plan.planes_passes(plan.planes_neo_rows(), plan.planes_neo_passes());
                        result["block_rows"] = plan.planes_block_rows();
                        result["n_sub"] = plan.n_sub();
                    }
                    if (plan.kind == cg::PlanKind::NeoChannels) {
                        const bool head = cg::neo_channels_head_wave(plan, *cg::call_device(call));
                        cg::Plan wave_plan = plan;
                        wave_plan.head_first = head;
                        result["head_wave"] = head;
                        result["head_share_rows"] = head ? plan.head_rows() : std::vector<cg::i64>{};
                        result["wmc_shares"] = wave_plan.wmc_shares();
                        result["wmc_bias_inject"] = wave_plan.wmc_bias_inject();
                        result["head_bias_rows"] = head && plan.geo.has_bias && cg::head_bias_rows(plan);
                        result["n_neo"] = plan.n_neo();
                        result["pass_rows"] = plan.pass_rows();
                        result["dest_whole"] = plan.dest_whole();
                        result["band_in_place"] = plan.band_in_place();
                        result["n_sub"] = plan.n_sub();
                        result["wslot"] = plan.wslot();
                        nb::list cores;
                        const auto grid = cg::call_device(call)->compute_with_storage_grid_size();
                        for (const auto& core : cg::cluster_cores(plan, grid).cores) {
                            cores.append(nb::make_tuple(core.x, core.y));
                        }
                        result["cores"] = cores;
                    }
                    if (plan.kind == cg::PlanKind::Lanes) {
                        result["rows"] = plan.lanes_holder_rows();
                        result["strided"] = plan.lanes_strided;
                        if (plan.lanes_strided) {
                            result["export_rows"] = plan.lanes_export_rows();
                            result["local"] = plan.lanes_local;
                            if (plan.lanes_local) {
                                result["cap_rows"] = plan.lanes_local_cap;
                                result["band_tiles"] = plan.lanes_local_band_tiles();
                            } else {
                                result["band_rows"] = plan.lanes_band_rows();
                            }
                        }
                        result["mode"] = cg::lanes_mode_name(plan.lanes_mode);
                        result["groups"] = plan.lanes_groups();
                        result["part_tiles"] = plan.lanes_part_tiles();
                        result["part_banks"] = plan.lanes_part_banks();
                        result["store_tiles"] = plan.lanes_store_tiles();
                        result["read_window"] = plan.lanes_read_window;
                        result["send_window"] = plan.lanes_send_window;
                        result["bias_rows"] = plan.lanes_bias_rows;
                        result["spread"] = plan.lanes_spread;
                        result["spread_groups"] = plan.lanes_spread_groups;
                    }
                    if (plan.kind == cg::PlanKind::Columns) {
                        result["delivery"] = cg::columns_delivery_name(plan.columns_delivery);
                        result["strided"] = plan.columns_strided;
                        result["chain"] = plan.columns_chain;
                        result["chain_block_sticks"] = plan.columns_chain_block_sticks();
                        result["twin_tiles"] = plan.columns_twin_tiles();
                        result["sweeps"] = plan.columns_sweeps();
                        result["column_tiles"] = plan.columns_column_tiles();
                        result["padded_tile_rows"] = plan.columns_tile_rows();
                        result["part_rows"] = plan.columns_part_rows();
                        result["slots"] = plan.columns_slots();
                        result["stream_tiles"] = plan.columns_stream_tiles();
                        result["band_tiles"] = plan.columns_band_tiles();
                        result["store_tiles"] = plan.columns_store_tiles();
                        result["read_window"] = plan.lanes_read_window;
                        result["send_window"] = plan.lanes_send_window;
                    }
                    if (plan.kind == cg::PlanKind::Spans) {
                        result["rows"] = plan.spans_rows;
                        result["neo_rows"] = plan.spans_neo_rows();
                        result["seam_head_rows"] = plan.spans_head;
                        result["seam_tail_rows"] = plan.spans_tail;
                        result["store_tiles"] = plan.spans_store_tiles();
                        result["staged"] = plan.spans_staged;
                        // In place: the fewest sticks of a cluster's shard behind the last row that the first
                        // half of a crossing tile-row reads there (its load reads kSpansSlackSticks sticks past the
                        // row); a shard's sticks where no cluster has such a row.
                        if (!plan.spans_staged) {
                            cg::i64 slack = plan.geo.in_shard_rows;
                            for (cg::i64 m = 0; m < plan.g_m; ++m) {
                                const cg::SpansCluster cluster = plan.spans_cluster(m);
                                const cg::i64 own_last = cluster.local_first + cluster.local_count - 1;
                                if (cluster.rows != 0 && cluster.local_count != 0 &&
                                    cluster.top_last >= cluster.local_first) {
                                    slack = std::min(
                                        slack,
                                        (m + 1) * plan.geo.in_shard_rows -
                                            (std::min(cluster.top_last, own_last) + 1) * plan.geo.w);
                                }
                            }
                            result["own_slack_sticks"] = slack;
                        }
                    }
                    if (plan.kind == cg::PlanKind::Ksplit) {
                        result["g_k"] = plan.g_k;
                        result["k_slice_tiles"] = plan.geo.k_t();
                        result["in_pitch"] = plan.geo.in_pitch;
                        result["n_blk"] = plan.n_blk();
                        result["units_per_neo"] = plan.units_per_neo();
                        result["wmc_shares"] = plan.wmc_shares();
                        result["wmc_pipe"] = plan.wmc_pipe();
                        result["wmc_bias_inject"] = plan.wmc_bias_inject();
                    }
                }
            }
            result["design"] = design;
            result["routes"] = cg::routes_to_codegen(call);
            return result;
        },
        nb::kw_only(),
        nb::arg("input_tensor"),
        nb::arg("weight_tensor"),
        nb::arg("device"),
        nb::arg("in_channels"),
        nb::arg("out_channels"),
        nb::arg("batch_size"),
        nb::arg("input_height"),
        nb::arg("input_width"),
        nb::arg("kernel_size"),
        nb::arg("stride") = nb::cast(std::array<uint32_t, 2>{1, 1}),
        nb::arg("padding") = nb::cast(std::array<uint32_t, 2>{0, 0}),
        nb::arg("dilation") = nb::cast(std::array<uint32_t, 2>{1, 1}),
        nb::arg("groups") = 1,
        nb::arg("dtype") = nb::none(),
        nb::arg("bias_tensor") = nb::none(),
        nb::arg("conv_config") = nb::none(),
        nb::arg("compute_config") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("slice_config") = nb::none(),
        R"doc(
            Verification only, not part of the ttnn API: what ttnn.experimental.quasar.conv2d would do with this
            call, without running it. Takes conv2d's arguments.

            Returns:
                dict with:
                - routes (bool): True if the call goes to the codegen path, False if it goes to the native op.
                - arch (bool): the call's device is a Quasar.
                - execution_controls (bool): no slice_config, and no conv_config that pins the sharding, the core
                  grid or the shard orientation.
                - scope_refusal (str): why the codegen path does not take the call; empty if it does.
                - demoted (bool): the call is kept on the native op because it would run slower (none today).
                - design (str or None): the plan the codegen path would run: "Plan" (the base design), "PadPlan",
                  "PlanesPlan", "NeoChannelsPlan", "KsplitPlan", "LanesPlan", "SpansPlan" or "ColumnsPlan"; None if
                  the call is off Quasar, out of scope or has no plan.
                - plan_refusal (str): why no plan fits, or that the plan's output shards are not the native op's;
                  empty if the call has a plan. Only for a call on Quasar and in scope.
                - the fields of that plan that decide its program, which depend on the design (for a "PadPlan" also
                  its STAIR and head-first wave choices).
                - static_l1_bytes (int): the L1 that plan's program takes in a cluster from the allocator's L1 base up.
                  The answer does not depend on what L1 holds: the call itself runs another plan, or the native op,
                  where a tensor in L1 lies below that.
                - output_through_writer (bool): that plan's clusters pack other shards than the native op's and its
                  writers send what they pack to the native op's shards within the plan's program.
                - native_output_memory_config (MemoryConfig or None): for a call on Quasar and in scope, the memory
                  config the native op returns the call's output in, where it returns it sharded in L1 (by height,
                  or in blocks for a matrix product that asks for them) and the codegen path does too; a routed
                  call's output has it.
        )doc");
}

}  // namespace

void bind_conv2d(nb::module_& mod) {
    const auto* doc = R"doc(
        Applies a 2D convolution over an input signal composed of several input planes.

        Performs a 2D convolution between the input tensor and weight tensor. A 2D kernel (weights tensor) traverses the image (4D input tensor) and a dot product is computed over the overlapping region. For more information, refer to `CNNs on Tenstorrent Architectures <https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/CNNs/ttcnn.md>`_ tech report.

        Args:
            input_tensor (ttnn.Tensor): The input tensor in [N, H, W, C] format. The tensor can be on either the host or the device.
            weight_tensor (ttnn.Tensor): The convolution weights, typically in [out_channels, in_channels // groups, kernel_height, kernel_width] format.
            device (ttnn.MeshDevice): This is a Tenstorrent-specific parameter. The device which will run the operation.
            in_channels (int): Number of channels in the input tensor.
            out_channels (int): Number of channels produced by the convolution.
            batch_size (int): The batch size of the input tensor.
            input_height (int): This is a Tenstorrent-specific parameter. The height of the input tensor.
            input_width (int): This is a Tenstorrent-specific parameter. The width of the input tensor.
            kernel_size (tuple[int, int]): The size of the convolving kernel.
            stride (tuple[int, int]): The stride of the convolution. Default: (1, 1).
            padding (tuple[int, int] or tuple[int, int, int, int]): Zero-padding added to both sides of the input. Default: (0, 0). [pad_height, pad_width] or [pad_top, pad_bottom, pad_left, pad_right].
            dilation (tuple[int, int]): The spacing between kernel elements. Default: (1, 1).
            groups (int): Number of blocked connections from input channels to output channels. Default: 1.

        Keyword Args:
            dtype (ttnn.DataType, optional): The data type of the output tensor. If not provided, it is inferred from the input tensor.
            bias_tensor (ttnn.Tensor, optional): The bias tensor to be added. Default: None.
            conv_config (ttnn.Conv2dConfig, optional): Configuration for convolution. Default: None.
            compute_config (ttnn.DeviceComputeKernelConfig, optional): Configuration for compute kernel. Default: None
            memory_config (ttnn.MemoryConfig, optional): Output Tensor's Memory Configuration. Default: None.
            slice_config (ttnn.Conv2dSliceConfig, optional): Configuration for slicing input & output tensors in DRAM. If set to None and input is in DRAM, DRAM slicing is automatically enabled. Default: None.
            return_output_dim (bool, optional): If true, the op also returns the height and width of the output tensor in [N, H, W, C] format. Default: False
            return_weights_and_bias (bool, optional): If true, the op also returns the preprocessed weight and bias on device. Default: False

        Returns:
            The output tensor, output height and width, and the preprocessed weights and bias.

            - ttnn.Tensor: Default. The output tensor, when return_output_dim = False and return_weights_and_bias = False
            - tuple[ttnn.Tensor, tuple[int, int]]: The output tensor, and its height and width, if return_output_dim = True
            - tuple[ttnn.Tensor, tuple[ttnn.Tensor, ttnn.Tensor]]: The output tensor, and its height and width, if return_weights_and_bias = True
            - tuple[ttnn.Tensor, tuple[int, int], tuple[ttnn.Tensor, ttnn.Tensor]]: The output tensor, and its height and width, if return_output_dim = True and return_weights_and_bias = True

        Note:
            The `input_tensor` supports the following data type and layout:

            .. list-table:: input_tensor
                :header-rows: 1

                * - dtype
                  - layout
                * - FLOAT32
                  - ROW_MAJOR, TILE
                * - BFLOAT16
                  - ROW_MAJOR, TILE
                * - BFLOAT8_B
                  - TILE

            The `output_tensor` supports the following data type and layout:

            .. list-table:: output_tensor
                :header-rows: 1

                * - dtype
                  - layout
                * - FLOAT32
                  - ROW_MAJOR, TILE
                * - BFLOAT16
                  - ROW_MAJOR, TILE
                * - BFLOAT8_B
                  - TILE

            The `weights_tensor` on the host, supports the following data type and layout:

            .. list-table:: weights_tensor (host)
                :header-rows: 1

                * - dtype
                  - layout
                * - FLOAT32
                  - ROW_MAJOR
                * - BFLOAT16
                  - ROW_MAJOR

            The `weights_tensor` prepared on device, supports the following data type and layout:

            .. list-table:: weights_tensor (prepared on device)
                :header-rows: 1

                * - dtype
                  - layout
                * - FLOAT32
                  - TILE
                * - BFLOAT16
                  - TILE
                * - BFLOAT8_B
                  - TILE

            The `bias_tensor` on the host, supports the following data type and layout:

            .. list-table:: bias_tensor (host)
                :header-rows: 1

                * - dtype
                  - layout
                * - FLOAT32
                  - ROW_MAJOR
                * - BFLOAT16
                  - ROW_MAJOR

            The `bias_tensor` prepared on device, supports the following data type and layout:

            .. list-table:: bias_tensor (prepared on device)
                :header-rows: 1

                * - dtype
                  - layout
                * - FLOAT32
                  - TILE
                * - BFLOAT16
                  - TILE
                * - BFLOAT8_B
                  - TILE
        )doc";

    ttnn::bind_function<"conv2d", "ttnn.experimental.quasar.">(
        mod,
        doc,
        &ttnn::operations::experimental::quasar::conv2d,
        nb::kw_only(),
        nb::arg("input_tensor"),
        nb::arg("weight_tensor"),
        nb::arg("device"),
        nb::arg("in_channels"),
        nb::arg("out_channels"),
        nb::arg("batch_size"),
        nb::arg("input_height"),
        nb::arg("input_width"),
        nb::arg("kernel_size"),
        nb::arg("stride") = nb::cast(std::array<uint32_t, 2>{1, 1}),
        nb::arg("padding") = nb::cast(std::array<uint32_t, 2>{0, 0}),
        nb::arg("dilation") = nb::cast(std::array<uint32_t, 2>{1, 1}),
        nb::arg("groups") = 1,
        nb::arg("dtype") = nb::none(),
        nb::arg("bias_tensor") = nb::none(),
        nb::arg("conv_config") = nb::none(),
        nb::arg("compute_config") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("slice_config") = nb::none(),
        nb::arg("return_output_dim") = false,
        nb::arg("return_weights_and_bias") = false);

    bind_conv2d_route(mod);
}

}  // namespace ttnn::operations::experimental::quasar::detail
