// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_device_operation.hpp"

#include <cstdint>
#include <optional>
#include <vector>

#include <tt_stl/assert.hpp>

#include "ttnn/operation.hpp"

namespace ttnn::prim {

namespace {

namespace cg = ttnn::operations::experimental::quasar::conv2d_codegen;

// Every field of a geometry, appended to `key`.
void append_geometry(std::vector<std::int64_t>& key, const cg::Geometry& g) {
    const std::vector<std::int64_t> fields = {
        g.n,
        g.h,
        g.w,
        g.c_in,
        g.c_out,
        g.kh,
        g.kw,
        g.sh,
        g.sw,
        g.pt,
        g.pb,
        g.pl,
        g.pr,
        g.dh,
        g.dw,
        g.h_out,
        g.w_out,
        g.tile_bytes,
        g.elem_bytes,
        g.in_shard_rows,
        g.in_shard_bytes,
        g.fp32_dest_acc_en,
        g.has_bias,
        static_cast<std::int64_t>(g.source),
        g.in_pitch,
        g.tiled,
        g.in_w_stride,
        static_cast<std::int64_t>(g.host_upload),
        g.in_shards_by_plan,
        g.taps_regime,
        g.spans_regime,
        g.in_untilize,
        g.native_out_rows,
        g.native_out_cores,
        static_cast<std::int64_t>(g.in_shard_cores.size())};
    key.insert(key.end(), fields.begin(), fields.end());
    for (const auto& [x, y] : g.in_shard_cores) {
        key.push_back(x);
        key.push_back(y);
    }
}

// Every field of a plan and its geometries (a KsplitPlan's K groups and the call's own geometry beside the K
// slice's), in one list.
std::vector<std::int64_t> plan_key(const cg::Plan& plan) {
    std::vector<std::int64_t> key = {
        static_cast<std::int64_t>(plan.kind),
        plan.g_m,
        plan.g_n,
        plan.rounds_per_group,
        plan.group_rows_dealt,
        plan.window_gathered,
        plan.m_b,
        plan.out_dram,
        plan.weight_mcast,
        plan.grid_x,
        plan.wp,
        plan.grid_cores,
        plan.group_rows_pad,
        plan.stair,
        plan.blocks,
        plan.head_first,
        plan.g_k,
        plan.full.has_value(),
        static_cast<std::int64_t>(plan.lanes_mode),
        plan.lanes_read_window,
        plan.lanes_send_window,
        plan.lanes_strided,
        plan.lanes_out_rows,
        plan.lanes_local,
        plan.lanes_local_cap,
        plan.lanes_spread,
        plan.lanes_spread_groups,
        static_cast<std::int64_t>(plan.lanes_out_cores.size()),
        static_cast<std::int64_t>(plan.columns_delivery),
        plan.columns_strided,
        plan.columns_chain,
        plan.spans_rows,
        plan.spans_head,
        plan.spans_tail,
        plan.spans_staged,
        static_cast<std::int64_t>(plan.spans_cores.size())};
    for (const auto& [x, y] : plan.lanes_out_cores) {
        key.push_back(x);
        key.push_back(y);
    }
    for (const auto& [x, y] : plan.spans_cores) {
        key.push_back(x);
        key.push_back(y);
    }
    append_geometry(key, plan.geo);
    if (plan.full) {
        append_geometry(key, *plan.full);
    }
    return key;
}

}  // namespace

Conv2dCodegenDeviceOperation::program_factory_t Conv2dCodegenDeviceOperation::select_program_factory(
    const operation_attributes_t& params, const tensor_args_t&) {
    if (params.plan.kind == cg::PlanKind::Pad) {
        if (params.plan.geo.in_untilize) {
            return Conv2dCodegenPadgridRowPassProgramFactory{};
        }
        return Conv2dCodegenPadgridProgramFactory{};
    }
    if (params.plan.kind == cg::PlanKind::Planes) {
        return Conv2dCodegenPlanesProgramFactory{};
    }
    if (params.plan.kind == cg::PlanKind::NeoChannels) {
        return Conv2dCodegenNeoChannelsProgramFactory{};
    }
    if (params.plan.kind == cg::PlanKind::Ksplit) {
        return Conv2dCodegenKsplitProgramFactory{};
    }
    if (params.plan.kind == cg::PlanKind::Lanes && params.plan.lanes_strided && params.plan.lanes_local) {
        return Conv2dCodegenLanesLocalProgramFactory{};
    }
    if (params.plan.kind == cg::PlanKind::Lanes && params.plan.lanes_strided) {
        return Conv2dCodegenLanesS2ProgramFactory{};
    }
    if (params.plan.kind == cg::PlanKind::Lanes) {
        return Conv2dCodegenLanesProgramFactory{};
    }
    if (params.plan.kind == cg::PlanKind::Spans) {
        return Conv2dCodegenSpansProgramFactory{};
    }
    if (params.plan.kind == cg::PlanKind::Columns && params.plan.columns_strided && params.plan.geo.kh == 1) {
        return Conv2dCodegenColumnsS2ProgramFactory{};
    }
    if (params.plan.kind == cg::PlanKind::Columns) {
        return Conv2dCodegenColumnsProgramFactory{};
    }
    return Conv2dCodegenProgramFactory{};
}

void Conv2dCodegenDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& params, const tensor_args_t& inputs) {
    TT_FATAL(
        params.plan.kind == cg::PlanKind::Base || params.plan.kind == cg::PlanKind::Pad ||
            params.plan.kind == cg::PlanKind::Planes || params.plan.kind == cg::PlanKind::NeoChannels ||
            params.plan.kind == cg::PlanKind::Ksplit || params.plan.kind == cg::PlanKind::Lanes ||
            params.plan.kind == cg::PlanKind::Spans || params.plan.kind == cg::PlanKind::Columns,
        "conv2d codegen: only the base plan, the PadPlan, the PlanesPlan, the NeoChannelsPlan, the KsplitPlan, the "
        "LanesPlan, the SpansPlan and the ColumnsPlan have a program factory");
    const bool store_plan = params.plan.kind == cg::PlanKind::Lanes || params.plan.kind == cg::PlanKind::Spans ||
                            params.plan.kind == cg::PlanKind::Columns;
    TT_FATAL(
        store_plan == inputs.store.has_value(),
        "conv2d codegen: a LanesPlan, a SpansPlan or a ColumnsPlan, and no other plan, has a store: this plan is {} "
        "of them, and the call has {} store",
        store_plan ? "one" : "none",
        inputs.store.has_value() ? "a" : "no");
    TT_FATAL(
        !inputs.store.has_value() || inputs.store->is_allocated(), "conv2d codegen: the plan's store is not allocated");
    TT_FATAL(
        !inputs.store.has_value() || inputs.store->device() == inputs.input.device(),
        "conv2d codegen: the plan's store is not on the input's device");
    TT_FATAL(inputs.input.is_allocated() && inputs.weight.is_allocated(), "conv2d codegen: operands not on device");
    TT_FATAL(inputs.output.is_allocated(), "conv2d codegen: the output is not allocated");
    TT_FATAL(
        inputs.weight.device() == inputs.input.device() && inputs.output.device() == inputs.input.device() &&
            (!inputs.bias.has_value() || inputs.bias->device() == inputs.input.device()),
        "conv2d codegen: an operand is not on the input's device");
    TT_FATAL(
        inputs.bias.has_value() == params.plan.geo.has_bias, "conv2d codegen: the plan was sized for another bias");
}

Conv2dCodegenDeviceOperation::spec_return_value_t Conv2dCodegenDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& inputs) {
    return inputs.output.tensor_spec();
}

Conv2dCodegenDeviceOperation::tensor_return_value_t Conv2dCodegenDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& inputs) {
    return inputs.output;
}

ttsl::hash::hash_t Conv2dCodegenDeviceOperation::compute_program_hash(
    const operation_attributes_t& params, const tensor_args_t& inputs) {
    const std::optional<tt::tt_metal::TensorSpec> bias_spec =
        inputs.bias.has_value() ? std::optional(inputs.bias->tensor_spec()) : std::nullopt;
    // (a plan's store follows from the plan)
    return tt::tt_metal::operation::hash_operation<Conv2dCodegenDeviceOperation>(
        plan_key(params.plan),
        static_cast<std::uint32_t>(params.activation),
        params.math_fidelity,
        params.math_approx_mode,
        params.fp32_dest_acc_en,
        inputs.input.tensor_spec(),
        inputs.weight.tensor_spec(),
        bias_spec,
        inputs.output.tensor_spec());
}

Tensor conv2d_codegen(const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs) {
    return ttnn::device_operation::launch<Conv2dCodegenDeviceOperation>(params, inputs);
}

}  // namespace ttnn::prim
