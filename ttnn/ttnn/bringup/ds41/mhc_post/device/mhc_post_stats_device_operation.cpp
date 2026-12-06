// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "mhc_post_stats_device_operation.hpp"
#include "mhc_post_given_output.hpp"

#include <algorithm>
#include <vector>

#include <tt-metalium/mesh/mesh_device.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::bringup::ds41::mhc_post_ttnn {

namespace {
constexpr uint32_t TILE_HW = 32;
constexpr uint32_t MAX_COLS_PER_BLOCK = 8;  // W block in L1: n * 8 fp32 tiles, double-buffered (256 KB at n = 4)
constexpr uint32_t UNIT_COST = 4;           // a unit's fixed work in column-tile equivalents (tuning estimate)
constexpr uint32_t MAX_PARTIALS = 64;       // partials per row (the root's CB holds one row's)
}  // namespace

MhcPostStatsPlan mhc_post_stats_plan(
    const MhcPostStatsInputs& in, const std::optional<tt::tt_metal::CoreCoord>& max_grid) {
    MhcPostStatsPlan p;
    p.n = in.residual.logical_shape()[-1] / in.input.logical_shape()[-1];  // = post's last dim without offsets
    p.col_tiles = in.input.logical_shape()[-1] / TILE_HW;
    const auto& padded = in.input.padded_shape();
    uint32_t lead = 1;
    for (size_t i = 0; i + 2 < padded.rank(); ++i) {
        lead *= padded[i];
    }
    p.row_tiles = lead * (padded[-2] / TILE_HW);
    const auto grid = cut_grid(in.input.device()->compute_with_storage_grid_size(), max_grid);
    const uint32_t cores = grid.x * grid.y;
    // The block width that minimises the busiest core's work, (units) x (B columns + a per-unit overhead of about
    // UNIT_COST columns: the coefficient build, the partial and its write; measured 2x2, 1024 x 2560: B = 8 0.330 ms,
    // 4 0.352, 2 0.487, 1 0.909), with at most MAX_PARTIALS partials per row (ties: the wider block).
    uint32_t best_cost = 0, best_cb = 0;
    for (uint32_t cb = 1; cb <= std::min(MAX_COLS_PER_BLOCK, p.col_tiles); ++cb) {
        const uint32_t nb = (p.col_tiles + cb - 1) / cb;
        if (nb > MAX_PARTIALS && cb < std::min(MAX_COLS_PER_BLOCK, p.col_tiles)) {
            continue;
        }
        const uint32_t units = nb * p.row_tiles;
        const uint32_t per_core = (units + cores - 1) / cores;
        const uint32_t cost = per_core * (cb + UNIT_COST);
        if (best_cb == 0 || cost <= best_cost) {
            best_cost = cost;
            best_cb = cb;
        }
    }
    p.cols_per_block = best_cb;
    p.blocks = (p.col_tiles + best_cb - 1) / best_cb;
    p.units = p.blocks * p.row_tiles;
    return p;
}

void MhcPostStatsDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    for (const Tensor* x : {&t.input, &t.residual, &t.post, &t.comb, &t.weight}) {
        TT_FATAL(x->storage_type() == ttnn::StorageType::DEVICE, "mhc_post: every operand must be on a device");
    }
    if (t.collapse_pre.has_value()) {
        TT_FATAL(
            t.collapse_pre->storage_type() == ttnn::StorageType::DEVICE, "mhc_post: every operand must be on a device");
    }
    if (t.norm_weight.has_value()) {
        TT_FATAL(
            t.norm_weight->storage_type() == ttnn::StorageType::DEVICE, "mhc_post: every operand must be on a device");
    }
    if (attrs.feed) {  // P.36
        TT_FATAL(attrs.norm && t.feed_output.has_value(), "mhc_post: feed_output needs norm_weight");
        TT_FATAL(
            t.feed_output->storage_type() == ttnn::StorageType::DEVICE, "mhc_post: every operand must be on a device");
    }
}

void MhcPostStatsDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {}

MhcPostStatsDeviceOperation::spec_return_value_t MhcPostStatsDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    auto layout = [](DataType d) {
        return tt::tt_metal::TensorLayout(
            d, tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE), ttnn::DRAM_MEMORY_CONFIG);
    };
    const auto& x = t.residual;
    spec_return_value_t specs;
    specs.emplace_back(x.logical_shape(), layout(x.dtype()));
    const auto& s = x.logical_shape();
    ttsl::SmallVector<uint32_t> dims;
    for (size_t i = 0; i + 1 < s.rank(); ++i) {
        dims.push_back(s[i]);
    }
    dims.push_back(TILE_HW);
    specs.emplace_back(ttnn::Shape(dims), layout(DataType::FLOAT32));
    const auto p = mhc_post_stats_plan(t, attrs.max_grid);
    specs.emplace_back(
        ttnn::Shape({1, 1, p.row_tiles * TILE_HW, p.blocks * TILE_HW}), layout(DataType::FLOAT32));  // scratch
    if (attrs.collapse) {  // P.34: hc (..., T, n (n + 2)) fp32 and y (..., T, C) in X's dtype (mhc_pre's specs)
        dims.back() = p.n * (p.n + 2);
        specs.emplace_back(ttnn::Shape(dims), layout(DataType::FLOAT32));
        dims.back() = t.input.logical_shape()[-1];
        specs.emplace_back(ttnn::Shape(dims), layout(x.dtype()));
    }
    return specs;
}

MhcPostStatsDeviceOperation::tensor_return_value_t MhcPostStatsDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto specs = compute_output_specs(attrs, t);
    const auto ins = {&t.input, &t.residual, &t.post, &t.comb, &t.weight};
    tensor_return_value_t out;
    out.push_back(given_or_new(t.output, specs[0], t.residual, ins, "output_tensor"));
    out.push_back(given_or_new(t.stats_output, specs[1], t.residual, ins, "stats_output"));
    out.push_back(given_or_new(t.stats_scratch, specs[2], t.residual, ins, "stats_scratch"));
    if (attrs.collapse) {
        TT_FATAL(t.collapse_pre.has_value(), "mhc_post: collapse needs collapse_pre");
        const auto ins2 = {&t.input, &t.residual, &t.post, &t.comb, &t.weight, &*t.collapse_pre};
        out.push_back(given_or_new(t.hc_output, specs[3], t.residual, ins2, "hc_output"));
        out.push_back(given_or_new(t.y_output, specs[4], t.residual, ins2, "y_output"));
    } else {
        TT_FATAL(
            !t.hc_output.has_value() && !t.y_output.has_value(), "mhc_post: hc_output / y_output need collapse_pre");
    }
    return out;
}

ttsl::hash::hash_t MhcPostStatsDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (attrs.roots_beyond) {  // MP.2: the hash without it, then the flag (off: every hash as before)
        auto off = attrs;
        off.roots_beyond = false;
        return tt::tt_metal::operation::hash_operation<MhcPostStatsDeviceOperation>(compute_program_hash(off, t), 5u);
    }
    if (attrs.tail_v2) {  // MP.2: the hash without it, then the flag (off: every hash as before)
        auto off = attrs;
        off.tail_v2 = false;
        return tt::tt_metal::operation::hash_operation<MhcPostStatsDeviceOperation>(compute_program_hash(off, t), 4u);
    }
    if (attrs.feed_beyond) {  // PM.1: the hash without it, then the flag (off: every hash as before)
        auto off = attrs;
        off.feed_beyond = false;
        return tt::tt_metal::operation::hash_operation<MhcPostStatsDeviceOperation>(compute_program_hash(off, t), 3u);
    }
    if (attrs.v2) {  // PB.8: the hash without it, then the flag (off: every hash as before)
        auto off = attrs;
        off.v2 = false;
        return tt::tt_metal::operation::hash_operation<MhcPostStatsDeviceOperation>(compute_program_hash(off, t), 2u);
    }
    if (attrs.fast) {  // P.83: the hash without it, then the flag (off: every hash as before)
        auto off = attrs;
        off.fast = false;
        return tt::tt_metal::operation::hash_operation<MhcPostStatsDeviceOperation>(compute_program_hash(off, t), true);
    }
    if (attrs.feed) {  // P.36: the hash without the feed, then the feed's spec, links, axis and the mesh shape (the
                       // semaphore addresses are runtime args)
        auto off = attrs;
        off.feed = false;
        const auto& ms = t.input.device()->shape();
        std::vector<uint32_t> mesh_dims;
        for (size_t i = 0; i < ms.dims(); ++i) {
            mesh_dims.push_back(ms[i]);
        }
        return tt::tt_metal::operation::hash_operation<MhcPostStatsDeviceOperation>(
            compute_program_hash(off, t), t.feed_output->tensor_spec(), attrs.feed_links, attrs.feed_axis, mesh_dims);
    }
    if (attrs.norm) {  // P.35: the hash without the norm, then the weight's spec (the scalars are runtime args)
        auto off = attrs;
        off.norm = false;
        return tt::tt_metal::operation::hash_operation<MhcPostStatsDeviceOperation>(
            compute_program_hash(off, t), true, true, t.norm_weight->tensor_spec());
    }
    if (attrs.collapse) {  // P.34: the off hash, then collapse_pre's spec (the scalars are runtime args); off: below
        auto off = attrs;
        off.collapse = false;
        return tt::tt_metal::operation::hash_operation<MhcPostStatsDeviceOperation>(
            compute_program_hash(off, t), true, t.collapse_pre->tensor_spec());
    }
    if (attrs.max_grid.has_value()) {  // FIX.15: the hash below, then the grid; the off hashes are unchanged
        auto off = attrs;
        off.max_grid.reset();
        return tt::tt_metal::operation::hash_operation<MhcPostStatsDeviceOperation>(
            compute_program_hash(off, t), attrs.max_grid->x, attrs.max_grid->y);
    }
    const auto& cc = attrs.compute_config;
    if (attrs.post_col != 0 || attrs.comb_col != 0) {  // P.19: column offsets, a separate program; off: below
        return tt::tt_metal::operation::hash_operation<MhcPostStatsDeviceOperation>(
            static_cast<uint32_t>(cc.math_fidelity),
            cc.fp32_dest_acc_en,
            cc.math_approx_mode,
            attrs.comb_transposed,
            t.input.tensor_spec(),
            t.residual.tensor_spec(),
            t.post.tensor_spec(),
            t.comb.tensor_spec(),
            t.weight.tensor_spec(),
            attrs.post_col,
            attrs.comb_col);
    }
    return tt::tt_metal::operation::hash_operation<MhcPostStatsDeviceOperation>(
        static_cast<uint32_t>(cc.math_fidelity),
        cc.fp32_dest_acc_en,
        cc.math_approx_mode,
        attrs.comb_transposed,
        t.input.tensor_spec(),
        t.residual.tensor_spec(),
        t.post.tensor_spec(),
        t.comb.tensor_spec(),
        t.weight.tensor_spec());
}

}  // namespace ttnn::operations::bringup::ds41::mhc_post_ttnn

namespace ttnn::prim::bringup::ds41 {

std::vector<ttnn::Tensor> mhc_post_stats(
    const ttnn::Tensor& input,
    const ttnn::Tensor& residual,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb,
    const ttnn::Tensor& weight,
    const tt::tt_metal::ComputeConfigDescriptor& compute_config,
    bool comb_transposed,
    uint32_t post_col,
    uint32_t comb_col,
    const std::optional<ttnn::Tensor>& output_tensor,
    const std::optional<ttnn::Tensor>& stats_output,
    const std::optional<ttnn::Tensor>& stats_scratch,
    std::optional<tt::tt_metal::CoreCoord> max_grid,
    const std::optional<ttnn::operations::bringup::ds41::mhc_post_ttnn::MhcPostCollapseArgs>& collapse) {
    using OperationType = ttnn::operations::bringup::ds41::mhc_post_ttnn::MhcPostStatsDeviceOperation;
    auto attrs = OperationType::operation_attributes_t{
        .compute_config = compute_config,
        .comb_transposed = comb_transposed,
        .post_col = post_col,
        .comb_col = comb_col,
        .max_grid = max_grid};
    auto args = OperationType::tensor_args_t{
        .input = input,
        .residual = residual,
        .post = post,
        .comb = comb,
        .weight = weight,
        .output = output_tensor,
        .stats_output = stats_output,
        .stats_scratch = stats_scratch};
    if (collapse.has_value()) {  // P.34
        attrs.collapse = true;
        attrs.hc_scale = collapse->scale;
        attrs.hc_base = collapse->base;
        attrs.hc_inv_nc = collapse->inv_nc;
        attrs.hc_norm_eps = collapse->norm_eps;
        attrs.hc_eps = collapse->hc_eps;
        attrs.hc_sinkhorn_iters = collapse->sinkhorn_iters;
        args.collapse_pre = collapse->collapse_pre;
        args.hc_output = collapse->hc_output;
        args.y_output = collapse->y_output;
        attrs.fast = collapse->fast;                                                     // P.83
        attrs.v2 = collapse->v2;                                                         // PB.8
        attrs.feed_beyond = collapse->feed_beyond && collapse->feed_output.has_value();  // PM.1
        attrs.tail_v2 = collapse->tail_v2;                                               // MP.2
        attrs.roots_beyond = collapse->tail_v2 && collapse->roots_beyond;
        if (collapse->norm_weight.has_value()) {                                         // P.35
            attrs.norm = true;
            attrs.rms_inv_w = 1.0 / static_cast<double>(input.logical_shape()[-1]);
            attrs.rms_eps = collapse->rms_eps;
            args.norm_weight = collapse->norm_weight;
        }
        if (collapse->feed_output.has_value()) {  // P.36
            TT_FATAL(collapse->feed_semaphores.size() == 2, "mhc_post: feed_semaphores must be (ready, arrival)");
            attrs.feed = true;
            attrs.feed_axis = collapse->feed_axis;
            attrs.feed_links = collapse->feed_links;
            attrs.feed_sems = {collapse->feed_semaphores[0], collapse->feed_semaphores[1]};
            args.feed_output = collapse->feed_output;
        }
    }
    return ttnn::device_operation::launch<OperationType>(attrs, args);
}

}  // namespace ttnn::prim::bringup::ds41
