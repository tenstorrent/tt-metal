// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_spans.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_lanes.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_placement.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_program_factory.hpp"

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

namespace {

using tt::tt_metal::CoreCoord;

std::vector<CoreCoord> spans_core_list(const std::vector<std::pair<i64, i64>>& pairs) {
    std::vector<CoreCoord> cores;
    cores.reserve(pairs.size());
    for (const auto& [x, y] : pairs) {
        cores.emplace_back(static_cast<std::size_t>(x), static_cast<std::size_t>(y));
    }
    return cores;
}

// The plan's clusters: the cores of the output's shards, in shard order.
std::vector<CoreCoord> spans_cores(const Plan& plan) { return spans_core_list(plan.spans_cores); }

}  // namespace

tt::tt_metal::MemoryConfig spans_output_memory_config(const Plan& plan) {
    const tt::tt_metal::ShardSpec shard(
        cores_to_set(spans_cores(plan)),
        {static_cast<std::uint32_t>(plan.out_shard_rows()), static_cast<std::uint32_t>(plan.geo.n_t() * kTile)},
        tt::tt_metal::ShardOrientation::ROW_MAJOR);
    return tt::tt_metal::MemoryConfig{
        tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, tt::tt_metal::BufferType::L1, shard};
}

tt::tt_metal::TensorSpec spans_store_spec(const Plan& plan, const CoreCoord& grid, tt::tt_metal::DataType dtype) {
    // A shard of one tile's width and the store's tiles' height on every core of the grid.
    const std::uint32_t shard_rows = static_cast<std::uint32_t>(plan.spans_store_tiles() * kTile);
    const std::uint32_t cores = static_cast<std::uint32_t>(grid.x * grid.y);
    const tt::tt_metal::ShardSpec shard(
        tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange(CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1))),
        {shard_rows, static_cast<std::uint32_t>(kTile)},
        tt::tt_metal::ShardOrientation::ROW_MAJOR);
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({1, 1, shard_rows * cores, static_cast<std::uint32_t>(kTile)}),
        tt::tt_metal::TensorLayout(
            dtype,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            tt::tt_metal::MemoryConfig{
                tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, tt::tt_metal::BufferType::L1, shard}));
}

bool spans_bases_fit(const Plan& plan, std::uint64_t input_address, std::uint64_t store_address) {
    if (plan.spans_staged) {
        return true;  // every position counts from the store's room: no base lies below its buffer
    }
    const Geometry& geo = plan.geo;
    const i64 under_bytes = plan.spans_under_sticks() * geo.stick_bytes();
    const i64 reach_bytes = (geo.in_shard_rows + (plan.spans_head + kSpansSeamRows) * geo.w) * geo.stick_bytes();
    return input_address >= static_cast<std::uint64_t>(under_bytes) &&
           store_address >= static_cast<std::uint64_t>(reach_bytes);
}

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen

namespace ttnn::prim {

namespace {

namespace cg = ttnn::operations::experimental::quasar::conv2d_codegen;
using cg::i64;
using conv2d_codegen_kernel_args::bind_named_tensors;
using conv2d_codegen_kernel_args::launch_tensor_args;
using conv2d_codegen_kernel_args::set_named_args;
using conv2d_codegen_kernel_args::u32_arg;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::KernelSpec;
using tt::tt_metal::KernelSpecName;
using tt::tt_metal::ProgramRunArgs;
using tt::tt_metal::ProgramSpec;
using tt::tt_metal::TensorParamName;

constexpr const char* kSpansKernelDir = "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/";
constexpr const char* kSpansFeed = "feed";
constexpr const char* kSpansCompute = "compute";

// Every launch of a SpansPlan program has a nonce of its own: the words its kernels write into the stores carry it,
// so what an earlier launch left there is not taken for this one's.
std::uint32_t spans_next_nonce() {
    static std::atomic<std::uint32_t> calls{0};
    return ++calls;
}

// The route launches a SpansPlan only with tensors that lie far enough up in L1 for the descriptors' bases.
void spans_check_bases(const cg::Plan& plan, const Conv2dCodegenInputs& inputs) {
    TT_FATAL(
        cg::spans_bases_fit(plan, inputs.input.mesh_buffer().address(), inputs.store->mesh_buffer().address()),
        "SPANS: the input at {} or the store at {} lies too low in L1 for the descriptors' bases",
        inputs.input.mesh_buffer().address(),
        inputs.store->mesh_buffer().address());
}

}  // namespace

ttnn::device_operation::ProgramArtifacts Conv2dCodegenSpansProgramFactory::create_program_artifacts(
    const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output) {
    const cg::Plan& plan = params.plan;
    const cg::Geometry& geo = plan.geo;
    const auto& input = inputs.input;
    const auto& weight = inputs.weight;
    TT_FATAL(plan.kind == cg::PlanKind::Spans, "conv2d codegen: the SPANS program takes a SpansPlan");
    TT_FATAL(inputs.bias.has_value() && geo.has_bias, "SPANS: the call has a bias");
    TT_FATAL(inputs.store.has_value(), "SPANS: the route allocates the plan's store");
    TT_FATAL(!params.fp32_dest_acc_en, "SPANS: a 16-bit accumulator");
    // The prepared weight: its first rows are the window's dense K tiles (the padded taps of TAPS with spans may
    // follow them), a page a tile.
    TT_FATAL(
        static_cast<i64>(weight.padded_shape()[2]) >= geo.k_t() * cg::kTile &&
            static_cast<i64>(weight.padded_shape()[3]) == geo.n_t() * cg::kTile,
        "SPANS: the prepared weight is {} x {}, the call's window {} x {}",
        weight.padded_shape()[2],
        weight.padded_shape()[3],
        geo.k_t() * cg::kTile,
        geo.n_t() * cg::kTile);
    cg::lanes_check_bank_runs(weight, "weight", geo.tile_bytes);
    auto* device = input.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    TT_FATAL(
        static_cast<i64>(device->num_dram_channels()) == geo.n_t(),
        "SPANS: the device has {} DRAM banks, a channel tile a bank is {}",
        device->num_dram_channels(),
        geo.n_t());

    // The shards: the output's on the plan's cores, in their order, and the input's on the cores the plan knows them
    // on (in place: the same cores); the store on every core.
    const std::vector<CoreCoord> cores = cg::spans_core_list(plan.spans_cores);
    const std::vector<CoreCoord> input_cores = cg::spans_core_list(geo.in_shard_cores);
    TT_FATAL(plan.spans_staged || cores == input_cores, "SPANS: in place, the output's shards lie on the input's");
    for (const auto& [tensor, where] :
         {std::pair{&input, &input_cores}, std::pair{static_cast<const Tensor*>(&output), &cores}}) {
        const auto& memory = tensor->memory_config();
        TT_FATAL(
            memory.buffer_type() == tt::tt_metal::BufferType::L1 &&
                memory.memory_layout() == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED &&
                memory.shard_spec().has_value(),
            "SPANS: the input and the output are height-sharded in L1");
        const auto& shard = *memory.shard_spec();
        TT_FATAL(
            tt::tt_metal::corerange_to_cores(
                shard.grid, std::nullopt, shard.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR) == *where,
            "SPANS: a tensor's shards are not on the plan's cores");
    }
    TT_FATAL(
        input.layout() == tt::tt_metal::Layout::ROW_MAJOR &&
            static_cast<i64>(input.memory_config().shard_spec()->shape[0]) == geo.in_shard_rows &&
            static_cast<i64>(input.mesh_buffer().aligned_page_size()) == geo.stick_bytes(),
        "SPANS: the input is row-major in shards of {} sticks of {} B, back to back",
        geo.in_shard_rows,
        geo.stick_bytes());
    TT_FATAL(
        output.layout() == tt::tt_metal::Layout::TILE &&
            static_cast<i64>(output.memory_config().shard_spec()->shape[0]) == plan.out_shard_rows(),
        "SPANS: the output's shards are {} rows, the plan's {}",
        output.memory_config().shard_spec()->shape[0],
        plan.out_shard_rows());
    TT_FATAL(
        inputs.store->tensor_spec() == cg::spans_store_spec(plan, grid, input.dtype()),
        "SPANS: the store is not the plan's");
    const i64 tile_bytes =
        static_cast<i64>(tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(input.dtype())));
    TT_FATAL(tile_bytes == geo.tile_bytes, "SPANS: a tile of {} B, the plan's {} B", tile_bytes, geo.tile_bytes);
    spans_check_bases(plan, inputs);

    tt::tt_metal::Group<tt::tt_metal::TensorParameter> tensor_parameters;
    tensor_parameters.push_back({.unique_id = TensorParamName{"input"}, .spec = input.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"weight"}, .spec = weight.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"bias"}, .spec = inputs.bias->tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"output"}, .spec = output.tensor_spec()});
    tensor_parameters.push_back({.unique_id = TensorParamName{"store"}, .spec = inputs.store->tensor_spec()});

    // What both kernels know of the store (conv2d_spans.hpp).
    const std::vector<std::pair<std::string, i64>> store_ct = {
        {"k_tiles", geo.k_t()},
        {"n_tiles", geo.n_t()},
        {"tile_bytes", tile_bytes},
        {"payload_tiles", plan.spans_payload_tiles()},
        {"in_w", geo.w},
        {"head_rows", plan.spans_head},
        {"under_sticks", plan.spans_under_sticks()},
        {"staged", plan.spans_staged ? 1 : 0}};

    // The engines.
    KernelSpec compute{
        .unique_id = KernelSpecName{kSpansCompute},
        .source = std::string(kSpansKernelDir) + "conv2d_spans_compute.cpp",
        .num_threads = u32_arg(cg::kCompute),
    };
    compute.hw_config = tt::tt_metal::ComputeHardwareConfig{
        .fpu_math_fidelity = params.math_fidelity,
        .sfpu_precision_mode =
            params.math_approx_mode ? tt::tt_metal::Precision::Approximate : tt::tt_metal::Precision::Precise,
        .enable_32_bit_dest = false,
        .double_buffer_dest = true,
    };
    bind_named_tensors(compute, {"input", "output", "store"});
    set_named_args(compute.compile_time_args, store_ct);
    set_named_args(
        compute.compile_time_args,
        {{"kernel_h", geo.kh},
         {"kernel_w", geo.kw},
         {"out_h", geo.h_out},
         {"out_w", geo.w_out},
         {"neo_rows", plan.spans_neo_rows()},
         {"activation", static_cast<i64>(params.activation)}});
    compute.runtime_arg_schema.runtime_arg_names = {
        "rows", "first_x", "first_col", "first_row", "local_first", "local_last"};
    compute.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    // A core's hart: its seam rows, and on the injector the weights.
    KernelSpec feed{
        .unique_id = KernelSpecName{kSpansFeed},
        .source = std::string(kSpansKernelDir) + "conv2d_spans_feed.cpp",
        .num_threads = 1,
    };
    feed.hw_config = ttnn::create_reader_datamovement_config();
    bind_named_tensors(feed, {"input", "weight", "bias", "store"});
    set_named_args(feed.compile_time_args, store_ct);
    set_named_args(feed.compile_time_args, {{"max_pieces", cg::kSpansSeamPieces}});
    feed.runtime_arg_schema.runtime_arg_names = {"inject", "rect", "pieces"};
    for (i64 i = 0; i < cg::kSpansSeamPieces; ++i) {
        feed.runtime_arg_schema.runtime_arg_names.push_back("piece" + std::to_string(i));
        feed.runtime_arg_schema.runtime_arg_names.push_back("place" + std::to_string(i));
    }
    feed.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    // The injector: the core from which the farthest corner of the cores' bounding box is nearest (its packets
    // follow each other the sooner), the first such in shard order.
    std::size_t x0 = cores.front().x, x1 = x0, y0 = cores.front().y, y1 = y0;
    for (const auto& core : cores) {
        x0 = std::min(x0, core.x);
        x1 = std::max(x1, core.x);
        y0 = std::min(y0, core.y);
        y1 = std::max(y1, core.y);
    }
    CoreCoord injector = cores.front();
    std::size_t reach = std::numeric_limits<std::size_t>::max();
    for (const auto& core : cores) {
        const std::size_t far = std::max(core.x - x0, x1 - core.x) + std::max(core.y - y0, y1 - core.y);
        if (far < reach) {
            injector = core;
            reach = far;
        }
    }
    // The rectangle of the weights' multicast, in NoC coordinates, and its destinations without the injector. Every
    // core of the grid has the store, so a core of the box that computes nothing takes the packets too.
    const CoreCoord a = device->worker_core_from_logical_core(CoreCoord(x0, y0));
    const CoreCoord b = device->worker_core_from_logical_core(CoreCoord(x1, y1));
    const i64 dests = static_cast<i64>((x1 - x0 + 1) * (y1 - y0 + 1)) - 1;
    const i64 sx = std::min(a.x, b.x), sy = std::min(a.y, b.y), ex = std::max(a.x, b.x), ey = std::max(a.y, b.y);
    TT_FATAL(
        ex < 64 && ey < 64 && dests < 64,
        "SPANS: a rectangle to NoC ({}, {}) of {} destinations does not fit its argument",
        ex,
        ey,
        dests);
    const std::uint32_t rect = u32_arg(sx | (sy << 6) | (ex << 12) | (ey << 18) | (dests << 24));

    using KernelRunArgs = ProgramRunArgs::KernelRunArgs;
    const std::uint32_t nonce = spans_next_nonce();
    KernelRunArgs compute_run{.kernel = KernelSpecName{kSpansCompute}};
    KernelRunArgs feed_run{.kernel = KernelSpecName{kSpansFeed}};
    compute_run.common_runtime_arg_values["nonce"] = nonce;
    feed_run.common_runtime_arg_values["nonce"] = nonce;
    const i64 image = geo.h_out * geo.w_out;
    for (std::size_t m = 0; m < cores.size(); ++m) {
        const CoreCoord& core = cores[m];
        const cg::SpansCluster cluster = plan.spans_cluster(static_cast<i64>(m));
        // A stick's position for the core: its index in the core's shard plus the sticks the descriptor lies below
        // it; staged, its place in the store's room, where the core's rows lie from its first on (conv2d_spans.hpp).
        const auto position = [&](i64 input_row) {
            return plan.spans_staged
                       ? (input_row - cluster.in_first) * geo.w
                       : input_row * geo.w - static_cast<i64>(m) * geo.in_shard_rows + plan.spans_under_sticks();
        };
        const i64 first = cluster.first_row * cg::kTile % image;  // the core's first position in its image
        compute_run.runtime_arg_values["rows"][core] = u32_arg(cluster.rows);
        compute_run.runtime_arg_values["first_x"][core] = u32_arg(cluster.rows ? position(cluster.in_first) : 0);
        compute_run.runtime_arg_values["first_col"][core] = u32_arg(first % geo.w_out);
        compute_run.runtime_arg_values["first_row"][core] = u32_arg(first / geo.w_out);
        // The core's own rows, by the positions of their first sticks; staged, none: no position is that high.
        const std::uint32_t none = std::numeric_limits<std::uint32_t>::max();
        const bool own = cluster.rows != 0 && !plan.spans_staged;
        compute_run.runtime_arg_values["local_first"][core] = own ? u32_arg(position(cluster.local_first)) : none;
        compute_run.runtime_arg_values["local_last"][core] =
            own ? u32_arg(position(cluster.local_first + cluster.local_count - 1)) : none;

        const std::vector<cg::SpansPiece> pieces = plan.spans_pieces(static_cast<i64>(m));
        TT_FATAL(
            static_cast<i64>(pieces.size()) <= cg::kSpansSeamPieces,
            "SPANS: the core ({}, {}) stages its seam rows in {} reads, the kernel has {}",
            core.x,
            core.y,
            pieces.size(),
            cg::kSpansSeamPieces);
        feed_run.runtime_arg_values["inject"][core] = core == injector ? 1 : 0;
        feed_run.runtime_arg_values["rect"][core] = rect;
        feed_run.runtime_arg_values["pieces"][core] = u32_arg(static_cast<i64>(pieces.size()));
        for (i64 i = 0; i < cg::kSpansSeamPieces; ++i) {
            const cg::SpansPiece piece =
                i < static_cast<i64>(pieces.size()) ? pieces[static_cast<std::size_t>(i)] : cg::SpansPiece{};
            TT_FATAL(
                piece.sticks < (1 << 16) && piece.to < (1 << 16), "SPANS: a piece of {} sticks at {}", piece.sticks, piece.to);
            feed_run.runtime_arg_values["piece" + std::to_string(i)][core] = u32_arg(piece.first);
            feed_run.runtime_arg_values["place" + std::to_string(i)][core] = u32_arg((piece.sticks << 16) | piece.to);
        }
    }

    // One work unit: every core runs both kernels.
    tt::tt_metal::Group<tt::tt_metal::WorkUnitSpec> work_units;
    work_units.push_back(tt::tt_metal::WorkUnitSpec{
        .name = "spans",
        .kernels = {KernelSpecName{kSpansFeed}, KernelSpecName{kSpansCompute}},
        .target_nodes = cg::cores_to_set(cores)});
    ProgramSpec spec{
        .name = "conv2d_spans",
        .kernels = {feed, compute},
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = std::move(work_units),
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(feed_run));
    run_args.kernel_run_args.push_back(std::move(compute_run));
    launch_tensor_args(run_args, inputs, output);
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs Conv2dCodegenSpansProgramFactory::override_runtime_arguments(
    const Conv2dCodegenParams& params,
    const Conv2dCodegenInputs& inputs,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // A cache hit: the tensors of this call, and its own nonce for both kernels.
    spans_check_bases(params.plan, inputs);
    return conv2d_codegen_kernel_args::cache_hit_run_args(
        {kSpansFeed, kSpansCompute}, spans_next_nonce(), inputs, output);
}

}  // namespace ttnn::prim
