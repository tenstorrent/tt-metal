// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "rms_allgather_program_factory.hpp"

#include <algorithm>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include "ttnn/operations/ccl/ccl_common.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/math.hpp>
#include <string>
#include <ranges>
#include <optional>
#include <vector>
#include <bit>

using uint32_t = std::uint32_t;
using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

namespace m2 = tt::tt_metal;

const m2::KernelSpecName READER_SENDER{"reader_sender"};
const m2::KernelSpecName READER_RECEIVER_ALL_TO_ALL{"reader_receiver_all_to_all"};
const m2::KernelSpecName READER_RECEIVER{"reader_receiver"};
const m2::KernelSpecName WRITER_SENDER{"writer_sender"};
const m2::KernelSpecName WRITER_ALL_TO_ALL{"writer_all_to_all"};
const m2::KernelSpecName WRITER_NOT_ALL_TO_ALL{"writer_not_all_to_all"};
const m2::KernelSpecName COMPUTE_SENDER{"compute_sender"};
const m2::KernelSpecName COMPUTE_ALL_TO_ALL{"compute_all_to_all"};
const m2::KernelSpecName COMPUTE_NOT_ALL_TO_ALL{"compute_not_all_to_all"};

const m2::DFBSpecName SCALER{"scaler"};
const m2::DFBSpecName SCALER_GLOBAL{"scaler_global"};
const m2::DFBSpecName EX_PARTIAL2{"ex_partial2"};
const m2::DFBSpecName EX2{"ex2"};
const m2::DFBSpecName EX_EXTERNAL2{"ex_external2"};
const m2::DFBSpecName PRE_IN0{"pre_in0"};
const m2::DFBSpecName X2{"x2"};
const m2::DFBSpecName TO_ALLGATHER{"to_allgather"};
const m2::DFBSpecName ORIGINAL_INPUT{"original_input"};
const m2::DFBSpecName UPDATED_RESIDUAL{"updated_residual"};
const m2::DFBSpecName IN0{"in0"};
const m2::DFBSpecName EX_GLOBAL{"ex_global"};
const m2::DFBSpecName OUT{"out"};
const m2::DFBSpecName GAMMA{"gamma"};
const m2::DFBSpecName EPS{"eps"};
const m2::DFBSpecName POST_SCALER_GLOBAL{"post_scaler_global"};
const m2::DFBSpecName IM{"im"};
const m2::DFBSpecName VAR{"var"};
const m2::DFBSpecName STATS_REDUCED{"stats_reduced"};
const m2::DFBSpecName STATS{"stats"};
const m2::DFBSpecName SIGNALING{"signaling"};

const m2::TensorParamName INPUT{"input"};
const m2::TensorParamName RESIDUAL{"residual"};
const m2::TensorParamName GAMMA_T{"gamma"};
const m2::TensorParamName STATS_T{"stats"};
const m2::TensorParamName OUTPUT{"output"};

const m2::SemaphoreSpecName REDUCE_SENDER{"reduce_sender"};
const m2::SemaphoreSpecName REDUCE_RECEIVER{"reduce_receiver"};
const m2::SemaphoreSpecName REDUCE_SECOND_STAGE{"reduce_second_stage"};
const m2::SemaphoreSpecName POST_REDUCE_SENDER{"post_reduce_sender"};
const m2::SemaphoreSpecName STATS_FILLED{"stats_filled"};
const m2::GlobalSemaphoreParamName OUT_READY{"out_ready"};
const m2::experimental::FabricConnectionsSpecName FORWARD{"forward"};
const m2::experimental::FabricConnectionsSpecName BACKWARD{"backward"};

// The fabric target of the route to `peer` on a 1D fabric, resolved like legacy append_fabric_connection_rt_args
// (tt_metal/fabric/fabric.cpp): the first direction, in the order N, S, E, W, Z, in which the peer is an immediate
// neighbour.
m2::experimental::FabricTargets fabric_target(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_fabric::FabricNodeId self,
    tt::tt_fabric::FabricNodeId peer) {
    using tt::tt_fabric::RoutingDirection;
    for (const auto direction :
         {RoutingDirection::N, RoutingDirection::S, RoutingDirection::E, RoutingDirection::W, RoutingDirection::Z}) {
        const auto neighbours = tt::tt_fabric::pipeline_get_chip_neighbors(mesh_device, self, direction);
        const auto it = neighbours.find(*peer.mesh_id);
        if (it != neighbours.end() && std::ranges::find(it->second, peer.chip_id) != it->second.end()) {
            return m2::experimental::Fabric1DTargets{direction};
        }
    }
    TT_THROW("Could not find any forwarding direction from {} to {}", self, peer);
}

// Every tensor by role and the caller's GlobalSemaphore (excluded from the program hash). Cache hits rebind these
// too: tensor arguments may share a buffer (a residual aliasing the input), so identity-resolved bindings can be stale.
m2::ProgramRunArgs rebind_run_args(
    const RMSAllGatherParams& operation_attributes, const RMSAllGatherInputs& tensor_args, const Tensor& output) {
    m2::ProgramRunArgs run_args;
    run_args.tensor_args.emplace(INPUT, tensor_args.input.mesh_tensor());
    if (tensor_args.residual_input_tensor.has_value()) {
        run_args.tensor_args.emplace(RESIDUAL, tensor_args.residual_input_tensor->mesh_tensor());
    }
    run_args.tensor_args.emplace(GAMMA_T, tensor_args.weight->mesh_tensor());
    run_args.tensor_args.emplace(STATS_T, tensor_args.stats->mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());
    run_args.global_semaphore_args.emplace(OUT_READY, std::cref(operation_attributes.semaphore));
    return run_args;
}

// Core split derived from the input shard spec.
struct RMSAllGatherCoreLayout {
    CoreRange bbox;
    CoreCoord grid_size;
    std::optional<CoreCoord> grid_offset;
    uint32_t num_blocks = 0;
    bool use_two_stage_reduce = false;
    uint32_t num_cores_all_to_all = 1;
    uint32_t num_none_all_to_all_workers = 0;
};

RMSAllGatherCoreLayout compute_core_layout(const ShardSpec& shard_spec, const CoreCoord& compute_with_storage_grid) {
    RMSAllGatherCoreLayout layout{.bbox = shard_spec.grid.bounding_box()};
    const auto& bbox = layout.bbox;
    layout.grid_size = {bbox.end_coord.x - bbox.start_coord.x + 1, bbox.end_coord.y - bbox.start_coord.y + 1};
    if (bbox.start_coord.x != 0 || bbox.start_coord.y != 0) {
        layout.grid_offset = bbox.start_coord;
    }
    layout.num_blocks = shard_spec.num_cores();

    // two-stage reduce
    // only do this for row/col dim are full length
    if (layout.grid_size.x > 1 && layout.grid_size.x <= compute_with_storage_grid.x &&
        layout.grid_size.y > 1) {  // row major and multiple rows
        layout.use_two_stage_reduce = true;
    }
    if (layout.use_two_stage_reduce) {
        layout.num_cores_all_to_all = layout.grid_size.y;
    }
    layout.num_none_all_to_all_workers = layout.num_blocks - layout.num_cores_all_to_all;
    return layout;
}

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_rms_allgather_program_at(
    const RMSAllGatherParams& operation_attributes,
    const ttnn::MeshCoordinate& mesh_coord,
    const RMSAllGatherInputs& tensor_args,
    Tensor& tensor_return_value) {
    // Setup device information
    ttnn::MeshDevice* mesh_device = tensor_args.input.device();
    const auto mesh_view = mesh_device->get_view();
    TT_FATAL(
        mesh_view.is_mesh_2d(), "all-gather invoked with cluster_axis API on >2D mesh, which is currently unsupported");
    // The writer multicasts the stats with 1D (linear) fabric routes.
    TT_FATAL(
        !tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(*mesh_device)),
        "rms_allgather needs a 1D fabric");
    const uint32_t coord_index = mesh_coord[operation_attributes.cluster_axis];
    const auto fabric_node_ids = (operation_attributes.cluster_axis == 0)
                                     ? mesh_view.get_fabric_node_ids_on_column(mesh_coord[1])
                                     : mesh_view.get_fabric_node_ids_on_row(mesh_coord[0]);

    std::optional<tt::tt_fabric::FabricNodeId> forward_fabric_node_id = std::nullopt;
    std::optional<tt::tt_fabric::FabricNodeId> backward_fabric_node_id = std::nullopt;
    uint32_t device_index = 0;
    for (uint32_t i = 0; i < operation_attributes.ring_size; ++i) {
        if (i == coord_index) {
            device_index = i;
            if (i != 0) {
                backward_fabric_node_id = fabric_node_ids.at(i - 1);
            } else if (operation_attributes.topology == ttnn::ccl::Topology::Ring) {
                backward_fabric_node_id = fabric_node_ids.at(operation_attributes.ring_size - 1);
            }
            if (i != operation_attributes.ring_size - 1) {
                forward_fabric_node_id = fabric_node_ids.at(i + 1);
            } else if (operation_attributes.topology == ttnn::ccl::Topology::Ring) {
                forward_fabric_node_id = fabric_node_ids.at(0);
            }
        }
    }

    const auto& a = tensor_args.input;
    const auto& b = tensor_args.residual_input_tensor;
    const auto& gamma = tensor_args.weight;
    const auto& stats = tensor_args.stats;
    auto& output = tensor_return_value;

    TT_FATAL(a.is_allocated(), "rms_allgather input tensor buffer is null");
    TT_FATAL(output.is_allocated(), "rms_allgather output tensor buffer is null");
    TT_FATAL(stats.has_value() && stats->is_allocated(), "rms_allgather requires an allocated stats tensor");
    TT_FATAL(!b.has_value() || b->is_allocated(), "rms_allgather residual_input_tensor buffer is null");
    TT_FATAL(gamma.has_value() && gamma->is_allocated(), "rms_allgather requires an allocated weight (gamma) tensor");

    // Program creation logic (previously in frmsnorm_multi_core_sharded)
    float eps = operation_attributes.eps;
    uint32_t subblock_wt = operation_attributes.subblock_wt;
    uint32_t block_wt = operation_attributes.block_wt;
    DeviceComputeKernelConfig compute_kernel_config = operation_attributes.compute_kernel_config;
    uint32_t num_links = operation_attributes.num_links;
    uint32_t ring_size = operation_attributes.ring_size;
    ::ttnn::ccl::Topology topology = operation_attributes.topology;
    bool use_noc1_only = operation_attributes.use_noc1_only;
    uint32_t block_wt_resharded = output.shard_spec().value().shape[1] / TILE_WIDTH;
    bool skip_write_back = output.shard_spec().value() == a.shard_spec().value();

    ////////////////////////////////////////////////////////////////////////////
    //                            Device Setup
    ////////////////////////////////////////////////////////////////////////////
    uint32_t stats_page_size;
    tt::DataFormat in_data_format = tt::tt_metal::datatype_to_dataformat_converter(a.dtype());
    tt::DataFormat out_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    tt::DataFormat stats_data_format = tt::tt_metal::datatype_to_dataformat_converter(stats.value().dtype());
    tt::DataFormat residual_data_format = in_data_format;
    if (b) {
        residual_data_format = tt::tt_metal::datatype_to_dataformat_converter(b.value().dtype());
    }
    if (stats.value().layout() == Layout::TILE) {
        stats_page_size = stats.value().tensor_spec().tile().get_tile_size(stats_data_format);
    } else {
        stats_page_size = stats.value().buffer()->page_size();
    }

    size_t num_targets_forward = 0;
    size_t num_targets_backward = 0;
    if (topology == ccl::Topology::Linear) {
        ccl::LineTopology line_topology(ring_size, device_index);
        num_targets_forward = line_topology.get_distance_to_end_of_line(ttnn::ccl::LineDirection::FORWARD);
        num_targets_backward = line_topology.get_distance_to_end_of_line(ttnn::ccl::LineDirection::BACKWARD);
    } else if (topology == ccl::Topology::Ring) {
        num_targets_forward = tt::div_up(ring_size - 1, 2);
        num_targets_backward = ring_size - 1 - num_targets_forward;
        if (device_index % 2 == 0) {
            std::swap(num_targets_forward, num_targets_backward);
        }
    }

    // Get worker cores, assuming 1 worker per link
    ShardSpec shard_spec = a.shard_spec().value();
    CoreRangeSet all_cores = shard_spec.grid;
    const auto& cores = corerange_to_cores(all_cores, all_cores.num_cores(), true);

    // Tensor Info
    const auto stats_tensor_cores = stats.value().memory_config().shard_spec()->grid;
    const auto stats_tensor_shard_shape = stats.value().memory_config().shard_spec()->shape;
    const auto stats_tensor_shard_num_pages = stats_tensor_shard_shape[0] * stats_tensor_shard_shape[1] / TILE_HW;

    // packer_l1_acc is not consumed: this op's kernels ignore it.
    [[maybe_unused]] auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(mesh_device->arch(), compute_kernel_config);

    if (!dst_full_sync_en) {
        if (fp32_dest_acc_en) {
            TT_FATAL(
                subblock_wt <= 4,
                "subblock_wt={}, but subblock width must be at most 4 tiles in fp32 mode when dst_full_sync_en is "
                "false",
                subblock_wt);
        } else {
            TT_FATAL(
                subblock_wt <= 8,
                "subblock_wt={}, but subblock width must be at most 8 tiles when dst_full_sync_en is false",
                subblock_wt);
        }
    } else {
        if (fp32_dest_acc_en) {
            TT_FATAL(
                subblock_wt <= 8,
                "subblock_wt={}, but subblock width must be at most 8 tiles in fp32 mode when dst_full_sync_en is true",
                subblock_wt);
        } else {
            TT_FATAL(
                subblock_wt <= 16,
                "subblock_wt={}, but subblock width must be at most 16 tiles when dst_full_sync_en is true",
                subblock_wt);
        }
    }
    tt::DataFormat cb_data_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    tt::DataFormat gamma_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(gamma.value().dtype());
    // tile sizes
    uint32_t in_single_tile_size = tt::tile_size(in_data_format);
    uint32_t residual_single_tile_size = tt::tile_size(residual_data_format);
    uint32_t single_tile_size = tt::tile_size(cb_data_format);
    uint32_t out_single_tile_size = tt::tile_size(out_data_format);
    uint32_t stats_single_tile_size = tt::tile_size(stats_data_format);
    uint32_t gamma_single_tile_size = tt::tile_size(gamma_cb_data_format);
    uint32_t bfloat16_tile_size = tt::tile_size(tt::DataFormat::Float16_b);

    log_debug(tt::LogOp, "in_data_format: {}", in_data_format);
    log_debug(tt::LogOp, "res_data_format: {}", residual_data_format);
    log_debug(tt::LogOp, "out_data_format: {}", out_data_format);
    log_debug(tt::LogOp, "cb_data_format: {}", cb_data_format);
    log_debug(tt::LogOp, "gamma_cb_data_format: {}", gamma_cb_data_format);
    log_debug(tt::LogOp, "math_fidelity: {}", math_fidelity);
    log_debug(tt::LogOp, "math_approx_mode: {}", math_approx_mode);
    log_debug(tt::LogOp, "fp32_dest_acc_en: {}", fp32_dest_acc_en);

    // tensor shape
    const auto& shape = a.padded_shape();
    uint32_t K = shape[-1];
    uint32_t Kt = K / TILE_WIDTH;

    const auto core_layout = compute_core_layout(shard_spec, mesh_device->compute_with_storage_grid_size());
    const auto& bbox = core_layout.bbox;
    const CoreCoord grid_size = core_layout.grid_size;
    const std::optional<CoreCoord> grid_offset = core_layout.grid_offset;
    // block
    const uint32_t num_blocks = core_layout.num_blocks;
    const bool use_two_stage_reduce = core_layout.use_two_stage_reduce;
    uint32_t num_subblocks_w = block_wt / subblock_wt;

    // Get all storage cores
    ShardSpec output_shard_spec = output.shard_spec().value();
    CoreRangeSet all_storage_cores = output_shard_spec.grid;
    if (!skip_write_back) {
        // The writer names each storage core by the output shard it holds (ShardView): storage core i, in row-major
        // order, must hold output shard i.
        const auto storage_core_coords = corerange_to_cores(all_storage_cores, all_storage_cores.num_cores(), true);
        const auto output_bds = output.tensor_spec().compute_buffer_sharding_args().buffer_distribution_spec();
        TT_FATAL(
            output_bds.has_value() && output_bds->num_shards() <= output_bds->cores().size() &&
                output_bds->num_shards() <= storage_core_coords.size() &&
                std::equal(
                    storage_core_coords.begin(),
                    storage_core_coords.begin() + output_bds->num_shards(),
                    output_bds->cores().begin()),
            "rms_allgather write-back needs output shard i on storage core i, at most one shard per core");
    }

    ////////////////////////////////////////////////////////////////////////////
    //                         Parameters Setup
    ////////////////////////////////////////////////////////////////////////////
    // block size for in0 (tensor a)
    uint32_t in0_block_tiles = block_wt;
    // post_all_gather_stats_block_tiles
    uint32_t post_all_gather_stats_block_tiles = stats.value().padded_shape()[-1] / TILE_WIDTH;
    uint32_t num_distributed_devices = post_all_gather_stats_block_tiles;

    uint32_t in0_CB_size = in0_block_tiles * in_single_tile_size;
    // block size for in1 (tensor b)
    uint32_t in1_CB_size = in0_block_tiles * residual_single_tile_size;
    // in2 - scaler
    uint32_t in2_CB_size = bfloat16_tile_size;
    // in3 - eps
    uint32_t in3_CB_size = bfloat16_tile_size;
    // gamma
    uint32_t in5_CB_size = in0_block_tiles * gamma_single_tile_size / 1;
    // itermediate buffers change later
    uint32_t x_CB_size = in0_block_tiles * single_tile_size;
    uint32_t ex_partial_CB_size = in0_block_tiles * single_tile_size / block_wt;
    uint32_t ex_CB_size = ex_partial_CB_size;
    uint32_t ex_global_CB_size = ex_partial_CB_size;
    uint32_t ex_external_CB_size = tt::div_up(Kt, block_wt) * single_tile_size;
    uint32_t stats_cb_size = post_all_gather_stats_block_tiles * single_tile_size;
    uint32_t stats_reduced_cb_size = single_tile_size;
    // output buffer size
    uint32_t out_CB_size = in0_block_tiles * out_single_tile_size;
    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////
    // define core ranges
    bool use_mcast = num_blocks > 1;

    uint32_t num_cores_x = grid_size.x;
    uint32_t num_cores_y = grid_size.y;
    // Number of cells in the multicast bounding box. The on-chip multicasts
    // below address the full `num_cores_x * num_cores_y` rectangle, which may
    // be larger than `num_blocks` (the shard worker count) when the shard
    // grid is non-rectangular. The NoC ack counter must be credited against
    // the rectangle size, not the worker count, otherwise the sender's
    // `noc_async_write_barrier()` waits for acks that never arrive.
    uint32_t num_mcast_dests = num_cores_x * num_cores_y;
    const uint32_t num_cores_all_to_all = core_layout.num_cores_all_to_all;
    uint32_t num_blocks_first_stage = num_blocks;
    uint32_t num_blocks_second_stage = 0;
    if (use_two_stage_reduce) {
        num_blocks_first_stage = num_cores_x;
        num_blocks_second_stage = num_cores_y;
    }
    // change tt::CBIndex external size
    if (use_two_stage_reduce) {
        ex_external_CB_size = (num_blocks_first_stage + num_blocks_second_stage - 1) * single_tile_size;
    }
    const uint32_t num_none_all_to_all_workers = core_layout.num_none_all_to_all_workers;

    CoreCoord start_core = {0, 0};

    CoreRange sender_cores(start_core, start_core);
    CoreRangeSet all_to_all_cores;
    CoreRangeSet all_to_all_workers_except_sender;
    CoreRangeSet not_all_to_all_workers;
    uint32_t num_cores_x_mcast, num_cores_y_mcast;
    sender_cores = {start_core, start_core};
    CoreCoord all_core_grid_size;
    CoreCoord none_core_grid_size;
    if (use_two_stage_reduce) {
        all_core_grid_size = {1, num_cores_y};
        none_core_grid_size = {num_cores_x - 1, num_cores_y};
    } else {
        all_core_grid_size = grid_size;
        none_core_grid_size = grid_size;
    }
    all_to_all_cores = num_cores_to_corerangeset(start_core, num_cores_all_to_all, all_core_grid_size, true);
    if (use_mcast) {
        CoreCoord all_start_core;
        CoreCoord end_core = sender_cores.end_coord;
        if (use_two_stage_reduce) {
            if (end_core.x == all_core_grid_size.x - 1) {
                all_start_core = {0, end_core.y + 1};
            } else {
                all_start_core = {end_core.x + 1, end_core.y};
            }
        } else {
            if (end_core.x == bbox.end_coord.x) {
                all_start_core = {0, end_core.y + 1};
            } else {
                all_start_core = {end_core.x + 1, end_core.y};
            }
        }
        all_to_all_workers_except_sender =
            num_cores_to_corerangeset(all_start_core, num_cores_all_to_all - 1, all_core_grid_size, true);
    }
    num_cores_x_mcast = num_cores_x;
    num_cores_y_mcast = num_cores_y;
    auto applyStartOffset = [](const CoreRangeSet& input_set, const CoreCoord& grid_offset) -> CoreRangeSet {
        if (input_set.empty()) {
            return input_set;
        }

        std::vector<CoreRange> new_ranges;
        new_ranges.reserve(input_set.size());

        for (const CoreRange& range : input_set.ranges()) {
            CoreCoord new_start = {range.start_coord.x + grid_offset.x, range.start_coord.y + grid_offset.y};
            CoreCoord new_end = {range.end_coord.x + grid_offset.x, range.end_coord.y + grid_offset.y};
            new_ranges.emplace_back(new_start, new_end);
        }

        return CoreRangeSet(std::move(new_ranges));
    };
    if (grid_offset.has_value()) {
        start_core = {start_core.x + grid_offset.value().x, start_core.y + grid_offset.value().y};
        sender_cores = {
            {sender_cores.start_coord.x + start_core.x, sender_cores.start_coord.y + start_core.y},
            {sender_cores.end_coord.x + start_core.x, sender_cores.end_coord.y + start_core.y}};
        all_to_all_cores = applyStartOffset(all_to_all_cores, grid_offset.value());
        all_to_all_workers_except_sender = applyStartOffset(all_to_all_workers_except_sender, grid_offset.value());
    }
    if (num_none_all_to_all_workers > 0) {
        // Workers that are not on the first all-to-all column. Computing this
        // as a bounding-box rectangle (the legacy path) silently includes
        // phantom cells when the shard grid is non-rectangular: the receiver
        // kernel then gets dispatched on cores that have no CBs allocated and
        // deadlocks in cb_reserve_back. Subtracting from the actual shard
        // grid is correct for both rectangular and non-rectangular layouts.
        // (Both operands are already in absolute coords here.)
        not_all_to_all_workers = all_cores.subtract(all_to_all_cores);
    }
    const bool has_all_to_all_receivers = use_mcast && !all_to_all_workers_except_sender.empty();
    const bool has_not_all_to_all_workers = num_none_all_to_all_workers > 0;

    ////////////////////////////////////////////////////////////////////////////
    //                      Dataflow buffers and tensors
    ////////////////////////////////////////////////////////////////////////////
    m2::ProgramSpec spec{.name = "rms_allgather"};
    const auto add_dfb = [&spec](
                             const m2::DFBSpecName& name,
                             uint32_t total_size,
                             uint32_t entry_size,
                             tt::DataFormat data_format,
                             std::optional<m2::TensorParamName> borrowed_from = std::nullopt) {
        spec.dataflow_buffers.push_back(m2::DataflowBufferSpec{
            .unique_id = name,
            .entry_size = entry_size,
            .num_entries = total_size / entry_size,
            .data_format_metadata = data_format,
            .borrowed_from = std::move(borrowed_from),
        });
    };
    add_dfb(SCALER, in2_CB_size, bfloat16_tile_size, tt::DataFormat::Float16_b);
    add_dfb(SCALER_GLOBAL, in2_CB_size, bfloat16_tile_size, tt::DataFormat::Float16_b);
    add_dfb(EX_PARTIAL2, ex_partial_CB_size, single_tile_size, cb_data_format);
    add_dfb(EX2, ex_CB_size, single_tile_size, cb_data_format);
    add_dfb(EX_EXTERNAL2, ex_external_CB_size, single_tile_size, cb_data_format);
    add_dfb(X2, x_CB_size, single_tile_size, cb_data_format);
    add_dfb(TO_ALLGATHER, stats_single_tile_size, stats_single_tile_size, stats_data_format);
    if (b) {
        // The pre-add reads the input and the residual, and overwrites the residual with their sum; the rest of the
        // op reads the sum.
        add_dfb(ORIGINAL_INPUT, in0_CB_size, in_single_tile_size, in_data_format, INPUT);
        add_dfb(UPDATED_RESIDUAL, in1_CB_size, residual_single_tile_size, residual_data_format, RESIDUAL);
        add_dfb(IN0, in1_CB_size, residual_single_tile_size, residual_data_format, RESIDUAL);
        add_dfb(PRE_IN0, in1_CB_size, residual_single_tile_size, residual_data_format, RESIDUAL);
    } else {
        add_dfb(IN0, in0_CB_size, in_single_tile_size, in_data_format, INPUT);
        add_dfb(PRE_IN0, in0_CB_size, in_single_tile_size, in_data_format, INPUT);
    }
    add_dfb(EX_GLOBAL, ex_global_CB_size, single_tile_size, cb_data_format);
    add_dfb(
        OUT,
        out_CB_size,
        out_single_tile_size,
        out_data_format,
        skip_write_back ? std::optional<m2::TensorParamName>(OUTPUT) : std::nullopt);
    add_dfb(GAMMA, in5_CB_size, gamma_single_tile_size, gamma_cb_data_format);
    add_dfb(EPS, in3_CB_size, bfloat16_tile_size, tt::DataFormat::Float16_b);
    add_dfb(POST_SCALER_GLOBAL, in2_CB_size, bfloat16_tile_size, tt::DataFormat::Float16_b);
    add_dfb(IM, x_CB_size, single_tile_size, cb_data_format);
    // The gathered statistics are reduced on the sender core alone, so these exist only there.
    add_dfb(VAR, ex_global_CB_size, single_tile_size, cb_data_format);
    add_dfb(STATS_REDUCED, stats_reduced_cb_size, single_tile_size, cb_data_format);
    add_dfb(STATS, stats_cb_size, single_tile_size, cb_data_format, STATS_T);
    add_dfb(SIGNALING, 2, 2, tt::DataFormat::Float16_b);

    spec.tensor_parameters.push_back(m2::TensorParameter{.unique_id = INPUT, .spec = a.tensor_spec()});
    if (b) {
        spec.tensor_parameters.push_back(m2::TensorParameter{.unique_id = RESIDUAL, .spec = b.value().tensor_spec()});
    }
    spec.tensor_parameters.push_back(m2::TensorParameter{.unique_id = GAMMA_T, .spec = gamma.value().tensor_spec()});
    spec.tensor_parameters.push_back(m2::TensorParameter{.unique_id = STATS_T, .spec = stats.value().tensor_spec()});
    spec.tensor_parameters.push_back(m2::TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});
    spec.global_semaphore_parameters.push_back(m2::GlobalSemaphoreParameter{.unique_id = OUT_READY});
    for (const auto& name : {REDUCE_SENDER, REDUCE_RECEIVER, REDUCE_SECOND_STAGE, POST_REDUCE_SENDER, STATS_FILLED}) {
        spec.semaphores.push_back(m2::SemaphoreSpec{.unique_id = name, .target_nodes = all_cores});
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      Kernels
    ////////////////////////////////////////////////////////////////////////////
    tt::tt_metal::NOC reader_noc = NOC::NOC_1;
    tt::tt_metal::NOC writer_noc = NOC::NOC_1;
    if (!use_noc1_only) {
        reader_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(mesh_device->arch());
        writer_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(mesh_device->arch());

        if (!skip_write_back) {
            reader_noc = NOC::NOC_0;
            writer_noc = NOC::NOC_1;
        }
    }
    const NOC_MODE noc_mode = use_noc1_only ? NOC_MODE::DM_DYNAMIC_NOC : NOC_MODE::DM_DEDICATED_NOC;
    const auto dm_hw_config = [noc_mode](DataMovementProcessor processor, NOC noc) {
        return m2::DataMovementHardwareConfig{
            .config_1xx = m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = processor, .noc = noc, .noc_mode = noc_mode}};
    };

    // The multicast rectangle of the shard grid, ordered for the NoC that sends the multicast.
    CoreCoord top_left_core_physical = mesh_device->worker_core_from_logical_core(start_core);
    CoreCoord bottom_right_core_physical = mesh_device->worker_core_from_logical_core(
        {(std::size_t)start_core.x + num_cores_x - 1, (std::size_t)start_core.y + num_cores_y - 1});
    const auto mcast_rect_args = [&](NOC noc) -> std::vector<std::pair<std::string, uint32_t>> {
        CoreCoord mcast_start = top_left_core_physical;
        CoreCoord mcast_end = bottom_right_core_physical;
        if (noc == NOC::NOC_1) {
            std::swap(mcast_start, mcast_end);
        }
        return {
            {"mcast_dest_noc_start_x", mcast_start.x},
            {"mcast_dest_noc_start_y", mcast_start.y},
            {"mcast_dest_noc_end_x", mcast_end.x},
            {"mcast_dest_noc_end_y", mcast_end.y}};
    };

    std::vector<uint32_t> in0_mcast_noc_x;
    std::vector<uint32_t> in0_mcast_noc_y;
    in0_mcast_noc_x.reserve(num_cores_x);
    in0_mcast_noc_y.reserve(num_cores_y);
    CoreCoord core_start_offset = grid_offset.value_or(CoreCoord{0, 0});
    for (uint32_t core_idx_x = core_start_offset.x; core_idx_x < num_cores_x + core_start_offset.x; ++core_idx_x) {
        in0_mcast_noc_x.push_back(mesh_device->worker_core_from_logical_core({core_idx_x, core_start_offset.y}).x);
    }
    for (uint32_t core_idx_y = core_start_offset.y; core_idx_y < num_cores_y + core_start_offset.y; ++core_idx_y) {
        in0_mcast_noc_y.push_back(mesh_device->worker_core_from_logical_core({core_start_offset.x, core_idx_y}).y);
    }

    // Readers
    const auto make_reader = [&](const m2::KernelSpecName& name, const char* source, bool is_sender, bool all_to_all) {
        m2::KernelSpec kernel{
            .unique_id = name,
            .source = source,
            .compile_time_args =
                {
                    {"num_blocks", num_blocks},
                    {"is_all_to_all_worker", static_cast<uint32_t>(all_to_all)},
                    {"num_x", all_to_all ? num_cores_x_mcast : 1},
                    {"num_y", all_to_all ? num_cores_y_mcast : 1},
                    {"use_two_stage_reduce", static_cast<uint32_t>(all_to_all && use_two_stage_reduce)},
                    {"num_blocks_first_stage", all_to_all ? num_blocks_first_stage : 0},
                    {"num_blocks_second_stage", all_to_all ? num_blocks_second_stage : 0},
                    {"single_tile_size_bytes", single_tile_size},
                    {"num_mcast_dests", num_mcast_dests},
                },
            .runtime_arg_schema =
                {.runtime_arg_names = {"all_to_all_tile_offset_bytes", "is_second_stage_reader", "start_x", "start_y"},
                 .common_runtime_array_args =
                     {{.name = "mcast_noc_x", .size = num_cores_x}, {.name = "mcast_noc_y", .size = num_cores_y}}},
            .hw_config = dm_hw_config(DataMovementProcessor::RISCV_0, reader_noc),
        };
        if (is_sender) {
            for (const auto& [arg_name, value] : mcast_rect_args(reader_noc)) {
                kernel.runtime_arg_schema.common_runtime_arg_names.push_back(arg_name);
            }
        }
        const auto bind_dfb = [&kernel](const m2::DFBSpecName& dfb, m2::DFBEndpointType role) {
            kernel.dfb_bindings.push_back(
                m2::DFBBinding{.dfb_spec_name = dfb, .accessor_name = dfb.get(), .endpoint_type = role});
        };
        bind_dfb(EX_PARTIAL2, m2::DFBEndpointType::CONSUMER);
        bind_dfb(EX2, m2::DFBEndpointType::CONSUMER);
        bind_dfb(EX_EXTERNAL2, m2::DFBEndpointType::PRODUCER);
        bind_dfb(EX_GLOBAL, m2::DFBEndpointType::PRODUCER);
        if (is_sender) {
            bind_dfb(STATS_REDUCED, m2::DFBEndpointType::CONSUMER);
        }
        for (const auto& sem : {REDUCE_SENDER, REDUCE_RECEIVER, REDUCE_SECOND_STAGE, POST_REDUCE_SENDER}) {
            kernel.semaphore_bindings.push_back(
                m2::SemaphoreBinding{.semaphore_spec_name = sem, .accessor_name = sem.get()});
        }
        return kernel;
    };
    constexpr const char* sender_reader_kernel_file =
        "ttnn/cpp/ttnn/operations/experimental/ccl/rms_allgather/device/kernels/dataflow/rms_sender_reader.cpp";
    constexpr const char* receiver_reader_kernel_file =
        "ttnn/cpp/ttnn/operations/experimental/ccl/rms_allgather/device/kernels/dataflow/rms_receiver_reader.cpp";
    spec.kernels.push_back(make_reader(READER_SENDER, sender_reader_kernel_file, true, true));
    if (has_all_to_all_receivers) {
        spec.kernels.push_back(make_reader(READER_RECEIVER_ALL_TO_ALL, receiver_reader_kernel_file, false, true));
    }
    if (has_not_all_to_all_workers) {
        spec.kernels.push_back(make_reader(READER_RECEIVER, receiver_reader_kernel_file, false, false));
    }

    // Runtime Args
    float cinv_pre = (1.0f / num_blocks);  // bcast-cores scaler
    float cinv = (1.0f / num_distributed_devices);
    float cinv_one = 1.0f;  // bcast-cores scaler for all-to-all cores not on first row/col
    uint32_t cinv_bits = std::bit_cast<uint32_t>(cinv);
    uint32_t cinv_pre_bits = std::bit_cast<uint32_t>(cinv_pre);
    uint32_t cinv_one_bits = std::bit_cast<uint32_t>(cinv_one);
    const uint32_t eps_bits = std::bit_cast<uint32_t>(eps);

    // Writers. Only the sender core gathers the statistics across devices.
    const auto make_writer = [&](const m2::KernelSpecName& name, bool is_sender, bool all_to_all) {
        m2::KernelSpec kernel{
            .unique_id = name,
            .source = "ttnn/cpp/ttnn/operations/experimental/ccl/rms_allgather/device/kernels/dataflow/rms_writer.cpp",
            .compile_time_args =
                {
                    {"is_all_to_all_worker", static_cast<uint32_t>(all_to_all)},
                    {"tensor0_page_size", stats_page_size},
                    {"num_targets_forward_direction", static_cast<uint32_t>(num_targets_forward)},
                    {"num_targets_backward_direction", static_cast<uint32_t>(num_targets_backward)},
                    {"num_links", num_links},
                    {"block_w", block_wt},
                    {"float32_dtype_gamma", static_cast<uint32_t>(gamma_cb_data_format == tt::DataFormat::Float32)},
                    {"worker_core_stride_w_bytes", block_wt * out_single_tile_size},
                    {"storage_core_stride_w_bytes", block_wt_resharded * out_single_tile_size},
                    {"num_mcast_dests", num_mcast_dests},
                },
            .runtime_arg_schema =
                {.runtime_arg_names = {"gamma_tile_start_id"},
                 .common_runtime_arg_names = {"scalar_c", "post_scalar_c", "eps"}},
            // The non-all-to-all writers multicast on the reader's NoC rectangle, as the legacy factory did.
            .hw_config = dm_hw_config(DataMovementProcessor::RISCV_1, writer_noc),
        };
        for (const auto& [arg_name, value] : mcast_rect_args(all_to_all ? writer_noc : reader_noc)) {
            kernel.runtime_arg_schema.common_runtime_arg_names.push_back(arg_name);
        }
        const auto bind_dfb = [&kernel](const m2::DFBSpecName& dfb, m2::DFBEndpointType role) {
            kernel.dfb_bindings.push_back(
                m2::DFBBinding{.dfb_spec_name = dfb, .accessor_name = dfb.get(), .endpoint_type = role});
        };
        bind_dfb(SCALER, m2::DFBEndpointType::PRODUCER);
        bind_dfb(SCALER_GLOBAL, m2::DFBEndpointType::PRODUCER);
        bind_dfb(POST_SCALER_GLOBAL, m2::DFBEndpointType::PRODUCER);
        bind_dfb(GAMMA, m2::DFBEndpointType::PRODUCER);
        bind_dfb(SIGNALING, m2::DFBEndpointType::PRODUCER);
        bind_dfb(TO_ALLGATHER, m2::DFBEndpointType::CONSUMER);
        kernel.tensor_bindings.push_back(m2::TensorBinding{.tensor_parameter_name = GAMMA_T, .accessor_name = "gamma"});
        kernel.semaphore_bindings.push_back(
            m2::SemaphoreBinding{.semaphore_spec_name = STATS_FILLED, .accessor_name = STATS_FILLED.get()});
        if (skip_write_back) {
            kernel.compiler_options.defines.emplace("SKIP_WRITE_BACK", "1");
        } else {
            bind_dfb(OUT, m2::DFBEndpointType::CONSUMER);
            kernel.tensor_bindings.push_back(
                m2::TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"});
            kernel.runtime_arg_schema.runtime_arg_names.push_back("num_segments_to_write_back");
            kernel.runtime_arg_schema.runtime_arg_names.push_back("storage_core_start_offset");
        }
        if (is_sender) {
            kernel.compiler_options.defines.emplace("ALL_GATHER_CORE", "1");
            // Only the sender's compute reads eps.
            bind_dfb(EPS, m2::DFBEndpointType::PRODUCER);
            kernel.tensor_bindings.push_back(
                m2::TensorBinding{.tensor_parameter_name = STATS_T, .accessor_name = "stats"});
            kernel.global_semaphore_bindings.push_back(
                m2::GlobalSemaphoreBinding{.global_semaphore_parameter_name = OUT_READY, .accessor_name = "out_ready"});
            kernel.runtime_arg_schema.common_runtime_arg_names.push_back("out_ready_sem_wait_value");
            kernel.runtime_arg_schema.common_runtime_arg_names.push_back("stats_shard_id");
            kernel.runtime_arg_schema.common_runtime_arg_names.push_back("stats_shard_tile_offset");
            kernel.runtime_arg_schema.common_runtime_arg_names.push_back("out_ready_sem_noc0_x");
            kernel.runtime_arg_schema.common_runtime_arg_names.push_back("out_ready_sem_noc0_y");
            for (const auto& [fabric_side, peer] :
                 {std::pair{FORWARD, forward_fabric_node_id}, std::pair{BACKWARD, backward_fabric_node_id}}) {
                if (peer.has_value()) {
                    kernel.advanced_options.fabric_connection_bindings.push_back(
                        m2::experimental::FabricConnectionBinding{
                            .fabric_connections_spec_name = fabric_side, .accessor_name = fabric_side.get()});
                }
            }
        }
        return kernel;
    };
    spec.kernels.push_back(make_writer(WRITER_SENDER, true, true));
    if (has_all_to_all_receivers) {
        spec.kernels.push_back(make_writer(WRITER_ALL_TO_ALL, false, true));
    }
    if (has_not_all_to_all_workers) {
        spec.kernels.push_back(make_writer(WRITER_NOT_ALL_TO_ALL, false, false));
    }
    const auto self_fabric_node_id = mesh_device->get_fabric_node_id(mesh_coord);
    for (const auto& [fabric_side, peer] :
         {std::pair{FORWARD, forward_fabric_node_id}, std::pair{BACKWARD, backward_fabric_node_id}}) {
        if (peer.has_value()) {
            spec.advanced_options.fabric_connections.push_back(m2::experimental::FabricConnectionsSpec{
                .unique_id = fabric_side,
                .targets = fabric_target(*mesh_device, self_fabric_node_id, peer.value()),
                .links = {{start_core, 0}},
            });
        }
    }

    // Compute. Only the sender core reduces the gathered statistics.
    const auto make_compute = [&](const m2::KernelSpecName& name, bool is_sender, bool all_to_all) {
        m2::KernelSpec kernel{
            .unique_id = name,
            .source = "ttnn/cpp/ttnn/operations/experimental/ccl/rms_allgather/device/kernels/compute/rms_compute.cpp",
            .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
            .compile_time_args =
                {
                    {"num_blocks_first_stage", num_blocks_first_stage},
                    {"block_w", block_wt},
                    {"subblock_w", subblock_wt},
                    {"num_subblocks_w", num_subblocks_w},
                    {"is_allgather_worker", static_cast<uint32_t>(all_to_all)},
                    {"num_tiles_per_block", block_wt},
                    {"float32_dtype", static_cast<uint32_t>(fp32_dest_acc_en)},
                    {"num_blocks_second_stage", num_blocks_second_stage},
                },
            .runtime_arg_schema =
                {.runtime_arg_names = {"num_reduce_tiles_per_block_h"},
                 .common_runtime_arg_names =
                     {"num_tiles_per_allgather_worker",
                      "use_two_stage_reduce",
                      "is_second_stage_reader",
                      "num_distributed_blocks"}},
            .hw_config =
                m2::ComputeHardwareConfig{
                    .fpu_math_fidelity = math_fidelity,
                    .sfpu_precision_mode = math_approx_mode ? m2::Precision::Approximate : m2::Precision::Precise,
                    .enable_32_bit_dest = fp32_dest_acc_en,
                    .config_1xx = m2::ComputeHardwareConfig::Compute1XXConfig{},
                },
        };
        if (b.has_value()) {
            kernel.compiler_options.defines.emplace("FUSE_PRE_ADD", "1");
        }
        const auto bind_dfb = [&kernel](const m2::DFBSpecName& dfb, m2::DFBEndpointType role) {
            kernel.dfb_bindings.push_back(
                m2::DFBBinding{.dfb_spec_name = dfb, .accessor_name = dfb.get(), .endpoint_type = role});
        };
        const auto bind_self_loop = [&bind_dfb](const m2::DFBSpecName& dfb) {
            bind_dfb(dfb, m2::DFBEndpointType::PRODUCER);
            bind_dfb(dfb, m2::DFBEndpointType::CONSUMER);
        };
        bind_dfb(SCALER, m2::DFBEndpointType::CONSUMER);
        bind_dfb(SCALER_GLOBAL, m2::DFBEndpointType::CONSUMER);
        bind_dfb(POST_SCALER_GLOBAL, m2::DFBEndpointType::CONSUMER);
        bind_dfb(GAMMA, m2::DFBEndpointType::CONSUMER);
        bind_dfb(SIGNALING, m2::DFBEndpointType::CONSUMER);
        bind_dfb(TO_ALLGATHER, m2::DFBEndpointType::PRODUCER);
        bind_dfb(EX_PARTIAL2, m2::DFBEndpointType::PRODUCER);
        bind_dfb(EX2, m2::DFBEndpointType::PRODUCER);
        bind_dfb(EX_EXTERNAL2, m2::DFBEndpointType::CONSUMER);
        bind_dfb(EX_GLOBAL, m2::DFBEndpointType::CONSUMER);
        bind_self_loop(PRE_IN0);
        bind_self_loop(IN0);
        bind_self_loop(X2);
        bind_self_loop(IM);
        if (b.has_value()) {
            bind_self_loop(ORIGINAL_INPUT);
            bind_self_loop(UPDATED_RESIDUAL);
        }
        if (skip_write_back) {
            kernel.compiler_options.defines.emplace("SKIP_WRITE_BACK", "1");
            bind_self_loop(OUT);
        } else {
            bind_dfb(OUT, m2::DFBEndpointType::PRODUCER);
        }
        if (is_sender) {
            kernel.compiler_options.defines.emplace("ALL_GATHER_CORE", "1");
            bind_dfb(EPS, m2::DFBEndpointType::CONSUMER);
            bind_self_loop(VAR);
            bind_self_loop(STATS);
            bind_dfb(STATS_REDUCED, m2::DFBEndpointType::PRODUCER);
        }
        // Float32 inputs unpack to SrcA/B, as the legacy factory's default did.
        if (fp32_dest_acc_en) {
            auto& unpack_modes = std::get<m2::ComputeHardwareConfig>(kernel.hw_config).unpack_modes;
            for (const auto& binding : kernel.dfb_bindings) {
                const auto dfb =
                    std::ranges::find(spec.dataflow_buffers, binding.dfb_spec_name, &m2::DataflowBufferSpec::unique_id);
                if (binding.endpoint_type == m2::DFBEndpointType::CONSUMER &&
                    dfb->data_format_metadata == tt::DataFormat::Float32) {
                    unpack_modes.emplace(binding.dfb_spec_name, UnpackMode::UnpackToSrc);
                }
            }
        }
        return kernel;
    };
    spec.kernels.push_back(make_compute(COMPUTE_SENDER, true, true));
    if (has_all_to_all_receivers) {
        spec.kernels.push_back(make_compute(COMPUTE_ALL_TO_ALL, false, true));
    }
    if (has_not_all_to_all_workers) {
        spec.kernels.push_back(make_compute(COMPUTE_NOT_ALL_TO_ALL, false, false));
    }

    spec.work_units.push_back(m2::WorkUnitSpec{
        .name = "sender", .kernels = {READER_SENDER, WRITER_SENDER, COMPUTE_SENDER}, .target_nodes = sender_cores});
    if (has_all_to_all_receivers) {
        spec.work_units.push_back(m2::WorkUnitSpec{
            .name = "all_to_all",
            .kernels = {READER_RECEIVER_ALL_TO_ALL, WRITER_ALL_TO_ALL, COMPUTE_ALL_TO_ALL},
            .target_nodes = all_to_all_workers_except_sender});
    }
    if (has_not_all_to_all_workers) {
        spec.work_units.push_back(m2::WorkUnitSpec{
            .name = "not_all_to_all",
            .kernels = {READER_RECEIVER, WRITER_NOT_ALL_TO_ALL, COMPUTE_NOT_ALL_TO_ALL},
            .target_nodes = not_all_to_all_workers});
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      Run args
    ////////////////////////////////////////////////////////////////////////////
    m2::ProgramRunArgs run_args = rebind_run_args(operation_attributes, tensor_args, output);
    for (const auto& kernel : spec.kernels) {
        run_args.kernel_run_args.push_back(m2::KernelRunArgs{.kernel = kernel.unique_id});
    }
    // Null when this core split places no such kernel.
    const auto find_run_args = [&run_args](const m2::KernelSpecName& name) -> m2::KernelRunArgs* {
        const auto it = std::ranges::find(run_args.kernel_run_args, name, &m2::KernelRunArgs::kernel);
        return it == run_args.kernel_run_args.end() ? nullptr : &*it;
    };
    auto& reader_sender_args = *find_run_args(READER_SENDER);
    auto* reader_all_to_all_args = find_run_args(READER_RECEIVER_ALL_TO_ALL);
    auto* reader_not_all_to_all_args = find_run_args(READER_RECEIVER);
    auto& writer_sender_args = *find_run_args(WRITER_SENDER);
    auto* writer_all_to_all_args = find_run_args(WRITER_ALL_TO_ALL);
    auto* writer_not_all_to_all_args = find_run_args(WRITER_NOT_ALL_TO_ALL);
    auto& compute_sender_args = *find_run_args(COMPUTE_SENDER);
    auto* compute_all_to_all_args = find_run_args(COMPUTE_ALL_TO_ALL);
    auto* compute_not_all_to_all_args = find_run_args(COMPUTE_NOT_ALL_TO_ALL);

    for (auto* reader : {&reader_sender_args, reader_all_to_all_args, reader_not_all_to_all_args}) {
        if (reader != nullptr) {
            reader->common_runtime_array_arg_values.emplace("mcast_noc_x", in0_mcast_noc_x);
            reader->common_runtime_array_arg_values.emplace("mcast_noc_y", in0_mcast_noc_y);
        }
    }
    for (const auto& [arg_name, value] : mcast_rect_args(reader_noc)) {
        reader_sender_args.common_runtime_arg_values.emplace(arg_name, value);
    }
    // The sender core averages across the first stage; the second-stage all-to-all cores already hold averages.
    const auto set_writer_common_args =
        [&](m2::KernelRunArgs* writer, NOC mcast_noc, uint32_t scalar_c, uint32_t post_scalar_c) {
            if (writer == nullptr) {
                return;
            }
            for (const auto& [arg_name, value] : mcast_rect_args(mcast_noc)) {
                writer->common_runtime_arg_values.emplace(arg_name, value);
            }
            writer->common_runtime_arg_values.emplace("scalar_c", scalar_c);
            writer->common_runtime_arg_values.emplace("post_scalar_c", post_scalar_c);
            writer->common_runtime_arg_values.emplace("eps", eps_bits);
        };
    set_writer_common_args(&writer_sender_args, writer_noc, cinv_pre_bits, cinv_bits);
    set_writer_common_args(writer_all_to_all_args, writer_noc, cinv_one_bits, cinv_one_bits);
    set_writer_common_args(writer_not_all_to_all_args, reader_noc, cinv_pre_bits, cinv_bits);

    // The writer addresses the stats destination by shard (ShardView): shard i must be on stats core i.
    const auto stats_cores_vec = corerange_to_cores(stats_tensor_cores, std::nullopt, true);
    const uint32_t stats_shard_id = stats_cores_vec.size() / ring_size * device_index;
    const uint32_t stats_shard_tile_offset = device_index % stats_tensor_shard_num_pages;
    const auto stats_bds = stats.value().tensor_spec().compute_buffer_sharding_args().buffer_distribution_spec();
    TT_FATAL(
        stats_bds.has_value() && stats_shard_id < stats_bds->cores().size() &&
            stats_bds->cores()[stats_shard_id] == stats_cores_vec.at(stats_shard_id),
        "rms_allgather needs stats shard {} on the stats grid's core {} in row-major order",
        stats_shard_id,
        stats_shard_id);
    // drain sync core is the first worker core
    const CoreCoord drain_sync_core = mesh_device->worker_core_from_logical_core(start_core);
    writer_sender_args.common_runtime_arg_values.emplace("out_ready_sem_wait_value", ring_size * num_links);
    writer_sender_args.common_runtime_arg_values.emplace("stats_shard_id", stats_shard_id);
    writer_sender_args.common_runtime_arg_values.emplace("stats_shard_tile_offset", stats_shard_tile_offset);
    writer_sender_args.common_runtime_arg_values.emplace("out_ready_sem_noc0_x", drain_sync_core.x);
    writer_sender_args.common_runtime_arg_values.emplace("out_ready_sem_noc0_y", drain_sync_core.y);

    const auto set_compute_common_args = [&](m2::KernelRunArgs* compute, bool is_second_stage_reader) {
        if (compute == nullptr) {
            return;
        }
        compute->common_runtime_arg_values.emplace("num_tiles_per_allgather_worker", 1);
        compute->common_runtime_arg_values.emplace("use_two_stage_reduce", static_cast<uint32_t>(use_two_stage_reduce));
        compute->common_runtime_arg_values.emplace(
            "is_second_stage_reader", static_cast<uint32_t>(is_second_stage_reader));
        compute->common_runtime_arg_values.emplace("num_distributed_blocks", num_distributed_devices);
    };
    set_compute_common_args(&compute_sender_args, use_two_stage_reduce);
    set_compute_common_args(compute_all_to_all_args, false);
    set_compute_common_args(compute_not_all_to_all_args, false);

    uint32_t last_core_width_index = cores.size() - 1;

    // For write back calculation
    uint32_t current_storage_core = 0;
    uint32_t current_storage_core_offset = 0;
    const uint32_t num_storage_cores = all_storage_cores.num_cores();

    for (uint32_t i = 0; i < cores.size(); ++i) {
        const auto& core = cores[i];

        log_debug(tt::LogOp, "core: {}, {}", core.x, core.y);

        uint32_t width_index = i;
        uint32_t width_index_two_stage = width_index % num_blocks_first_stage;
        const bool is_all_to_all = (not use_two_stage_reduce and width_index < num_cores_all_to_all) or
                                   (use_two_stage_reduce and width_index_two_stage < 1);

        uint32_t all_to_all_worker_tile_offset_size_bytes;
        if (use_two_stage_reduce) {
            all_to_all_worker_tile_offset_size_bytes = (width_index_two_stage)*single_tile_size;
        } else {
            all_to_all_worker_tile_offset_size_bytes = (width_index)*single_tile_size;
        }
        uint32_t gamma_tile_start_id = width_index * block_wt;
        uint32_t num_reduce_tiles_per_block_h = block_wt;
        // account for padding
        if (width_index == last_core_width_index) {
            num_reduce_tiles_per_block_h = Kt - last_core_width_index * block_wt;
        }

        auto& compute = width_index == 0 ? compute_sender_args
                                         : (is_all_to_all ? *compute_all_to_all_args : *compute_not_all_to_all_args);
        m2::AddRuntimeArgsForNode(
            compute.runtime_arg_values, core, {{"num_reduce_tiles_per_block_h", num_reduce_tiles_per_block_h}});

        auto& reader = width_index == 0 ? reader_sender_args
                                        : (is_all_to_all ? *reader_all_to_all_args : *reader_not_all_to_all_args);
        const bool is_second_stage_reader = is_all_to_all && use_two_stage_reduce && width_index < 1;
        m2::AddRuntimeArgsForNode(
            reader.runtime_arg_values,
            core,
            {{"all_to_all_tile_offset_bytes", all_to_all_worker_tile_offset_size_bytes},
             {"is_second_stage_reader", static_cast<uint32_t>(is_second_stage_reader)},
             {"start_x", is_all_to_all ? static_cast<uint32_t>(core.x - start_core.x) : 0},
             {"start_y", is_all_to_all ? static_cast<uint32_t>(core.y - start_core.y) : 0}});

        auto& writer = width_index == 0 ? writer_sender_args
                                        : (is_all_to_all ? *writer_all_to_all_args : *writer_not_all_to_all_args);
        m2::AddRuntimeArgsForNode(writer.runtime_arg_values, core, {{"gamma_tile_start_id", gamma_tile_start_id}});
        if (skip_write_back) {
            continue;
        }
        // Set writer runtime args: which output shards (storage cores) this worker's block lands in.
        std::vector<uint32_t> write_back_segments;
        const uint32_t storage_core_start_offset = current_storage_core_offset * out_single_tile_size;
        uint32_t current_worker_num_segments_to_write_back = 0;
        uint32_t worker_core_current_offset = 0;

        while (worker_core_current_offset <
               block_wt) {  // Continue until all worker core data has been written to corresponding storage cores
            uint32_t num_tiles_available_at_current_storage_core = block_wt_resharded - current_storage_core_offset;
            uint32_t num_tiles_left_on_current_worker_core = block_wt - worker_core_current_offset;
            uint32_t num_tiles_to_write_back =
                std::min(num_tiles_left_on_current_worker_core, num_tiles_available_at_current_storage_core);
            current_worker_num_segments_to_write_back += 1;

            log_debug(
                tt::LogOp,
                "New segment for worker core {}, Worker core offset: {}, Storage core offset: {}, Num tiles to "
                "write "
                "back: {}",
                i,
                worker_core_current_offset,
                current_storage_core_offset,
                num_tiles_to_write_back);

            write_back_segments.push_back(num_tiles_to_write_back);  // num_tiles_to_write_back
            write_back_segments.push_back(current_storage_core);     // output shard id of the storage core
            worker_core_current_offset += num_tiles_to_write_back;
            current_storage_core_offset += num_tiles_to_write_back;

            if (current_storage_core_offset >= block_wt_resharded) {
                current_storage_core += 1;        // Move to next storage core
                current_storage_core_offset = 0;  // Reset offset on new storage core

                TT_FATAL(
                    current_storage_core <= num_storage_cores,
                    "current_storage_core {} is exceeding number of storage cores {}",
                    current_storage_core,
                    num_storage_cores);
            }
        }
        m2::AddRuntimeArgsForNode(
            writer.runtime_arg_values,
            core,
            {{"num_segments_to_write_back", current_worker_num_segments_to_write_back},
             {"storage_core_start_offset", storage_core_start_offset}});
        writer.advanced_options.runtime_varargs[core] = std::move(write_back_segments);
    }

    // The segment list is ragged (how many storage cores a worker's block spans depends on the storage cursor), and
    // the vararg count is per kernel: every node declares the longest list, zero-padded.
    if (!skip_write_back) {
        size_t longest = 0;
        for (const auto& kernel_args : run_args.kernel_run_args) {
            for (const auto& [node, varargs] : kernel_args.advanced_options.runtime_varargs) {
                longest = std::max(longest, varargs.size());
            }
        }
        for (auto& kernel_args : run_args.kernel_run_args) {
            for (auto& [node, varargs] : kernel_args.advanced_options.runtime_varargs) {
                varargs.resize(longest, 0);
            }
        }
        for (auto& kernel : spec.kernels) {
            if (kernel.unique_id == WRITER_SENDER || kernel.unique_id == WRITER_ALL_TO_ALL ||
                kernel.unique_id == WRITER_NOT_ALL_TO_ALL) {
                kernel.advanced_options.num_runtime_varargs = static_cast<uint32_t>(longest);
            }
        }
    }

    return {
        .range = ttnn::MeshCoordinateRange(mesh_coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts RMSAllGatherProgramFactory::create_mesh_workload_artifacts(
    const RMSAllGatherParams& operation_attributes,
    const RMSAllGatherInputs& tensor_args,
    Tensor& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    const auto coords = tensor_coords.coords();
    artifacts.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        artifacts.programs.push_back(CMAKE_UNIQUE_NAMESPACE::build_rms_allgather_program_at(
            operation_attributes, coord, tensor_args, tensor_return_value));
    }
    return artifacts;
}

tt::tt_metal::ProgramRunArgs RMSAllGatherProgramFactory::override_runtime_arguments(
    const RMSAllGatherParams& operation_attributes,
    const RMSAllGatherInputs& tensor_args,
    Tensor& tensor_return_value,
    const ttnn::MeshCoordinateRange& /*range*/) {
    return CMAKE_UNIQUE_NAMESPACE::rebind_run_args(operation_attributes, tensor_args, tensor_return_value);
}

}  // namespace ttnn::experimental::prim
