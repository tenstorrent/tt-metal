// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "neighbor_pad_async_program_factory.hpp"

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <algorithm>
#include <array>
#include <utility>
#include <optional>
#include <set>

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

namespace {
// ccl/ is a unity build, so this file's helpers live in a per-source namespace.
namespace CMAKE_UNIQUE_NAMESPACE {

constexpr const char* INPUT = "input";
constexpr const char* OUTPUT = "output";
constexpr const char* H_NEIGHBOR_SEM = "h_neighbor";
constexpr const char* W_NEIGHBOR_SEM = "w_neighbor";
constexpr const char* BARRIER_SEM = "barrier";
constexpr const char* H_READER_KERNEL = "h_reader";
constexpr const char* H_WRITER_FWD_KERNEL = "h_writer_fwd";
constexpr const char* H_WRITER_BWD_KERNEL = "h_writer_bwd";
constexpr const char* LOCAL_READER_KERNEL = "local_reader";
constexpr const char* LOCAL_WRITER_KERNEL = "local_writer";
constexpr const char* W_READER_KERNEL = "w_reader";
constexpr const char* W_WRITER_FWD_KERNEL = "w_writer_fwd";
constexpr const char* W_WRITER_BWD_KERNEL = "w_writer_bwd";

// The fabric target toward `peer`. Same resolution as legacy append_fabric_connection_rt_args: on a 2D fabric the
// peer itself; on a 1D fabric the first direction, in the order N, S, E, W, Z, in which it is a neighbour.
tt::tt_metal::experimental::FabricTargets fabric_target(
    const distributed::MeshDevice& mesh_device, tt::tt_fabric::FabricNodeId self, tt::tt_fabric::FabricNodeId peer) {
    using tt::tt_fabric::RoutingDirection;
    if (tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(mesh_device))) {
        return tt::tt_metal::experimental::Fabric2DTargets{peer};
    }
    for (const auto direction :
         {RoutingDirection::N, RoutingDirection::S, RoutingDirection::E, RoutingDirection::W, RoutingDirection::Z}) {
        const auto neighbours = tt::tt_fabric::pipeline_get_chip_neighbors(mesh_device, self, direction);
        const auto it = neighbours.find(*peer.mesh_id);
        if (it != neighbours.end() && std::ranges::find(it->second, peer.chip_id) != it->second.end()) {
            return tt::tt_metal::experimental::Fabric1DTargets{direction};
        }
    }
    TT_THROW("neighbor_pad_async: no fabric direction from {} to {}", self, peer);
}

// Holds the cores of a call and the split of its work over the fabric cores.
// For a padded dim other than 0 they follow the attributes and the dims before
// the padded one only, so a shape-free program keeps them (see
// neighbor_pad_async_is_shape_free).
struct NeighborPadLayout {
    uint32_t num_links = 0;       // H fabric links, capped so the fabric cores
                                  // fit the grid width
    uint32_t pad2_num_links = 0;  // W fabric links, capped the same way
    uint32_t num_h_fabric_cores = 0;
    uint32_t num_w_fabric_cores = 0;
    uint32_t outer_dim_size = 1;           // product of the dims before the
                                           // padded one
    uint32_t num_sticks_per_halo_dim = 1;  // sticks per row of the padded dim;
                                           // splits the work only for dim 0
    CoreRangeSet worker_core_ranges;       // H fabric cores
    CoreRangeSet core_group_1;
    uint32_t dims_per_core_group_1 = 0;
    uint32_t dims_per_core_group_2 = 0;
    CoreRangeSet w_fabric_core_range;
    CoreRangeSet local_copy_cores;  // the rest of the grid
};

NeighborPadLayout neighbor_pad_layout(const NeighborPadAsyncParams& operation_attributes, const Tensor& input_tensor) {
    NeighborPadLayout layout;
    const auto& input_tensor_shape = input_tensor.padded_shape();
    for (size_t d = operation_attributes.dim + 1; d < input_tensor_shape.size() - 1; d++) {
        layout.num_sticks_per_halo_dim *= input_tensor_shape[d];
    }
    for (size_t d = 0; d < operation_attributes.dim; d++) {
        layout.outer_dim_size *= input_tensor_shape[d];
    }

    // Cap num_links and pad2_num_links so total fabric cores fit within the device compute grid width.
    // WH has 8x8 logical grid vs BH's 14x10, so large link counts can exceed the grid.
    const bool is_2d = operation_attributes.pad_dim2.has_value();
    const auto compute_grid_size = input_tensor.device()->compute_with_storage_grid_size();
    uint32_t num_links = operation_attributes.num_links;
    uint32_t pad2_num_links = operation_attributes.pad2_num_links;
    const uint32_t total_fabric_cores = (num_links * 2) + (is_2d ? pad2_num_links * 2 : 0);
    if (total_fabric_cores > compute_grid_size.x) {
        // Reduce pad2_num_links first (W-fabric), then num_links (H-fabric) if still too many
        const uint32_t max_total = compute_grid_size.x;
        const uint32_t h_cores = num_links * 2;
        if (is_2d) {
            const uint32_t available_for_w = (max_total > h_cores) ? (max_total - h_cores) : 0;
            pad2_num_links = available_for_w / 2;
            if (pad2_num_links == 0) {
                // H-fabric alone exceeds grid, reduce num_links too
                pad2_num_links = 1;
                num_links = (max_total - 2) / 2;  // reserve 2 cores for 1 W link
            }
        } else {
            num_links = max_total / 2;
        }
    }
    layout.num_links = num_links;
    layout.pad2_num_links = pad2_num_links;
    layout.num_h_fabric_cores = num_links * 2;
    layout.num_w_fabric_cores = is_2d ? (pad2_num_links * 2) : 0;

    const CoreCoord core_grid(layout.num_h_fabric_cores, 1);
    auto [num_cores, worker_core_ranges, core_group_1, core_group_2, dims_per_core_group_1, dims_per_core_group_2] =
        (operation_attributes.dim > 0) ? split_work_to_cores(core_grid, layout.outer_dim_size * 2)
                                       : split_work_to_cores(core_grid, layout.num_sticks_per_halo_dim * 2);
    layout.worker_core_ranges = worker_core_ranges;
    layout.core_group_1 = core_group_1;
    layout.dims_per_core_group_1 = dims_per_core_group_1;
    layout.dims_per_core_group_2 = dims_per_core_group_2;

    CoreRangeSet fabric_cores = layout.worker_core_ranges;
    if (is_2d) {
        layout.w_fabric_core_range = CoreRangeSet(
            CoreRange({layout.num_h_fabric_cores, 0}, {layout.num_h_fabric_cores + layout.num_w_fabric_cores - 1, 0}));
        fabric_cores = fabric_cores.merge(layout.w_fabric_core_range);
    }
    const CoreRangeSet all_cores(CoreRange({0, 0}, {compute_grid_size.x - 1, compute_grid_size.y - 1}));
    layout.local_copy_cores = all_cores.subtract(fabric_cores);
    return layout;
}

// Returns the number of dims of the padded dim's outer split that the H fabric
// core on (core_x, 0) handles.
uint32_t h_core_dims(const NeighborPadLayout& layout, uint32_t core_x) {
    return layout.core_group_1.contains(CoreCoord(core_x, 0)) ? layout.dims_per_core_group_1
                                                              : layout.dims_per_core_group_2;
}

// Returns the range of T batches that the W fabric link handles. The T batches
// are the outer dims plus the T front padding, split evenly over the links.
std::pair<uint32_t, uint32_t> w_link_t_range(
    const NeighborPadAsyncParams& operation_attributes, const NeighborPadLayout& layout, uint32_t w_link) {
    const uint32_t w_t_total = layout.outer_dim_size + operation_attributes.t_front_pad;
    const uint32_t t_per_link = w_t_total / layout.pad2_num_links;
    const uint32_t t_extra = w_t_total % layout.pad2_num_links;
    return {(w_link * t_per_link) + std::min(w_link, t_extra), t_per_link + (w_link < t_extra ? 1 : 0)};
}

// Holds the sizes of one call that reach the kernels only as runtime args. The
// builder writes them with the set_* functions below, and a shape-free cache
// hit rewrites just them with the same functions.
struct NeighborPadShapeValues {
    uint32_t input_halo_dim_size = 0;             // padded dim, input
    uint32_t output_halo_dim_size = 0;            // padded dim, output
    uint32_t num_sticks_per_halo_dim = 0;         // sticks per row of the
                                                  // padded dim, input
    uint32_t output_num_sticks_per_halo_dim = 0;  // the same, output (wider by
                                                  // the W padding for 2D)
    uint32_t t_front_pad_stick_offset = 0;        // output sticks before the
                                                  // first input T batch
    uint32_t mask_device_h_offset = 0;            // global index of this
                                                  // device's first row, for
                                                  // logical_h masking
    uint32_t local_copy_units = 0;                // rows the local-copy cores
                                                  // split
};

NeighborPadShapeValues neighbor_pad_shape_values(
    const NeighborPadAsyncParams& operation_attributes,
    const NeighborPadLayout& layout,
    const Tensor& input_tensor,
    const Tensor& output_tensor,
    uint32_t device_index) {
    NeighborPadShapeValues values;
    values.input_halo_dim_size = input_tensor.padded_shape()[operation_attributes.dim];
    values.output_halo_dim_size = output_tensor.padded_shape()[operation_attributes.dim];
    values.num_sticks_per_halo_dim = layout.num_sticks_per_halo_dim;
    values.output_num_sticks_per_halo_dim =
        layout.num_sticks_per_halo_dim + (operation_attributes.pad_dim2.has_value()
                                              ? operation_attributes.pad2_left + operation_attributes.pad2_right
                                              : 0);
    values.t_front_pad_stick_offset =
        operation_attributes.t_front_pad * values.output_halo_dim_size * values.output_num_sticks_per_halo_dim;
    values.mask_device_h_offset =
        (operation_attributes.logical_h > 0) ? (device_index * values.input_halo_dim_size) : 0u;
    values.local_copy_units = (operation_attributes.dim > 0) ? (layout.outer_dim_size * values.input_halo_dim_size)
                                                             : values.input_halo_dim_size;
    return values;
}

// Returns the local-copy args {unit_offset, units, fill_offset, fill_count} of
// core i of num_cores. The units are the rows to copy and the fill the T front
// padding's zero sticks, each split evenly over the cores. The reader takes the
// first two.
std::array<uint32_t, 4> local_copy_work(const NeighborPadShapeValues& v, uint32_t num_cores, uint32_t i) {
    const uint32_t base = v.local_copy_units / num_cores;
    const uint32_t rem = v.local_copy_units % num_cores;
    const uint32_t fill_base = v.t_front_pad_stick_offset / num_cores;
    const uint32_t fill_rem = v.t_front_pad_stick_offset % num_cores;
    return {
        (i * base) + std::min(i, rem),
        base + (i < rem ? 1u : 0u),
        (i * fill_base) + std::min(i, fill_rem),
        fill_base + (i < fill_rem ? 1u : 0u)};
}

// These functions write the shape values to each kernel's run args. The
// builder writes them over the values it set first, and a shape-free cache hit
// writes them to empty run args, which update just them.

// The H fabric kernels, for a padded dim other than 0. Each link's first core
// takes its first outer dim from the cores before it.
void set_h_shape_args(
    ProgramRunArgs::KernelRunArgs& reader,
    ProgramRunArgs::KernelRunArgs (&writers)[2],
    const NeighborPadLayout& layout,
    const NeighborPadShapeValues& v) {
    reader.common_runtime_arg_values["input_halo_dim_size"] = v.input_halo_dim_size;
    reader.common_runtime_arg_values["num_sticks_per_halo_dim"] = v.num_sticks_per_halo_dim;
    for (auto& writer : writers) {
        writer.common_runtime_arg_values["input_halo_dim_size"] = v.input_halo_dim_size;
        writer.common_runtime_arg_values["output_halo_dim_size"] = v.output_halo_dim_size;
        writer.common_runtime_arg_values["num_sticks_per_halo_dim"] = v.output_num_sticks_per_halo_dim;
    }
    uint32_t link_first_dim = 0;
    for (uint32_t link = 0; link < layout.num_links; link++) {
        for (uint32_t direction = 0; direction < 2; direction++) {
            const CoreCoord core = {(link * 2) + direction, 0};
            AddRuntimeArgsForNode(
                reader.runtime_arg_values,
                core,
                {{"outer_dim_offset_start_id", link_first_dim * v.num_sticks_per_halo_dim * v.input_halo_dim_size},
                 {"num_sticks_to_read", v.num_sticks_per_halo_dim}});
            AddRuntimeArgsForNode(
                writers[direction].runtime_arg_values,
                core,
                {{"outer_dim_offset_start_id",
                  (link_first_dim * v.output_num_sticks_per_halo_dim * v.output_halo_dim_size) +
                      v.t_front_pad_stick_offset},
                 {"num_sticks_to_read", v.num_sticks_per_halo_dim}});
        }
        link_first_dim += h_core_dims(layout, (link * 2) + 1);
    }
}

// The local-copy kernels, on the cores in local_cores.
void set_local_copy_shape_args(
    ProgramRunArgs::KernelRunArgs& reader,
    ProgramRunArgs::KernelRunArgs& writer,
    const std::vector<CoreCoord>& local_cores,
    const NeighborPadShapeValues& v) {
    reader.common_runtime_arg_values["input_halo_dim_size"] = v.input_halo_dim_size;
    reader.common_runtime_arg_values["num_sticks_to_read"] = v.num_sticks_per_halo_dim;
    reader.common_runtime_arg_values["num_sticks_per_halo_dim"] = v.num_sticks_per_halo_dim;
    writer.common_runtime_arg_values["input_halo_dim_size"] = v.input_halo_dim_size;
    writer.common_runtime_arg_values["output_halo_dim_size"] = v.output_halo_dim_size;
    writer.common_runtime_arg_values["num_sticks_to_read"] = v.num_sticks_per_halo_dim;
    writer.common_runtime_arg_values["num_sticks_per_halo_dim"] = v.output_num_sticks_per_halo_dim;
    writer.common_runtime_arg_values["device_h_offset"] = v.mask_device_h_offset;
    writer.common_runtime_arg_values["t_front_pad_stick_offset"] = v.t_front_pad_stick_offset;
    // Every core the kernels run on gets its work split, including cores with no work.
    const uint32_t num_local_cores = local_cores.size();
    for (uint32_t i = 0; i < num_local_cores; ++i) {
        const auto work = local_copy_work(v, num_local_cores, i);
        AddRuntimeArgsForNode(
            reader.runtime_arg_values, local_cores[i], {{"total_rows_start", work[0]}, {"rows_count", work[1]}});
        AddRuntimeArgsForNode(
            writer.runtime_arg_values,
            local_cores[i],
            {{"total_rows_start", work[0]},
             {"rows_count", work[1]},
             {"zero_fill_start", work[2]},
             {"zero_fill_count", work[3]}});
    }
}

// The W fabric kernels, for 2D padding.
void set_w_shape_args(
    ProgramRunArgs::KernelRunArgs& reader,
    ProgramRunArgs::KernelRunArgs (&writers)[2],
    const NeighborPadAsyncParams& operation_attributes,
    const NeighborPadLayout& layout,
    const NeighborPadShapeValues& v) {
    reader.common_runtime_arg_values["output_row_width"] = v.output_num_sticks_per_halo_dim;
    reader.common_runtime_arg_values["num_interior_sticks"] = v.num_sticks_per_halo_dim;
    reader.common_runtime_arg_values["h_in"] = v.input_halo_dim_size;
    reader.common_runtime_arg_values["device_h_offset"] = v.mask_device_h_offset;
    for (auto& writer : writers) {
        writer.common_runtime_arg_values["input_halo_dim_size"] = v.input_halo_dim_size;
        writer.common_runtime_arg_values["output_halo_dim_size"] = v.output_num_sticks_per_halo_dim;  // W'
        writer.common_runtime_arg_values["w2_h_in"] = v.input_halo_dim_size;
        writer.common_runtime_arg_values["w2_h_out"] = v.output_halo_dim_size;
    }
    for (uint32_t w_link = 0; w_link < layout.pad2_num_links; w_link++) {
        const uint32_t w_t_count = w_link_t_range(operation_attributes, layout, w_link).second;
        for (uint32_t w_direction = 0; w_direction < 2; w_direction++) {
            const CoreCoord core = {layout.num_h_fabric_cores + (w_link * 2) + w_direction, 0};
            writers[w_direction].runtime_arg_values["outer_dim_size"][core] = w_t_count * v.output_halo_dim_size;
        }
    }
}

// Fused 2D NeighborPad Algorithm (single op, two phases):
//
// Input: [B,T,H,W,C] fractured across 2D mesh (H across rows, W across columns)
// Output: [B,T,H+2pH,W+2pW,C]
//
// Phase 0 — Startup barrier (multicast sync across all devices):
//   H fabric writers multicast barrier with all H-axis devices (same column).
//   W fabric writers multicast barrier with all W-axis devices (same row).
//   Together these transitively synchronize all devices, ensuring the previous
//   dispatch has completed before any new fabric data is sent.
//
// Phase 1 — Interior copy + H halo exchange (all ~120 cores active):
//   Local copy cores: read input sticks → write to output DRAM at (h+pH, w+pW) offset.
//   H fabric writer (BRISC): self-pad zeros/replicate to output DRAM for H pad rows,
//     send H boundary data to neighbor via fabric.
//   H fabric reader (NCRISC): receive H halo from fabric → L1 → output DRAM.
//   All Phase 1 cores (local copy writers, H fabric writers, and H fabric readers)
//     signal Phase 2 barrier on completion.
//
// Phase 2 — W halo exchange (2–8 W fabric cores, i.e. 2 × pad2_num_links):
//   W reader: waits on Phase 2 barrier, then reads W boundary sticks from output DRAM
//     (safe because Phase 1 calls noc_async_write_barrier() before signaling the barrier).
//     Sends to neighbor via fabric or self-pads. Receives from neighbor → L1 → CB.
//   W writer: pops from CB, writes self-pad and incoming W padding to output DRAM,
//     sends W boundary data to neighbor via fabric.
ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_at(
    const NeighborPadAsyncParams& operation_attributes,
    const ttnn::MeshCoordinate& mesh_coordinate,
    const NeighborPadAsyncInputs& tensor_args,
    Tensor& tensor_return_value) {
    const DFBSpecName OUT{"out"};
    const ScratchpadSpecName RECV{"recv"};
    const ScratchpadSpecName ZERO_STICK{"zero_stick"};
    const TensorParamName INPUT_TENSOR{INPUT};
    const TensorParamName OUTPUT_TENSOR{OUTPUT};
    const GlobalSemaphoreParamName H_NEIGHBOR{H_NEIGHBOR_SEM};
    const GlobalSemaphoreParamName W_NEIGHBOR{W_NEIGHBOR_SEM};
    const GlobalSemaphoreParamName BARRIER{BARRIER_SEM};

    auto* mesh_device = tensor_args.input_tensor.device();

    // Use MeshCoordinates to find forward and backward devices
    // This is safe on bigmesh where remote devices might not exist on this rank
    uint32_t device_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(
        tensor_args.input_tensor, mesh_coordinate, operation_attributes.cluster_axis);

    std::optional<MeshCoordinate> forward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
        tensor_args.input_tensor, mesh_coordinate, 1, ttnn::ccl::Topology::Linear, operation_attributes.cluster_axis);

    std::optional<MeshCoordinate> backward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
        tensor_args.input_tensor, mesh_coordinate, -1, ttnn::ccl::Topology::Linear, operation_attributes.cluster_axis);

    // Tensor Info
    const auto& input_tensor = tensor_args.input_tensor.mesh_tensor();
    const auto& output_tensor = tensor_return_value.mesh_tensor();

    // Get OP Config, topology config
    // Use the buffer's aligned page size (architecture-specific: 32B on WH, 64B on BH).
    // The interleaved address generator spaces pages at aligned_page_size intervals,
    // so NOC transfers must use this size to avoid sub-minimum or misaligned reads.
    const uint32_t page_size = static_cast<uint32_t>(input_tensor.mesh_buffer().aligned_page_size());
    const NeighborPadLayout layout = neighbor_pad_layout(operation_attributes, tensor_args.input_tensor);
    const NeighborPadShapeValues shape_values = neighbor_pad_shape_values(
        operation_attributes, layout, tensor_args.input_tensor, tensor_return_value, device_index);
    const uint32_t num_sticks_per_halo_dim = shape_values.num_sticks_per_halo_dim;
    const uint32_t input_halo_dim_size = shape_values.input_halo_dim_size;
    const uint32_t output_halo_dim_size = shape_values.output_halo_dim_size;
    const uint32_t outer_dim_size = layout.outer_dim_size;

    // Determine first/last device from physical neighbor availability along the primary axis.
    const bool is_first_device = !backward_coord.has_value();
    const bool is_last_device = !forward_coord.has_value();

    log_trace(
        tt::LogOp,
        "NeighborPad H-fabric: mesh_coord=({},{}), device_index={}, src_node_id={}, is_first={}, is_last={}, "
        "cluster_axis={}",
        mesh_coordinate[0],
        mesh_coordinate[1],
        device_index,
        mesh_device->get_fabric_node_id(mesh_coordinate),
        is_first_device,
        is_last_device,
        operation_attributes.cluster_axis);

    bool is_padding_zeros = operation_attributes.padding_mode == "zeros";
    const bool is_2d = operation_attributes.pad_dim2.has_value();

    // For 2D padding: compute secondary dimension metrics
    uint32_t output_num_sticks_per_halo_dim = num_sticks_per_halo_dim;  // default: same as input
    uint32_t writer_stick_start_id = 0;
    uint32_t writer_num_sticks_to_read = num_sticks_per_halo_dim;
    if (is_2d) {
        // The output has extra W padding, so its row width is wider
        output_num_sticks_per_halo_dim =
            num_sticks_per_halo_dim + operation_attributes.pad2_left + operation_attributes.pad2_right;
        writer_stick_start_id = operation_attributes.pad2_left;
    }

    const uint32_t t_front_pad = operation_attributes.t_front_pad;
    // Offset (in sticks) added to all output write addresses so input data lands at T>=t_front_pad
    const uint32_t t_front_pad_stick_offset = t_front_pad * output_halo_dim_size * output_num_sticks_per_halo_dim;

    // Get worker cores
    constexpr uint32_t MAX_PAD2_NUM_LINKS = 4;  // kernel arrays sized for pad2_num_links * 2 = 8 targets

    auto compute_grid_size = mesh_device->compute_with_storage_grid_size();
    const uint32_t num_links = layout.num_links;
    const uint32_t pad2_num_links = layout.pad2_num_links;
    if (num_links != operation_attributes.num_links ||
        (is_2d && pad2_num_links != operation_attributes.pad2_num_links)) {
        log_warning(
            tt::LogOp,
            "neighbor_pad_async: Capped num_links from {} to {} and pad2_num_links from {} to {} "
            "to fit device compute grid width {}",
            operation_attributes.num_links,
            num_links,
            operation_attributes.pad2_num_links,
            pad2_num_links,
            compute_grid_size.x);
    }

    const uint32_t num_h_fabric_cores = layout.num_h_fabric_cores;
    const uint32_t num_w_fabric_cores = layout.num_w_fabric_cores;
    TT_FATAL(
        pad2_num_links <= MAX_PAD2_NUM_LINKS,
        "pad2_num_links ({}) exceeds maximum supported ({}). Kernel Phase 2 signal target arrays are sized for {}.",
        pad2_num_links,
        MAX_PAD2_NUM_LINKS,
        MAX_PAD2_NUM_LINKS * 2);
    const uint32_t dims_per_core_group_1 = layout.dims_per_core_group_1;

    // Reader -> writer DFB on every core, double buffered
    uint32_t num_sticks_to_write_per_packet = 1;
    uint32_t dfb_num_entries = 2 * num_sticks_to_write_per_packet;  // double buffering
    tt::DataFormat df = datatype_to_dataformat_converter(tensor_args.input_tensor.dtype());

    // L1 receive buffer for 2D padding: fabric-delivered H halo corner sticks arrive here.
    // Corners-only optimization: only W-boundary sticks (pad2_left + pad2_right per row) go
    // to L1; non-corner sticks go directly to neighbor DRAM via fabric.
    // Buffer must hold ALL outer_dims' corner sticks (no per-outer_dim reuse) because the
    // fabric pipeline can deliver data for outer_dim N+1 before the reader finishes
    // copying outer_dim N.
    uint32_t corner_sticks_per_row =
        is_2d ? std::min(operation_attributes.pad2_left + operation_attributes.pad2_right, num_sticks_per_halo_dim) : 0;
    uint32_t recv_buf_size = 0;
    if (is_2d) {
        uint32_t max_padding = std::max(operation_attributes.padding_left, operation_attributes.padding_right);
        uint32_t max_outer_dims_per_core = dims_per_core_group_1;
        uint32_t recv_total_sticks = max_outer_dims_per_core * max_padding * corner_sticks_per_row;
        // At least one stick: both H kernels bind it in 2D, and the writer sends its address to the neighbour.
        recv_buf_size = std::max(recv_total_sticks, 1u) * page_size;
    }

    // Phase 2 W-axis setup (for 2D padding)
    std::vector<CoreCoord> w_fabric_logical_cores;
    std::vector<CoreCoord> w_fabric_virtual_cores;
    bool is_first_w_device = true;
    bool is_last_w_device = true;
    std::optional<MeshCoordinate> w_forward_coord;
    std::optional<MeshCoordinate> w_backward_coord;

    if (is_2d) {
        // W-axis device topology
        w_forward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
            tensor_args.input_tensor,
            mesh_coordinate,
            1,
            ttnn::ccl::Topology::Linear,
            operation_attributes.pad2_cluster_axis);
        w_backward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
            tensor_args.input_tensor,
            mesh_coordinate,
            -1,
            ttnn::ccl::Topology::Linear,
            operation_attributes.pad2_cluster_axis);

        is_first_w_device = !w_backward_coord.has_value();
        is_last_w_device = !w_forward_coord.has_value();

        // W fabric core coordinates (placed after H fabric cores in first row)
        w_fabric_logical_cores.reserve(num_w_fabric_cores);
        w_fabric_virtual_cores.reserve(num_w_fabric_cores);
        for (uint32_t i = 0; i < num_w_fabric_cores; i++) {
            CoreCoord wc = {num_h_fabric_cores + i, 0};
            w_fabric_logical_cores.push_back(wc);
            w_fabric_virtual_cores.push_back(mesh_device->worker_core_from_logical_core(wc));
        }

        // W link distribution: T-batch-aligned (each link handles complete T batches).
        // This simplifies per-row type detection in kernels (no partial-T-batch edge cases).
        // W recv: the W writer sends padding sticks directly to the neighbor's output DRAM (same pattern as 1D H);
        // the W reader just waits for the completion semaphore. w_link_t_range gives each link's T batches.
    }

    // Compute H fabric unicast route configuration
    auto [h_unicast_forward_args, h_unicast_backward_args] =
        ::ttnn::ccl::get_forward_backward_line_unicast_configuration(
            mesh_coordinate, forward_coord, backward_coord, mesh_device);

    // Compute H fabric multicast barrier route configuration
    auto [num_targets_forward, num_targets_backward] = ::ttnn::ccl::get_forward_backward_line_mcast_distance(
        operation_attributes.ring_size, device_index, operation_attributes.topology, false);
    auto [h_mcast_forward_args, h_mcast_backward_args] = ::ttnn::ccl::get_forward_backward_line_mcast_configuration(
        mesh_coordinate, forward_coord, backward_coord, num_targets_forward, num_targets_backward, mesh_device);

    // Phase 2 signal targets of the H writers: the W fabric reader cores (2D only)
    constexpr uint32_t MAX_PHASE2_SIGNAL_TARGETS = 8;
    std::vector<uint32_t> phase2_signal_noc_x(MAX_PHASE2_SIGNAL_TARGETS, 0);
    std::vector<uint32_t> phase2_signal_noc_y(MAX_PHASE2_SIGNAL_TARGETS, 0);
    for (uint32_t s = 0; s < num_w_fabric_cores; s++) {
        phase2_signal_noc_x[s] = w_fabric_virtual_cores[s].x;
        phase2_signal_noc_y[s] = w_fabric_virtual_cores[s].y;
    }

    const auto src_fabric_node_id = mesh_device->get_fabric_node_id(mesh_coordinate);
    ProgramSpec spec{.name = "neighbor_pad_async"};
    ProgramRunArgs run_args;

    // A writer sends toward one neighbour: direction 0 forward, direction 1 backward. It binds the fabric connection
    // to that neighbour when the neighbour exists; the source is shared by the H and W writers.
    auto add_writer = [&](const KernelSpecName& name,
                          bool is_w_fabric_writer,
                          uint32_t ring_size,
                          const GlobalSemaphoreParamName& neighbor_sem,
                          const GlobalSemaphoreParamName& barrier_sem,
                          const char* side,
                          Table<NodeCoord, uint32_t> fabric_links,
                          const std::optional<MeshCoordinate>& peer,
                          KernelSpec::RuntimeArgSchema runtime_arg_schema) {
        KernelSpec writer{
            .unique_id = name,
            .source =
                "ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_async/device/kernels/"
                "minimal_default_writer.cpp",
            .dfb_bindings = {DFBBinding{
                .dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER}},
            .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT_TENSOR, .accessor_name = "output"}},
            .global_semaphore_bindings =
                {
                    GlobalSemaphoreBinding{
                        .global_semaphore_parameter_name = neighbor_sem, .accessor_name = "neighbor_sem"},
                    GlobalSemaphoreBinding{
                        .global_semaphore_parameter_name = barrier_sem, .accessor_name = "barrier_sem"},
                },
            .compile_time_args =
                {
                    {"is_padding_zeros", static_cast<uint32_t>(is_padding_zeros)},
                    {"stick_size", page_size},
                    {"use_l1_intermediate", static_cast<uint32_t>(is_2d && !is_w_fabric_writer)},
                    {"handle_incoming_writes", static_cast<uint32_t>(is_2d && !is_w_fabric_writer)},
                    {"is_w_fabric_writer", static_cast<uint32_t>(is_w_fabric_writer)},
                    {"ring_size", ring_size},
                },
            .runtime_arg_schema = std::move(runtime_arg_schema),
            .hw_config = ttnn::create_writer_datamovement_config(),
        };
        if (is_2d && !is_w_fabric_writer) {
            writer.scratchpad_bindings.push_back(
                ScratchpadBinding{.scratchpad_spec_name = RECV, .accessor_name = "recv"});
        }
        if (peer.has_value()) {
            const tt::tt_metal::experimental::FabricConnectionsSpecName routes{std::string(name.get()) + "_routes"};
            spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
                .unique_id = routes,
                .targets = fabric_target(*mesh_device, src_fabric_node_id, mesh_device->get_fabric_node_id(*peer)),
                .links = std::move(fabric_links),
            });
            writer.advanced_options.fabric_connection_bindings.push_back(
                tt::tt_metal::experimental::FabricConnectionBinding{
                    .fabric_connections_spec_name = routes, .accessor_name = side});
        }
        spec.kernels.push_back(std::move(writer));
    };

    // The writer's args. Values the same on every core of a kernel are common args; per core only the core's share
    // of the work, its direction and its routes.
    const KernelSpec::RuntimeArgSchema writer_args{
        .runtime_arg_names =
            {"outer_dim_offset_start_id",
             "stick_start_id",
             "outer_dim_size",
             "padding",
             "num_sticks_to_read",
             "neighbor_sem_noc0_x",
             "neighbor_sem_noc0_y",
             "barrier_sem_noc0_x",
             "barrier_sem_noc0_y",
             "is_first_chip",
             "is_last_chip",
             "direction"},
        .common_runtime_arg_names =
            {"input_halo_dim_size",
             "output_halo_dim_size",
             "padding_left",
             "num_sticks_per_halo_dim",
             "use_barrier_sem",
             "num_phase2_signal_targets",
             "w2_h_pad_top",
             "w2_h_in",
             "w2_h_pad_bot",
             "w2_h_out"},
        .runtime_array_args = {{.name = "unicast_route", .size = 2}, {.name = "barrier_mcast_route", .size = 6}},
        .common_runtime_array_args =
            {{.name = "phase2_signal_noc_x", .size = MAX_PHASE2_SIGNAL_TARGETS},
             {.name = "phase2_signal_noc_y", .size = MAX_PHASE2_SIGNAL_TARGETS}},
    };
    // H writers: w2_t_start and w2_t_count are the W writers' per-core work split, unused here.
    KernelSpec::RuntimeArgSchema h_writer_args = writer_args;
    h_writer_args.common_runtime_arg_names.push_back("w2_t_start");
    h_writer_args.common_runtime_arg_names.push_back("w2_t_count");
    // W writers: the H work-split args are unused by the two-pass path, so the same on every core.
    KernelSpec::RuntimeArgSchema w_writer_args = writer_args;
    std::erase_if(w_writer_args.runtime_arg_names, [](const std::string& name) {
        return name == "outer_dim_offset_start_id" || name == "stick_start_id" || name == "num_sticks_to_read";
    });
    w_writer_args.common_runtime_arg_names.insert(
        w_writer_args.common_runtime_arg_names.end(),
        {"outer_dim_offset_start_id", "stick_start_id", "num_sticks_to_read"});
    w_writer_args.runtime_arg_names.push_back("w2_t_start");
    w_writer_args.runtime_arg_names.push_back("w2_t_count");

    // H fabric cores: core {link * 2 + direction, 0}; direction 0 pads left (top) and sends forward, direction 1
    // pads right (bottom) and sends backward.
    const KernelSpecName H_READER{H_READER_KERNEL};
    const KernelSpecName H_WRITER_FWD{H_WRITER_FWD_KERNEL};
    const KernelSpecName H_WRITER_BWD{H_WRITER_BWD_KERNEL};
    std::set<CoreRange> h_fwd_cores;
    std::set<CoreRange> h_bwd_cores;
    Table<NodeCoord, uint32_t> h_fwd_links;
    Table<NodeCoord, uint32_t> h_bwd_links;
    for (uint32_t link = 0; link < num_links; link++) {
        h_fwd_cores.insert(CoreRange(CoreCoord{link * 2, 0}));
        h_bwd_cores.insert(CoreRange(CoreCoord{(link * 2) + 1, 0}));
        h_fwd_links.emplace(CoreCoord{link * 2, 0}, link);
        h_bwd_links.emplace(CoreCoord{(link * 2) + 1, 0}, link);
    }

    KernelSpec h_reader{
        .unique_id = H_READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_async/device/kernels/minimal_default_reader.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT_TENSOR, .accessor_name = "input"}},
        .global_semaphore_bindings = {GlobalSemaphoreBinding{
            .global_semaphore_parameter_name = H_NEIGHBOR, .accessor_name = "neighbor_sem"}},
        .compile_time_args =
            {
                {"is_padding_zeros", static_cast<uint32_t>(is_padding_zeros)},
                {"stick_size", page_size},
                {"use_l1_intermediate", static_cast<uint32_t>(is_2d)},
            },
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"outer_dim_offset_start_id",
                  "stick_start_id",
                  "outer_dim_size",
                  "padding",
                  "num_sticks_to_read",
                  "is_first_chip",
                  "is_last_chip",
                  "direction"},
             .common_runtime_arg_names =
                 {"input_halo_dim_size", "num_sticks_per_halo_dim", "num_l1_recv_sticks_per_row"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    if (is_2d) {
        h_reader.scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = RECV, .accessor_name = "recv"});
    }
    spec.kernels.push_back(std::move(h_reader));
    add_writer(
        H_WRITER_FWD,
        false,
        operation_attributes.ring_size,
        H_NEIGHBOR,
        BARRIER,
        "fwd",
        std::move(h_fwd_links),
        forward_coord,
        h_writer_args);
    add_writer(
        H_WRITER_BWD,
        false,
        operation_attributes.ring_size,
        H_NEIGHBOR,
        BARRIER,
        "bwd",
        std::move(h_bwd_links),
        backward_coord,
        h_writer_args);

    KernelRunArgs h_reader_run_args{.kernel = H_READER};
    h_reader_run_args.common_runtime_arg_values = {
        {"input_halo_dim_size", input_halo_dim_size},
        {"num_sticks_per_halo_dim", num_sticks_per_halo_dim},
        {"num_l1_recv_sticks_per_row", corner_sticks_per_row},
    };
    // For 2D case, H fabric writer uses output row width and W offset
    const uint32_t h_writer_num_sticks_per_halo_dim = is_2d ? output_num_sticks_per_halo_dim : num_sticks_per_halo_dim;
    KernelRunArgs::CommonRuntimeArgValues h_writer_common_args = {
        {"input_halo_dim_size", input_halo_dim_size},
        {"output_halo_dim_size", output_halo_dim_size},
        {"padding_left", operation_attributes.padding_left},
        {"num_sticks_per_halo_dim", h_writer_num_sticks_per_halo_dim},
        {"use_barrier_sem", 1u},
        {"num_phase2_signal_targets", num_w_fabric_cores},
        {"w2_t_start", 0u},
        {"w2_t_count", 0u},
        {"w2_h_pad_top", 0u},
        {"w2_h_in", 0u},
        {"w2_h_pad_bot", 0u},
        {"w2_h_out", 0u},
    };
    KernelRunArgs h_writer_run_args[2] = {{.kernel = H_WRITER_FWD}, {.kernel = H_WRITER_BWD}};
    for (auto& args : h_writer_run_args) {
        args.common_runtime_arg_values = h_writer_common_args;
        args.common_runtime_array_arg_values = {
            {"phase2_signal_noc_x", phase2_signal_noc_x}, {"phase2_signal_noc_y", phase2_signal_noc_y}};
    }

    // Set per-core runtime args for H fabric cores
    uint32_t link_offset_start_id = 0;
    uint32_t writer_link_offset_start_id = 0;  // separate offset for writer (uses output row width)
    for (uint32_t link = 0; link < num_links; link++) {
        uint32_t link_dims_to_read = 0;

        // direction 0 means pad left (top), 1 means pad right (bottom)
        for (uint32_t direction = 0; direction < 2; direction++) {
            CoreCoord core = {(link * 2) + direction, 0};
            CoreCoord opposite_core = {(link * 2) + (1 - direction), 0};
            CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);
            CoreCoord virtual_opposite_core = mesh_device->worker_core_from_logical_core(opposite_core);
            link_dims_to_read = h_core_dims(layout, core.x);
            const uint32_t padding = direction ? operation_attributes.padding_right : operation_attributes.padding_left;
            const uint32_t is_first_chip = direction ? is_last_device : is_first_device;
            const uint32_t is_last_chip = direction ? is_first_device : is_last_device;

            AddRuntimeArgsForNode(
                h_reader_run_args.runtime_arg_values,
                core,
                {
                    {"outer_dim_offset_start_id",
                     (operation_attributes.dim > 0) ? link_offset_start_id * input_halo_dim_size : outer_dim_size - 1},
                    {"stick_start_id", (operation_attributes.dim == 0) ? link_offset_start_id : 0},
                    {"outer_dim_size", (operation_attributes.dim > 0) ? link_dims_to_read : outer_dim_size},
                    {"padding", padding},
                    {"num_sticks_to_read",
                     (operation_attributes.dim == 0) ? link_dims_to_read : num_sticks_per_halo_dim},
                    {"is_first_chip", is_first_chip},
                    {"is_last_chip", is_last_chip},
                    {"direction", direction},
                });

            auto& writer_run_args = h_writer_run_args[direction];
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {
                    {"outer_dim_offset_start_id",
                     (operation_attributes.dim > 0)
                         ? writer_link_offset_start_id * output_halo_dim_size + t_front_pad_stick_offset
                         : outer_dim_size - 1},
                    {"stick_start_id", (operation_attributes.dim == 0) ? link_offset_start_id : writer_stick_start_id},
                    {"outer_dim_size", (operation_attributes.dim > 0) ? link_dims_to_read : outer_dim_size},
                    {"padding", padding},
                    {"num_sticks_to_read",
                     (operation_attributes.dim == 0) ? link_dims_to_read : writer_num_sticks_to_read},
                    {"neighbor_sem_noc0_x", virtual_core.x},
                    {"neighbor_sem_noc0_y", virtual_core.y},
                    {"barrier_sem_noc0_x", virtual_opposite_core.x},
                    {"barrier_sem_noc0_y", virtual_opposite_core.y},
                    {"is_first_chip", is_first_chip},
                    {"is_last_chip", is_last_chip},
                    {"direction", direction},
                });
            const auto& h_unicast_args = direction ? h_unicast_backward_args : h_unicast_forward_args;
            const auto& h_mcast_args = direction ? h_mcast_backward_args : h_mcast_forward_args;
            writer_run_args.runtime_array_arg_values["unicast_route"][core] =
                std::vector<uint32_t>(h_unicast_args.begin(), h_unicast_args.end());
            writer_run_args.runtime_array_arg_values["barrier_mcast_route"][core] =
                std::vector<uint32_t>(h_mcast_args.begin(), h_mcast_args.end());
        }
        if (operation_attributes.dim > 0) {
            link_offset_start_id += (link_dims_to_read * num_sticks_per_halo_dim);
            // Writer offset uses output row width (wider for 2D due to W padding)
            writer_link_offset_start_id += (link_dims_to_read * output_num_sticks_per_halo_dim);
        } else {
            link_offset_start_id += link_dims_to_read;
            writer_link_offset_start_id += link_dims_to_read;
        }
    }
    if (operation_attributes.dim > 0) {
        set_h_shape_args(h_reader_run_args, h_writer_run_args, layout, shape_values);
    }
    run_args.kernel_run_args.push_back(std::move(h_reader_run_args));
    run_args.kernel_run_args.push_back(std::move(h_writer_run_args[0]));
    run_args.kernel_run_args.push_back(std::move(h_writer_run_args[1]));
    spec.work_units.push_back(
        WorkUnitSpec{.name = "h_fwd", .kernels = {H_READER, H_WRITER_FWD}, .target_nodes = CoreRangeSet(h_fwd_cores)});
    spec.work_units.push_back(
        WorkUnitSpec{.name = "h_bwd", .kernels = {H_READER, H_WRITER_BWD}, .target_nodes = CoreRangeSet(h_bwd_cores)});

    // Local copy workers on cores not used by fabric: AllCores - FabricCores
    const CoreRangeSet& local_copy_cores = layout.local_copy_cores;
    if (!local_copy_cores.empty()) {
        const KernelSpecName LOCAL_READER{LOCAL_READER_KERNEL};
        const KernelSpecName LOCAL_WRITER{LOCAL_WRITER_KERNEL};
        spec.kernels.push_back(KernelSpec{
            .unique_id = LOCAL_READER,
            .source =
                "ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_async/device/kernels/local_copy_reader.cpp",
            .dfb_bindings = {DFBBinding{
                .dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER}},
            .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT_TENSOR, .accessor_name = "input"}},
            .compile_time_args = {{"stick_size", page_size}},
            .runtime_arg_schema =
                {.runtime_arg_names = {"total_rows_start", "rows_count"},
                 .common_runtime_arg_names =
                     {"stick_start_id", "input_halo_dim_size", "num_sticks_to_read", "num_sticks_per_halo_dim"}},
            .hw_config = ttnn::create_reader_datamovement_config(),
        });
        spec.kernels.push_back(KernelSpec{
            .unique_id = LOCAL_WRITER,
            .source =
                "ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_async/device/kernels/local_copy_writer.cpp",
            .dfb_bindings = {DFBBinding{
                .dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER}},
            .scratchpad_bindings = {ScratchpadBinding{
                .scratchpad_spec_name = ZERO_STICK, .accessor_name = "zero_stick"}},
            .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT_TENSOR, .accessor_name = "output"}},
            .compile_time_args = {{"stick_size", page_size}},
            .runtime_arg_schema =
                {.runtime_arg_names = {"total_rows_start", "rows_count", "zero_fill_start", "zero_fill_count"},
                 .common_runtime_arg_names =
                     {"stick_start_id",
                      "input_halo_dim_size",
                      "output_halo_dim_size",
                      "padding_left",
                      "num_sticks_to_read",
                      "num_sticks_per_halo_dim",
                      "logical_h",
                      "device_h_offset",
                      "t_front_pad_stick_offset"}},
            .hw_config = ttnn::create_writer_datamovement_config(),
        });
        spec.scratchpads.push_back(ScratchpadSpec{.unique_id = ZERO_STICK, .size_per_node = page_size});
        spec.work_units.push_back(
            WorkUnitSpec{.name = "local", .kernels = {LOCAL_READER, LOCAL_WRITER}, .target_nodes = local_copy_cores});

        KernelRunArgs local_reader_run_args{.kernel = LOCAL_READER};
        local_reader_run_args.common_runtime_arg_values = {
            {"stick_start_id", 0u},
            {"input_halo_dim_size", input_halo_dim_size},
            {"num_sticks_to_read", num_sticks_per_halo_dim},
            {"num_sticks_per_halo_dim", num_sticks_per_halo_dim},
        };
        // device_h_offset = device_index * input_halo_dim_size (starting global index for this device's shard)
        uint32_t mask_device_h_offset =
            (operation_attributes.logical_h > 0) ? (device_index * input_halo_dim_size) : 0u;
        KernelRunArgs local_writer_run_args{.kernel = LOCAL_WRITER};
        local_writer_run_args.common_runtime_arg_values = {
            {"stick_start_id", writer_stick_start_id},
            {"input_halo_dim_size", input_halo_dim_size},
            {"output_halo_dim_size", output_halo_dim_size},
            {"padding_left", operation_attributes.padding_left},
            {"num_sticks_to_read", writer_num_sticks_to_read},
            {"num_sticks_per_halo_dim", output_num_sticks_per_halo_dim},
            {"logical_h", operation_attributes.logical_h},
            {"device_h_offset", mask_device_h_offset},
            {"t_front_pad_stick_offset", t_front_pad_stick_offset},
        };

        // Distribute work evenly across local-copy cores and set per-core runtime args
        set_local_copy_shape_args(
            local_reader_run_args,
            local_writer_run_args,
            corerange_to_cores(local_copy_cores, std::nullopt, /*row_wise=*/true),
            shape_values);
        run_args.kernel_run_args.push_back(std::move(local_reader_run_args));
        run_args.kernel_run_args.push_back(std::move(local_writer_run_args));
    }

    // Phase 2: W fabric kernels (for 2D padding)
    if (is_2d) {
        // H fabric writers signal the barrier after writing H halo to output DRAM.
        // Local copy writers no longer signal (W reader reads interior rows from INPUT, not OUTPUT).
        uint32_t barrier_count = num_h_fabric_cores;

        // W-axis startup barrier: compute ring size, device index, and multicast routes.
        // W writers use this barrier to synchronize with all W-axis devices (same row),
        // ensuring the previous dispatch has completed before sending new fabric data.
        const auto& mesh_view_w = mesh_device->get_view();
        uint32_t w_ring_size =
            (operation_attributes.pad2_cluster_axis.value() == 0) ? mesh_view_w.num_rows() : mesh_view_w.num_cols();
        uint32_t w_device_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(
            tensor_args.input_tensor, mesh_coordinate, operation_attributes.pad2_cluster_axis);
        auto [w_num_targets_forward, w_num_targets_backward] = ::ttnn::ccl::get_forward_backward_line_mcast_distance(
            w_ring_size, w_device_index, operation_attributes.topology, false);
        auto [w_mcast_forward_args, w_mcast_backward_args] = ::ttnn::ccl::get_forward_backward_line_mcast_configuration(
            mesh_coordinate,
            w_forward_coord,
            w_backward_coord,
            w_num_targets_forward,
            w_num_targets_backward,
            mesh_device);
        auto [w_unicast_forward_args, w_unicast_backward_args] =
            ::ttnn::ccl::get_forward_backward_line_unicast_configuration(
                mesh_coordinate, w_forward_coord, w_backward_coord, mesh_device);

        const KernelSpecName W_READER{W_READER_KERNEL};
        const KernelSpecName W_WRITER_FWD{W_WRITER_FWD_KERNEL};
        const KernelSpecName W_WRITER_BWD{W_WRITER_BWD_KERNEL};
        std::set<CoreRange> w_fwd_cores;
        std::set<CoreRange> w_bwd_cores;
        Table<NodeCoord, uint32_t> w_fwd_links;
        Table<NodeCoord, uint32_t> w_bwd_links;
        for (uint32_t w_link = 0; w_link < pad2_num_links; w_link++) {
            w_fwd_cores.insert(CoreRange(w_fabric_logical_cores[w_link * 2]));
            w_bwd_cores.insert(CoreRange(w_fabric_logical_cores[(w_link * 2) + 1]));
            w_fwd_links.emplace(w_fabric_logical_cores[w_link * 2], w_link);
            w_bwd_links.emplace(w_fabric_logical_cores[(w_link * 2) + 1], w_link);
        }

        // Phase 1: reads interior rows from INPUT; Phase 2: reads H-pad rows from OUTPUT.
        spec.kernels.push_back(KernelSpec{
            .unique_id = W_READER,
            .source = "ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_async/device/kernels/phase2_w_reader.cpp",
            .dfb_bindings = {DFBBinding{
                .dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER}},
            .tensor_bindings =
                {
                    TensorBinding{.tensor_parameter_name = OUTPUT_TENSOR, .accessor_name = "output"},
                    TensorBinding{.tensor_parameter_name = INPUT_TENSOR, .accessor_name = "input"},
                },
            .global_semaphore_bindings =
                {
                    GlobalSemaphoreBinding{.global_semaphore_parameter_name = BARRIER, .accessor_name = "barrier_sem"},
                    GlobalSemaphoreBinding{
                        .global_semaphore_parameter_name = W_NEIGHBOR, .accessor_name = "neighbor_sem"},
                },
            .compile_time_args =
                {
                    {"is_padding_zeros", static_cast<uint32_t>(is_padding_zeros)},
                    {"stick_size", page_size},
                },
            .runtime_arg_schema =
                {.runtime_arg_names = {"t_count", "t_start", "padding", "is_first_chip", "is_last_chip", "direction"},
                 .common_runtime_arg_names =
                     {"barrier_count",
                      "output_row_width",
                      "pad2_left",
                      "num_interior_sticks",
                      "h_pad_top",
                      "h_in",
                      "h_pad_bot",
                      "t_front_pad",
                      "logical_h",
                      "device_h_offset"}},
            .hw_config = ttnn::create_reader_datamovement_config(),
        });
        // W writers: Use h_neighbor_semaphore (not barrier_semaphore) for the W startup barrier: the W reader
        // (NCRISC) on the same core uses barrier_semaphore for the Phase 2 barrier.
        add_writer(
            W_WRITER_FWD,
            true,
            w_ring_size,
            W_NEIGHBOR,
            H_NEIGHBOR,
            "fwd",
            std::move(w_fwd_links),
            w_forward_coord,
            w_writer_args);
        add_writer(
            W_WRITER_BWD,
            true,
            w_ring_size,
            W_NEIGHBOR,
            H_NEIGHBOR,
            "bwd",
            std::move(w_bwd_links),
            w_backward_coord,
            w_writer_args);

        // logical_h/device_h_offset mirror the same masking applied in local_copy_writer:
        // rows at global H index >= logical_h must be zeroed in the W exchange too.
        uint32_t w_reader_device_h_offset =
            (operation_attributes.logical_h > 0) ? (device_index * input_halo_dim_size) : 0u;
        KernelRunArgs w_reader_run_args{.kernel = W_READER};
        w_reader_run_args.common_runtime_arg_values = {
            {"barrier_count", barrier_count},
            {"output_row_width", output_num_sticks_per_halo_dim},
            {"pad2_left", operation_attributes.pad2_left},
            {"num_interior_sticks", num_sticks_per_halo_dim},
            {"h_pad_top", operation_attributes.padding_left},
            {"h_in", input_halo_dim_size},
            {"h_pad_bot", operation_attributes.padding_right},
            {"t_front_pad", t_front_pad},
            {"logical_h", operation_attributes.logical_h},
            {"device_h_offset", w_reader_device_h_offset},
        };
        // outer_dim_offset_start_id, stick_start_id and num_sticks_to_read are unused by the W writer's two-pass path.
        KernelRunArgs::CommonRuntimeArgValues w_writer_common_args = {
            {"outer_dim_offset_start_id", 0u},
            {"stick_start_id", 0u},
            {"num_sticks_to_read", 1u},
            {"input_halo_dim_size", input_halo_dim_size},
            {"output_halo_dim_size", output_num_sticks_per_halo_dim},
            {"padding_left", operation_attributes.pad2_left},
            {"num_sticks_per_halo_dim", 1u},
            {"use_barrier_sem", 1u},
            {"num_phase2_signal_targets", 0u},
            {"w2_h_pad_top", operation_attributes.padding_left},
            {"w2_h_in", input_halo_dim_size},
            {"w2_h_pad_bot", operation_attributes.padding_right},
            {"w2_h_out", output_halo_dim_size},
        };
        const std::vector<uint32_t> no_signal_targets(MAX_PHASE2_SIGNAL_TARGETS, 0);
        KernelRunArgs w_writer_run_args[2] = {{.kernel = W_WRITER_FWD}, {.kernel = W_WRITER_BWD}};
        for (auto& args : w_writer_run_args) {
            args.common_runtime_arg_values = w_writer_common_args;
            args.common_runtime_array_arg_values = {
                {"phase2_signal_noc_x", no_signal_targets}, {"phase2_signal_noc_y", no_signal_targets}};
        }

        // Each link handles whole T batches (T-batch-aligned distribution).
        for (uint32_t w_link = 0; w_link < pad2_num_links; w_link++) {
            const auto [w_t_start, w_t_count] = w_link_t_range(operation_attributes, layout, w_link);

            for (uint32_t w_direction = 0; w_direction < 2; w_direction++) {
                uint32_t w_core_idx = (w_link * 2) + w_direction;
                CoreCoord w_core = w_fabric_logical_cores[w_core_idx];
                CoreCoord w_virtual_core = w_fabric_virtual_cores[w_core_idx];
                const uint32_t padding = w_direction ? operation_attributes.pad2_right : operation_attributes.pad2_left;
                const uint32_t is_first_chip = w_direction ? is_last_w_device : is_first_w_device;
                const uint32_t is_last_chip = w_direction ? is_first_w_device : is_last_w_device;

                AddRuntimeArgsForNode(
                    w_reader_run_args.runtime_arg_values,
                    w_core,
                    {
                        {"t_count", w_t_count},
                        {"t_start", w_t_start},
                        {"padding", padding},
                        {"is_first_chip", is_first_chip},
                        {"is_last_chip", is_last_chip},
                        {"direction", w_direction},
                    });

                auto& writer_run_args = w_writer_run_args[w_direction];
                const CoreCoord& w_opposite_virtual_core = w_fabric_virtual_cores[(w_link * 2) + (1 - w_direction)];
                AddRuntimeArgsForNode(
                    writer_run_args.runtime_arg_values,
                    w_core,
                    {
                        {"outer_dim_size", w_t_count * output_halo_dim_size},
                        {"padding", padding},
                        {"neighbor_sem_noc0_x", w_virtual_core.x},
                        {"neighbor_sem_noc0_y", w_virtual_core.y},
                        {"barrier_sem_noc0_x", w_opposite_virtual_core.x},
                        {"barrier_sem_noc0_y", w_opposite_virtual_core.y},
                        {"is_first_chip", is_first_chip},
                        {"is_last_chip", is_last_chip},
                        {"direction", w_direction},
                        {"w2_t_start", w_t_start},
                        {"w2_t_count", w_t_count},
                    });
                // W unicast route args: 1 hop to the W neighbour on 1D, its fabric node on 2D
                const auto& w_unicast_args = w_direction ? w_unicast_backward_args : w_unicast_forward_args;
                const auto& w_mcast_args = w_direction ? w_mcast_backward_args : w_mcast_forward_args;
                writer_run_args.runtime_array_arg_values["unicast_route"][w_core] =
                    std::vector<uint32_t>(w_unicast_args.begin(), w_unicast_args.end());
                writer_run_args.runtime_array_arg_values["barrier_mcast_route"][w_core] =
                    std::vector<uint32_t>(w_mcast_args.begin(), w_mcast_args.end());
            }
        }
        set_w_shape_args(w_reader_run_args, w_writer_run_args, operation_attributes, layout, shape_values);
        run_args.kernel_run_args.push_back(std::move(w_reader_run_args));
        run_args.kernel_run_args.push_back(std::move(w_writer_run_args[0]));
        run_args.kernel_run_args.push_back(std::move(w_writer_run_args[1]));
        spec.work_units.push_back(WorkUnitSpec{
            .name = "w_fwd", .kernels = {W_READER, W_WRITER_FWD}, .target_nodes = CoreRangeSet(w_fwd_cores)});
        spec.work_units.push_back(WorkUnitSpec{
            .name = "w_bwd", .kernels = {W_READER, W_WRITER_BWD}, .target_nodes = CoreRangeSet(w_bwd_cores)});
    }

    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT, .entry_size = page_size, .num_entries = dfb_num_entries, .data_format_metadata = df});
    if (is_2d) {
        ScratchpadSpec recv{.unique_id = RECV, .size_per_node = recv_buf_size};
        // The H reader reads the corner sticks the neighbour's H writer sent; the H writer only takes its address.
        recv.advanced_options.allow_instance_multi_binding = true;
        spec.scratchpads.push_back(std::move(recv));
    }
    // A shape-free program takes tensors of every size of the padded dims. Their row width, and so the page size,
    // is in the program hash.
    const TensorSpecRelaxations relaxations{
        .dynamic_tensor_shape = neighbor_pad_async_is_shape_free(operation_attributes, tensor_args),
        .match_page_size = true};
    spec.tensor_parameters = {
        TensorParameter{.unique_id = INPUT_TENSOR, .spec = input_tensor.tensor_spec(), .relaxations = relaxations},
        TensorParameter{.unique_id = OUTPUT_TENSOR, .spec = output_tensor.tensor_spec(), .relaxations = relaxations},
    };
    spec.global_semaphore_parameters = {
        GlobalSemaphoreParameter{.unique_id = H_NEIGHBOR}, GlobalSemaphoreParameter{.unique_id = BARRIER}};
    if (is_2d) {
        spec.global_semaphore_parameters.push_back(GlobalSemaphoreParameter{.unique_id = W_NEIGHBOR});
    }

    run_args.tensor_args.emplace(INPUT_TENSOR, input_tensor);
    run_args.tensor_args.emplace(OUTPUT_TENSOR, output_tensor);
    run_args.global_semaphore_args.emplace(H_NEIGHBOR, std::cref(operation_attributes.h_neighbor_semaphore));
    run_args.global_semaphore_args.emplace(BARRIER, std::cref(operation_attributes.barrier_semaphore));
    if (is_2d) {
        run_args.global_semaphore_args.emplace(W_NEIGHBOR, std::cref(operation_attributes.w_neighbor_semaphore));
    }

    return {
        .range = ttnn::MeshCoordinateRange(mesh_coordinate),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

bool neighbor_pad_async_is_shape_free(
    const NeighborPadAsyncParams& args, const NeighborPadAsyncInputs& /*tensor_args*/) {
    // The input is never sharded (validated); a sharded output's accessor args
    // would carry its shard shape.
    return args.runtime_shapes && args.dim > 0 && !args.output_mem_config.is_sharded();
}

ttnn::device_operation::MeshWorkloadArtifacts NeighborPadAsyncMeshWorkloadFactory::create_mesh_workload_artifacts(
    const NeighborPadAsyncParams& operation_attributes,
    const NeighborPadAsyncInputs& tensor_args,
    Tensor& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;

    // Synchronize all devices before dispatching neighbor_pad programs.
    // This ensures all previous fabric-initiated writes (from prior ops) have completed.
    auto* mesh_device = tensor_args.input_tensor.device();
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, {});

    const auto coords = tensor_coords.coords();
    artifacts.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        artifacts.programs.push_back(
            CMAKE_UNIQUE_NAMESPACE::build_program_at(operation_attributes, coord, tensor_args, tensor_return_value));
    }
    return artifacts;
}

ProgramRunArgs NeighborPadAsyncMeshWorkloadFactory::override_runtime_arguments(
    const NeighborPadAsyncParams& operation_attributes,
    const NeighborPadAsyncInputs& tensor_args,
    Tensor& tensor_return_value,
    const ttnn::MeshCoordinateRange& range) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    ProgramRunArgs run_args;
    if (neighbor_pad_async_is_shape_free(operation_attributes, tensor_args)) {
        // The program serves every size of the padded dims, so rewrite the args
        // that follow them, through the same functions the builder writes them
        // with. The cores and the rest of the args are the same for every size.
        const Tensor& input_tensor = tensor_args.input_tensor;
        const NeighborPadLayout layout = neighbor_pad_layout(operation_attributes, input_tensor);
        const uint32_t device_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(
            input_tensor, range.start_coord(), operation_attributes.cluster_axis);
        const NeighborPadShapeValues values =
            neighbor_pad_shape_values(operation_attributes, layout, input_tensor, tensor_return_value, device_index);

        KernelRunArgs h_reader{.kernel = KernelSpecName{H_READER_KERNEL}};
        KernelRunArgs h_writers[2] = {
            {.kernel = KernelSpecName{H_WRITER_FWD_KERNEL}}, {.kernel = KernelSpecName{H_WRITER_BWD_KERNEL}}};
        set_h_shape_args(h_reader, h_writers, layout, values);
        run_args.kernel_run_args.push_back(std::move(h_reader));
        run_args.kernel_run_args.push_back(std::move(h_writers[0]));
        run_args.kernel_run_args.push_back(std::move(h_writers[1]));

        if (!layout.local_copy_cores.empty()) {
            KernelRunArgs local_reader{.kernel = KernelSpecName{LOCAL_READER_KERNEL}};
            KernelRunArgs local_writer{.kernel = KernelSpecName{LOCAL_WRITER_KERNEL}};
            set_local_copy_shape_args(
                local_reader,
                local_writer,
                corerange_to_cores(layout.local_copy_cores, std::nullopt, /*row_wise=*/true),
                values);
            run_args.kernel_run_args.push_back(std::move(local_reader));
            run_args.kernel_run_args.push_back(std::move(local_writer));
        }

        if (operation_attributes.pad_dim2.has_value()) {
            KernelRunArgs w_reader{.kernel = KernelSpecName{W_READER_KERNEL}};
            KernelRunArgs w_writers[2] = {
                {.kernel = KernelSpecName{W_WRITER_FWD_KERNEL}}, {.kernel = KernelSpecName{W_WRITER_BWD_KERNEL}}};
            set_w_shape_args(w_reader, w_writers, operation_attributes, layout, values);
            run_args.kernel_run_args.push_back(std::move(w_reader));
            run_args.kernel_run_args.push_back(std::move(w_writers[0]));
            run_args.kernel_run_args.push_back(std::move(w_writers[1]));
        }
    }
    run_args.tensor_args.emplace(TensorParamName{INPUT}, tensor_args.input_tensor.mesh_tensor());
    run_args.tensor_args.emplace(TensorParamName{OUTPUT}, tensor_return_value.mesh_tensor());
    run_args.global_semaphore_args.emplace(
        GlobalSemaphoreParamName{H_NEIGHBOR_SEM}, std::cref(operation_attributes.h_neighbor_semaphore));
    run_args.global_semaphore_args.emplace(
        GlobalSemaphoreParamName{BARRIER_SEM}, std::cref(operation_attributes.barrier_semaphore));
    if (operation_attributes.pad_dim2.has_value()) {
        run_args.global_semaphore_args.emplace(
            GlobalSemaphoreParamName{W_NEIGHBOR_SEM}, std::cref(operation_attributes.w_neighbor_semaphore));
    }
    return run_args;
}

}  // namespace ttnn::experimental::prim
