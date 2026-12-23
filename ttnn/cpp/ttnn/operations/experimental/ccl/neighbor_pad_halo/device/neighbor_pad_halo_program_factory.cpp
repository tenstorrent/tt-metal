// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "neighbor_pad_halo_program_factory.hpp"

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_mux_spec.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <vector>

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

namespace {
// ccl/ is a unity build, so this file's helpers live in a per-source namespace.
namespace CMAKE_UNIQUE_NAMESPACE {

namespace fabric_api = tt::tt_metal::experimental;

constexpr const char* INPUT = "input";
constexpr const char* HALO = "halo";
constexpr const char* PADDED = "padded";
constexpr const char* H_NEIGHBOR_SEM = "h_neighbor";
constexpr const char* W_NEIGHBOR_SEM = "w_neighbor";
constexpr const char* BARRIER_SEM = "barrier";

KernelSpec make_kernel(const KernelSpecName& name, const std::string& file, bool is_reader) {
    return KernelSpec{
        .unique_id = name,
        .source = "ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_halo/device/kernels/" + file,
        .hw_config = is_reader ? ttnn::create_reader_datamovement_config() : ttnn::create_writer_datamovement_config(),
    };
}

// Padded-output mode: copy the interior into the padded output on the free cores of columns >= 1.
void add_interior_copy(
    ProgramSpec& spec,
    ProgramRunArgs& run_args,
    const NpHaloParams& op,
    const MeshTensor& padded,
    uint32_t page_size,
    uint32_t outer_dim_size,
    uint32_t Hd,
    uint32_t Wd,
    CoreCoord compute_grid_size,
    const CoreRangeSet& occupied_cores) {
    TT_FATAL(
        compute_grid_size.x > 1, "NpHalo: the padded output needs a second core column, grid is {}", compute_grid_size);
    const CoreRangeSet copy_cores =
        CoreRangeSet(CoreRange({1, 0}, {compute_grid_size.x - 1, compute_grid_size.y - 1})).subtract(occupied_cores);
    TT_FATAL(!copy_cores.empty(), "NpHalo: the fabric senders leave no core to copy the interior");

    const KernelSpecName INTERIOR_COPY{"interior_copy"};
    const ScratchpadSpecName STAGING{"staging"};
    const TensorParamName PADDED_TENSOR{PADDED};
    constexpr uint32_t batch = 8;  // sticks per barrier batch

    spec.scratchpads.push_back(ScratchpadSpec{.unique_id = STAGING, .size_per_node = batch * page_size});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = PADDED_TENSOR, .spec = padded.tensor_spec()});
    run_args.tensor_args.emplace(PADDED_TENSOR, padded);

    KernelSpec copy = make_kernel(INTERIOR_COPY, "np_fused_scatter_writer.cpp", /*is_reader=*/false);
    copy.scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = STAGING, .accessor_name = "staging"}};
    copy.tensor_bindings = {
        TensorBinding{.tensor_parameter_name = TensorParamName{INPUT}, .accessor_name = "input"},
        TensorBinding{.tensor_parameter_name = PADDED_TENSOR, .accessor_name = "padded"}};
    copy.compile_time_args = {
        {"page_size", page_size},
        {"Hp", Hd + 2 * op.np_padding_h},
        {"Wp", Wd + 2 * op.np_padding_w},
        {"Hd", Hd},
        {"Wd", Wd},
        {"pH", op.np_padding_h},
        {"pW", op.np_padding_w},
        {"batch", batch}};
    copy.runtime_arg_schema = {.runtime_arg_names = {"stick_start", "stick_count"}};
    spec.kernels.push_back(std::move(copy));
    spec.work_units.push_back(
        WorkUnitSpec{.name = "interior_copy", .kernels = {INTERIOR_COPY}, .target_nodes = copy_cores});

    const uint32_t interior_sticks = outer_dim_size * Hd * Wd;
    const uint32_t num_copy_cores = copy_cores.num_cores();
    const uint32_t per_core = (interior_sticks + num_copy_cores - 1) / num_copy_cores;
    KernelRunArgs copy_run_args{.kernel = INTERIOR_COPY};
    uint32_t assigned = 0;
    for (const auto& core : corerange_to_cores(copy_cores)) {
        const uint32_t count = std::min(per_core, interior_sticks - assigned);
        AddRuntimeArgsForNode(
            copy_run_args.runtime_arg_values, core, {{"stick_start", assigned}, {"stick_count", count}});
        assigned += count;
    }
    run_args.kernel_run_args.push_back(std::move(copy_run_args));
}

// The halo exchange of one device. Per (link, direction), one directly connected writer core or several writer cores
// behind a fabric mux send this device's edge sticks into the neighbour's compact halo buffer
// [H-top | H-bottom | W-left | W-right]. The W exchange also forwards the corners, so its readers wait until the H halo
// has landed. Direction 0 sends forward and fills the top / left halo, direction 1 sends backward and fills the
// bottom / right halo.
ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_at(
    const NpHaloParams& op, const ttnn::MeshCoordinate& mesh_coordinate, const NpHaloInputs& tensor_args) {
    const DFBSpecName H_PAD{"h_pad"};
    const DFBSpecName H_SEND{"h_send"};
    const DFBSpecName W_SEND{"w_send"};
    const ScratchpadSpecName RECV{"recv"};
    const TensorParamName INPUT_TENSOR{INPUT};
    const TensorParamName HALO_TENSOR{HALO};
    const GlobalSemaphoreParamName H_NEIGHBOR{H_NEIGHBOR_SEM};
    const GlobalSemaphoreParamName W_NEIGHBOR{W_NEIGHBOR_SEM};
    const GlobalSemaphoreParamName BARRIER{BARRIER_SEM};
    constexpr uint32_t num_directions = 2;

    auto* mesh_device = tensor_args.input_tensor.device();
    const MeshTensor& input = tensor_args.input_tensor.mesh_tensor();
    const MeshTensor& halo = tensor_args.halo_buffer.mesh_tensor();

    auto neighbor = [&](int offset, std::optional<uint32_t> cluster_axis) {
        return ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
            tensor_args.input_tensor, mesh_coordinate, offset, ttnn::ccl::Topology::Linear, cluster_axis);
    };
    // The neighbour each direction sends to
    const std::array<std::optional<MeshCoordinate>, num_directions> h_peer = {
        neighbor(1, op.np_cluster_axis), neighbor(-1, op.np_cluster_axis)};
    const std::array<std::optional<MeshCoordinate>, num_directions> w_peer = {
        neighbor(1, op.np_pad2_cluster_axis), neighbor(-1, op.np_pad2_cluster_axis)};

    // ---------------------------------------------------------------- Shapes (BTHWC)
    const auto& input_shape = tensor_args.input_tensor.padded_shape();
    const uint32_t outer_dim_size = input_shape[0] * input_shape[1];
    // The input is [.., H + 2 * input_pad_h, W + 2 * input_pad_w, C]
    const uint32_t input_frame_rows = input_shape[2];
    const uint32_t input_row_sticks = input_shape[3];
    const uint32_t H_dev = input_frame_rows - 2 * op.input_pad_h;
    const uint32_t W_dev = input_row_sticks - 2 * op.input_pad_w;
    const uint32_t h_total = H_dev + 2 * op.np_padding_h;
    const uint32_t page_size = input.mesh_buffer().aligned_page_size();
    const bool is_padding_zeros = op.padding_mode == "zeros";

    // First pages of the halo buffer's sections
    const uint32_t h_section_sticks = outer_dim_size * op.np_padding_h * W_dev;
    const std::array<uint32_t, num_directions> h_section_base = {0, h_section_sticks};
    const uint32_t w_left_base = 2 * h_section_sticks;
    const std::array<uint32_t, num_directions> w_section_base = {
        w_left_base, w_left_base + outer_dim_size * op.np_pad2_left * h_total};
    const std::array<uint32_t, num_directions> w_padding = {op.np_pad2_left, op.np_pad2_right};

    // ---------------------------------------------------------------- Links
    const auto compute_grid_size = mesh_device->compute_with_storage_grid_size();
    uint32_t num_links = static_cast<uint32_t>(op.np_num_links);
    uint32_t pad2_num_links = static_cast<uint32_t>(op.np_pad2_num_links);
    // Fabric cores live in the first column (y-axis), so bound against compute_grid_size.y.
    if ((num_links + pad2_num_links) * num_directions > compute_grid_size.y) {
        const uint32_t max_total = compute_grid_size.y;
        const uint32_t h_cores = num_links * num_directions;
        pad2_num_links = (max_total > h_cores) ? (max_total - h_cores) / num_directions : 0;
        if (pad2_num_links == 0) {
            pad2_num_links = 1;
            num_links = (max_total - num_directions) / num_directions;
        }
    }

    // ---------------------------------------------------------------- Coalescing and worker counts
    // Sticks on the same DRAM bank share a packet: with zero padding and one halo row (H) or column (W) per side.
    const uint32_t num_dram_banks = mesh_device->allocator()->get_num_banks(BufferType::DRAM);
    const uint32_t fabric_max_payload = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes());
    const uint32_t max_coalesce_sticks = std::min(64u, fabric_max_payload / page_size);
    const bool can_coalesce = is_padding_zeros && max_coalesce_sticks >= 2;
    const uint32_t h_coalesce = (can_coalesce && op.np_padding_h == 1) ? max_coalesce_sticks : 0;
    const uint32_t w_coalesce =
        (can_coalesce && op.np_pad2_left == 1 && op.np_pad2_right == 1) ? max_coalesce_sticks : 0;
    // Without coalescing, the corner sticks go through the receiver's L1, which commits them for the W exchange.
    const bool h_use_l1 = h_coalesce == 0;

    // More workers per (link, direction), behind a fabric mux, for more data per link
    auto workers_for_bytes = [](uint64_t bytes_per_link) -> uint32_t {
        return bytes_per_link > 256u * 1024u ? 4 : (bytes_per_link > 4u * 1024u ? 2 : 1);
    };
    const uint32_t frames_per_link = outer_dim_size / num_links;
    const uint32_t frames_extra = outer_dim_size % num_links;
    const uint32_t num_h_workers =
        (h_coalesce > 0 && frames_per_link >= 2)
            ? workers_for_bytes(static_cast<uint64_t>(h_section_sticks) * page_size / num_links)
            : 1;
    const bool use_h_mux = num_h_workers > 1;

    const uint32_t w_rows = outer_dim_size * h_total;
    const uint32_t w_rows_per_link = w_rows / pad2_num_links;
    const uint32_t w_rows_extra = w_rows % pad2_num_links;
    // Each worker gets whole bank-count rows, so there are at most this many workers with rows.
    const uint32_t w_units_per_link = std::max(1u, w_rows_per_link / num_dram_banks);
    const uint32_t num_w_workers =
        (w_coalesce > 0)
            ? std::min(
                  w_units_per_link,
                  workers_for_bytes(static_cast<uint64_t>(w_rows) * op.np_pad2_left * page_size / pad2_num_links))
            : 1;
    const bool use_w_mux = num_w_workers > 1;

    // ---------------------------------------------------------------- Cores
    // Direct writers: column 0, the H cores then the W cores. Mux paths, one row per (link, direction): a mux column
    // followed by its worker columns, W first.
    const uint32_t w_mux_col = 1;
    const uint32_t h_mux_col = use_w_mux ? (w_mux_col + 1 + num_w_workers) : 1;
    auto h_core = [&](uint32_t link, uint32_t direction, uint32_t worker) -> CoreCoord {
        const uint32_t row = link * num_directions + direction;
        return use_h_mux ? CoreCoord{h_mux_col + 1 + worker, row} : CoreCoord{0, row};
    };
    auto w_core = [&](uint32_t link, uint32_t direction, uint32_t worker) -> CoreCoord {
        const uint32_t row = link * num_directions + direction;
        return use_w_mux ? CoreCoord{w_mux_col + 1 + worker, row} : CoreCoord{0, num_links * num_directions + row};
    };
    const uint32_t num_h_cores = num_links * num_directions * num_h_workers;
    const uint32_t num_w_cores = pad2_num_links * num_directions * num_w_workers;

    // The W readers, which every H core releases
    std::vector<uint32_t> w_reader_noc_x;
    std::vector<uint32_t> w_reader_noc_y;
    for (uint32_t link = 0; link < pad2_num_links; link++) {
        for (uint32_t direction = 0; direction < num_directions; direction++) {
            for (uint32_t worker = 0; worker < num_w_workers; worker++) {
                const auto virtual_core = mesh_device->worker_core_from_logical_core(w_core(link, direction, worker));
                w_reader_noc_x.push_back(virtual_core.x);
                w_reader_noc_y.push_back(virtual_core.y);
            }
        }
    }

    const auto src_fabric_node_id = mesh_device->get_fabric_node_id(mesh_coordinate);

    const auto data_format = datatype_to_dataformat_converter(tensor_args.input_tensor.dtype());
    ProgramSpec spec{
        .name = "neighbor_pad_halo",
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT_TENSOR, .spec = input.tensor_spec()},
                TensorParameter{.unique_id = HALO_TENSOR, .spec = halo.tensor_spec()},
            },
        .global_semaphore_parameters =
            {
                GlobalSemaphoreParameter{.unique_id = H_NEIGHBOR},
                GlobalSemaphoreParameter{.unique_id = W_NEIGHBOR},
                GlobalSemaphoreParameter{.unique_id = BARRIER},
            },
    };
    ProgramRunArgs run_args;
    CoreRangeSet occupied_cores;

    // Put a mux for (link, direction) on `mux_core` and make the workers of `writer` its clients.
    auto bind_mux = [&](KernelSpec& writer,
                        const CoreCoord& mux_core,
                        const MeshCoordinate& peer,
                        uint32_t link,
                        const CoreCoord& termination_master) {
        const fabric_api::FabricMuxSpecName mux_name{writer.unique_id.get() + "_mux"};
        spec.advanced_options.fabric_muxes.push_back(fabric_api::FabricMuxSpec{
            .unique_id = mux_name,
            .node = mux_core,
            .target = ttnn::operations::ccl::common::get_fabric_target(
                *mesh_device, src_fabric_node_id, mesh_device->get_fabric_node_id(peer)),
            .link = link,
            .num_buffers_per_client = 4,  // the measured 2x4 sweet spot
            .version_specific_config = fabric_api::FabricMuxSpecV1Config{
                .noc = NOC::NOC_0, .termination_master = {.kernel = writer.unique_id, .node = termination_master}}});
        writer.advanced_options.fabric_mux_bindings.push_back(
            fabric_api::FabricMuxBinding{.fabric_mux_spec_name = mux_name, .accessor_name = "mux"});
        writer.compiler_options.defines.emplace("HAS_MUX", "1");
        occupied_cores = occupied_cores.merge(CoreRangeSet(CoreRange(mux_core)));
    };
    // Connect `writer`, on one core per link, to `peer`.
    auto bind_connection =
        [&](KernelSpec& writer, const MeshCoordinate& peer, uint32_t direction, Table<NodeCoord, uint32_t> links) {
            const fabric_api::FabricConnectionsSpecName routes{writer.unique_id.get() + "_routes"};
            spec.advanced_options.fabric_connections.push_back(fabric_api::FabricConnectionsSpec{
                .unique_id = routes,
                .targets = ttnn::operations::ccl::common::get_fabric_targets(
                    *mesh_device, src_fabric_node_id, {mesh_device->get_fabric_node_id(peer)}),
                .links = std::move(links)});
            writer.advanced_options.fabric_connection_bindings.push_back(fabric_api::FabricConnectionBinding{
                .fabric_connections_spec_name = routes, .accessor_name = direction ? "bwd" : "fwd"});
        };

    // ---------------------------------------------------------------- H exchange
    constexpr uint32_t pad_dfb_entries = 2;
    const uint32_t corner_sticks_per_row = std::min(op.np_pad2_left + op.np_pad2_right, W_dev);
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = H_PAD,
        .entry_size = page_size,
        .num_entries = pad_dfb_entries,
        .data_format_metadata = data_format});
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = H_SEND,
        .entry_size = page_size,
        .num_entries = (use_h_mux ? 4 : 2) * W_dev,
        .data_format_metadata = data_format});
    if (h_use_l1) {
        // Holds the corner sticks of all frames of a core: the neighbour does not wait for them to be committed.
        const uint32_t max_frames_per_core = frames_per_link + (frames_extra > 0 ? 1 : 0);
        const uint32_t recv_sticks = std::max(1u, max_frames_per_core * op.np_padding_h * corner_sticks_per_row);
        ScratchpadSpec recv{.unique_id = RECV, .size_per_node = recv_sticks * page_size};
        recv.advanced_options.allow_instance_multi_binding = true;
        spec.scratchpads.push_back(std::move(recv));
    }

    const KernelSpecName H_READER{"h_reader"};
    KernelSpec h_reader = make_kernel(H_READER, "np_h_reader.cpp", /*is_reader=*/true);
    h_reader.dfb_bindings = {ProducerOf(H_PAD, "pad"), ProducerOf(H_SEND, "send")};
    h_reader.tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT_TENSOR, .accessor_name = "input"}};
    h_reader.global_semaphore_bindings = {
        GlobalSemaphoreBinding{.global_semaphore_parameter_name = H_NEIGHBOR, .accessor_name = "neighbor_sem"}};
    h_reader.compile_time_args = {
        {"is_padding_zeros", static_cast<uint32_t>(is_padding_zeros)},
        {"stick_size", page_size},
        {"use_l1_intermediate", static_cast<uint32_t>(h_use_l1)},
        {"coalesce", h_coalesce},
        {"num_dram_banks", num_dram_banks}};
    h_reader.runtime_arg_schema = {
        .runtime_arg_names =
            {"outer_dim_offset_start_id", "outer_dim_size", "is_first_chip", "is_last_chip", "direction"},
        .common_runtime_arg_names = {
            "input_halo_dim_size",
            "num_sticks_to_read",
            "padding",
            "input_row_sticks",
            "input_frame_rows",
            "stick_start_id",
            "num_l1_recv_sticks_per_row"}};
    KernelRunArgs h_reader_run_args{.kernel = H_READER};
    h_reader_run_args.common_runtime_arg_values = {
        {"input_halo_dim_size", H_dev},
        {"num_sticks_to_read", W_dev},
        {"padding", op.np_padding_h},
        {"input_row_sticks", input_row_sticks},
        {"input_frame_rows", input_frame_rows},
        {"stick_start_id", op.input_pad_h * input_row_sticks + op.input_pad_w},
        {"num_l1_recv_sticks_per_row", corner_sticks_per_row}};

    // The kernel after which a core's incoming H halo is in DRAM releases the W readers: the writer when it commits the
    // corners from L1, else the reader.
    auto release_w_readers = [&](KernelSpec& kernel, KernelRunArgs& kernel_run_args) {
        kernel.compiler_options.defines.emplace("SIGNAL_W_READERS", "1");
        kernel.compile_time_args.emplace("num_w_readers", num_w_cores);
        kernel.runtime_arg_schema.common_runtime_array_args = {
            {.name = "w_reader_noc_x", .size = num_w_cores}, {.name = "w_reader_noc_y", .size = num_w_cores}};
        kernel_run_args.common_runtime_array_arg_values = {
            {"w_reader_noc_x", w_reader_noc_x}, {"w_reader_noc_y", w_reader_noc_y}};
    };
    if (h_use_l1) {
        h_reader.scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = RECV, .accessor_name = "recv"}};
    } else {
        release_w_readers(h_reader, h_reader_run_args);
        h_reader.global_semaphore_bindings.push_back(
            GlobalSemaphoreBinding{.global_semaphore_parameter_name = BARRIER, .accessor_name = "barrier_sem"});
        h_reader.compile_time_args.emplace("pad_dfb_entries", pad_dfb_entries);
    }

    // Frames {first, count} of a worker: the link's frames, split evenly over its workers
    auto h_worker_frames = [&](uint32_t link, uint32_t worker) -> std::pair<uint32_t, uint32_t> {
        const uint32_t link_first_frame = link * frames_per_link + std::min(link, frames_extra);
        const uint32_t link_frames = frames_per_link + (link < frames_extra ? 1 : 0);
        const uint32_t frames_per_worker = link_frames / num_h_workers;
        const uint32_t worker_extra = link_frames % num_h_workers;
        return {
            link_first_frame + worker * frames_per_worker + std::min(worker, worker_extra),
            frames_per_worker + (worker < worker_extra ? 1 : 0)};
    };
    for (uint32_t link = 0; link < num_links; link++) {
        for (uint32_t direction = 0; direction < num_directions; direction++) {
            for (uint32_t worker = 0; worker < num_h_workers; worker++) {
                const auto [first_frame, num_frames] = h_worker_frames(link, worker);
                AddRuntimeArgsForNode(
                    h_reader_run_args.runtime_arg_values,
                    h_core(link, direction, worker),
                    {{"outer_dim_offset_start_id", first_frame * input_frame_rows * input_row_sticks},
                     {"outer_dim_size", num_frames},
                     {"is_first_chip", static_cast<uint32_t>(!h_peer[1 - direction].has_value())},
                     {"is_last_chip", static_cast<uint32_t>(!h_peer[direction].has_value())},
                     {"direction", direction}});
            }
        }
    }
    spec.kernels.push_back(std::move(h_reader));

    if (use_h_mux) {
        for (uint32_t link = 0; link < num_links; link++) {
            for (uint32_t direction = 0; direction < num_directions; direction++) {
                const KernelSpecName writer_name{fmt::format("h_mux_writer_l{}_d{}", link, direction)};
                KernelSpec writer = make_kernel(writer_name, "np_h_mux_writer.cpp", /*is_reader=*/false);
                writer.dfb_bindings = {ConsumerOf(H_PAD, "pad"), ConsumerOf(H_SEND, "send")};
                writer.tensor_bindings = {TensorBinding{.tensor_parameter_name = HALO_TENSOR, .accessor_name = "halo"}};
                writer.global_semaphore_bindings = {GlobalSemaphoreBinding{
                    .global_semaphore_parameter_name = H_NEIGHBOR, .accessor_name = "neighbor_sem"}};
                writer.compile_time_args = {
                    {"stick_size", page_size}, {"coalesce", h_coalesce}, {"num_dram_banks", num_dram_banks}};
                writer.runtime_arg_schema = {
                    .runtime_arg_names = {"h_base", "outer_dim_count", "same_dir_noc_x", "same_dir_noc_y"},
                    .common_runtime_arg_names = {"padding", "row_sticks", "is_first_chip"}};
                KernelRunArgs writer_run_args{.kernel = writer_name};
                writer_run_args.common_runtime_arg_values = {
                    {"padding", op.np_padding_h},
                    {"row_sticks", W_dev},
                    {"is_first_chip", static_cast<uint32_t>(!h_peer[1 - direction].has_value())}};
                for (uint32_t worker = 0; worker < num_h_workers; worker++) {
                    const auto [first_frame, num_frames] = h_worker_frames(link, worker);
                    const auto core = h_core(link, direction, worker);
                    const auto virtual_core = mesh_device->worker_core_from_logical_core(core);
                    AddRuntimeArgsForNode(
                        writer_run_args.runtime_arg_values,
                        core,
                        {{"h_base", h_section_base[direction] + first_frame * op.np_padding_h * W_dev},
                         {"outer_dim_count", num_frames},
                         {"same_dir_noc_x", virtual_core.x},
                         {"same_dir_noc_y", virtual_core.y}});
                }
                const auto first_core = h_core(link, direction, 0);
                const CoreRangeSet worker_cores(CoreRange(first_core, h_core(link, direction, num_h_workers - 1)));
                if (h_peer[direction].has_value()) {
                    bind_mux(writer, CoreCoord{h_mux_col, first_core.y}, *h_peer[direction], link, first_core);
                }
                occupied_cores = occupied_cores.merge(worker_cores);
                spec.work_units.push_back(WorkUnitSpec{
                    .name = writer_name.get(), .kernels = {H_READER, writer_name}, .target_nodes = worker_cores});
                spec.kernels.push_back(std::move(writer));
                run_args.kernel_run_args.push_back(std::move(writer_run_args));
            }
        }
    } else {
        const uint32_t device_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(
            tensor_args.input_tensor, mesh_coordinate, op.np_cluster_axis);
        const auto [unicast_forward, unicast_backward] = ::ttnn::ccl::get_forward_backward_line_unicast_configuration(
            mesh_coordinate, h_peer[0], h_peer[1], mesh_device);
        const auto [num_targets_forward, num_targets_backward] =
            ::ttnn::ccl::get_forward_backward_line_mcast_distance(op.np_ring_size, device_index, op.np_topology, false);
        const auto [mcast_forward, mcast_backward] = ::ttnn::ccl::get_forward_backward_line_mcast_configuration(
            mesh_coordinate, h_peer[0], h_peer[1], num_targets_forward, num_targets_backward, mesh_device);

        for (uint32_t direction = 0; direction < num_directions; direction++) {
            const KernelSpecName writer_name{direction ? "h_writer_bwd" : "h_writer_fwd"};
            const auto& unicast_route = direction ? unicast_backward : unicast_forward;
            const auto& mcast_route = direction ? mcast_backward : mcast_forward;
            KernelSpec writer = make_kernel(writer_name, "np_h_writer.cpp", /*is_reader=*/false);
            writer.dfb_bindings = {ConsumerOf(H_PAD, "pad"), ConsumerOf(H_SEND, "send")};
            writer.tensor_bindings = {TensorBinding{.tensor_parameter_name = HALO_TENSOR, .accessor_name = "halo"}};
            writer.global_semaphore_bindings = {
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = H_NEIGHBOR, .accessor_name = "neighbor_sem"},
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = BARRIER, .accessor_name = "barrier_sem"}};
            writer.compile_time_args = {
                {"is_padding_zeros", static_cast<uint32_t>(is_padding_zeros)},
                {"stick_size", page_size},
                {"use_l1_intermediate", static_cast<uint32_t>(h_use_l1)},
                {"ring_size", op.np_ring_size},
                {"direction", direction},
                {"corner_first", static_cast<uint32_t>(op.np_padding_h == 1)},
                {"coalesce", h_coalesce},
                {"num_dram_banks", num_dram_banks}};
            writer.runtime_arg_schema = {
                .runtime_arg_names =
                    {"outer_dim_offset_start_id",
                     "outer_dim_size",
                     "same_dir_noc_x",
                     "same_dir_noc_y",
                     "opposite_dir_noc_x",
                     "opposite_dir_noc_y"},
                .common_runtime_arg_names = {
                    "padding",
                    "pad2_left",
                    "pad2_right",
                    "row_sticks",
                    "is_first_chip",
                    "is_last_chip",
                    "unicast_dst_mesh_id",
                    "unicast_dst_chip_id",
                    "mcast_dst_mesh_id",
                    "mcast_dst_chip_id",
                    "mcast_e_num_hops",
                    "mcast_w_num_hops",
                    "mcast_n_num_hops",
                    "mcast_s_num_hops"}};
            KernelRunArgs writer_run_args{.kernel = writer_name};
            writer_run_args.common_runtime_arg_values = {
                {"padding", op.np_padding_h},
                {"pad2_left", op.np_pad2_left},
                {"pad2_right", op.np_pad2_right},
                {"row_sticks", W_dev},
                {"is_first_chip", static_cast<uint32_t>(!h_peer[1 - direction].has_value())},
                {"is_last_chip", static_cast<uint32_t>(!h_peer[direction].has_value())},
                {"unicast_dst_mesh_id", unicast_route[0]},
                {"unicast_dst_chip_id", unicast_route[1]},
                {"mcast_dst_mesh_id", mcast_route[0]},
                {"mcast_dst_chip_id", mcast_route[1]},
                {"mcast_e_num_hops", mcast_route[2]},
                {"mcast_w_num_hops", mcast_route[3]},
                {"mcast_n_num_hops", mcast_route[4]},
                {"mcast_s_num_hops", mcast_route[5]}};
            if (h_use_l1) {
                writer.scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = RECV, .accessor_name = "recv"}};
                release_w_readers(writer, writer_run_args);
            }

            std::vector<CoreRange> cores;
            Table<NodeCoord, uint32_t> links;
            for (uint32_t link = 0; link < num_links; link++) {
                const auto [first_frame, num_frames] = h_worker_frames(link, 0);
                const auto core = h_core(link, direction, 0);
                const auto virtual_core = mesh_device->worker_core_from_logical_core(core);
                const auto opposite_core = mesh_device->worker_core_from_logical_core(h_core(link, 1 - direction, 0));
                AddRuntimeArgsForNode(
                    writer_run_args.runtime_arg_values,
                    core,
                    {{"outer_dim_offset_start_id", h_section_base[direction] + first_frame * op.np_padding_h * W_dev},
                     {"outer_dim_size", num_frames},
                     {"same_dir_noc_x", virtual_core.x},
                     {"same_dir_noc_y", virtual_core.y},
                     {"opposite_dir_noc_x", opposite_core.x},
                     {"opposite_dir_noc_y", opposite_core.y}});
                cores.emplace_back(core);
                links.emplace(core, link);
            }
            if (h_peer[direction].has_value()) {
                bind_connection(writer, *h_peer[direction], direction, std::move(links));
            }
            spec.work_units.push_back(WorkUnitSpec{
                .name = writer_name.get(), .kernels = {H_READER, writer_name}, .target_nodes = CoreRangeSet(cores)});
            spec.kernels.push_back(std::move(writer));
            run_args.kernel_run_args.push_back(std::move(writer_run_args));
        }
    }
    run_args.kernel_run_args.push_back(std::move(h_reader_run_args));

    // ---------------------------------------------------------------- W exchange
    // Deep enough to double-buffer a coalesced group, or a stick
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = W_SEND,
        .entry_size = page_size,
        .num_entries = (use_w_mux ? 16 : 2) * std::max(1u, w_coalesce),
        .data_format_metadata = data_format});

    const KernelSpecName W_READER{"w_reader"};
    KernelSpec w_reader = make_kernel(W_READER, "np_phase2_w_reader.cpp", /*is_reader=*/true);
    w_reader.dfb_bindings = {ProducerOf(W_SEND, "send")};
    w_reader.tensor_bindings = {
        TensorBinding{.tensor_parameter_name = INPUT_TENSOR, .accessor_name = "input"},
        TensorBinding{.tensor_parameter_name = HALO_TENSOR, .accessor_name = "halo"}};
    w_reader.global_semaphore_bindings = {
        GlobalSemaphoreBinding{.global_semaphore_parameter_name = BARRIER, .accessor_name = "barrier_sem"},
        GlobalSemaphoreBinding{.global_semaphore_parameter_name = W_NEIGHBOR, .accessor_name = "neighbor_sem"}};
    w_reader.compile_time_args = {
        {"is_padding_zeros", static_cast<uint32_t>(is_padding_zeros)},
        {"stick_size", page_size},
        {"coalesce", w_coalesce},
        {"mux_mode", static_cast<uint32_t>(use_w_mux)},
        {"num_dram_banks", num_dram_banks}};
    w_reader.runtime_arg_schema = {
        .runtime_arg_names =
            {"outer_dim_size", "outer_dim_start", "padding", "is_first_chip", "is_last_chip", "direction"},
        .common_runtime_arg_names = {
            "barrier_count",
            "num_interior_sticks",
            "input_halo_dim_size",
            "padding_h",
            "h_halo_hbot_base",
            "input_pad_h",
            "input_pad_w"}};
    KernelRunArgs w_reader_run_args{.kernel = W_READER};
    w_reader_run_args.common_runtime_arg_values = {
        {"barrier_count", num_h_cores},
        {"num_interior_sticks", W_dev},
        {"input_halo_dim_size", H_dev},
        {"padding_h", op.np_padding_h},
        {"h_halo_hbot_base", h_section_base[1]},
        {"input_pad_h", op.input_pad_h},
        {"input_pad_w", op.input_pad_w}};
    // Rows of a worker: whole bank-count rows, with the rest of the link's rows on its last worker
    auto w_worker_rows = [&](uint32_t link, uint32_t worker) -> std::pair<uint32_t, uint32_t> {
        const uint32_t link_rows = w_rows_per_link + (link < w_rows_extra ? 1 : 0);
        const uint32_t rows_per_worker = link_rows / num_dram_banks / num_w_workers * num_dram_banks;
        const uint32_t first_row = link * w_rows_per_link + std::min(link, w_rows_extra) + worker * rows_per_worker;
        return {first_row, worker + 1 == num_w_workers ? link_rows - worker * rows_per_worker : rows_per_worker};
    };
    for (uint32_t link = 0; link < pad2_num_links; link++) {
        for (uint32_t direction = 0; direction < num_directions; direction++) {
            for (uint32_t worker = 0; worker < num_w_workers; worker++) {
                const auto [first_row, num_rows] = w_worker_rows(link, worker);
                AddRuntimeArgsForNode(
                    w_reader_run_args.runtime_arg_values,
                    w_core(link, direction, worker),
                    {{"outer_dim_size", num_rows},
                     {"outer_dim_start", first_row},
                     {"padding", w_padding[direction]},
                     {"is_first_chip", static_cast<uint32_t>(!w_peer[1 - direction].has_value())},
                     {"is_last_chip", static_cast<uint32_t>(!w_peer[direction].has_value())},
                     {"direction", direction}});
            }
        }
    }
    spec.kernels.push_back(std::move(w_reader));
    run_args.kernel_run_args.push_back(std::move(w_reader_run_args));

    if (use_w_mux) {
        for (uint32_t link = 0; link < pad2_num_links; link++) {
            for (uint32_t direction = 0; direction < num_directions; direction++) {
                const KernelSpecName writer_name{fmt::format("w_mux_writer_l{}_d{}", link, direction)};
                KernelSpec writer = make_kernel(writer_name, "np_w_mux_writer.cpp", /*is_reader=*/false);
                writer.dfb_bindings = {ConsumerOf(W_SEND, "send")};
                writer.tensor_bindings = {TensorBinding{.tensor_parameter_name = HALO_TENSOR, .accessor_name = "halo"}};
                writer.global_semaphore_bindings = {GlobalSemaphoreBinding{
                    .global_semaphore_parameter_name = W_NEIGHBOR, .accessor_name = "neighbor_sem"}};
                writer.compile_time_args = {
                    {"stick_size", page_size}, {"coalesce", w_coalesce}, {"num_dram_banks", num_dram_banks}};
                writer.runtime_arg_schema = {
                    .runtime_arg_names = {"base", "outer_dim_size", "same_dir_noc_x", "same_dir_noc_y"}};
                KernelRunArgs writer_run_args{.kernel = writer_name};
                for (uint32_t worker = 0; worker < num_w_workers; worker++) {
                    const auto core = w_core(link, direction, worker);
                    const auto virtual_core = mesh_device->worker_core_from_logical_core(core);
                    const auto [first_row, num_rows] = w_worker_rows(link, worker);
                    AddRuntimeArgsForNode(
                        writer_run_args.runtime_arg_values,
                        core,
                        {{"base", w_section_base[direction] + first_row * w_padding[direction]},
                         {"outer_dim_size", num_rows},
                         {"same_dir_noc_x", virtual_core.x},
                         {"same_dir_noc_y", virtual_core.y}});
                }
                const auto first_core = w_core(link, direction, 0);
                const CoreRangeSet worker_cores(CoreRange(first_core, w_core(link, direction, num_w_workers - 1)));
                if (w_peer[direction].has_value()) {
                    bind_mux(writer, CoreCoord{w_mux_col, first_core.y}, *w_peer[direction], link, first_core);
                }
                occupied_cores = occupied_cores.merge(worker_cores);
                spec.work_units.push_back(WorkUnitSpec{
                    .name = writer_name.get(), .kernels = {W_READER, writer_name}, .target_nodes = worker_cores});
                spec.kernels.push_back(std::move(writer));
                run_args.kernel_run_args.push_back(std::move(writer_run_args));
            }
        }
    } else {
        const auto [unicast_forward, unicast_backward] = ::ttnn::ccl::get_forward_backward_line_unicast_configuration(
            mesh_coordinate, w_peer[0], w_peer[1], mesh_device);
        for (uint32_t direction = 0; direction < num_directions; direction++) {
            const KernelSpecName writer_name{direction ? "w_writer_bwd" : "w_writer_fwd"};
            const auto& unicast_route = direction ? unicast_backward : unicast_forward;
            KernelSpec writer = make_kernel(writer_name, "np_w_writer.cpp", /*is_reader=*/false);
            writer.dfb_bindings = {ConsumerOf(W_SEND, "send")};
            writer.tensor_bindings = {TensorBinding{.tensor_parameter_name = HALO_TENSOR, .accessor_name = "halo"}};
            // The W cores do not take part in the H exchange, so its semaphore serves their startup barrier.
            writer.global_semaphore_bindings = {
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = W_NEIGHBOR, .accessor_name = "neighbor_sem"},
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = H_NEIGHBOR, .accessor_name = "startup_sem"}};
            writer.compile_time_args = {
                {"stick_size", page_size},
                {"direction", direction},
                {"coalesce", w_coalesce},
                {"num_dram_banks", num_dram_banks}};
            writer.runtime_arg_schema = {
                .runtime_arg_names =
                    {"base",
                     "outer_dim_size",
                     "same_dir_noc_x",
                     "same_dir_noc_y",
                     "opposite_dir_noc_x",
                     "opposite_dir_noc_y"},
                .common_runtime_arg_names = {
                    "input_halo_dim_size",
                    "padding_h",
                    "padding",
                    "is_first_chip",
                    "is_last_chip",
                    "unicast_dst_mesh_id",
                    "unicast_dst_chip_id"}};
            KernelRunArgs writer_run_args{.kernel = writer_name};
            writer_run_args.common_runtime_arg_values = {
                {"input_halo_dim_size", H_dev},
                {"padding_h", op.np_padding_h},
                {"padding", w_padding[direction]},
                {"is_first_chip", static_cast<uint32_t>(!w_peer[1 - direction].has_value())},
                {"is_last_chip", static_cast<uint32_t>(!w_peer[direction].has_value())},
                {"unicast_dst_mesh_id", unicast_route[0]},
                {"unicast_dst_chip_id", unicast_route[1]}};

            std::vector<CoreRange> cores;
            Table<NodeCoord, uint32_t> links;
            for (uint32_t link = 0; link < pad2_num_links; link++) {
                const auto core = w_core(link, direction, 0);
                const auto virtual_core = mesh_device->worker_core_from_logical_core(core);
                const auto opposite_core = mesh_device->worker_core_from_logical_core(w_core(link, 1 - direction, 0));
                const auto [first_row, num_rows] = w_worker_rows(link, 0);
                AddRuntimeArgsForNode(
                    writer_run_args.runtime_arg_values,
                    core,
                    {{"base", w_section_base[direction] + first_row * w_padding[direction]},
                     {"outer_dim_size", num_rows},
                     {"same_dir_noc_x", virtual_core.x},
                     {"same_dir_noc_y", virtual_core.y},
                     {"opposite_dir_noc_x", opposite_core.x},
                     {"opposite_dir_noc_y", opposite_core.y}});
                cores.emplace_back(core);
                links.emplace(core, link);
            }
            if (w_peer[direction].has_value()) {
                bind_connection(writer, *w_peer[direction], direction, std::move(links));
            }
            spec.work_units.push_back(WorkUnitSpec{
                .name = writer_name.get(), .kernels = {W_READER, writer_name}, .target_nodes = CoreRangeSet(cores)});
            spec.kernels.push_back(std::move(writer));
            run_args.kernel_run_args.push_back(std::move(writer_run_args));
        }
    }

    run_args.tensor_args.emplace(INPUT_TENSOR, input);
    run_args.tensor_args.emplace(HALO_TENSOR, halo);
    run_args.global_semaphore_args.emplace(H_NEIGHBOR, std::cref(op.h_neighbor_semaphore));
    run_args.global_semaphore_args.emplace(W_NEIGHBOR, std::cref(op.w_neighbor_semaphore));
    run_args.global_semaphore_args.emplace(BARRIER, std::cref(op.barrier_semaphore));

    if (op.output_padded) {
        add_interior_copy(
            spec,
            run_args,
            op,
            tensor_args.padded_output.value().mesh_tensor(),
            page_size,
            outer_dim_size,
            H_dev,
            W_dev,
            compute_grid_size,
            occupied_cores);
    }

    return {
        .range = ttnn::MeshCoordinateRange(mesh_coordinate),
        .spec = std::move(spec),
        .run_params = std::move(run_args)};
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts NpHaloMeshWorkloadFactory::create_mesh_workload_artifacts(
    const NpHaloParams& operation_attributes,
    const NpHaloInputs& tensor_args,
    Tensor& /*tensor_return_value*/,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    // Synchronize before dispatching programs.
    tt::tt_metal::distributed::Synchronize(*tensor_args.input_tensor.device(), std::nullopt, {});

    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    const auto coords = tensor_coords.coords();
    artifacts.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        artifacts.programs.push_back(
            CMAKE_UNIQUE_NAMESPACE::build_program_at(operation_attributes, coord, tensor_args));
    }
    return artifacts;
}

ProgramRunArgs NpHaloMeshWorkloadFactory::override_runtime_arguments(
    const NpHaloParams& operation_attributes,
    const NpHaloInputs& tensor_args,
    Tensor& /*tensor_return_value*/,
    const ttnn::MeshCoordinateRange& /*range*/) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    ProgramRunArgs run_args;
    run_args.tensor_args.emplace(TensorParamName{INPUT}, tensor_args.input_tensor.mesh_tensor());
    run_args.tensor_args.emplace(TensorParamName{HALO}, tensor_args.halo_buffer.mesh_tensor());
    if (operation_attributes.output_padded) {
        run_args.tensor_args.emplace(TensorParamName{PADDED}, tensor_args.padded_output.value().mesh_tensor());
    }
    run_args.global_semaphore_args.emplace(
        GlobalSemaphoreParamName{H_NEIGHBOR_SEM}, std::cref(operation_attributes.h_neighbor_semaphore));
    run_args.global_semaphore_args.emplace(
        GlobalSemaphoreParamName{W_NEIGHBOR_SEM}, std::cref(operation_attributes.w_neighbor_semaphore));
    run_args.global_semaphore_args.emplace(
        GlobalSemaphoreParamName{BARRIER_SEM}, std::cref(operation_attributes.barrier_semaphore));
    return run_args;
}

}  // namespace ttnn::experimental::prim
