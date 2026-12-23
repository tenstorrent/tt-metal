// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "neighbor_pad_halo_program_factory.hpp"

// NP fabric includes
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/shared_with_host/hetergeneous_data_structs.hpp"
#include "ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/operations/ccl/common/types/ccl_types_args_emitters.hpp"
#include "ttnn/operations/ccl/common/host/ccl_command_stream_builders.hpp"
#include "ttnn/operations/ccl/common/uops/command_lowering.hpp"
#include "ttnn/operations/ccl/common/host/ccl_worker_builder.hpp"
#include "ttnn/operations/ccl/common/host/command_backend_runtime_args_overrider.hpp"

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>  // FabricMuxConfig, get_tt_fabric_channel_buffer_size_bytes
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/operations/cb_utils.hpp"
#include <algorithm>
#include <map>
#include <string>
#include <tt-metalium/discovery/hal.hpp>

#include <optional>
#include <ranges>
#include <sstream>
#include <type_traits>

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

namespace {

uint32_t np_num_dram_banks(tt::tt_metal::distributed::MeshDevice* mesh_device) {
    return mesh_device->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
}

// Kernel order in every program; the mux and scatter kernels follow.
enum NpHaloKernel : uint32_t { H_READER, H_WRITER, W_READER, W_WRITER };

void add_cb(
    ProgramDescriptor& desc,
    const CoreRangeSet& cores,
    uint32_t cb_index,
    uint32_t num_pages,
    uint32_t page_size,
    tt::DataFormat df) {
    desc.cbs.push_back(CBDescriptor{
        .total_size = num_pages * page_size,
        .core_ranges = cores,
        .format_descriptors = {
            {CBFormatDescriptor{.buffer_index = cb_index, .data_format = df, .page_size = page_size}}}});
}

KernelDescriptor make_kernel(
    const std::string& file,
    const CoreRangeSet& cores,
    std::vector<uint32_t> compile_time_args,
    KernelDescriptor::ConfigDescriptor config,
    tt::tt_metal::distributed::MeshDevice* mesh_device) {
    KernelDescriptor kernel;
    kernel.kernel_source = "ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_halo/device/kernels/" + file;
    kernel.core_ranges = cores;
    kernel.compile_time_args = std::move(compile_time_args);
    kernel.defines = {{"NP_DRAM_BANKS", std::to_string(np_num_dram_banks(mesh_device))}};
    kernel.config = config;
    return kernel;
}

KernelDescriptor make_mux_kernel(const CoreRangeSet& cores, std::vector<uint32_t> compile_time_args) {
    KernelDescriptor kernel;
    kernel.kernel_source = "tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp";
    kernel.core_ranges = cores;
    kernel.compile_time_args = std::move(compile_time_args);
    kernel.opt_level = KernelBuildOptLevel::O3;
    kernel.config =
        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default};
    return kernel;
}

// Cores already claimed by the fabric senders, which the interior scatter must not land on.
struct NpHaloOccupiedCores {
    CoreRangeSet np_workers;
    CoreRangeSet hw_workers;
    CoreRangeSet hmux;
    CoreRangeSet w_workers;
    CoreRangeSet wmux;
};

// Geometry the interior scatter needs; a subset of what create_at derives up front.
struct NpHaloScatterGeometry {
    const MeshTensor& input;
    uint32_t page_size;
    uint32_t outer_dim_size;
    uint32_t input_halo_dim_size;
    uint32_t num_sticks_per_halo_dim;
    CoreCoord compute_grid_size;
};

// Padded-output fused mode: copy the interior into the padded output on whatever cores the fabric
// senders left free. Runs only when a padded output is present and there is a column to spare.
void setup_interior_scatter(
    ProgramDescriptor& desc,
    const NpHaloParams& op,
    const NpHaloInputs& tensor_args,
    const NpHaloScatterGeometry& geom,
    const NpHaloOccupiedCores& occ) {
    if (!(op.output_padded && tensor_args.padded_output.has_value() && geom.compute_grid_size.x > 1)) {
        return;
    }

    const auto& padded_tensor = tensor_args.padded_output.value().mesh_tensor();
    const uint32_t Hd_i = geom.input_halo_dim_size;      // interior H (input is unpadded in repack mode)
    const uint32_t Wd_i = geom.num_sticks_per_halo_dim;  // interior W
    const uint32_t Hp_i = Hd_i + 2 * op.np_padding_h;
    const uint32_t Wp_i = Wd_i + 2 * op.np_padding_w;
    const uint32_t n_int = geom.outer_dim_size * Hd_i * Wd_i;
    // Free cores = cols [1, grid.x) minus the NP sender workers (col 0 is fabric)
    const CoreRangeSet cols_ge1(CoreRange({1, 0}, {geom.compute_grid_size.x - 1, geom.compute_grid_size.y - 1}));
    const CoreRangeSet scatter_cores = cols_ge1.subtract(occ.np_workers)
                                           .subtract(occ.hw_workers)
                                           .subtract(occ.hmux)
                                           .subtract(occ.w_workers)
                                           .subtract(occ.wmux);
    const uint32_t num_scatter = scatter_cores.num_cores();
    if (n_int == 0 || num_scatter == 0) {
        return;
    }

    const uint32_t per_core = (n_int + num_scatter - 1) / num_scatter;

    constexpr uint32_t sc_cb_id = tt::CBIndex::c_0;
    constexpr uint32_t sc_pages = 8;
    tt::DataFormat sc_df = datatype_to_dataformat_converter(tensor_args.input_tensor.dtype());
    add_cb(desc, scatter_cores, sc_cb_id, sc_pages, geom.page_size, sc_df);

    std::vector<uint32_t> sc_ct = {
        geom.page_size, Hp_i, Wp_i, Hd_i, Wd_i, op.np_padding_h, op.np_padding_w, sc_cb_id, sc_pages};
    TensorAccessorArgs(geom.input).append_to(sc_ct);
    TensorAccessorArgs(padded_tensor).append_to(sc_ct);
    auto kernel = make_kernel(
        "np_fused_scatter_writer.cpp",
        scatter_cores,
        std::move(sc_ct),
        WriterConfigDescriptor{},
        geom.input.mesh_buffer().device());
    kernel.emplace_common_runtime_args({geom.input, padded_tensor});

    uint32_t assigned = 0;
    for (const auto& cr : scatter_cores.ranges()) {
        for (const auto& c : cr) {
            const uint32_t start = assigned;
            const uint32_t count = (start >= n_int) ? 0u : std::min(per_core, n_int - start);
            kernel.runtime_args.emplace_back(c, std::vector<uint32_t>{start, count});
            assigned += count;
        }
    }
    desc.kernels.push_back(std::move(kernel));
}

// Everything the W-axis fabric setup reads out of create_at's derived geometry. Grouped so the
// setup keeps one parameter instead of the ~40 locals it consumes.
struct NpHaloWPlan {
    tt::tt_metal::distributed::MeshDevice* mesh_device;
    const NpHaloParams& op;
    const NpHaloInputs& tensor_args;
    const ttnn::MeshCoordinate& mesh_coordinate;

    const MeshTensor& input;
    const MeshTensor& halo;

    uint32_t page_size;
    tt::DataFormat df;
    uint32_t l1_scratch_cb_page_size_bytes;
    uint32_t sender_cb_index;

    uint32_t num_sticks_per_halo_dim;
    uint32_t input_halo_dim_size;
    uint32_t outer_dim_size;

    bool is_padding_zeros;
    bool is_first_w_device;
    bool is_last_w_device;

    uint32_t num_links;
    uint32_t pad2_num_links;
    uint32_t num_directions;
    uint32_t num_h_fabric_cores;
    uint32_t num_w_workers;
    uint32_t num_h_workers;

    uint32_t w_coalesce_n;
    uint32_t use_corner_first;
    bool use_w_mux;
    bool use_h_mux;

    uint8_t np_num_buffers;

    const std::optional<MeshCoordinate>& w_forward_coord;
    const std::optional<MeshCoordinate>& w_backward_coord;
    uint32_t w_forward_device_offset;
    uint32_t w_backward_device_offset;

    uint32_t w_rows_per_link;
    uint32_t w_extra_rows;
    uint32_t w_section_wleft_base;
    uint32_t w_section_wright_base;

    const std::vector<CoreCoord>& w_fabric_logical_cores;
    const std::vector<CoreCoord>& w_fabric_virtual_cores;
    const CoreRangeSet& w_fabric_core_range;
    const std::vector<CoreCoord>& mux_worker_logical;
    const std::vector<CoreCoord>& mux_core_logical;
    const std::vector<CoreCoord>& mux_worker_virtual;
};

struct NpHaloWSetup {
    CoreRangeSet occ_w_workers;
    CoreRangeSet occ_wmux;
    std::optional<KernelDescriptor> mux_kernel;
};

// W-axis (2D padding) fabric kernels: the mux path when the W send is coalesced across several
// workers per link, the single-worker path otherwise.
NpHaloWSetup setup_w_fabric(ProgramDescriptor& desc, const NpHaloWPlan& p) {
    NpHaloWSetup out;

    auto* mesh_device = p.mesh_device;
    const auto& op = p.op;
    const auto& tensor_args = p.tensor_args;
    const auto& mesh_coordinate = p.mesh_coordinate;
    const MeshTensor& input = p.input;
    const MeshTensor& halo = p.halo;
    const uint32_t page_size = p.page_size;
    const tt::DataFormat df = p.df;
    const uint32_t l1_scratch_cb_page_size_bytes = p.l1_scratch_cb_page_size_bytes;
    const uint32_t sender_cb_index = p.sender_cb_index;
    const uint32_t num_sticks_per_halo_dim = p.num_sticks_per_halo_dim;
    const uint32_t input_halo_dim_size = p.input_halo_dim_size;
    const uint32_t outer_dim_size = p.outer_dim_size;
    const bool is_padding_zeros = p.is_padding_zeros;
    const bool is_first_w_device = p.is_first_w_device;
    const bool is_last_w_device = p.is_last_w_device;
    const uint32_t num_links = p.num_links;
    const uint32_t pad2_num_links = p.pad2_num_links;
    const uint32_t num_directions = p.num_directions;
    const uint32_t num_h_fabric_cores = p.num_h_fabric_cores;
    const uint32_t num_w_workers = p.num_w_workers;
    const uint32_t num_h_workers = p.num_h_workers;
    const uint32_t w_coalesce_n = p.w_coalesce_n;
    const uint32_t use_corner_first = p.use_corner_first;
    const bool use_w_mux = p.use_w_mux;
    const bool use_h_mux = p.use_h_mux;
    const uint8_t np_num_buffers = p.np_num_buffers;
    const auto& w_forward_coord = p.w_forward_coord;
    const auto& w_backward_coord = p.w_backward_coord;
    const uint32_t w_forward_device_offset = p.w_forward_device_offset;
    const uint32_t w_backward_device_offset = p.w_backward_device_offset;
    const uint32_t w_rows_per_link = p.w_rows_per_link;
    const uint32_t w_extra_rows = p.w_extra_rows;
    const uint32_t w_section_wleft_base = p.w_section_wleft_base;
    const uint32_t w_section_wright_base = p.w_section_wright_base;
    const auto& w_fabric_logical_cores = p.w_fabric_logical_cores;
    const auto& w_fabric_virtual_cores = p.w_fabric_virtual_cores;
    const CoreRangeSet& w_fabric_core_range = p.w_fabric_core_range;
    const auto& mux_worker_logical = p.mux_worker_logical;
    const auto& mux_core_logical = p.mux_core_logical;
    const auto& mux_worker_virtual = p.mux_worker_virtual;

    const auto& mesh_view_w = mesh_device->get_view();
    uint32_t w_ring_size = (op.np_pad2_cluster_axis.value() == 0) ? mesh_view_w.num_rows() : mesh_view_w.num_cols();
    uint32_t w_device_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(
        tensor_args.input_tensor, mesh_coordinate, op.np_pad2_cluster_axis);
    auto [w_num_targets_forward, w_num_targets_backward] =
        ::ttnn::ccl::get_forward_backward_line_mcast_distance(w_ring_size, w_device_index, op.np_topology, false);
    auto [w_mcast_forward_args, w_mcast_backward_args] = ::ttnn::ccl::get_forward_backward_line_mcast_configuration(
        mesh_coordinate, w_forward_coord, w_backward_coord, w_num_targets_forward, w_num_targets_backward, mesh_device);

    // --------------------------------------------------------------------- FABRIC-MUX W path
    if (use_w_mux) {
        using tt::tt_fabric::FabricMuxChannelType;
        const size_t mux_buf_size = tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
        // num_buffers per channel: 4 (np_num_buffers) is the measured 2x4 sweet spot (+~3pp). The mux's map goes in
        // program-local L1 (placed below, once the mux cores are known); its addresses are offsets until then.
        auto mux_cfg = tt::tt_fabric::FabricMuxConfig(
            *mesh_device,
            /*num_full_size_channels=*/static_cast<uint8_t>(num_w_workers),
            /*num_header_only_channels=*/0,
            /*num_buffers_full_size_channel=*/np_num_buffers,
            /*num_buffers_header_only_channel=*/0,
            mux_buf_size,
            /*base_l1_address=*/0);

        // Core layout (halo-only op: cols>=1 are free)

        // W reader + mux writer kernels on the worker cores.
        std::vector<uint32_t> mux_reader_ct = {sender_cb_index, is_padding_zeros, page_size};
        TensorAccessorArgs(halo).append_to(mux_reader_ct);
        TensorAccessorArgs(input).append_to(mux_reader_ct);
        mux_reader_ct.push_back(w_coalesce_n);
        mux_reader_ct.push_back(1);  // W_MUX_MODE: coalesce for edge devices too
        std::vector<uint32_t> mux_writer_ct = {sender_cb_index, page_size};
        TensorAccessorArgs(halo).append_to(mux_writer_ct);
        mux_writer_ct.push_back(w_coalesce_n);

        // Reuse the hoisted core lists (flat: [link*2+dir][worker] for workers, [link*2+dir] for mux).
        const std::vector<CoreCoord>& mux_worker_cores = mux_worker_logical;
        const std::vector<CoreCoord>& mux_mux_cores = mux_core_logical;
        std::set<CoreRange> worker_crs, mux_crs;
        for (const auto& c : mux_worker_cores) {
            worker_crs.insert(CoreRange(c));
        }
        // Only create a mux kernel for (link,dir) that actually SEND (have a send-neighbor)
        for (uint32_t s = 0; s < mux_mux_cores.size(); s++) {
            const uint32_t w_dir_s = s % 2;
            const bool sends = w_dir_s == 0 ? !is_last_w_device : !is_first_w_device;
            if (sends) {
                mux_crs.insert(CoreRange(mux_mux_cores[s]));
            }
        }
        CoreRangeSet worker_crset(worker_crs);
        CoreRangeSet mux_crset(mux_crs);
        out.occ_w_workers = worker_crset;
        out.occ_wmux = mux_crset;
        // A line of one device sends in neither direction and has no mux.
        if (!mux_crs.empty()) {
            mux_cfg.place_in_program_local_l1(desc, mux_crset);
        }
        ttnn::ccl::fabric_mux_connection_ct_args(
            num_w_workers, FabricMuxChannelType::FULL_SIZE_CHANNEL, mux_cfg, mux_writer_ct);

        // Send CB (c_in0) on the mux worker cores
        add_cb(desc, worker_crset, sender_cb_index, 16 * w_coalesce_n, l1_scratch_cb_page_size_bytes, df);

        auto w_reader = make_kernel(
            "np_phase2_w_reader.cpp", worker_crset, std::move(mux_reader_ct), ReaderConfigDescriptor{}, mesh_device);
        w_reader.emplace_common_runtime_args(
            {halo,
             static_cast<uint32_t>(op.barrier_semaphore.address()),     // smuggled-rta-ok: override
             static_cast<uint32_t>(op.w_neighbor_semaphore.address()),  // smuggled-rta-ok: override
             input});
        auto w_writer = make_kernel(
            "np_w_mux_writer.cpp", worker_crset, std::move(mux_writer_ct), WriterConfigDescriptor{}, mesh_device);
        w_writer.emplace_common_runtime_args({
            halo,
            halo,
            static_cast<uint32_t>(op.w_neighbor_semaphore.address())  // smuggled-rta-ok: override
        });
        if (!mux_crs.empty()) {
            out.mux_kernel = make_mux_kernel(mux_crset, mux_cfg.get_fabric_mux_compile_time_args());
        }

        for (uint32_t w_link = 0; w_link < pad2_num_links; w_link++) {
            for (uint32_t w_dir = 0; w_dir < 2; w_dir++) {
                const uint32_t s = w_link * 2 + w_dir;
                const bool dir_has_neighbor = w_dir ? w_backward_coord.has_value() : w_forward_coord.has_value();
                // Mux kernel RT args (one mux core per (link,dir)); only meaningful if the dir has a neighbor.
                CoreCoord mux_lc = mux_mux_cores[s];
                CoreCoord mux_vc = mesh_device->worker_core_from_logical_core(mux_lc);
                if (dir_has_neighbor) {
                    const auto src_id = mesh_device->get_fabric_node_id(mesh_coordinate);
                    const auto dst_id =
                        mesh_device->get_fabric_node_id(w_dir ? w_backward_coord.value() : w_forward_coord.value());
                    auto mux_rt =
                        mux_cfg.get_fabric_mux_run_time_args(*mesh_device, src_id, dst_id, w_link, desc, {mux_lc});
                    out.mux_kernel->runtime_args.emplace_back(mux_lc, std::move(mux_rt));
                }
                // Termination master = worker 0 of this (link,dir) group.
                CoreCoord term_master_lc = mux_worker_cores[s * num_w_workers + 0];
                CoreCoord term_master_vc = mesh_device->worker_core_from_logical_core(term_master_lc);
                // Split this (link,dir)'s W rows across workers.
                const uint32_t rows_this_link = w_rows_per_link + (w_link < w_extra_rows ? 1 : 0);
                const uint32_t base_link_start = (w_link * w_rows_per_link) + std::min(w_link, w_extra_rows);
                // Bank-aligned per-worker split: each worker's start is a whole number of bank-count rows
                const uint32_t BANKS = np_num_dram_banks(mesh_device);
                const uint32_t units = rows_this_link / BANKS;
                const uint32_t units_per_wk = units / num_w_workers;
                const uint32_t pw = w_dir ? op.np_pad2_right : op.np_pad2_left;
                const uint32_t section_base = w_dir ? w_section_wright_base : w_section_wleft_base;
                // recv-sem target = the SAME-direction worker core
                for (uint32_t wk = 0; wk < num_w_workers; wk++) {
                    CoreCoord wc = mux_worker_cores[s * num_w_workers + wk];
                    CoreCoord wc_vc = mux_worker_virtual[s * num_w_workers + wk];
                    const uint32_t wk_start = base_link_start + wk * units_per_wk * BANKS;
                    const bool last_wk = (wk == num_w_workers - 1);
                    const uint32_t wk_count =
                        last_wk ? (rows_this_link - wk * units_per_wk * BANKS) : (units_per_wk * BANKS);
                    // Reader RT args (same layout as the standard W reader)
                    const uint32_t h_signal_count =
                        use_h_mux ? (num_links * num_directions * num_h_workers) : num_h_fabric_cores;
                    std::vector<uint32_t> r_rt = {
                        wk_count,
                        wk_start,
                        pw,
                        h_signal_count,
                        num_sticks_per_halo_dim,
                        static_cast<uint32_t>(w_dir ? is_last_w_device : is_first_w_device),
                        static_cast<uint32_t>(w_dir ? is_first_w_device : is_last_w_device),
                        w_dir,
                        input_halo_dim_size,
                        op.np_padding_h,
                        outer_dim_size * op.np_padding_h * num_sticks_per_halo_dim,
                        op.input_pad_h,
                        op.input_pad_w};
                    w_reader.runtime_args.emplace_back(wc, std::move(r_rt));
                    // Writer RT args: per-core (base,rows,sem xy,dir,route) then mux conn (0..16)
                    std::vector<uint32_t> w_rt = {
                        section_base + wk_start * pw,
                        wk_count,
                        wc_vc.x,
                        wc_vc.y,
                        static_cast<uint32_t>(is_first_w_device),
                        static_cast<uint32_t>(is_last_w_device),
                        w_dir,
                        0u,
                        static_cast<uint32_t>(w_dir ? w_backward_device_offset : w_forward_device_offset)};
                    ttnn::ccl::fabric_mux_connection_rt_args(
                        dir_has_neighbor,
                        /*is_termination_master=*/wk == 0,
                        FabricMuxChannelType::FULL_SIZE_CHANNEL,
                        mux_vc,
                        wk,
                        wc,
                        mux_cfg,
                        desc,
                        term_master_vc,
                        w_rt,
                        std::nullopt);
                    w_writer.runtime_args.emplace_back(wc, std::move(w_rt));
                }
            }
        }
        desc.kernels.push_back(std::move(w_reader));
        desc.kernels.push_back(std::move(w_writer));
    } else {
        // W reader kernel
        std::vector<uint32_t> w_reader_ct = {sender_cb_index, is_padding_zeros, page_size};
        TensorAccessorArgs(halo).append_to(w_reader_ct);
        TensorAccessorArgs(input).append_to(w_reader_ct);
        w_reader_ct.push_back(w_coalesce_n);  // W-send bank-major coalesce factor (0=off)
        w_reader_ct.push_back(0);             // W_MUX_MODE off (standard 1-worker path)
        auto w_reader = make_kernel(
            "np_phase2_w_reader.cpp",
            w_fabric_core_range,
            std::move(w_reader_ct),
            ReaderConfigDescriptor{},
            mesh_device);
        w_reader.emplace_common_runtime_args(
            {halo,
             static_cast<uint32_t>(op.barrier_semaphore.address()),     // smuggled-rta-ok: override
             static_cast<uint32_t>(op.w_neighbor_semaphore.address()),  // smuggled-rta-ok: override
             input});

        // W writer kernel
        std::vector<uint32_t> w_writer_ct = {sender_cb_index, is_padding_zeros, page_size};
        TensorAccessorArgs(halo).append_to(w_writer_ct);
        w_writer_ct.push_back(0);                 // use_l1_intermediate
        w_writer_ct.push_back(0);                 // recv_cb_id
        w_writer_ct.push_back(0);                 // handle_incoming_writes
        w_writer_ct.push_back(1);                 // is_w_fabric_writer
        w_writer_ct.push_back(w_ring_size);       // ring_size
        w_writer_ct.push_back(sender_cb_index);   // send_cb_id: W keeps the c_in0 per-stick path
        w_writer_ct.push_back(use_corner_first);  // unused on W writer; keeps arg layout aligned
        w_writer_ct.push_back(w_coalesce_n);      // W-send bank-major coalesce factor (0=off)
        auto w_writer = make_kernel(
            "np_writer.cpp", w_fabric_core_range, std::move(w_writer_ct), WriterConfigDescriptor{}, mesh_device);
        w_writer.emplace_common_runtime_args(
            {halo,
             halo,
             static_cast<uint32_t>(op.w_neighbor_semaphore.address()),  // smuggled-rta-ok: override
             static_cast<uint32_t>(op.h_neighbor_semaphore.address()),  // smuggled-rta-ok: override
             input_halo_dim_size,
             static_cast<uint32_t>(op.np_padding_h)});  // [4],[5]: W-writer interior-first reorder dims

        // Per-core W fabric runtime args
        for (uint32_t w_link = 0; w_link < pad2_num_links; w_link++) {
            const uint32_t w_link_start = (w_link * w_rows_per_link) + std::min(w_link, w_extra_rows);
            const uint32_t w_link_count = w_rows_per_link + (w_link < w_extra_rows ? 1 : 0);

            for (uint32_t w_direction = 0; w_direction < 2; w_direction++) {
                uint32_t w_core_idx = (w_link * 2) + w_direction;
                CoreCoord w_core = w_fabric_logical_cores[w_core_idx];
                CoreCoord w_virtual_core = w_fabric_virtual_cores[w_core_idx];

                // barrier_count = number of H workers that signal the H->W barrier
                uint32_t barrier_count = use_h_mux ? (num_links * num_directions * num_h_workers) : num_h_fabric_cores;

                // W reader runtime args
                std::vector<uint32_t> w_reader_rt_args = {
                    w_link_count,
                    w_link_start,
                    w_direction ? op.np_pad2_right : op.np_pad2_left,
                    barrier_count,
                    num_sticks_per_halo_dim};
                w_reader_rt_args.push_back(w_direction ? is_last_w_device : is_first_w_device);
                w_reader_rt_args.push_back(w_direction ? is_first_w_device : is_last_w_device);
                w_reader_rt_args.push_back(w_direction);
                w_reader_rt_args.push_back(input_halo_dim_size);
                w_reader_rt_args.push_back(op.np_padding_h);
                // h_halo_hbot_base
                w_reader_rt_args.push_back(outer_dim_size * op.np_padding_h * num_sticks_per_halo_dim);
                // Padded-input strides for the W-edge interior reads (0 = contiguous).
                w_reader_rt_args.push_back(op.input_pad_h);
                w_reader_rt_args.push_back(op.input_pad_w);
                w_reader.runtime_args.emplace_back(w_core, std::move(w_reader_rt_args));

                // W writer runtime args — addresses the W-section of the compact buffer
                uint32_t w_pad = w_direction ? op.np_pad2_right : op.np_pad2_left;
                uint32_t w_base = w_direction ? w_section_wright_base : w_section_wleft_base;
                std::vector<uint32_t> w_writer_rt_args = {
                    w_base + w_link_start * w_pad,
                    0,
                    num_sticks_per_halo_dim,
                    w_pad,
                    w_link_count,
                    w_pad,
                    0,
                    1,
                    1,
                    w_virtual_core.x,
                    w_virtual_core.y,
                    true,
                    w_fabric_virtual_cores[(w_link * 2) + (1 - w_direction)].x,
                    w_fabric_virtual_cores[(w_link * 2) + (1 - w_direction)].y};
                // No Phase 2 signal targets
                constexpr uint32_t MAX_PHASE2_SIGNAL_TARGETS = 8;
                w_writer_rt_args.push_back(0);
                for (uint32_t s = 0; s < MAX_PHASE2_SIGNAL_TARGETS * 2; s++) {
                    w_writer_rt_args.push_back(0);
                }
                w_writer_rt_args.push_back(w_direction ? is_last_w_device : is_first_w_device);
                w_writer_rt_args.push_back(w_direction ? is_first_w_device : is_last_w_device);
                w_writer_rt_args.push_back(w_direction);
                // W unicast route args
                uint32_t w_device_offset = w_direction ? w_backward_device_offset : w_forward_device_offset;
                w_writer_rt_args.push_back(0);                // dst_mesh_id (unused for 1D)
                w_writer_rt_args.push_back(w_device_offset);  // distance_in_hops
                // W barrier multicast route info
                const auto& w_mcast_args = w_direction ? w_mcast_backward_args : w_mcast_forward_args;
                w_writer_rt_args.insert(w_writer_rt_args.end(), w_mcast_args.begin(), w_mcast_args.end());
                // Fabric connection args
                if (w_direction) {
                    w_writer_rt_args.push_back(false);
                    w_writer_rt_args.push_back(w_backward_coord.has_value());
                    if (w_backward_coord.has_value()) {
                        const auto src_fabric_node_id = mesh_device->get_fabric_node_id(mesh_coordinate);
                        const auto dst_fabric_node_id = mesh_device->get_fabric_node_id(w_backward_coord.value());
                        tt::tt_fabric::append_fabric_connection_rt_args(
                            *mesh_device,
                            src_fabric_node_id,
                            dst_fabric_node_id,
                            w_link,
                            desc,
                            {w_core},
                            w_writer_rt_args);
                    }
                } else {
                    w_writer_rt_args.push_back(w_forward_coord.has_value());
                    if (w_forward_coord.has_value()) {
                        const auto src_fabric_node_id = mesh_device->get_fabric_node_id(mesh_coordinate);
                        const auto dst_fabric_node_id = mesh_device->get_fabric_node_id(w_forward_coord.value());
                        tt::tt_fabric::append_fabric_connection_rt_args(
                            *mesh_device,
                            src_fabric_node_id,
                            dst_fabric_node_id,
                            w_link,
                            desc,
                            {w_core},
                            w_writer_rt_args);
                    }
                    w_writer_rt_args.push_back(false);
                }
                // fabric_only: override W writer rt_args to index into compact halo buffer W section
                {
                    const uint32_t h_total = input_halo_dim_size + 2 * op.np_padding_h;
                    const uint32_t wleft_base = outer_dim_size * 2u * op.np_padding_h * num_sticks_per_halo_dim;
                    const uint32_t wright_base = wleft_base + outer_dim_size * op.np_pad2_left * h_total;
                    const uint32_t pw_this_dir = w_direction ? op.np_pad2_right : op.np_pad2_left;
                    const uint32_t section_base = w_direction ? wright_base : wleft_base;
                    w_writer_rt_args[0] = section_base + w_link_start * pw_this_dir;
                    w_writer_rt_args[3] = pw_this_dir;
                    w_writer_rt_args[6] = 0;
                    w_writer_rt_args[7] = 1;
                    w_writer_rt_args[8] = 1;
                }
                w_writer.runtime_args.emplace_back(w_core, std::move(w_writer_rt_args));
            }
        }
        desc.kernels.push_back(std::move(w_reader));
        desc.kernels.push_back(std::move(w_writer));
    }  // end else (standard 1-worker W path)
    return out;
}

// ============================================================================ create_at
ProgramDescriptor build_program_descriptor_at(
    const NpHaloParams& op, const ttnn::MeshCoordinate& mesh_coordinate, const NpHaloInputs& tensor_args) {
    auto* mesh_device = tensor_args.input_tensor.device();

    ProgramDescriptor desc;

    // Padded-output fused mode: mux worker/mux core ranges
    CoreRangeSet occ_hw_workers, occ_hmux;

    // ========================================================================= PART 1: NP FABRIC KERNELS

    // Use MeshCoordinates to find forward and backward devices along H axis
    uint32_t device_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(
        tensor_args.input_tensor, mesh_coordinate, op.np_cluster_axis);

    std::optional<MeshCoordinate> forward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
        tensor_args.input_tensor, mesh_coordinate, 1, ttnn::ccl::Topology::Linear, op.np_cluster_axis);

    std::optional<MeshCoordinate> backward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
        tensor_args.input_tensor, mesh_coordinate, -1, ttnn::ccl::Topology::Linear, op.np_cluster_axis);

    // Tensor info
    const auto& input_tensor_shape = tensor_args.input_tensor.padded_shape();
    const MeshTensor& input = tensor_args.input_tensor.mesh_tensor();
    const MeshTensor& halo = tensor_args.halo_buffer.mesh_tensor();

    // H-dim is index 2 in BTHWC layout (B=0, T=1, H=2, W=3, C=4)
    constexpr uint32_t np_dim = 2;
    uint32_t page_size = input.mesh_buffer().aligned_page_size();

    // num_sticks_per_halo_dim = W_dev (product of dims between H and C)
    uint32_t num_sticks_per_halo_dim = 1;
    for (size_t d = np_dim + 1; d < input_tensor_shape.size() - 1; d++) {
        num_sticks_per_halo_dim *= input_tensor_shape[d];
    }
    uint32_t input_halo_dim_size = input_tensor_shape[np_dim];  // H_dev

    // Padded-input mode: the input tensor is [.., H+2pH, W+2pW, C]
    const bool padded_input = op.input_pad_h > 0 || op.input_pad_w > 0;
    const uint32_t reader_row_stride = num_sticks_per_halo_dim;  // padded W (input tensor W)
    const uint32_t reader_frame_rows = input_halo_dim_size;      // padded H (input tensor H)
    if (padded_input) {
        num_sticks_per_halo_dim -= 2 * op.input_pad_w;  // -> interior W_dev
        input_halo_dim_size -= 2 * op.input_pad_h;      // -> interior H_dev
    }

    // In fabric_only mode output is a compact halo buffer
    uint32_t output_halo_dim_size = op.np_padding_h + op.np_padding_h;  // padding_left + padding_right

    // outer_dim_size = B * T (all dims before H)
    uint32_t outer_dim_size = 1;
    for (size_t d = 0; d < np_dim; d++) {
        outer_dim_size *= input_tensor_shape[d];
    }

    bool is_first_device = !backward_coord.has_value();
    bool is_last_device = !forward_coord.has_value();
    bool is_padding_zeros = op.padding_mode == "zeros";

    // Fabric-mux buffers per channel
    const uint8_t np_num_buffers = 4;

    // H corner-first (PCC-neutral): the H-writer sends the W-boundary corner sticks to the neighbor's L1 recv buffer
    const uint32_t use_corner_first = (op.np_padding_h == 1) ? 1u : 0u;

    // For the compact halo buffer, H-section rows are exactly W_dev wide
    uint32_t output_num_sticks_per_halo_dim = num_sticks_per_halo_dim;
    uint32_t writer_stick_start_id = 0;
    uint32_t writer_num_sticks_to_read = num_sticks_per_halo_dim;

    auto compute_grid_size = mesh_device->compute_with_storage_grid_size();
    uint32_t num_links = static_cast<uint32_t>(op.np_num_links);
    uint32_t pad2_num_links = static_cast<uint32_t>(op.np_pad2_num_links);

    // H-send bank-major coalescing
    const uint32_t fabric_max_payload = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes());
    const uint32_t max_coalesce_sticks = std::max(1u, std::min(64u, fabric_max_payload / page_size));
    // Zeros only: the bank-major coalesced path handles the interior + zero fill
    uint32_t h_coalesce_n = 0;
    if (op.np_padding_h == 1 && is_padding_zeros) {
        h_coalesce_n = max_coalesce_sticks;
        if (h_coalesce_n < 2) {
            h_coalesce_n = 0;
        }
    }
    const uint32_t h_use_l1 = (h_coalesce_n > 0) ? 0u : 1u;  // straight-to-DRAM when coalescing

    constexpr uint32_t MAX_PAD2_NUM_LINKS = 4;
    uint32_t total_fabric_cores = (num_links * 2) + (pad2_num_links * 2);
    // Fabric cores live in the first column (y-axis), so bound against compute_grid_size.y.
    if (total_fabric_cores > compute_grid_size.y) {
        uint32_t max_total = compute_grid_size.y;
        uint32_t h_cores = num_links * 2;
        uint32_t available_for_w = (max_total > h_cores) ? (max_total - h_cores) : 0;
        pad2_num_links = available_for_w / 2;
        if (pad2_num_links == 0) {
            pad2_num_links = 1;
            num_links = (max_total - 2) / 2;
        }
    }

    uint32_t num_h_fabric_cores = num_links * 2;
    uint32_t num_w_fabric_cores = pad2_num_links * 2;
    TT_FATAL(
        pad2_num_links <= MAX_PAD2_NUM_LINKS,
        "pad2_num_links ({}) exceeds maximum supported ({})",
        pad2_num_links,
        MAX_PAD2_NUM_LINKS);

    // Fabric-mux worker count, auto-selected by W data-moved
    uint32_t num_w_workers = 1;
    {
        const uint32_t w_h_total_est = input_halo_dim_size + 2 * op.np_padding_h;
        const uint64_t w_rows_est = static_cast<uint64_t>(outer_dim_size) * w_h_total_est;  // W interior rows/dir
        const uint64_t w_bytes_per_link_dir =
            (pad2_num_links > 0) ? (w_rows_est * op.np_pad2_left * page_size / pad2_num_links) : 0;
        uint32_t heuristic = 1;
        if (w_bytes_per_link_dir > 256u * 1024u) {
            heuristic = 4;
        } else if (w_bytes_per_link_dir > 4u * 1024u) {
            heuristic = 2;
        }
        // Auto-engage the W mux from the per-link byte heuristic
        if (is_padding_zeros) {
            num_w_workers = heuristic;
        }
        // Clamp to available bank-count-row units per link so no worker gets 0 rows
        const uint32_t w_units_per_link =
            (pad2_num_links > 0) ? (w_rows_est / pad2_num_links / np_num_dram_banks(mesh_device)) : 0u;
        num_w_workers = std::max(1u, std::min<uint32_t>(num_w_workers, std::max(1u, w_units_per_link)));
        log_debug(
            tt::LogOp,
            "np_halo mux: W bytes/(link,dir)={}, heuristic={}, num_w_workers={}",
            w_bytes_per_link_dir,
            heuristic,
            num_w_workers);
    }

    // H fabric cores occupy column 0, rows [0, num_h_fabric_cores)
    CoreCoord np_core_grid(1, num_h_fabric_cores);
    auto
        [num_np_cores,
         np_worker_core_ranges,
         np_core_group_1,
         np_core_group_2,
         np_dims_per_core_group_1,
         np_dims_per_core_group_2] = split_work_to_cores(np_core_grid, outer_dim_size * 2);

    // L1 scratch CB for NP fabric transfer
    uint32_t l1_scratch_cb_page_size_bytes = page_size;
    uint32_t num_sticks_to_write_per_packet = 1;
    uint32_t np_cb_num_pages = 2 * num_sticks_to_write_per_packet;
    tt::DataFormat df = datatype_to_dataformat_converter(tensor_args.input_tensor.dtype());

    uint32_t sender_cb_index = tt::CB::c_in0;
    add_cb(desc, np_worker_core_ranges, sender_cb_index, np_cb_num_pages, l1_scratch_cb_page_size_bytes, df);

    // Dedicated H-send CB: the H-reader batches a full halo row
    uint32_t hsend_cb_index = tt::CB::c_in2;
    uint32_t hsend_cb_num_pages = 2 * num_sticks_per_halo_dim;
    add_cb(desc, np_worker_core_ranges, hsend_cb_index, hsend_cb_num_pages, l1_scratch_cb_page_size_bytes, df);

    // L1 receive buffer for 2D padding: fabric-delivered H halo corner sticks arrive here
    uint32_t recv_cb_index = tt::CB::c_in1;
    uint32_t corner_sticks_per_row = std::min(op.np_pad2_left + op.np_pad2_right, num_sticks_per_halo_dim);
    uint32_t max_padding = op.np_padding_h;  // symmetric H padding; matches main's max(left,right)
    uint32_t max_outer_dims_per_core = np_dims_per_core_group_1;
    uint32_t recv_total_sticks = max_outer_dims_per_core * max_padding * corner_sticks_per_row;
    if (recv_total_sticks > 0) {
        add_cb(desc, np_worker_core_ranges, recv_cb_index, recv_total_sticks, page_size, df);
    }

    // Phase 2 W-axis setup (for 2D padding)
    std::vector<CoreCoord> w_fabric_logical_cores;
    std::vector<CoreCoord> w_fabric_virtual_cores;
    CoreRangeSet w_fabric_core_range;
    bool is_first_w_device = true;
    bool is_last_w_device = true;
    uint32_t w_forward_device_offset = 0;
    uint32_t w_backward_device_offset = 0;
    std::optional<MeshCoordinate> w_forward_coord;
    std::optional<MeshCoordinate> w_backward_coord;
    uint32_t w_outer_dim_size = 0;
    uint32_t w_rows_per_link = 0;
    uint32_t w_extra_rows = 0;
    uint32_t w_section_wleft_base = 0;
    uint32_t w_section_wright_base = 0;
    uint32_t w_coalesce_n = 0;  // W-send bank-major coalesce factor (0 = per-stick); set below

    w_forward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
        tensor_args.input_tensor, mesh_coordinate, 1, ttnn::ccl::Topology::Linear, op.np_pad2_cluster_axis);
    w_backward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
        tensor_args.input_tensor, mesh_coordinate, -1, ttnn::ccl::Topology::Linear, op.np_pad2_cluster_axis);

    is_first_w_device = !w_backward_coord.has_value();
    is_last_w_device = !w_forward_coord.has_value();
    if (w_forward_coord.has_value()) {
        w_forward_device_offset = 1;
    }
    if (w_backward_coord.has_value()) {
        w_backward_device_offset = 1;
    }

    for (uint32_t i = 0; i < num_w_fabric_cores; i++) {
        CoreCoord wc = {0, num_h_fabric_cores + i};
        w_fabric_logical_cores.push_back(wc);
        w_fabric_virtual_cores.push_back(mesh_device->worker_core_from_logical_core(wc));
    }
    w_fabric_core_range =
        CoreRangeSet(CoreRange({0, num_h_fabric_cores}, {0, num_h_fabric_cores + num_w_fabric_cores - 1}));

    // fabric_only: W exchange covers all H_dev + 2*ph rows per T
    uint32_t h_total = input_halo_dim_size + 2 * op.np_padding_h;
    w_outer_dim_size = outer_dim_size * h_total;

    // W-section base offsets in the compact halo buffer: Layout: [H-top | H-bot | W-left | W-right]
    uint32_t h_section_sticks = outer_dim_size * 2 * op.np_padding_h * num_sticks_per_halo_dim;
    w_section_wleft_base = h_section_sticks;
    w_section_wright_base = w_section_wleft_base + outer_dim_size * op.np_pad2_left * h_total;

    w_rows_per_link = w_outer_dim_size / pad2_num_links;
    w_extra_rows = w_outer_dim_size % pad2_num_links;

    // W-send bank-major coalescing across the interleaved DRAM banks
    const bool w_coalesce_ok = (op.np_pad2_left == 1) && (op.np_pad2_right == 1) && is_padding_zeros;
    if (w_coalesce_ok) {
        w_coalesce_n = max_coalesce_sticks;  // sticks per fabric-max-payload packet
        if (w_coalesce_n < 2) {
            w_coalesce_n = 0;
        }
    }
    // W send CB (c_in0 on W cores): deep enough to double-buffer a coalesce group (per-stick uses 2).
    uint32_t w_cb_num_pages = (w_coalesce_n > 0) ? (2 * w_coalesce_n) : np_cb_num_pages;
    add_cb(desc, w_fabric_core_range, sender_cb_index, w_cb_num_pages, l1_scratch_cb_page_size_bytes, df);

    // Mux gating + W worker/mux core coords, computed HERE (before the H-writer setup) so the H->W barrier signal
    const bool use_w_mux = (num_w_workers > 1) && (w_coalesce_n > 0);
    std::vector<CoreCoord> mux_worker_logical, mux_worker_virtual, mux_core_logical;
    if (use_w_mux) {
        for (uint32_t s = 0; s < pad2_num_links * 2; s++) {
            mux_core_logical.push_back(CoreCoord{1, s});
            for (uint32_t wk = 0; wk < num_w_workers; wk++) {
                CoreCoord wc{2 + wk, s};
                mux_worker_logical.push_back(wc);
                mux_worker_virtual.push_back(mesh_device->worker_core_from_logical_core(wc));
            }
        }
    }

    // Compute H fabric unicast and multicast route configurations
    auto [h_unicast_forward_args, h_unicast_backward_args] =
        ::ttnn::ccl::get_forward_backward_line_unicast_configuration(
            mesh_coordinate, forward_coord, backward_coord, mesh_device);

    auto [num_targets_forward, num_targets_backward] =
        ::ttnn::ccl::get_forward_backward_line_mcast_distance(op.np_ring_size, device_index, op.np_topology, false);
    auto [h_mcast_forward_args, h_mcast_backward_args] = ::ttnn::ccl::get_forward_backward_line_mcast_configuration(
        mesh_coordinate, forward_coord, backward_coord, num_targets_forward, num_targets_backward, mesh_device);

    uint32_t num_directions = 2;

    // H-mux: mirror the W-mux (N workers per (link,dir) feed the H-axis eth link through a mux)
    const uint64_t h_bytes_per_link = (num_links > 0) ? (static_cast<uint64_t>(outer_dim_size) * op.np_padding_h *
                                                         num_sticks_per_halo_dim * page_size / num_links)
                                                      : 0;
    const uint32_t h_frames_per_link = (num_links > 0) ? (outer_dim_size / num_links) : 0;
    // Auto-engage H workers by per-(link,dir) bytes, mirroring the W heuristic: 4 for the large
    uint32_t num_h_workers = 1;
    if (is_padding_zeros && (h_frames_per_link >= 2u)) {
        if (h_bytes_per_link > 256u * 1024u) {
            num_h_workers = 4;
        } else if (h_bytes_per_link > 4u * 1024u) {
            num_h_workers = 2;
        }
    }
    const bool use_h_mux = (h_coalesce_n > 0) && (num_h_workers > 1);
    std::vector<CoreCoord> hmux_worker_logical, hmux_worker_virtual, hmux_core_logical;
    if (use_h_mux) {
        const uint32_t h_mux_col = use_w_mux ? (2u + num_w_workers) : 1u;
        for (uint32_t s = 0; s < num_links * num_directions; s++) {
            hmux_core_logical.push_back(CoreCoord{h_mux_col, s});
            for (uint32_t wk = 0; wk < num_h_workers; wk++) {
                CoreCoord wc{h_mux_col + 1 + wk, s};
                hmux_worker_logical.push_back(wc);
                hmux_worker_virtual.push_back(mesh_device->worker_core_from_logical_core(wc));
            }
        }
    }
    std::optional<KernelDescriptor> hmux_kernel;

    if (!use_h_mux) {
        // ------------------------------------------------------------------------- NP H-fabric reader kernel
        std::vector<uint32_t> h_reader_ct = {
            sender_cb_index,   // cb_output_id
            is_padding_zeros,  // is_padding_zeros
            page_size};        // stick_size
        TensorAccessorArgs(input).append_to(h_reader_ct);
        h_reader_ct.push_back(h_use_l1);        // use_l1_intermediate (0 when H-coalescing)
        h_reader_ct.push_back(recv_cb_index);   // recv_cb_id
        h_reader_ct.push_back(hsend_cb_index);  // send_cb_id (batched H send)
        h_reader_ct.push_back(h_coalesce_n);    // H-send bank-major coalesce factor (0=off)
        h_reader_ct.push_back(0);               // H_SIGNAL_W_RECV: direct path, np_writer signals
        auto h_reader = make_kernel(
            "np_h_reader.cpp", np_worker_core_ranges, std::move(h_reader_ct), ReaderConfigDescriptor{}, mesh_device);
        h_reader.emplace_common_runtime_args({
            input,
            halo,
            static_cast<uint32_t>(op.h_neighbor_semaphore.address())  // smuggled-rta-ok: override
        });

        // ------------------------------------------------------------------------- NP H-fabric writer kernel
        std::vector<uint32_t> h_writer_ct = {
            sender_cb_index,   // cb_output_id
            is_padding_zeros,  // is_padding_zeros
            page_size};        // stick_size
        TensorAccessorArgs(halo).append_to(h_writer_ct);
        h_writer_ct.push_back(h_use_l1);          // use_l1_intermediate (0 when H-coalescing)
        h_writer_ct.push_back(recv_cb_index);     // recv_cb_id
        h_writer_ct.push_back(h_use_l1);          // handle_incoming_writes (0 when H-coalescing)
        h_writer_ct.push_back(0);                 // is_w_fabric_writer (false for H)
        h_writer_ct.push_back(op.np_ring_size);   // ring_size
        h_writer_ct.push_back(hsend_cb_index);    // send_cb_id (batched H send)
        h_writer_ct.push_back(use_corner_first);  // H-writer corner-first gate
        h_writer_ct.push_back(h_coalesce_n);      // coalesce factor (H-writer uses the H branch)
        auto h_writer = make_kernel(
            "np_writer.cpp", np_worker_core_ranges, std::move(h_writer_ct), WriterConfigDescriptor{}, mesh_device);
        h_writer.emplace_common_runtime_args({
            input,
            halo,
            static_cast<uint32_t>(op.h_neighbor_semaphore.address()),  // smuggled-rta-ok: override
            static_cast<uint32_t>(op.barrier_semaphore.address())      // smuggled-rta-ok: override
        });

        // Set per-core runtime args for H fabric cores
        uint32_t link_offset_start_id = 0;
        uint32_t writer_link_offset_start_id = 0;
        for (uint32_t link = 0; link < num_links; link++) {
            uint32_t link_dims_to_read = 0;

            for (uint32_t direction = 0; direction < num_directions; direction++) {
                CoreCoord core = {0, link * num_directions + direction};
                CoreCoord opposite_core = {0, (link * num_directions) + (1 - direction)};
                CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);
                CoreCoord virtual_opposite_core = mesh_device->worker_core_from_logical_core(opposite_core);
                if (np_core_group_1.contains(core)) {
                    link_dims_to_read = np_dims_per_core_group_1;
                } else {
                    link_dims_to_read = np_dims_per_core_group_2;
                }
                // Reader runtime args
                const uint32_t rd_frame_base = padded_input ? (link_offset_start_id / num_sticks_per_halo_dim) *
                                                                  reader_frame_rows * reader_row_stride
                                                            : link_offset_start_id * input_halo_dim_size;
                std::vector<uint32_t> reader_rt_args = {
                    rd_frame_base,  // outer_dim_offset_start_id
                    padded_input ? (op.input_pad_h * reader_row_stride + op.input_pad_w) : 0u,  // stick_start_id
                    input_halo_dim_size,                                         // input_halo_dim_size (interior)
                    link_dims_to_read,                                           // outer_dim_size
                    op.np_padding_h,                                             // padding (symmetric)
                    num_sticks_per_halo_dim,                                     // num_sticks_to_read (interior)
                    padded_input ? reader_row_stride : num_sticks_per_halo_dim,  // num_sticks_per_halo_dim (stride)
                    corner_sticks_per_row,                                       // num_l1_recv_sticks_per_row
                    padded_input ? reader_frame_rows : input_halo_dim_size};     // input_frame_rows (frame stride)
                reader_rt_args.push_back(direction ? is_last_device : is_first_device);  // is_first_chip
                reader_rt_args.push_back(direction ? is_first_device : is_last_device);  // is_last_chip
                reader_rt_args.push_back(direction);                                     // direction
                h_reader.runtime_args.emplace_back(core, std::move(reader_rt_args));

                // Writer runtime args
                uint32_t h_writer_num_sticks_per_halo_dim = output_num_sticks_per_halo_dim;
                uint32_t h_writer_stick_start = writer_stick_start_id;
                uint32_t h_writer_num_sticks_to_read = writer_num_sticks_to_read;

                std::vector<uint32_t> writer_rt_args = {
                    writer_link_offset_start_id * output_halo_dim_size,  // outer_dim_offset_start_id
                    h_writer_stick_start,                                // stick_start_id
                    input_halo_dim_size,                                 // input_halo_dim_size
                    output_halo_dim_size,                                // output_halo_dim_size
                    link_dims_to_read,                                   // outer_dim_size
                    op.np_padding_h,                                     // padding (symmetric)
                    op.np_pad2_left,                   // padding_left (W-axis, for L1 corner detection)
                    h_writer_num_sticks_to_read,       // num_sticks_to_read
                    h_writer_num_sticks_per_halo_dim,  // num_sticks_per_halo_dim
                    virtual_core.x,                    // neighbor_sem_noc0_x
                    virtual_core.y,                    // neighbor_sem_noc0_y
                    true,                              // use_barrier_semaphore
                    virtual_opposite_core.x,           // barrier_sem_noc0_x
                    virtual_opposite_core.y};          // barrier_sem_noc0_y
                // Phase 2 signal targets (W fabric reader cores)
                constexpr uint32_t MAX_PHASE2_SIGNAL_TARGETS = 8;
                const std::vector<CoreCoord>& w_sig_cores = use_w_mux ? mux_worker_virtual : w_fabric_virtual_cores;
                const uint32_t n_w_sig = static_cast<uint32_t>(w_sig_cores.size());
                writer_rt_args.push_back(n_w_sig);
                for (uint32_t s = 0; s < MAX_PHASE2_SIGNAL_TARGETS; s++) {
                    if (s < n_w_sig) {
                        writer_rt_args.push_back(w_sig_cores[s].x);
                        writer_rt_args.push_back(w_sig_cores[s].y);
                    } else {
                        writer_rt_args.push_back(0);
                        writer_rt_args.push_back(0);
                    }
                }
                writer_rt_args.push_back(direction ? is_last_device : is_first_device);  // is_first_chip
                writer_rt_args.push_back(direction ? is_first_device : is_last_device);  // is_last_chip
                writer_rt_args.push_back(direction);                                     // direction
                // Unicast route args
                const auto& h_unicast_args = direction ? h_unicast_backward_args : h_unicast_forward_args;
                writer_rt_args.insert(writer_rt_args.end(), h_unicast_args.begin(), h_unicast_args.end());
                // Barrier multicast route info
                const auto& h_mcast_args = direction ? h_mcast_backward_args : h_mcast_forward_args;
                writer_rt_args.insert(writer_rt_args.end(), h_mcast_args.begin(), h_mcast_args.end());
                // Fabric connection args
                if (direction) {
                    writer_rt_args.push_back(false);
                    writer_rt_args.push_back(backward_coord.has_value());
                    if (backward_coord.has_value()) {
                        const auto src_fabric_node_id = mesh_device->get_fabric_node_id(mesh_coordinate);
                        const auto dst_fabric_node_id = mesh_device->get_fabric_node_id(backward_coord.value());
                        tt::tt_fabric::append_fabric_connection_rt_args(
                            *mesh_device, src_fabric_node_id, dst_fabric_node_id, link, desc, {core}, writer_rt_args);
                    }
                } else {
                    writer_rt_args.push_back(forward_coord.has_value());
                    if (forward_coord.has_value()) {
                        const auto src_fabric_node_id = mesh_device->get_fabric_node_id(mesh_coordinate);
                        const auto dst_fabric_node_id = mesh_device->get_fabric_node_id(forward_coord.value());
                        tt::tt_fabric::append_fabric_connection_rt_args(
                            *mesh_device, src_fabric_node_id, dst_fabric_node_id, link, desc, {core}, writer_rt_args);
                    }
                    writer_rt_args.push_back(false);
                }
                // fabric_only mode: override writer rt_args to index into the compact halo buffer
                {
                    uint32_t link_t_start = (output_num_sticks_per_halo_dim > 0)
                                                ? (writer_link_offset_start_id / output_num_sticks_per_halo_dim)
                                                : 0u;
                    uint32_t top_halo_total = outer_dim_size * op.np_padding_h * num_sticks_per_halo_dim;
                    uint32_t h_top_link_start = link_t_start * op.np_padding_h * num_sticks_per_halo_dim;
                    uint32_t h_bot_link_start =
                        top_halo_total + link_t_start * op.np_padding_h * num_sticks_per_halo_dim;
                    writer_rt_args[0] = direction ? h_bot_link_start : h_top_link_start;  // per-link offset
                    writer_rt_args[1] = 0;                        // stick_start_id (no W-offset in compact)
                    writer_rt_args[3] = op.np_padding_h;          // output_halo_dim_size (compact)
                    writer_rt_args[8] = num_sticks_per_halo_dim;  // stride = W_dev, not padded W
                }
                h_writer.runtime_args.emplace_back(core, std::move(writer_rt_args));
            }
            link_offset_start_id += (link_dims_to_read * num_sticks_per_halo_dim);
            writer_link_offset_start_id += (link_dims_to_read * output_num_sticks_per_halo_dim);
        }
        desc.kernels.push_back(std::move(h_reader));
        desc.kernels.push_back(std::move(h_writer));
    }  // end if(!use_h_mux)

    if (use_h_mux) {
        using tt::tt_fabric::FabricMuxChannelType;
        const size_t mux_buf_size = tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
        // The mux's map goes in program-local L1 (placed below, once the mux cores are known).
        auto hmux_cfg = tt::tt_fabric::FabricMuxConfig(
            *mesh_device,
            static_cast<uint8_t>(num_h_workers),
            0,
            np_num_buffers,
            0,
            mux_buf_size,
            /*base_l1_address=*/0);

        std::set<CoreRange> hw_crs, hm_crs;
        for (const auto& c : hmux_worker_logical) {
            hw_crs.insert(CoreRange(c));
        }
        // Mux kernel only for (link,dir) that send (edge outward dirs don't).
        for (uint32_t s = 0; s < hmux_core_logical.size(); s++) {
            const bool sends = (s % num_directions == 0) ? !is_last_device : !is_first_device;
            if (sends) {
                hm_crs.insert(CoreRange(hmux_core_logical[s]));
            }
        }
        CoreRangeSet hw_crset(hw_crs);
        CoreRangeSet hm_crset(hm_crs);
        occ_hw_workers = hw_crset;
        occ_hmux = hm_crset;
        // A line of one device sends in neither direction and has no mux.
        if (!hm_crs.empty()) {
            hmux_cfg.place_in_program_local_l1(desc, hm_crset);
        }

        // Send CB (hsend) + sender CB (c_in0) on the H worker cores
        add_cb(desc, hw_crset, hsend_cb_index, 4u * num_sticks_per_halo_dim, l1_scratch_cb_page_size_bytes, df);
        add_cb(desc, hw_crset, sender_cb_index, np_cb_num_pages, l1_scratch_cb_page_size_bytes, df);

        // H reader on worker cores (same CT layout as the standard H reader).
        std::vector<uint32_t> hr_ct = {sender_cb_index, is_padding_zeros, page_size};
        TensorAccessorArgs(input).append_to(hr_ct);
        hr_ct.push_back(h_use_l1);
        hr_ct.push_back(recv_cb_index);
        hr_ct.push_back(hsend_cb_index);
        hr_ct.push_back(h_coalesce_n);
        hr_ct.push_back(1);  // H_SIGNAL_W_RECV: this reader signals the H->W barrier after its recv drains
        auto h_reader =
            make_kernel("np_h_reader.cpp", hw_crset, std::move(hr_ct), ReaderConfigDescriptor{}, mesh_device);
        h_reader.emplace_common_runtime_args({
            input,
            halo,
            static_cast<uint32_t>(op.h_neighbor_semaphore.address()),  // smuggled-rta-ok: override
            static_cast<uint32_t>(op.barrier_semaphore.address())      // smuggled-rta-ok: override
        });

        // H-mux writer on worker cores. CT: is_padding_zeros, c_in0 (is_first local pad), hsend, stick.
        std::vector<uint32_t> hw_ct = {is_padding_zeros, sender_cb_index, hsend_cb_index, page_size};
        TensorAccessorArgs(halo).append_to(hw_ct);
        hw_ct.push_back(h_coalesce_n);
        ttnn::ccl::fabric_mux_connection_ct_args(
            num_h_workers, FabricMuxChannelType::FULL_SIZE_CHANNEL, hmux_cfg, hw_ct);
        auto h_writer =
            make_kernel("np_h_mux_writer.cpp", hw_crset, std::move(hw_ct), WriterConfigDescriptor{}, mesh_device);
        h_writer.emplace_common_runtime_args({
            input,
            halo,
            static_cast<uint32_t>(op.h_neighbor_semaphore.address())  // smuggled-rta-ok: override
        });
        if (!hm_crs.empty()) {
            hmux_kernel = make_mux_kernel(hm_crset, hmux_cfg.get_fabric_mux_compile_time_args());
        }

        // W-reader barrier targets (H workers signal these so the W reader clears its H->W wait).
        const std::vector<CoreCoord>& w_sig = use_w_mux ? mux_worker_virtual : w_fabric_virtual_cores;
        const uint32_t top_halo_total = outer_dim_size * op.np_padding_h * num_sticks_per_halo_dim;
        const uint32_t frames_per_link = outer_dim_size / num_links;
        const uint32_t frames_extra = outer_dim_size % num_links;

        for (uint32_t link = 0; link < num_links; link++) {
            const uint32_t link_f0 = link * frames_per_link + std::min(link, frames_extra);
            const uint32_t link_fc = frames_per_link + (link < frames_extra ? 1u : 0u);
            const uint32_t per_wk = link_fc / num_h_workers;
            const uint32_t extra_wk = link_fc % num_h_workers;
            for (uint32_t dir = 0; dir < num_directions; dir++) {
                const uint32_t s = link * num_directions + dir;
                CoreCoord mux_lc = hmux_core_logical[s];
                CoreCoord mux_vc = mesh_device->worker_core_from_logical_core(mux_lc);
                const bool sends = (dir == 0) ? !is_last_device : !is_first_device;
                if (sends) {
                    const auto src_id = mesh_device->get_fabric_node_id(mesh_coordinate);
                    const auto dst_id =
                        mesh_device->get_fabric_node_id(dir ? backward_coord.value() : forward_coord.value());
                    auto mux_rt =
                        hmux_cfg.get_fabric_mux_run_time_args(*mesh_device, src_id, dst_id, link, desc, {mux_lc});
                    hmux_kernel->runtime_args.emplace_back(mux_lc, std::move(mux_rt));
                }
                CoreCoord term_master_vc =
                    mesh_device->worker_core_from_logical_core(hmux_worker_logical[s * num_h_workers + 0]);
                const uint32_t h_section_base = dir ? top_halo_total : 0u;
                const uint32_t h_dev_off = (dir ? backward_coord.has_value() : forward_coord.has_value()) ? 1u : 0u;
                for (uint32_t wk = 0; wk < num_h_workers; wk++) {
                    CoreCoord wc = hmux_worker_logical[s * num_h_workers + wk];
                    CoreCoord wc_vc = hmux_worker_virtual[s * num_h_workers + wk];
                    const uint32_t wk_f0 = link_f0 + wk * per_wk + std::min(wk, extra_wk);
                    const uint32_t wk_fc = per_wk + (wk < extra_wk ? 1u : 0u);
                    // Reader RT args (same layout as the standard H reader). wk_f0 is in FRAME units here.
                    std::vector<uint32_t> r_rt = {
                        padded_input
                            ? wk_f0 * reader_frame_rows * reader_row_stride
                            : wk_f0 * num_sticks_per_halo_dim * input_halo_dim_size,  // outer_dim_offset_start_id
                        padded_input ? (op.input_pad_h * reader_row_stride + op.input_pad_w) : 0u,  // stick_start_id
                        input_halo_dim_size,
                        wk_fc,  // outer_dim_size (frames this worker owns)
                        op.np_padding_h,
                        num_sticks_per_halo_dim,
                        padded_input ? reader_row_stride : num_sticks_per_halo_dim,
                        corner_sticks_per_row,
                        padded_input ? reader_frame_rows : input_halo_dim_size};  // input_frame_rows
                    r_rt.push_back(dir ? is_last_device : is_first_device);
                    r_rt.push_back(dir ? is_first_device : is_last_device);
                    r_rt.push_back(dir);
                    // H->W barrier targets: this reader signals these W-reader cores after its recv drains.
                    constexpr uint32_t MAX_W_BARRIER_TARGETS = 16;
                    r_rt.push_back(static_cast<uint32_t>(w_sig.size()));
                    for (uint32_t t = 0; t < MAX_W_BARRIER_TARGETS; t++) {
                        r_rt.push_back(t < w_sig.size() ? w_sig[t].x : 0u);
                        r_rt.push_back(t < w_sig.size() ? w_sig[t].y : 0u);
                    }
                    h_reader.runtime_args.emplace_back(wc, std::move(r_rt));
                    // Writer RT args (np_h_mux_writer layout).
                    std::vector<uint32_t> w_rt = {
                        h_section_base + wk_f0 * op.np_padding_h * num_sticks_per_halo_dim,  // h_base
                        wk_fc,                                                               // outer_dim_count
                        op.np_padding_h,
                        num_sticks_per_halo_dim,  // num_sticks_to_read (W_dev)
                        num_sticks_per_halo_dim,  // num_sticks_per_halo_dim
                        wc_vc.x,
                        wc_vc.y,  // recv-sem target = same-dir worker
                        // is_first/is_last direction-adjusted (match np_h_reader + np_writer).
                        static_cast<uint32_t>(dir ? is_last_device : is_first_device),
                        static_cast<uint32_t>(dir ? is_first_device : is_last_device),
                        0u,
                        h_dev_off};  // route mesh, distance-in-hops
                    ttnn::ccl::fabric_mux_connection_rt_args(
                        sends,
                        /*is_termination_master=*/wk == 0,
                        FabricMuxChannelType::FULL_SIZE_CHANNEL,
                        mux_vc,
                        wk,
                        wc,
                        hmux_cfg,
                        desc,
                        term_master_vc,
                        w_rt,
                        std::nullopt);
                    h_writer.runtime_args.emplace_back(wc, std::move(w_rt));
                }
            }
        }
        desc.kernels.push_back(std::move(h_reader));
        desc.kernels.push_back(std::move(h_writer));
    }

    // ------------------------------------------------------------------------- W fabric kernels for 2D padding
    NpHaloWSetup w_setup = setup_w_fabric(
        desc,
        NpHaloWPlan{
            mesh_device,
            op,
            tensor_args,
            mesh_coordinate,
            input,
            halo,
            page_size,
            df,
            l1_scratch_cb_page_size_bytes,
            sender_cb_index,
            num_sticks_per_halo_dim,
            input_halo_dim_size,
            outer_dim_size,
            is_padding_zeros,
            is_first_w_device,
            is_last_w_device,
            num_links,
            pad2_num_links,
            num_directions,
            num_h_fabric_cores,
            num_w_workers,
            num_h_workers,
            w_coalesce_n,
            use_corner_first,
            use_w_mux,
            use_h_mux,
            np_num_buffers,
            w_forward_coord,
            w_backward_coord,
            w_forward_device_offset,
            w_backward_device_offset,
            w_rows_per_link,
            w_extra_rows,
            w_section_wleft_base,
            w_section_wright_base,
            w_fabric_logical_cores,
            w_fabric_virtual_cores,
            w_fabric_core_range,
            mux_worker_logical,
            mux_core_logical,
            mux_worker_virtual});
    if (hmux_kernel.has_value()) {
        desc.kernels.push_back(std::move(*hmux_kernel));
    }
    if (w_setup.mux_kernel.has_value()) {
        desc.kernels.push_back(std::move(*w_setup.mux_kernel));
    }

    // ------------------------------------------------------------------------ Padded-output fused mode: copy
    setup_interior_scatter(
        desc,
        op,
        tensor_args,
        NpHaloScatterGeometry{
            input, page_size, outer_dim_size, input_halo_dim_size, num_sticks_per_halo_dim, compute_grid_size},
        NpHaloOccupiedCores{np_worker_core_ranges, occ_hw_workers, occ_hmux, w_setup.occ_w_workers, w_setup.occ_wmux});
    return desc;
}

}  // namespace

WorkloadDescriptor NpHaloMeshWorkloadFactory::create_workload_descriptor(
    const NpHaloParams& operation_attributes,
    const NpHaloInputs& tensor_args,
    Tensor& /*tensor_return_value*/,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    // Synchronize before dispatching programs.
    tt::tt_metal::distributed::Synchronize(*tensor_args.input_tensor.device(), std::nullopt, {});

    WorkloadDescriptor workload_descriptor;
    const auto coords = tensor_coords.coords();
    workload_descriptor.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        workload_descriptor.programs.push_back(
            {ttnn::MeshCoordinateRange(coord), build_program_descriptor_at(operation_attributes, coord, tensor_args)});
    }
    return workload_descriptor;
}

// The tensor addresses are buffer bindings; the caller's semaphores are not in the program hash.
void NpHaloMeshWorkloadFactory::override_runtime_arguments(
    Program& program,
    const NpHaloParams& op,
    const NpHaloInputs& /*tensor_args*/,
    Tensor& /*tensor_return_value*/,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_coordinate*/) {
    const uint32_t h_sem_addr = op.h_neighbor_semaphore.address();
    const uint32_t barrier_sem_addr = op.barrier_semaphore.address();
    const uint32_t w_sem_addr = op.w_neighbor_semaphore.address();

    // The mux paths have no startup barrier in the writers; there the H reader signals the H->W barrier.
    for (const uint32_t kernel : {H_READER, H_WRITER}) {
        auto& args = GetCommonRuntimeArgs(program, kernel);
        args[2] = h_sem_addr;
        if (args.size() > 3) {
            args[3] = barrier_sem_addr;
        }
    }
    auto& w_reader_args = GetCommonRuntimeArgs(program, W_READER);
    w_reader_args[1] = barrier_sem_addr;
    w_reader_args[2] = w_sem_addr;
    auto& w_writer_args = GetCommonRuntimeArgs(program, W_WRITER);
    w_writer_args[2] = w_sem_addr;
    if (w_writer_args.size() > 3) {
        w_writer_args[3] = h_sem_addr;
    }
}

}  // namespace ttnn::experimental::prim
