// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include "reduce_to_root_op.hpp"

#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/reduction/generic/generic_reductions.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/global_semaphore.hpp"
#include <tt-metalium/execution/distributed.hpp>

namespace ttnn::operations::ccl {

inline bool mux_connection_valid(uint32_t dir, bool is_leftmost, bool is_sender_device) {
    if (is_sender_device) {
        return (dir && !is_leftmost) || (!dir && is_leftmost);
    }
    return true;
};

inline std::vector<MeshCoordinate> find_send_recv(
    uint32_t dir,
    bool is_leftmost,
    bool is_sender_device,
    bool is_root_device,
    bool is_root2_device,
    const MeshCoordinate& device_coordinate,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord) {
    std::vector<MeshCoordinate> transfer_coords;
    MeshCoordinate send_coord = device_coordinate;
    MeshCoordinate receive_coord = device_coordinate;
    if (is_sender_device) {
        if (is_leftmost) {  // left
            if (forward_coord.has_value() == 0) {
                TT_FATAL(false, "ReduceToRoot: leftmost sender device must have a forward coordinate defined.");
            }
            send_coord = device_coordinate;
            receive_coord = forward_coord.has_value() ? forward_coord.value() : device_coordinate;
        } else {  // right
            if (backward_coord.has_value() == 0) {
                TT_FATAL(false, "ReduceToRoot: rightmost sender device must have a backward coordinate defined.");
            }
            send_coord = device_coordinate;
            receive_coord = backward_coord.has_value() ? backward_coord.value() : device_coordinate;
        }
    } else if (is_root_device) {
        if (backward_coord.has_value() == 0 || forward_coord.has_value() == 0) {
            TT_FATAL(false, "ReduceToRoot: root sender device must have a fwd and backward coordinate defined.");
        }
        // switch send and recv when the device acts like a receiver
        send_coord = device_coordinate;
        auto sender_coord_1 = backward_coord.has_value() ? backward_coord.value() : device_coordinate;
        auto sender_coord_2 = forward_coord.has_value() ? forward_coord.value() : device_coordinate;
        if (dir == 0) {
            receive_coord = sender_coord_1;
        } else {
            receive_coord = sender_coord_2;
        }
    } else if (is_root2_device) {
        if (backward_coord.has_value() == 0 || forward_coord.has_value() == 0) {
            TT_FATAL(false, "ReduceToRoot: root2 sender device must have a fwd and backward coordinate defined.");
        }
        send_coord = device_coordinate;
        receive_coord = forward_coord.has_value() ? forward_coord.value() : device_coordinate;
        if (dir) {
            send_coord = device_coordinate;
            receive_coord = backward_coord.has_value() ? backward_coord.value() : device_coordinate;
        }
    }
    transfer_coords.push_back(send_coord);
    transfer_coords.push_back(receive_coord);
    return transfer_coords;
}

inline void fabric_mux_ct_args(
    const uint32_t num_workers_per_direction,
    const tt::tt_fabric::FabricMuxChannelType channel_type,
    const tt::tt_fabric::FabricMuxConfig& mux_kernel_config,
    std::vector<uint32_t>& worker_ct_args) {
    worker_ct_args.push_back(mux_kernel_config.get_num_buffers(channel_type));  // fabric_mux_num_buffers_per_channel
    worker_ct_args.push_back(
        mux_kernel_config.get_buffer_size_bytes(channel_type));  // fabric_mux_channel_buffer_size_bytes
    // A mux in program-local L1 publishes its map's address in a semaphore, which its clients wait on in place of the
    // status word; every other mux address is then an offset from that address.
    worker_ct_args.push_back(
        mux_kernel_config.is_in_program_local_l1()
            ? mux_kernel_config.get_l1_base_semaphore_id()
            : mux_kernel_config.get_status_address());  // fabric_mux_status_address or l1_base_semaphore_id
    worker_ct_args.push_back(
        mux_kernel_config.get_termination_signal_address());  // fabric_mux_termination_signal_address
    worker_ct_args.push_back(num_workers_per_direction);      // num_mux_clients
}

inline void fabric_mux_rt_args(
    const bool is_termination_master,
    const tt::tt_fabric::FabricMuxChannelType channel_type,
    const CoreCoord& mux_virtual_core,
    const uint32_t worker_id,
    const CoreCoord& worker_logical_core,
    const tt::tt_fabric::FabricMuxConfig& mux_kernel_config,
    tt::tt_metal::ProgramDescriptor& desc,
    CoreCoord termination_master_virtual_core,
    tt::tt_metal::KernelDescriptor::RTArgList& worker_rt_args) {
    auto create_semaphore = [&]() {
        const auto id = desc.find_available_semaphore_id(worker_logical_core, tt::CoreType::WORKER);
        TT_FATAL(id.has_value(), "ReduceToRoot: no semaphore id left on core {}", worker_logical_core);
        desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = *id, .core_ranges = CoreRangeSet(CoreRange(worker_logical_core)), .initial_value = 0});
        return *id;
    };
    worker_rt_args.push_back(is_termination_master);  // is_termination_master
    worker_rt_args.push_back(mux_virtual_core.x);     // fabric_mux_x
    worker_rt_args.push_back(mux_virtual_core.y);     // fabric_mux_y
    worker_rt_args.push_back(
        mux_kernel_config.get_channel_base_address(channel_type, worker_id));  // fabric_mux_channel_base_address
    worker_rt_args.push_back(
        mux_kernel_config.get_connection_info_address(channel_type, worker_id));  // fabric_mux_connection_info_address
    worker_rt_args.push_back(mux_kernel_config.get_connection_handshake_address(
        channel_type, worker_id));  // fabric_mux_connection_handshake_address
    worker_rt_args.push_back(
        mux_kernel_config.get_flow_control_address(channel_type, worker_id));  // fabric_mux_flow_control_address
    worker_rt_args.push_back(
        mux_kernel_config.get_buffer_index_address(channel_type, worker_id));  // fabric_mux_buffer_index_address
    worker_rt_args.push_back(
        mux_kernel_config.get_channel_credits_stream_id(channel_type, worker_id));  // fabric_mux_channel_id
    worker_rt_args.push_back(create_semaphore());                                   // termination_sync_address
    worker_rt_args.push_back(create_semaphore());                                   // local_fabric_mux_status_address
    worker_rt_args.push_back(create_semaphore());                                   // local_flow_control_address
    worker_rt_args.push_back(create_semaphore());                                   // local_teardown_address
    worker_rt_args.push_back(create_semaphore());                                   // local_buffer_index_address
    worker_rt_args.push_back(termination_master_virtual_core.x);                    // termination_master_noc_x
    worker_rt_args.push_back(termination_master_virtual_core.y);                    // termination_master_noc_y
}

tt::tt_metal::ProgramDescriptor build_program_descriptor(
    const ReduceToRootOp::tensor_args_t& tensor_args,
    const ReduceToRootOp::operation_attributes_t& operation_attributes,
    const MeshCoordinate& device_coordinate,
    const std::optional<ttnn::MeshCoordinate>& forward_coord,
    const std::optional<ttnn::MeshCoordinate>& backward_coord,
    const ReduceToRootOp::tensor_return_value_t& output_tensors,
    const std::vector<tt::tt_metal::GlobalSemaphore>& semaphores) {
    const MeshCoordinate& root_coord = operation_attributes.root_coord;
    const float scale_fp32 = operation_attributes.scale_fp32;
    auto* mesh_device = tensor_args.input_tensor_l.device();
    const auto& input_tensor_l = tensor_args.input_tensor_l;
    const auto& input_tensor_s = tensor_args.input_tensor_s;
    const auto& input_tensor_m = tensor_args.input_tensor_m;
    const auto& intermediate_tensor = output_tensors.at(0)[0];

    const auto& output_tensor_l = output_tensors.at(1)[0];
    const auto& output_tensor_s = output_tensors.at(1)[1];
    const auto& output_tensor_m = output_tensors.at(1)[2];

    // check which device within the column:
    // root device
    // root2 device: the intermediate device (has forward and backward neighbors) but not root
    // senders are leaf devices (only have one neighbor)

    // check which device is this one based on coordinates
    auto* device = input_tensor_l.device();
    bool is_root_device = false;
    bool is_root2_device = false;
    bool is_sender_device = false;
    bool is_leftmost = false;
    if (device_coordinate == root_coord) {
        // this is the root device
        is_root_device = true;
    } else if (device_coordinate != root_coord && backward_coord.has_value() && backward_coord.value() == root_coord) {
        // this is the intermediate device
        is_root2_device = true;
    } else if (backward_coord.has_value() && forward_coord.has_value() == 0) {
        // this is a sender device
        is_sender_device = true;
        is_leftmost = false;
    } else if (forward_coord.has_value() && backward_coord.has_value() == 0 && forward_coord.value() == root_coord) {
        // this is a sender device
        is_sender_device = true;
        is_leftmost = true;
    }
    TT_FATAL(
        is_root_device || is_root2_device || is_sender_device,
        "ReduceToRoot runs on a line of 4 devices with the root second, but device {} has no role for root {}",
        device_coordinate,
        root_coord);

    const auto semaphore_round1_addr = static_cast<uint32_t>(
        semaphores[0].address());  // smuggled-rta-ok: persistent GlobalSemaphore (parked on the WorkloadDescriptor)
    const auto semaphore_round2_addr = static_cast<uint32_t>(
        semaphores[1].address());  // smuggled-rta-ok: persistent GlobalSemaphore (parked on the WorkloadDescriptor)

    // Extract shard grid from input tensor
    TT_FATAL(input_tensor_l.is_sharded(), "Input tensor must be sharded");
    const auto& shard_spec = input_tensor_l.shard_spec().value();
    const auto& shard_grid = shard_spec.grid;

    // Get all cores from the shard grid
    std::vector<CoreCoord> all_coord_cores;
    all_coord_cores.reserve(shard_grid.num_cores());
    for (const auto& core_range : shard_grid.ranges()) {
        auto cores = corerange_to_cores(core_range, std::nullopt);
        all_coord_cores.insert(all_coord_cores.end(), cores.begin(), cores.end());
    }
    const CoreRangeSet all_cores = shard_grid;
    const uint32_t num_shard_cores = all_coord_cores.size();

    uint32_t input_l_total_num_pages = data_movement::get_num_pages(input_tensor_l);
    const uint32_t input_l_num_pages = input_l_total_num_pages / num_shard_cores;
    const uint32_t input_num_tiles = input_l_num_pages;

    const uint32_t input_page_size_bytes = input_tensor_l.tensor_spec().compute_page_size_bytes();
    const uint32_t l1_alignment =
        tt::tt_metal::experimental::get_device_properties(*mesh_device).node_local_mem_alignment();

    uint32_t packet_size_bytes = input_num_tiles * input_page_size_bytes;

    tt::tt_metal::ProgramDescriptor desc;

    // sdpa compute values
    const auto tile_width = input_tensor_l.tensor_spec().tile().get_width();
    const auto tile_height = input_tensor_l.tensor_spec().tile().get_height();

    bool use_mla = true;
    uint32_t q_heads_parallel_factor = 1;
    uint32_t head_dim_v = input_num_tiles * tile_width;
    // auto q_shape = {1, 1, 8, 512} ; //{1, B, PNH, DH};
    // auto k_shape = {1, 8, 256, 512}; //{B, NKV, S, DH};
    uint32_t PNH = 8;                            // q_shape[2],
    uint32_t DH = input_num_tiles * tile_width;  // k_shape[3];
    uint32_t DHt = DH / tile_width;
    uint32_t vDHt = use_mla ? head_dim_v / tile_width : DHt;
    uint32_t PNHt = PNH / q_heads_parallel_factor / tile_height;

    const uint32_t Sq_chunk_t = PNHt;

    const auto tiny_tile = tt::tt_metal::Tile({8, 32});
    auto stats_tile = tiny_tile;

    // Create buffers
    const uint32_t aligned_input_page_size_bytes = tt::round_up(input_page_size_bytes, l1_alignment);
    tt::DataFormat input_dataformat = tt::tt_metal::datatype_to_dataformat_converter(input_tensor_l.dtype());

    auto add_cb = [&](uint32_t cb_id, uint32_t num_pages, uint32_t page_size, tt::DataFormat data_format) {
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = num_pages * page_size,
            .core_ranges = all_cores,
            .format_descriptors = {tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_id),
                .data_format = data_format,
                .page_size = page_size,
                .tile = tt::tt_metal::TileDescriptor(stats_tile)}}});
    };
    auto add_tiles_cb = [&](uint32_t cb_id, uint32_t num_tiles) {
        add_cb(cb_id, num_tiles, aligned_input_page_size_bytes, input_dataformat);
    };

    constexpr auto compute_cb_l = tt::CBIndex::c_0;
    constexpr auto compute_cb_s = tt::CBIndex::c_1;
    constexpr auto compute_cb_m = tt::CBIndex::c_2;
    constexpr auto compute_cb_2_l = tt::CBIndex::c_3;
    constexpr auto compute_cb_2_s = tt::CBIndex::c_4;
    constexpr auto compute_cb_2_m = tt::CBIndex::c_5;
    constexpr auto packet_header_cb_id = tt::CBIndex::c_6;
    constexpr auto packet_cb_id = tt::CBIndex::c_7;
    constexpr auto intermediate_cb_l = tt::CBIndex::c_8;
    constexpr auto intermediate_cb_s = tt::CBIndex::c_9;
    constexpr auto intermediate_cb_m = tt::CBIndex::c_10;
    constexpr auto compute_out_cb_l = tt::CBIndex::c_11;
    constexpr auto compute_out_cb_s = tt::CBIndex::c_12;
    constexpr auto compute_out_cb_m = tt::CBIndex::c_13;
    constexpr auto cb_exp_max_diff_2 = tt::CBIndex::c_14;
    constexpr auto cb_exp_max_diff = tt::CBIndex::c_15;
    constexpr auto cb_m_temp = tt::CBIndex::c_16;
    constexpr auto packet_header_cb_id_2 = tt::CBIndex::c_17;
    constexpr auto packet_cb_id_2 = tt::CBIndex::c_18;
    constexpr auto cb_s_temp = tt::CBIndex::c_19;
    constexpr auto cb_s1_temp = tt::CBIndex::c_20;
    constexpr auto cb_s2_temp = tt::CBIndex::c_21;
    constexpr auto cb_l1_temp = tt::CBIndex::c_22;
    constexpr auto cb_l2_temp = tt::CBIndex::c_23;

    // The writers append the s and m pages after the l payload, so a packet is 2 aligned pages larger than the payload.
    const uint32_t total_pkt_size = packet_size_bytes + (2 * aligned_input_page_size_bytes);

    const uint32_t fabric_max_payload_size_bytes = tt::tt_fabric::get_tt_fabric_max_payload_size_bytes();
    TT_FATAL(
        total_pkt_size <= fabric_max_payload_size_bytes,
        "ReduceToRoot needs to send {} B per shard core ({} B of l payload plus 2 x {} B for the s and m pages), which "
        "exceeds the fabric maximum payload of {} B. Use a narrower l shard or a smaller page size, or raise "
        "max_packet_payload_size_bytes in FabricRouterConfig.",
        total_pkt_size,
        packet_size_bytes,
        aligned_input_page_size_bytes,
        fabric_max_payload_size_bytes);

    constexpr uint32_t num_packet_headers = 4;
    const uint32_t packet_header_size_bytes = tt::tt_fabric::get_tt_fabric_packet_header_size_bytes();
    add_cb(packet_header_cb_id, num_packet_headers, packet_header_size_bytes, tt::DataFormat::RawUInt32);
    add_cb(packet_cb_id, 2, total_pkt_size, input_dataformat);
    if (is_root2_device) {
        add_cb(packet_header_cb_id_2, num_packet_headers, packet_header_size_bytes, tt::DataFormat::RawUInt32);
        add_cb(packet_cb_id_2, 1, total_pkt_size, input_dataformat);
    }
    if (is_root_device) {
        add_tiles_cb(intermediate_cb_l, input_num_tiles);
        add_tiles_cb(intermediate_cb_s, 1);
        add_tiles_cb(intermediate_cb_m, 1);
    }
    if (!is_sender_device) {
        for (const uint32_t cb_id : {compute_cb_l, compute_cb_2_l, compute_out_cb_l, cb_l1_temp, cb_l2_temp}) {
            add_tiles_cb(cb_id, input_num_tiles);
        }
        for (const uint32_t cb_id :
             {compute_cb_s,
              compute_cb_m,
              compute_cb_2_s,
              compute_cb_2_m,
              compute_out_cb_s,
              compute_out_cb_m,
              cb_exp_max_diff_2,
              cb_exp_max_diff,
              cb_m_temp,
              cb_s_temp,
              cb_s1_temp,
              cb_s2_temp}) {
            add_tiles_cb(cb_id, 1);
        }
    }

    tt::tt_metal::KernelDescriptor reader_kernel;
    tt::tt_metal::KernelDescriptor writer_kernel;
    auto set_kernel = [&](tt::tt_metal::KernelDescriptor& kernel,
                          const char* file,
                          std::vector<uint32_t>& compile_time_args,
                          tt::tt_metal::KernelDescriptor::ConfigDescriptor config) {
        kernel.kernel_source = std::string("ttnn/cpp/ttnn/operations/ccl/reduce_to_root/device/kernels/") + file;
        kernel.core_ranges = all_cores;
        kernel.compile_time_args = compile_time_args;
        kernel.config = std::move(config);
    };
    std::vector<uint32_t> reader_ct_args;
    std::vector<uint32_t> writer_ct_args;
    std::vector<uint32_t> compute_ct_args;

    // 1. Setup muxes for each device type
    const uint32_t num_workers_per_direction = 4;
    const auto buffer_size_bytes_full_size_channel =
        tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);

    std::vector<CoreCoord> mux_cores = {
        CoreCoord(2, 0), CoreCoord(2, 1), CoreCoord(2, 2), CoreCoord(2, 3)};  // to be modified based on device type

    if (operation_attributes.input_mux_cores.has_value()) {
        mux_cores = operation_attributes.input_mux_cores.value();
    }
    auto all_mux_cores = mux_cores;
    if (is_sender_device) {
        mux_cores = {mux_cores[0], mux_cores[2]};
    }

    CoreRangeSet mux_core_range_set = CoreRangeSet(mux_cores);

    // The mux's map goes in program-local L1 (a circular buffer on the mux cores), so it stays clear of persistent
    // L1 there; its addresses are offsets until the mux publishes the map's base.
    tt::tt_fabric::FabricMuxConfig mux_kernel_config = tt::tt_fabric::FabricMuxConfig(
        *mesh_device, num_workers_per_direction, 0, 2, 0, buffer_size_bytes_full_size_channel, /*base_l1_address=*/0);
    mux_kernel_config.place_in_program_local_l1(desc, mux_core_range_set);

    tt::tt_metal::KernelDescriptor mux_kernel;
    mux_kernel.kernel_source = "tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp";
    mux_kernel.core_ranges = mux_core_range_set;
    mux_kernel.compile_time_args = mux_kernel_config.get_fabric_mux_compile_time_args();
    mux_kernel.opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
    mux_kernel.config = tt::tt_metal::DataMovementConfigDescriptor{
        .processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .noc = tt::tt_metal::NOC::RISCV_0_default};

    if (is_sender_device) {
        reader_ct_args = {input_num_tiles, input_page_size_bytes, packet_cb_id};
        set_kernel(reader_kernel, "sender_reader_kernel.cpp", reader_ct_args, tt::tt_metal::ReaderConfigDescriptor{});

        writer_ct_args = {
            0,
            packet_header_cb_id,
            packet_cb_id,
            l1_alignment,
            input_num_tiles,
            input_page_size_bytes,
            packet_size_bytes};
        writer_ct_args[0] = writer_ct_args.size();

        fabric_mux_ct_args(
            num_workers_per_direction,
            tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
            mux_kernel_config,
            writer_ct_args);

        set_kernel(writer_kernel, "sender_writer_kernel.cpp", writer_ct_args, tt::tt_metal::WriterConfigDescriptor{});
    }

    else if (is_root_device) {
        reader_ct_args = {
            0,
            packet_header_cb_id,
            packet_cb_id,
            compute_cb_2_l,
            compute_cb_2_s,
            compute_cb_2_m,
            l1_alignment,
            compute_cb_l,
            compute_cb_s,
            compute_cb_m,
            input_num_tiles,
            input_page_size_bytes,
            packet_size_bytes};
        reader_ct_args[0] = reader_ct_args.size();

        fabric_mux_ct_args(
            num_workers_per_direction,
            tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
            mux_kernel_config,
            reader_ct_args);

        set_kernel(
            reader_kernel, "root_receive_reader_kernel.cpp", reader_ct_args, tt::tt_metal::ReaderConfigDescriptor{});

        writer_ct_args = {compute_out_cb_l, compute_out_cb_s, compute_out_cb_m, input_num_tiles, input_page_size_bytes};
        set_kernel(
            writer_kernel, "root_receive_writer_kernel.cpp", writer_ct_args, tt::tt_metal::WriterConfigDescriptor{});
    } else if (is_root2_device) {
        reader_ct_args = {
            0,
            packet_header_cb_id,
            packet_cb_id,
            compute_cb_l,
            compute_cb_s,
            compute_cb_m,
            l1_alignment,
            compute_cb_2_l,
            compute_cb_2_s,
            compute_cb_2_m,
            input_num_tiles,
            input_page_size_bytes,
            packet_size_bytes};
        reader_ct_args[0] = reader_ct_args.size();

        fabric_mux_ct_args(
            num_workers_per_direction,
            tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
            mux_kernel_config,
            reader_ct_args);

        set_kernel(
            reader_kernel, "root2_receive_reader_kernel.cpp", reader_ct_args, tt::tt_metal::ReaderConfigDescriptor{});

        writer_ct_args = {
            0,
            compute_out_cb_l,
            compute_out_cb_s,
            compute_out_cb_m,
            packet_header_cb_id_2,
            packet_cb_id_2,
            l1_alignment,
            input_num_tiles,
            input_page_size_bytes,
            packet_size_bytes};
        writer_ct_args[0] = writer_ct_args.size();

        fabric_mux_ct_args(
            num_workers_per_direction,
            tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
            mux_kernel_config,
            writer_ct_args);

        set_kernel(writer_kernel, "root2_writer_kernel.cpp", writer_ct_args, tt::tt_metal::WriterConfigDescriptor{});
    }

    tt::tt_metal::KernelDescriptor compute_kernel;
    if (!is_sender_device) {
        // scale = 1/sqrt(head_size)
        // Encode scale as float-to-uint32 using union for proper bit representation
        union {
            float f;
            uint32_t u;
        } scale_union{};
        scale_union.f = scale_fp32;
        uint32_t scale_val = scale_union.u;
        uint32_t loop_size = is_root_device ? 2 : 1;

        auto compute_kernel_configuration = ttnn::init_device_compute_kernel_config(
            input_tensor_l.device()->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi4, true, false, false);

        auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
            get_compute_kernel_config_args(input_tensor_l.device()->arch(), compute_kernel_configuration);

        compute_ct_args = {compute_out_cb_l, compute_cb_l,      compute_cb_2_l,    compute_cb_s,     compute_cb_2_m,
                           compute_cb_m,     compute_out_cb_m,  cb_exp_max_diff_2, compute_cb_2_s,   cb_exp_max_diff,
                           compute_out_cb_s, cb_m_temp,         cb_s_temp,         cb_s1_temp,       cb_s2_temp,
                           cb_l1_temp,       cb_l2_temp,        scale_val,         Sq_chunk_t,       vDHt,
                           loop_size,        intermediate_cb_l, intermediate_cb_s, intermediate_cb_m};
        set_kernel(
            compute_kernel,
            "compute_kernel.cpp",
            compute_ct_args,
            tt::tt_metal::ComputeConfigDescriptor{
                .math_fidelity = math_fidelity, .fp32_dest_acc_en = true, .math_approx_mode = math_approx_mode});
        compute_kernel.opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
    }
    // set runtime args

    // Split cores into links - divide all cores evenly between links
    constexpr auto num_links = 2;
    std::vector<CoreRangeSet> cores_per_link;

    // Split cores evenly: first half to link 1, second half to link 2
    const uint32_t cores_per_link_count = num_shard_cores / num_links;
    TT_FATAL(
        num_shard_cores % num_links == 0,
        "Number of shard cores ({}) must be evenly divisible by number of links ({})",
        num_shard_cores,
        num_links);

    std::vector<CoreCoord> cores_link_1(all_coord_cores.begin(), all_coord_cores.begin() + cores_per_link_count);
    std::vector<CoreCoord> cores_link_2(all_coord_cores.begin() + cores_per_link_count, all_coord_cores.end());

    cores_per_link.push_back(CoreRangeSet(cores_link_1));
    cores_per_link.push_back(CoreRangeSet(cores_link_2));

    // Set termination master to the first core of each link
    std::vector<CoreCoord> termination_masters = {cores_link_1[0], cores_link_2[0]};
    CoreCoord termination_master = termination_masters[0];

    for (uint32_t link_idx = 0; link_idx < num_links; link_idx++) {
        uint32_t start_idx = link_idx == 0 ? 0 : 2;
        termination_master = termination_masters[link_idx];
        for (uint32_t dir = 0; dir < 2; dir++) {
            CoreCoord mux_logical_core = dir == 0 ? all_mux_cores[start_idx] : all_mux_cores[start_idx + 1];
            if (is_sender_device) {
                mux_logical_core = link_idx == 0 ? all_mux_cores[0] : all_mux_cores[2];
            }
            if (mux_connection_valid(dir, is_leftmost, is_sender_device)) {
                std::vector<uint32_t> mux_rt_args = {};
                auto transfer_coords = find_send_recv(
                    dir,
                    is_leftmost,
                    is_sender_device,
                    is_root_device,
                    is_root2_device,
                    device_coordinate,
                    forward_coord,
                    backward_coord);
                const auto& send_coord = transfer_coords[0];
                const auto& receive_coord = transfer_coords[1];
                const auto src_node_id = mesh_device->get_fabric_node_id(send_coord);
                const auto dst_node_id = mesh_device->get_fabric_node_id(receive_coord);
                mux_rt_args = mux_kernel_config.get_fabric_mux_run_time_args(
                    *mesh_device, src_node_id, dst_node_id, link_idx, desc, {mux_logical_core});
                mux_kernel.runtime_args.emplace_back(mux_logical_core, std::move(mux_rt_args));
            }
        }

        uint32_t worker_id = 0;
        for (auto c : corerange_to_cores(cores_per_link[link_idx], std::nullopt)) {
            tt::tt_metal::KernelDescriptor::RTArgList reader_runtime_args;
            tt::tt_metal::KernelDescriptor::RTArgList writer_runtime_args;

            auto data_core_coord = device->worker_core_from_logical_core(c);
            auto core_noc_x = data_core_coord.x;
            auto core_noc_y = data_core_coord.y;

            if (is_sender_device) {
                reader_runtime_args.push_back(input_tensor_l.mesh_tensor());
                reader_runtime_args.push_back(input_tensor_s.mesh_tensor());
                reader_runtime_args.push_back(input_tensor_m.mesh_tensor());
                reader_runtime_args.push_back(core_noc_x);
                reader_runtime_args.push_back(core_noc_y);
                reader_kernel.emplace_runtime_args(c, reader_runtime_args);

                writer_runtime_args.push_back(intermediate_tensor.mesh_tensor());
                writer_runtime_args.push_back(semaphore_round1_addr);
                writer_runtime_args.push_back(core_noc_x);
                writer_runtime_args.push_back(core_noc_y);
                CoreCoord mux_virtual_core = mesh_device->worker_core_from_logical_core(all_mux_cores[start_idx]);
                fabric_mux_rt_args(
                    c == termination_master,
                    tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
                    mux_virtual_core,
                    worker_id,
                    c,
                    mux_kernel_config,
                    desc,
                    mesh_device->worker_core_from_logical_core(termination_master),
                    writer_runtime_args);
                writer_kernel.emplace_runtime_args(c, writer_runtime_args);

            } else if (is_root_device) {
                CoreCoord mux_virtual_core_fwd = mesh_device->worker_core_from_logical_core(all_mux_cores[start_idx]);
                CoreCoord mux_virtual_core_bwd =
                    mesh_device->worker_core_from_logical_core(all_mux_cores[start_idx + 1]);
                // The args before those of the first mux, and the number of args per mux
                constexpr uint32_t num_leading_args = 9;
                constexpr uint32_t num_mux_args = 16;
                reader_runtime_args.push_back(num_leading_args + num_mux_args);  // index of the second mux's args
                reader_runtime_args.push_back(input_tensor_l.mesh_tensor());
                reader_runtime_args.push_back(input_tensor_s.mesh_tensor());
                reader_runtime_args.push_back(input_tensor_m.mesh_tensor());
                reader_runtime_args.push_back(intermediate_tensor.mesh_tensor());
                reader_runtime_args.push_back(semaphore_round1_addr);
                reader_runtime_args.push_back(semaphore_round2_addr);
                reader_runtime_args.push_back(core_noc_x);
                reader_runtime_args.push_back(core_noc_y);

                // first receiving from device on the left
                fabric_mux_rt_args(
                    c == termination_master,
                    tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
                    mux_virtual_core_fwd,
                    worker_id,
                    c,
                    mux_kernel_config,
                    desc,
                    mesh_device->worker_core_from_logical_core(termination_master),
                    reader_runtime_args);

                // then receiving from device on the right
                fabric_mux_rt_args(
                    c == termination_master,
                    tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
                    mux_virtual_core_bwd,
                    worker_id,
                    c,
                    mux_kernel_config,
                    desc,
                    mesh_device->worker_core_from_logical_core(termination_master),
                    reader_runtime_args);

                reader_kernel.emplace_runtime_args(c, reader_runtime_args);
                writer_runtime_args.push_back(output_tensor_l.mesh_tensor());
                writer_runtime_args.push_back(output_tensor_s.mesh_tensor());
                writer_runtime_args.push_back(output_tensor_m.mesh_tensor());
                writer_runtime_args.push_back(core_noc_x);
                writer_runtime_args.push_back(core_noc_y);
                writer_kernel.emplace_runtime_args(c, writer_runtime_args);
            } else if (is_root2_device) {
                CoreCoord mux_virtual_core_fwd = mesh_device->worker_core_from_logical_core(all_mux_cores[start_idx]);
                CoreCoord mux_virtual_core_bwd =
                    mesh_device->worker_core_from_logical_core(all_mux_cores[start_idx + 1]);
                reader_runtime_args.push_back(input_tensor_l.mesh_tensor());
                reader_runtime_args.push_back(input_tensor_s.mesh_tensor());
                reader_runtime_args.push_back(input_tensor_m.mesh_tensor());
                reader_runtime_args.push_back(intermediate_tensor.mesh_tensor());
                reader_runtime_args.push_back(semaphore_round1_addr);
                reader_runtime_args.push_back(core_noc_x);
                reader_runtime_args.push_back(core_noc_y);

                fabric_mux_rt_args(
                    c == termination_master,
                    tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
                    mux_virtual_core_fwd,
                    worker_id,
                    c,
                    mux_kernel_config,
                    desc,
                    mesh_device->worker_core_from_logical_core(termination_master),
                    reader_runtime_args);

                reader_kernel.emplace_runtime_args(c, reader_runtime_args);
                writer_runtime_args.push_back(intermediate_tensor.mesh_tensor());
                writer_runtime_args.push_back(semaphore_round2_addr);
                writer_runtime_args.push_back(core_noc_x);
                writer_runtime_args.push_back(core_noc_y);
                fabric_mux_rt_args(
                    c == termination_master,
                    tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL,
                    mux_virtual_core_bwd,
                    worker_id,
                    c,
                    mux_kernel_config,
                    desc,
                    mesh_device->worker_core_from_logical_core(termination_master),
                    writer_runtime_args);

                writer_kernel.emplace_runtime_args(c, writer_runtime_args);
            }
            worker_id++;
        }
    }

    desc.kernels.push_back(std::move(reader_kernel));
    desc.kernels.push_back(std::move(writer_kernel));
    desc.kernels.push_back(std::move(mux_kernel));
    if (!is_sender_device) {
        desc.kernels.push_back(std::move(compute_kernel));
    }
    return desc;
}

tt::tt_metal::WorkloadDescriptor ReduceToRootOp::ReduceToRoot::create_workload_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    auto* mesh_device = tensor_args.input_tensor_l.device();
    const auto sub_device_id = mesh_device->get_sub_device_ids().at(0);
    const auto available_cores =
        mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, sub_device_id);

    tt::tt_metal::WorkloadDescriptor workload;
    // One semaphore per round
    for (uint32_t round = 0; round < 2; ++round) {
        workload.semaphores.push_back(ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0));
    }
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, {});

    for (const auto& coord : tensor_coords.coords()) {
        auto neighbor = [&](int offset) {
            return ttnn::ccl::get_physical_neighbor_from_physical_coord(
                tensor_args.input_tensor_l, coord, offset, tt::tt_fabric::Topology::Linear, std::nullopt);
        };
        workload.programs.push_back(
            {.range = ttnn::MeshCoordinateRange(coord),
             .descriptor = build_program_descriptor(
                 tensor_args,
                 operation_attributes,
                 coord,
                 neighbor(1),
                 neighbor(-1),
                 tensor_return_value,
                 workload.semaphores)});
    }
    return workload;
}
}  // namespace ttnn::operations::ccl
