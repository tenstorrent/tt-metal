// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_attention_all_gather_async_multi_core_with_workers_program_factory.hpp"
#include "ring_attention_all_gather_async_device_operation_types.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include "ttnn/operations/ccl/shared_with_host/hetergeneous_data_structs.hpp"
#include "ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/math.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "cpp/ttnn/operations/ccl/common/types/ccl_types_args_emitters.hpp"
#include "cpp/ttnn/operations/ccl/common/host/ccl_command_stream_builders.hpp"
#include "cpp/ttnn/operations/ccl/common/uops/command_lowering.hpp"
#include "cpp/ttnn/operations/ccl/common/host/ccl_worker_builder.hpp"
#include "cpp/ttnn/operations/ccl/common/host/command_backend_runtime_args_overrider.hpp"
#include <optional>
#include <tuple>
#include <unordered_map>

namespace ttnn::experimental::prim {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

// Per-coord ProgramDescriptor build. Pulled into an anonymous-namespace helper so
// create_workload_descriptor() can loop coords and reuse this body verbatim. The
// CMake-provided namespace keeps file-local names distinct in unity builds.
tt::tt_metal::ProgramDescriptor build_ring_attention_all_gather_program_descriptor(
    const RingAttentionAllGatherAsyncMultiCoreWithWorkersProgramFactory::operation_attributes_t& operation_attributes,
    const RingAttentionAllGatherAsyncMultiCoreWithWorkersProgramFactory::tensor_args_t& tensor_args,
    RingAttentionAllGatherAsyncMultiCoreWithWorkersProgramFactory::tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinate& mesh_coordinate) {
    tt::tt_metal::ProgramDescriptor desc;
    std::optional<ttnn::experimental::ccl::AllGatherFusedOpSignaler> empty_fused_op_signaler;
    log_debug(tt::LogOp, "DEBUG: build_ring_attention_all_gather_program_descriptor is called");

    uint32_t device_index = ttnn::ccl::get_linearized_index_from_physical_coord(
        tensor_args.input_tensor[0], mesh_coordinate, operation_attributes.cluster_axis);

    std::optional<MeshCoordinate> forward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
        tensor_args.input_tensor[0],
        mesh_coordinate,
        1,
        operation_attributes.topology,
        operation_attributes.cluster_axis);

    std::optional<MeshCoordinate> backward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
        tensor_args.input_tensor[0],
        mesh_coordinate,
        -1,
        operation_attributes.topology,
        operation_attributes.cluster_axis);

    ring_attention_all_gather_async_multi_core_with_workers_helper(
        desc,
        tensor_args.input_tensor,
        mesh_coordinate,
        forward_coord,
        backward_coord,
        tensor_return_value,
        operation_attributes.dim,
        operation_attributes.num_links,
        operation_attributes.ring_size,
        device_index,
        operation_attributes.topology,
        operation_attributes.semaphore,
        operation_attributes.sub_device_id,
        empty_fused_op_signaler);

    return desc;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

// Returns a WorkloadDescriptor with one ProgramDescriptor per coord: device_index /
// forward_coord / backward_coord all depend on the mesh coordinate, so descriptors
// cannot be shared across coords.
tt::tt_metal::WorkloadDescriptor
RingAttentionAllGatherAsyncMultiCoreWithWorkersProgramFactory::create_workload_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor wd;
    const auto coords = tensor_coords.coords();
    wd.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        auto desc = CMAKE_UNIQUE_NAMESPACE::build_ring_attention_all_gather_program_descriptor(
            operation_attributes, tensor_args, tensor_return_value, coord);
        wd.programs.push_back({ttnn::MeshCoordinateRange(coord), std::move(desc)});
    }
    return wd;
}

namespace ring_attention_all_gather_async_dynamic {

void record_semaphore_arg_slot(
    SemaphoreArgPatch& patch,
    tt::tt_metal::Program& program,
    uint32_t kernel_idx,
    uint32_t arg_idx,
    uint32_t semaphore_idx) {
    SemaphoreArgSlot slot{.kernel_idx = kernel_idx, .arg_idx = arg_idx, .semaphore_idx = semaphore_idx};
    const auto& args_by_core = tt::tt_metal::GetRuntimeArgs(program, kernel_idx);
    for (uint32_t x = 0; x < args_by_core.size(); ++x) {
        for (uint32_t y = 0; y < args_by_core[x].size(); ++y) {
            const auto& args = args_by_core[x][y];
            if (args.size() == 0) {
                continue;
            }
            TT_FATAL(
                arg_idx < args.size(),
                "Kernel {} core ({}, {}) has {} runtime args, no semaphore arg {}",
                kernel_idx,
                x,
                y,
                args.size(),
                arg_idx);
            slot.cores.emplace_back(x, y);
        }
    }
    TT_FATAL(!slot.cores.empty(), "Kernel {} has no runtime arguments", kernel_idx);
    patch.slots.push_back(std::move(slot));
}

void record_all_gather_semaphore_arg_slots(
    SemaphoreArgPatch& patch, tt::tt_metal::Program& program, uint32_t first_kernel_idx) {
    namespace ag_detail = ttnn::ring_attention_all_gather_async_detail;
    record_semaphore_arg_slot(
        patch,
        program,
        first_kernel_idx + ag_detail::kReaderForwardKernelOffset,
        kReaderSemaphoreArg,
        kForwardSemaphoreIdx);
    record_semaphore_arg_slot(
        patch,
        program,
        first_kernel_idx + ag_detail::kWriterForwardKernelOffset,
        kWriterSemaphoreArg,
        kForwardSemaphoreIdx);
    record_semaphore_arg_slot(
        patch,
        program,
        first_kernel_idx + ag_detail::kReaderBackwardKernelOffset,
        kReaderSemaphoreArg,
        kBackwardSemaphoreIdx);
    record_semaphore_arg_slot(
        patch,
        program,
        first_kernel_idx + ag_detail::kWriterBackwardKernelOffset,
        kWriterSemaphoreArg,
        kBackwardSemaphoreIdx);
}

std::vector<uint32_t> semaphore_addresses(const std::vector<GlobalSemaphore>& semaphores) {
    std::vector<uint32_t> addresses;
    addresses.reserve(semaphores.size());
    for (const auto& semaphore : semaphores) {
        addresses.push_back(static_cast<uint32_t>(semaphore.address()));
    }
    return addresses;
}

void apply_semaphore_arg_patch(
    SemaphoreArgPatch& patch, tt::tt_metal::Program& program, const std::vector<GlobalSemaphore>& semaphores) {
    auto addresses = semaphore_addresses(semaphores);
    if (addresses == patch.addresses) {
        return;
    }
    for (const auto& slot : patch.slots) {
        TT_FATAL(
            slot.semaphore_idx < addresses.size(),
            "Kernel {} needs semaphore {}, got {} semaphores",
            slot.kernel_idx,
            slot.semaphore_idx,
            addresses.size());
        const uint32_t address = addresses[slot.semaphore_idx];
        auto& args_by_core = tt::tt_metal::GetRuntimeArgs(program, slot.kernel_idx);
        for (const auto& core : slot.cores) {
            args_by_core[core.x][core.y][slot.arg_idx] = address;
        }
    }
    patch.addresses = std::move(addresses);
}

}  // namespace ring_attention_all_gather_async_dynamic

RingAttentionAllGatherAsyncMeshWorkloadFactory::cached_mesh_workload_t
RingAttentionAllGatherAsyncMeshWorkloadFactory::create_mesh_workload(
    const RingAttentionAllGatherAsyncParams& operation_attributes,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const RingAttentionAllGatherAsyncInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value) {
    namespace dyn = ring_attention_all_gather_async_dynamic;
    auto descriptor_cached = descriptor_adapter_t::create_mesh_workload(
        operation_attributes, tensor_coords, tensor_args, tensor_return_value);
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_variables;
    for (auto& [range, program] : descriptor_cached.workload.get_programs()) {
        auto& shared = shared_variables[range];
        shared.descriptor = std::move(descriptor_cached.shared_variables.at(range));
        dyn::record_all_gather_semaphore_arg_slots(shared.semaphore_patch, program, dyn::kReaderForwardKernelIdx);
        shared.semaphore_patch.addresses = dyn::semaphore_addresses(operation_attributes.semaphore);
    }
    return {std::move(descriptor_cached.workload), std::move(shared_variables)};
}

void RingAttentionAllGatherAsyncMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const RingAttentionAllGatherAsyncParams& operation_attributes,
    const RingAttentionAllGatherAsyncInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value) {
    if (cached_workload.shared_variables.empty()) {
        return;
    }
    // Every coordinate's descriptor copy holds the same workload resources, so collect once.
    const auto collected = descriptor_adapter_t::collect_tensor_buffers(
        tensor_args,
        tensor_return_value,
        cached_workload.shared_variables.begin()->second.descriptor.workload_descriptor);
    for (auto& [range, program] : cached_workload.workload.get_programs()) {
        auto& shared = cached_workload.shared_variables.at(range);
        if (!shared.descriptor.resolved_bindings.empty()) {
            tt::tt_metal::apply_resolved_bindings(program, shared.descriptor.resolved_bindings, collected.buffers);
        }
        ring_attention_all_gather_async_dynamic::apply_semaphore_arg_patch(
            shared.semaphore_patch, program, operation_attributes.semaphore);
    }
}

}  // namespace ttnn::experimental::prim

namespace ttnn {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

constexpr uint32_t kBatchDimension = 0;
constexpr uint32_t kHeadDimension = 1;
constexpr uint32_t kSequenceDimension = 2;
constexpr uint32_t kWidthDimension = 3;

// Independent performance tunables. Keep these named rather than deriving one from another: the reader prefetch
// window and writer header pool protect different pipelines.
constexpr uint32_t kPrefetchPackets = 4;
// The halo writer scatters up to the fabric's scatter-write chunk limit (NOC_SCATTER_WRITE_MAX_CHUNKS).
constexpr uint32_t kMaxHaloPagesPerPacket = 4;
constexpr uint32_t kPacketHeaderSlots = 8;
constexpr uint32_t kDoubleBufferingFactor = 2;
constexpr uint32_t kMaxScatterPagesPerPacket = 2;

constexpr uint32_t kSingleWorkerPerLink = 1;
constexpr uint32_t kContiguousPagesAdvanced = 1;
constexpr bool kForwardDirection = true;
constexpr bool kBackwardDirection = false;

bool supports_output_bank_owned_schedule(
    const std::vector<Tensor>& output_tensors, int32_t dim, uint32_t transport_page_size) {
    if (dim != kSequenceDimension || output_tensors.empty() || transport_page_size == 0) {
        return false;
    }
    const auto* device = output_tensors.front().device();
    const uint32_t num_dram_banks = device->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    return device->arch() == tt::ARCH::BLACKHOLE && num_dram_banks > 0 &&
           std::all_of(
               output_tensors.begin(),
               output_tensors.end(),
               [transport_page_size, device](const Tensor& tensor) {
                   return tensor.device() == device && tensor.buffer()->is_dram() &&
                          tensor.buffer()->buffer_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED &&
                          tensor.buffer()->aligned_page_size() == transport_page_size;
               }) &&
           tt::tt_fabric::get_tt_fabric_max_payload_size_bytes() / transport_page_size >= kMaxScatterPagesPerPacket;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

bool ring_attention_all_gather_async_detail::uses_output_bank_owned_schedule(
    const std::vector<Tensor>& input_tensors, const std::vector<Tensor>& output_tensors, int32_t dim) {
    return !input_tensors.empty() && CMAKE_UNIQUE_NAMESPACE::supports_output_bank_owned_schedule(
                                         output_tensors, dim, input_tensors.front().buffer()->page_size());
}

void ring_attention_neighbor_halo_exchange_helper(
    tt::tt_metal::ProgramDescriptor& desc,
    const std::vector<Tensor>& input_tensors,
    const MeshCoordinate& target_device_coord,
    const MeshCoordinate& transport_device_coord,
    const MeshCoordinate& unicast_destination_coord,
    std::vector<Tensor>& output_tensors,
    uint32_t num_links,
    uint32_t ring_size,
    uint32_t ring_index,
    ttnn::ccl::Topology topology,
    const std::vector<GlobalSemaphore>& semaphores,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    const ttnn::experimental::ccl::AllGatherFusedOpSignaler& fused_op_signaler,
    CoreCoord core_grid_offset,
    ttnn::ccl::CoreAllocationStrategy core_allocation_strategy,
    std::optional<uint32_t> input_batch_slice_idx,
    std::optional<uint32_t> gather_valid_Ht,
    const RingAttentionNeighborHaloConfig& halo) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    using tt::tt_metal::CBDescriptor;
    using tt::tt_metal::CBFormatDescriptor;
    using tt::tt_metal::KernelDescriptor;
    using tt::tt_metal::ReaderConfigDescriptor;
    using tt::tt_metal::SemaphoreDescriptor;
    using tt::tt_metal::WriterConfigDescriptor;

    TT_FATAL(!input_tensors.empty() && input_tensors.size() == output_tensors.size(), "Invalid halo tensor list");
    TT_FATAL(
        semaphores.size() >= 4,
        "Neighbor halo requires four global semaphores: backward all-gather, forward all-gather, halo arrivals and "
        "halo receiver credits. Sliding-window models must allocate 4 semaphores; non-halo models may allocate 2");
    for (const auto& credit : halo.credits) {
        TT_FATAL(
            credit.sender_noc.size() == num_links,
            "Neighbor halo credit has {} sender cores for {} links",
            credit.sender_noc.size(),
            num_links);
        TT_FATAL(
            credit.send_backward == halo.send_backward || halo.credit_transport_coord.has_value(),
            "Neighbor halo credit against the data direction needs a second fabric connection");
    }
    TT_FATAL(
        halo.derives_cache_batch_on_device() == halo.derives_start_on_device(),
        "Neighbor halo slot_id and kv_actual_isl metadata must be supplied together");

    auto* mesh_device = input_tensors.front().device();
    const bool wrap_endpoint = ring_index == 0 || ring_index + 1 == ring_size;
    const auto transport_topology = wrap_endpoint ? topology : ttnn::ccl::Topology::Linear;
    auto mutable_input_tensors = input_tensors;
    const auto op_config = ttnn::ccl::CCLOpConfig(mutable_input_tensors, output_tensors, transport_topology);
    auto unicast_forward_args = std::get<0>(ccl::get_forward_backward_line_unicast_configuration(
        target_device_coord, unicast_destination_coord, std::nullopt, mesh_device));
    if (tt::tt_fabric::is_1d_fabric_config(tt::tt_fabric::GetFabricConfig(*mesh_device))) {
        unicast_forward_args[1] = halo.distance;
    }

    const auto [worker_core_range, worker_cores] = ttnn::ccl::choose_worker_cores(
        num_links,
        kSingleWorkerPerLink,
        mesh_device,
        sub_device_id,
        core_grid_offset,
        std::nullopt,
        core_allocation_strategy);
    const CoreRangeSet workers(worker_core_range);

    const uint32_t page_size = op_config.get_page_size();
    const uint32_t packet_buffer_bytes = tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
    const uint32_t pages_per_packet = std::min(packet_buffer_bytes / page_size, kMaxHaloPagesPerPacket);
    const uint32_t cb_pages = kDoubleBufferingFactor * kPrefetchPackets * pages_per_packet;
    const auto data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensors.front().dtype());
    constexpr uint32_t data_cb = tt::CB::c_in2;
    constexpr uint32_t packet_header_cb = tt::CB::c_in1;
    constexpr uint32_t reader_meta_cb = tt::CB::c_in4;
    constexpr uint32_t writer_meta_cb = tt::CB::c_in5;
    constexpr uint32_t meta_cb_page_size = 32;
    const uint32_t packet_header_bytes = tt::tt_fabric::get_tt_fabric_packet_header_size_bytes();

    desc.cbs.push_back(CBDescriptor{
        .total_size = cb_pages * page_size,
        .core_ranges = workers,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(data_cb), .data_format = data_format, .page_size = page_size}}},
    });
    desc.cbs.push_back(CBDescriptor{
        .total_size = kPacketHeaderSlots * packet_header_bytes * kDoubleBufferingFactor,
        .core_ranges = workers,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(packet_header_cb),
            .data_format = tt::DataFormat::RawUInt32,
            .page_size = packet_header_bytes}}},
    });
    if (halo.derives_start_on_device()) {
        for (const uint32_t meta_cb : {reader_meta_cb, writer_meta_cb}) {
            desc.cbs.push_back(CBDescriptor{
                .total_size = meta_cb_page_size,
                .core_ranges = workers,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(meta_cb),
                    .data_format = tt::DataFormat::RawUInt32,
                    .page_size = meta_cb_page_size,
                }}},
            });
        }
    }

    const uint32_t num_inputs = input_tensors.size();
    KernelDescriptor reader_kernel{};
    reader_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/kernels/"
        "ring_attention_neighbor_halo_reader.cpp";
    reader_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_kernel.core_ranges = workers;
    reader_kernel.config = WriterConfigDescriptor{};
    reader_kernel.compile_time_args = {
        ring_index,
        ring_size,
        data_cb,
        pages_per_packet,
        page_size,
        num_inputs,
        kPrefetchPackets,
        reader_meta_cb,
        static_cast<uint32_t>(halo.collects_arrivals()),
        halo.arrivals_expected,
        static_cast<uint32_t>(halo.multicast())};
    for (uint32_t input = 0; input < num_inputs; ++input) {
        reader_kernel.compile_time_args.push_back(page_size);
    }
    for (const auto& input : input_tensors) {
        tt::tt_metal::TensorAccessorArgs(input.buffer()).append_to(reader_kernel.compile_time_args);
    }
    // Metadata accessors follow the input accessors.
    reader_kernel.compile_time_args.push_back(halo.derives_start_on_device() ? 1u : 0u);
    if (halo.derives_start_on_device()) {
        tt::tt_metal::TensorAccessorArgs(halo.slot_id->buffer()).append_to(reader_kernel.compile_time_args);
        tt::tt_metal::TensorAccessorArgs(halo.kv_actual_isl->buffer()).append_to(reader_kernel.compile_time_args);
    }

    KernelDescriptor writer_kernel{};
    writer_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/kernels/"
        "ring_attention_neighbor_halo_writer.cpp";
    writer_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_kernel.core_ranges = workers;
    writer_kernel.config = ReaderConfigDescriptor{};
    writer_kernel.compile_time_args = {
        packet_header_cb,
        data_cb,
        pages_per_packet,
        page_size,
        num_inputs,
        unicast_forward_args[0],
        unicast_forward_args[1],
        static_cast<uint32_t>(halo.send_backward),
        writer_meta_cb,
        static_cast<uint32_t>(halo.multicast()),
    };
    for (uint32_t input = 0; input < num_inputs; ++input) {
        writer_kernel.compile_time_args.push_back(page_size);
    }
    for (const auto& output : output_tensors) {
        tt::tt_metal::TensorAccessorArgs(output.buffer()).append_to(writer_kernel.compile_time_args);
    }
    writer_kernel.compile_time_args.push_back(halo.derives_start_on_device() ? 1u : 0u);
    if (halo.derives_start_on_device()) {
        tt::tt_metal::TensorAccessorArgs(halo.kv_actual_isl->buffer()).append_to(writer_kernel.compile_time_args);
    }

    auto halo_signaler = fused_op_signaler;
    const auto worker_list = corerange_to_cores(workers, std::nullopt, true);
    if (worker_list.size() > 1) {
        const uint32_t sem_id = desc.semaphores.size();
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = sem_id,
            .core_type = tt::CoreType::WORKER,
            .core_ranges = workers,
            .initial_value = 0,
        });
        halo_signaler.all_gather_worker_sync_semaphore = sem_id;
    }
    halo_signaler.all_gather_worker_cores_noc.clear();
    for (const auto& worker : worker_list) {
        halo_signaler.all_gather_worker_cores_noc.push_back(mesh_device->worker_core_from_logical_core(worker));
    }
    halo_signaler.initialized_all_gather = true;

    // semaphores[0]/[1] coordinate the backward/forward all-gather directions. Keep halo
    // arrivals on semaphores[2] so the protocols cannot consume each other's signals.
    const auto& halo_semaphore = semaphores.at(2);
    const auto& credit_semaphore = semaphores.at(3);
    for (uint32_t link = 0; link < num_links; ++link) {
        KernelDescriptor::RTArgList reader_args;
        reader_args.push_back(static_cast<uint32_t>(
            halo_semaphore.address()));  // smuggled-rta-ok: re-applied via override_runtime_arguments()
        reader_args.push_back(link);
        KernelDescriptor::RTArgList writer_args;
        const CoreCoord worker_physical = mesh_device->worker_core_from_logical_core(worker_cores[link]);
        // Every exchange increments the SAME per-link core's semaphore on the receiver, so one reader
        // per link can wait for the whole halo. Sender and receiver lay out workers identically, so the
        // sender's rendezvous cores are also the receiver's.
        TT_FATAL(
            !halo.has_rendezvous() || halo.rendezvous_noc.size() == num_links,
            "Neighbor halo has {} rendezvous cores for {} links",
            halo.rendezvous_noc.size(),
            num_links);
        const CoreCoord arrival_core = halo.has_rendezvous() ? halo.rendezvous_noc[link] : worker_physical;
        writer_args.push_back(arrival_core.x);
        writer_args.push_back(arrival_core.y);
        writer_args.push_back(static_cast<uint32_t>(
            halo_semaphore.address()));  // smuggled-rta-ok: re-applied via override_runtime_arguments()

        writer_args.push_back(link);
        writer_args.push_back(static_cast<uint32_t>(
            credit_semaphore.address()));  // smuggled-rta-ok: re-applied via override_runtime_arguments()

        std::vector<uint32_t> halo_input_Wt;
        halo_input_Wt.reserve(num_inputs);
        for (uint32_t input = 0; input < num_inputs; ++input) {
            const auto input_shape = input_tensors[input].padded_shape();
            const auto output_shape = output_tensors[input].padded_shape();
            const uint32_t input_heads = input_shape[kHeadDimension];
            const uint32_t input_Wt = input_shape[kWidthDimension] / tt::constants::TILE_WIDTH;
            const uint32_t input_Ht = input_shape[kSequenceDimension] / tt::constants::TILE_HEIGHT;
            const uint32_t output_Wt = output_shape[kWidthDimension] / tt::constants::TILE_WIDTH;
            const uint32_t output_Ht = output_shape[kSequenceDimension] / tt::constants::TILE_HEIGHT;
            TT_FATAL(
                output_Wt == input_Wt,
                "Neighbor halo requires matching input/output tile widths, got input Wt={} and output Wt={}",
                input_Wt,
                output_Wt);
            const uint32_t tail_rows = halo.tail_rows();
            const uint32_t dest_end =
                halo.send_to_next_count_Ht == tail_rows ? halo.dest_row_base : halo.second_dest_row_base;
            TT_FATAL(
                output_Ht >= dest_end + tail_rows,
                "Neighbor halo output has {} tile rows but hop {} requires {}",
                output_Ht,
                halo.hop,
                dest_end + tail_rows);
            TT_FATAL(
                halo.send_to_next_start_Ht <= input_Ht && tail_rows <= input_Ht - halo.send_to_next_start_Ht,
                "Neighbor halo [{}, {}) exceeds input Ht={}",
                halo.send_to_next_start_Ht,
                halo.send_to_next_start_Ht + halo.send_to_next_count_Ht,
                input_Ht);

            const uint32_t range_start_page = 0;
            TT_FATAL(
                halo.send_to_next_count_Ht == tail_rows ||
                    (halo.send_second_start_Ht <= input_Ht && tail_rows <= input_Ht - halo.send_second_start_Ht),
                "Second neighbor halo exceeds the input cache");
            const uint32_t range_page_count = halo.send_to_next_count_Ht * input_Wt;
            const uint32_t valid_pages = std::min(gather_valid_Ht.value_or(input_Ht), input_Ht) * input_Wt;
            TT_FATAL(
                (halo.send_to_next_start_Ht + tail_rows) * input_Wt <= valid_pages &&
                    (halo.send_to_next_count_Ht == tail_rows ||
                     (halo.send_second_start_Ht + tail_rows) * input_Wt <= valid_pages),
                "Neighbor halo [{}, {}) exceeds the valid per-head page prefix {}",
                range_start_page,
                range_start_page + range_page_count,
                valid_pages);
            TT_FATAL(
                range_page_count >= num_links,
                "Neighbor halo has {} pages for {} links; every worker must send at least one page",
                range_page_count,
                num_links);
            const uint32_t pages_per_worker = range_page_count / num_links;
            const uint32_t remainder = range_page_count % num_links;
            const uint32_t input_tile_start = range_start_page + link * pages_per_worker + std::min(link, remainder);
            const uint32_t input_tile_end =
                range_start_page + (link + 1) * pages_per_worker + std::min(link + 1, remainder);
            TT_FATAL(
                !input_batch_slice_idx.has_value() || *input_batch_slice_idx < input_shape[kBatchDimension],
                "input_batch_slice_idx={} out of range for input batch={}",
                input_batch_slice_idx.value_or(0),
                input_shape[kBatchDimension]);
            const uint32_t batch_head_count = input_batch_slice_idx.has_value() || halo.derives_cache_batch_on_device()
                                                  ? input_heads
                                                  : input_shape[kBatchDimension] * input_heads;
            const uint32_t input_batch_base = ttnn::ring_attention_all_gather_async_detail::input_batch_base_pages(
                input_batch_slice_idx.value_or(0), input_heads, input_Ht, input_Wt);

            reader_args.push_back(input_Ht * input_Wt);
            reader_args.push_back(batch_head_count);
            reader_args.push_back(input_tile_start);
            reader_args.push_back(input_tile_end);
            reader_args.push_back(input_batch_base);
            reader_args.push_back(halo.send_to_next_start_Ht * input_Wt);
            reader_args.push_back(halo.send_second_start_Ht * input_Wt);
            reader_args.push_back(tail_rows * input_Wt);
            if (halo.derives_cache_batch_on_device()) {
                reader_args.push_back(input_shape[kBatchDimension]);
            }

            writer_args.push_back(output_Ht * output_Wt);
            writer_args.push_back(batch_head_count);
            writer_args.push_back(input_tile_start);
            writer_args.push_back(input_tile_end);
            // Where this hop's block starts in each of the receiver's halo slots, and the pages per tail.
            writer_args.push_back(halo.dest_row_base * output_Wt);
            writer_args.push_back(halo.second_dest_row_base * output_Wt);
            writer_args.push_back(tail_rows * output_Wt);
            halo_input_Wt.push_back(input_Wt);
        }

        if (halo.multicast()) {
            for (auto* args : {&reader_args, &writer_args}) {
                args->push_back(halo.hop_origin_rows.size());
                for (const uint32_t origin : halo.hop_origin_rows) {
                    args->push_back(origin);
                }
            }
            for (const uint32_t wt : halo_input_Wt) {
                reader_args.push_back(wt);
            }
        }

        // Runtime metadata follows the tensor descriptors and precedes accessor addresses.
        if (halo.derives_start_on_device()) {
            uint32_t cache_local_tile_rows = input_tensors.front().padded_shape()[2] / tt::constants::TILE_HEIGHT;
            for (const auto& input : input_tensors) {
                cache_local_tile_rows = std::min(
                    cache_local_tile_rows, static_cast<uint32_t>(input.padded_shape()[2] / tt::constants::TILE_HEIGHT));
            }
            uint32_t halo_slot_count =
                output_tensors.front().padded_shape()[2] / tt::constants::TILE_HEIGHT / halo.halo_tile_rows;
            for (const auto& output : output_tensors) {
                halo_slot_count = std::min(
                    halo_slot_count,
                    static_cast<uint32_t>(output.padded_shape()[2] / tt::constants::TILE_HEIGHT / halo.halo_tile_rows));
            }
            const auto append_halo_meta =
                [&](KernelDescriptor::RTArgList& args, bool with_cache_batch, bool with_ring_size) {
                    if (with_cache_batch) {
                        args.push_back(halo.slot_id->buffer());
                        args.push_back(halo.kv_cache_num_layers);
                        args.push_back(halo.kv_cache_layer_idx);
                    }
                    args.push_back(halo.kv_actual_isl->buffer());
                    args.push_back(halo.q_local_tile_rows);
                    args.push_back(halo.halo_tile_rows);
                    args.push_back(cache_local_tile_rows);
                    args.push_back(halo_slot_count);
                    args.push_back(halo.source_device);
                    if (with_ring_size) {
                        args.push_back(ring_size);
                    }
                    args.push_back(num_links);
                    args.push_back(halo.hop);
                    for (const uint32_t wt : halo_input_Wt) {
                        args.push_back(wt);
                    }
                };
            // The reader has ring_size as a compile-time arg; the writer does not.
            append_halo_meta(reader_args, /*with_cache_batch=*/true, /*with_ring_size=*/false);
            append_halo_meta(writer_args, /*with_cache_batch=*/false, /*with_ring_size=*/true);
        }
        for (const auto& input : input_tensors) {
            reader_args.push_back(input.buffer());
        }
        std::vector<uint32_t> signaler_args;
        halo_signaler.push_all_gather_fused_op_rt_args(signaler_args, num_links, link, 0);
        reader_args.append(signaler_args);
        reader_kernel.emplace_runtime_args(worker_cores[link], reader_args);

        for (const auto& output : output_tensors) {
            writer_args.push_back(output.buffer());
        }
        // FabricConnectionManager consumes flags in forward-then-backward order. The linear
        // wrap sender uses the backward connection, so its sender descriptor must follow the
        // backward flag instead of the forward one.
        const std::optional<MeshCoordinate> data_neighbour = transport_device_coord;
        const auto append_connection = [&](const std::optional<MeshCoordinate>& neighbour) {
            writer_args.push_back(neighbour.has_value() ? 1u : 0u);
            if (!neighbour.has_value()) {
                return;
            }
            std::vector<uint32_t> fabric_args;
            tt::tt_fabric::append_fabric_connection_rt_args(
                *mesh_device,
                mesh_device->get_fabric_node_id(target_device_coord),
                mesh_device->get_fabric_node_id(neighbour.value()),
                halo.link_base + link,
                desc,
                worker_cores[link],
                fabric_args);
            writer_args.append(fabric_args);
        };
        append_connection(halo.send_backward ? halo.credit_transport_coord : data_neighbour);
        append_connection(halo.send_backward ? data_neighbour : halo.credit_transport_coord);
        // Link hand-off, read by the writer straight after the fabric args; both flags are 0 when
        // this hop owns its link.
        writer_args.push_back(static_cast<uint32_t>(halo.waits_for_predecessor));
        writer_args.push_back(static_cast<uint32_t>(halo.signals_successor));
        writer_args.push_back(halo.chain_semaphore_id);
        writer_args.push_back(halo.successor_noc_x);
        writer_args.push_back(halo.successor_noc_y);
        writer_args.push_back(halo.credits_expected);
        writer_args.push_back(halo.credits.size());
        for (const auto& credit : halo.credits) {
            writer_args.push_back(static_cast<uint32_t>(credit.send_backward));
            writer_args.push_back(credit.route_arg0);
            writer_args.push_back(credit.route_arg1);
            writer_args.push_back(credit.sender_noc[link].x);
            writer_args.push_back(credit.sender_noc[link].y);
        }
        writer_kernel.emplace_runtime_args(worker_cores[link], writer_args);
    }

    desc.kernels.push_back(std::move(reader_kernel));
    desc.kernels.push_back(std::move(writer_kernel));
}

void ring_attention_all_gather_async_multi_core_with_workers_helper(
    tt::tt_metal::ProgramDescriptor& desc,
    const std::vector<Tensor>& input_tensor,
    const MeshCoordinate& target_device_coord,
    std::optional<MeshCoordinate> forward_device_coord,
    std::optional<MeshCoordinate> backward_device_coord,
    std::vector<Tensor>& output_tensor,
    int32_t dim,
    uint32_t num_links,
    uint32_t ring_size,
    uint32_t ring_index,
    ttnn::ccl::Topology topology,
    const std::vector<GlobalSemaphore>& semaphore,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<ttnn::experimental::ccl::AllGatherFusedOpSignaler>& fused_op_signaler,
    const CoreCoord core_grid_offset,
    ttnn::ccl::CoreAllocationStrategy core_allocation_strategy,
    std::optional<uint32_t> input_batch_slice_idx,
    std::optional<uint32_t> gather_valid_Ht,
    std::optional<Tensor> slot_id,
    std::optional<Tensor> kv_actual_isl,
    uint32_t chunk_local_tiles,
    uint32_t kv_cache_num_layers,
    uint32_t kv_cache_layer_idx,
    bool split_forwarding_enabled,
    bool partial_readiness_enabled,
    RingAttentionRankMapping rank_mapping,
    RingAttentionBalance* balance,
    const std::optional<Tensor>& page_table) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    using tt::tt_metal::CBDescriptor;
    using tt::tt_metal::CBFormatDescriptor;
    using tt::tt_metal::KernelDescriptor;
    using tt::tt_metal::ReaderConfigDescriptor;
    using tt::tt_metal::SemaphoreDescriptor;
    using tt::tt_metal::WriterConfigDescriptor;

    auto* mesh_device = input_tensor[0].device();
    // Preserve a single axis-mode kernel shape regardless of the parent mesh geometry.
    // The mapping is compile-time disabled in this mode, so nonzero dimensions would
    // only create redundant JIT variants.
    if (!rank_mapping.full_mesh) {
        rank_mapping = {};
    }
    // Linear here is a full-mesh open path; the neighbour checks below adapt to it.
    TT_FATAL(
        !rank_mapping.full_mesh || topology == ttnn::ccl::Topology::Ring || topology == ttnn::ccl::Topology::Linear,
        "full-mesh ring-attention all-gather requires Ring or Linear topology");
    TT_FATAL(
        !rank_mapping.full_mesh || (rank_mapping.mesh_rows > 0 && rank_mapping.mesh_cols > 0 &&
                                    rank_mapping.mesh_rows * rank_mapping.mesh_cols == ring_size),
        "invalid full-mesh rank mapping: rows={}, cols={}, ring_size={}",
        rank_mapping.mesh_rows,
        rank_mapping.mesh_cols,
        ring_size);
    if (rank_mapping.full_mesh) {
        const auto live_mesh_shape = mesh_device->shape();
        TT_FATAL(
            live_mesh_shape.dims() == 2 && live_mesh_shape[0] == rank_mapping.mesh_rows &&
                live_mesh_shape[1] == rank_mapping.mesh_cols,
            "full-mesh ring-attention mapping {}x{} does not match live mesh shape {}",
            rank_mapping.mesh_rows,
            rank_mapping.mesh_cols,
            live_mesh_shape);
        TT_FATAL(
            rank_mapping.mesh_rows > 1 && rank_mapping.mesh_cols > 1,
            "full-mesh ring-attention requires both mesh dimensions greater than one, got {}x{}",
            rank_mapping.mesh_rows,
            rank_mapping.mesh_cols);
        TT_FATAL(
            tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(*mesh_device)),
            "full-mesh ring-attention requires Fabric2D");
        TT_FATAL(
            target_device_coord.dims() == 2,
            "full-mesh ring-attention target coordinate must be 2D, got {}",
            target_device_coord);
        TT_FATAL(
            target_device_coord[0] < rank_mapping.mesh_rows && target_device_coord[1] < rank_mapping.mesh_cols,
            "full-mesh ring-attention target coordinate {} is outside {}x{} mesh",
            target_device_coord,
            rank_mapping.mesh_rows,
            rank_mapping.mesh_cols);
        const uint32_t rank_from_coordinate = ttnn::ccl::snake_ring::index_from_coordinate(
            target_device_coord[0],
            target_device_coord[1],
            rank_mapping.mesh_rows,
            rank_mapping.mesh_cols,
            rank_mapping.orientation);
        TT_FATAL(
            rank_from_coordinate == ring_index,
            "full-mesh ring-attention transport rank {} does not match target coordinate {} (expected {})",
            ring_index,
            target_device_coord,
            rank_from_coordinate);
        // An even lane count is what lets the walk return to rank 0; an open path never does.
        const bool closed = topology == ttnn::ccl::Topology::Ring;
        if (closed) {
            const uint32_t lane_count = rank_mapping.orientation == ttnn::ccl::snake_ring::Orientation::Row
                                            ? rank_mapping.mesh_rows
                                            : rank_mapping.mesh_cols;
            TT_FATAL(
                lane_count % 2 == 0,
                "full-mesh ring-attention snake closure requires an even lane count, got {}",
                lane_count);
        }

        const auto coordinate_for_rank = [&](uint32_t transport_rank) {
            return MeshCoordinate(
                ttnn::ccl::snake_ring::coordinate_row(
                    transport_rank, rank_mapping.mesh_rows, rank_mapping.mesh_cols, rank_mapping.orientation),
                ttnn::ccl::snake_ring::coordinate_col(
                    transport_rank, rank_mapping.mesh_rows, rank_mapping.mesh_cols, rank_mapping.orientation));
        };
        // On an open path the end ranks are dead in one direction, exactly as on an axis line.
        if (closed || ring_index + 1 < ring_size) {
            const auto expected_forward = coordinate_for_rank((ring_index + 1) % ring_size);
            TT_FATAL(
                forward_device_coord.has_value() && *forward_device_coord == expected_forward,
                "full-mesh ring-attention forward neighbor for transport rank {} must be {}, got {}",
                ring_index,
                expected_forward,
                forward_device_coord);
        } else {
            TT_FATAL(
                !forward_device_coord.has_value(),
                "full-mesh open path must leave transport rank {} without a forward neighbor, got {}",
                ring_index,
                forward_device_coord);
        }
        if (closed || ring_index > 0) {
            const auto expected_backward = coordinate_for_rank((ring_index + ring_size - 1) % ring_size);
            TT_FATAL(
                backward_device_coord.has_value() && *backward_device_coord == expected_backward,
                "full-mesh ring-attention backward neighbor for transport rank {} must be {}, got {}",
                ring_index,
                expected_backward,
                backward_device_coord);
        } else {
            TT_FATAL(
                !backward_device_coord.has_value(),
                "full-mesh open path must leave transport rank {} without a backward neighbor, got {}",
                ring_index,
                backward_device_coord);
        }
    }
    [[maybe_unused]] const bool is_first_chip = ring_index == 0;
    [[maybe_unused]] const bool is_last_chip = ring_index == ring_size - 1;
    log_trace(
        tt::LogOp,
        "DEBUG: device: {}, is_first_chip: {}, is_last_chip: {}",
        input_tensor.at(0).device()->id(),
        is_first_chip,
        is_last_chip);

    /* All gather fusion */
    const bool fuse_op = fused_op_signaler.has_value();

    std::optional<ttnn::experimental::ccl::AllGatherFusedOpSignaler> fused_op_signaler_sender_workers;
    std::optional<ttnn::experimental::ccl::AllGatherFusedOpSignaler> fused_op_signaler_forward;
    std::optional<ttnn::experimental::ccl::AllGatherFusedOpSignaler> fused_op_signaler_backward;

    if (fuse_op) {
        fused_op_signaler_backward = fused_op_signaler.value();
        fused_op_signaler_sender_workers = fused_op_signaler.value();
        fused_op_signaler_forward = fused_op_signaler.value();
    }

    // Get OP Config, topology config
    std::vector<Tensor> input_tensors = input_tensor;
    const std::vector<Tensor>& output_tensors = output_tensor;
    const auto& op_config = ttnn::ccl::CCLOpConfig(input_tensors, output_tensors, topology);
    auto [unicast_forward_args, unicast_backward_args] = ccl::get_forward_backward_line_unicast_configuration(
        target_device_coord, forward_device_coord, backward_device_coord, mesh_device);
    auto [num_targets_forward, num_targets_backward, dynamic_alternate] =
        ttnn::ccl::get_forward_backward_configuration(ring_size, ring_index, topology);
    (void)dynamic_alternate;
    if (topology == ttnn::ccl::Topology::Ring && ring_index % 2 == 0) {
        std::swap(num_targets_forward, num_targets_backward);
    }
    // L1 Scratch CB Creation
    const uint32_t max_payload_size_bytes = tt::tt_fabric::get_tt_fabric_max_payload_size_bytes();
    const uint32_t l1_scratch_cb_page_size_bytes = op_config.get_page_size();
    const uint32_t num_dram_banks = mesh_device->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    const bool output_bank_owned_schedule =
        ring_attention_all_gather_async_detail::uses_output_bank_owned_schedule(input_tensor, output_tensor, dim);
    if (partial_readiness_enabled) {
        TT_FATAL(fuse_op, "Partial all-gather readiness requires a fused consumer");
        TT_FATAL(topology == ttnn::ccl::Topology::Ring, "Partial all-gather readiness requires Ring topology");
        TT_FATAL(
            num_targets_forward > 0 && num_targets_backward > 0,
            "Partial all-gather readiness requires active traffic in both ring directions");
        TT_FATAL(
            output_bank_owned_schedule,
            "Partial all-gather readiness currently requires the bank-owned packet schedule");
        TT_FATAL(!split_forwarding_enabled, "Partial readiness and split forwarding cannot be enabled together");
        TT_FATAL(input_tensor.size() == 1, "Partial all-gather readiness currently supports one input tensor");
        const auto shape = input_tensor.front().padded_shape();
        const uint32_t batch_heads =
            (input_batch_slice_idx.has_value() ? 1u : shape[kBatchDimension]) * shape[kHeadDimension];
        TT_FATAL(
            batch_heads == 1,
            "Partial all-gather readiness currently supports one gathered batch/head, got {}",
            batch_heads);
    }
    struct WorkerPlacement {
        CoreCoord core;
        uint32_t link;
    };
    const uint32_t num_reserved_ccl_cores = num_links * ring_attention_all_gather_async_detail::kRingDirectionCount;
    auto worker_core_selection = ttnn::ccl::choose_worker_cores(
        num_links,
        ring_attention_all_gather_async_detail::kRingDirectionCount,
        mesh_device,
        sub_device_id,
        core_grid_offset,
        std::nullopt,
        core_allocation_strategy);
    auto& sender_reserved_cores = std::get<1>(worker_core_selection);
    TT_FATAL(
        sender_reserved_cores.size() == num_reserved_ccl_cores,
        "Ring attention requested {} CCL cores but only {} are available in the selected worker region",
        num_reserved_ccl_cores,
        sender_reserved_cores.size());

    std::vector<WorkerPlacement> forward_workers;
    std::vector<WorkerPlacement> backward_workers;
    const auto direction_core_slot = [](uint32_t link, bool is_forward) {
        return link * ring_attention_all_gather_async_detail::kRingDirectionCount + static_cast<uint32_t>(is_forward);
    };
    for (uint32_t link = 0; link < num_links; ++link) {
        backward_workers.push_back(WorkerPlacement{
            .core = sender_reserved_cores[direction_core_slot(link, kBackwardDirection)], .link = link});
        forward_workers.push_back(
            WorkerPlacement{.core = sender_reserved_cores[direction_core_slot(link, kForwardDirection)], .link = link});
    }

    const auto placements_to_core_ranges = [](const std::vector<WorkerPlacement>& placements) {
        std::set<CoreRange> ranges;
        for (const auto& placement : placements) {
            ranges.insert(CoreRange(placement.core));
        }
        return CoreRangeSet(ranges);
    };
    const CoreRangeSet sender_forward_core_ranges = placements_to_core_ranges(forward_workers);
    const CoreRangeSet sender_backward_core_ranges = placements_to_core_ranges(backward_workers);

    const uint32_t max_pages_per_packet = max_payload_size_bytes / l1_scratch_cb_page_size_bytes;
    TT_FATAL(
        max_pages_per_packet > 0,
        "Ring attention all-gather page size {} exceeds the Fabric payload limit {}",
        l1_scratch_cb_page_size_bytes,
        max_payload_size_bytes);
    const uint32_t num_pages_per_packet =
        output_bank_owned_schedule ? max_pages_per_packet : std::min(max_pages_per_packet, kMaxScatterPagesPerPacket);
    // Must be >= kDoubleBufferingFactor * prefetch_packets * num_pages_per_packet for deadlock-free buffering
    // (see PREFETCH_PACKETS in ring_attention_all_gather_reader.cpp).
    const uint32_t cb_num_pages = kDoubleBufferingFactor * kPrefetchPackets * num_pages_per_packet;
    const tt::DataFormat df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor[0].dtype());

    // CBs for transferring data between sender_reader and sender_writer
    uint32_t sender_forward_cb_index = tt::CB::c_in0;
    desc.cbs.push_back(CBDescriptor{
        .total_size = cb_num_pages * l1_scratch_cb_page_size_bytes,
        .core_ranges = sender_forward_core_ranges,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(sender_forward_cb_index),
            .data_format = df,
            .page_size = l1_scratch_cb_page_size_bytes,
        }}},
    });

    uint32_t sender_backward_cb_index = tt::CB::c_in2;
    desc.cbs.push_back(CBDescriptor{
        .total_size = cb_num_pages * l1_scratch_cb_page_size_bytes,
        .core_ranges = sender_backward_core_ranges,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(sender_backward_cb_index),
            .data_format = df,
            .page_size = l1_scratch_cb_page_size_bytes,
        }}},
    });

    // Set aside a buffer we can use for storing packet headers in (particularly for atomic incs)
    const auto reserved_packet_header_forward_CB_index = tt::CB::c_in1;
    const auto packet_header_size_bytes = tt::tt_fabric::get_tt_fabric_packet_header_size_bytes();
    desc.cbs.push_back(CBDescriptor{
        .total_size = kPacketHeaderSlots * packet_header_size_bytes * kDoubleBufferingFactor,
        .core_ranges = sender_forward_core_ranges,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(reserved_packet_header_forward_CB_index),
            .data_format = tt::DataFormat::RawUInt32,
            .page_size = packet_header_size_bytes,
        }}},
    });

    const auto reserved_packet_header_backward_CB_index = tt::CB::c_in1;
    desc.cbs.push_back(CBDescriptor{
        .total_size = kPacketHeaderSlots * packet_header_size_bytes * kDoubleBufferingFactor,
        .core_ranges = sender_backward_core_ranges,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(reserved_packet_header_backward_CB_index),
            .data_format = tt::DataFormat::RawUInt32,
            .page_size = packet_header_size_bytes,
        }}},
    });

    // The host value is a structural placeholder for the indexed gather. On the
    // trace-safe path the reader derives the actual cache slot from slot_id.
    // Extent and slot are SEPARATE options, not one flag. main tied them together
    // (slot_id.has_value() == kv_actual_isl.has_value()), but the indexer's kv_deduped path passes the
    // extent while deliberately dropping the slot: _tp_replicate_index_kbuf hands the op a rebuilt
    // BATCH-1 slab with no slot to select. So the implication is one-directional -- a slot needs an
    // extent, an extent does not need a slot.
    const bool has_slot_metadata = slot_id.has_value();
    const bool has_metadata = kv_actual_isl.has_value();
    TT_FATAL(!has_slot_metadata || has_metadata, "slot metadata requires KV-extent metadata");
    const bool has_balance = balance != nullptr;
    TT_FATAL(
        !has_balance || (fuse_op && !rank_mapping.full_mesh),
        "Ring attention load balancing needs a fused consumer and an axis ring");
    // Balance scratch: one head's Q or output pages of a row block, or a payload; then the partner page.
    const uint32_t balance_cb_index = tt::CB::c_in4;
    uint32_t balance_list_offset = 0;
    if (has_balance) {
        auto& config = *balance;
        const uint32_t data_bytes = tt::round_up(
            std::max(
                {config.block_tiles * config.dht * config.q_page_bytes,
                 config.block_tiles * config.vdht * config.out_page_bytes,
                 max_payload_size_bytes}),
            64u);
        balance_list_offset = data_bytes;
        const uint32_t list_bytes = tt::round_up(config.q_blocks, 16u) * sizeof(uint32_t);
        const CoreRangeSet writers = sender_forward_core_ranges.merge(sender_backward_core_ranges);
        desc.cbs.push_back(CBDescriptor{
            .total_size = data_bytes + list_bytes,
            .core_ranges = writers,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(balance_cb_index),
                .data_format = tt::DataFormat::RawUInt32,
                .page_size = data_bytes + list_bytes,
            }}},
        });
        config.writer_flag_semaphore = static_cast<uint32_t>(desc.semaphores.size());
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = config.writer_flag_semaphore,
            .core_type = tt::CoreType::WORKER,
            .core_ranges = writers,
            .initial_value = 0,
        });
        config.writer_cores_noc.clear();
        for (const auto& w : forward_workers) {
            config.writer_cores_noc.push_back(mesh_device->worker_core_from_logical_core(w.core));
        }
        for (const auto& w : backward_workers) {
            config.writer_cores_noc.push_back(mesh_device->worker_core_from_logical_core(w.core));
        }
    }
    const uint32_t meta_cb_index = tt::CB::c_in3;
    if (has_metadata) {
        const uint32_t meta_cb_page_size_bytes = kv_actual_isl->buffer()->page_size();
        TT_FATAL(
            meta_cb_page_size_bytes >= sizeof(uint32_t),
            "Ring attention metadata CB page has {} bytes; a uint32 scalar requires at least {}",
            meta_cb_page_size_bytes,
            sizeof(uint32_t));
        for (const auto& core_ranges : {sender_forward_core_ranges, sender_backward_core_ranges}) {
            desc.cbs.push_back(CBDescriptor{
                .total_size = meta_cb_page_size_bytes,
                .core_ranges = core_ranges,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(meta_cb_index),
                    .data_format = tt::DataFormat::RawUInt32,
                    .page_size = meta_cb_page_size_bytes,
                }}},
            });
        }
    }

    // Paged KV: one CB holds the slot's page-table row on every sender core.
    const bool paged_kv = page_table.has_value();
    TT_FATAL(!paged_kv || has_slot_metadata, "a paged KV gather reads its slot from slot_id metadata");
    const uint32_t page_table_cb_index = tt::CB::c_in5;
    const uint32_t page_table_stick_size = paged_kv ? page_table->mesh_buffer().aligned_page_size() : 0;
    if (paged_kv) {
        for (const auto& core_ranges : {sender_forward_core_ranges, sender_backward_core_ranges}) {
            desc.cbs.push_back(CBDescriptor{
                .total_size = page_table_stick_size,
                .core_ranges = core_ranges,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(page_table_cb_index),
                    .data_format = tt::DataFormat::Int32,
                    .page_size = page_table_stick_size,
                }}},
            });
        }
    }

    // Tensor Info
    const uint32_t num_inputs = input_tensor.size();
    // Even-ring split-forwarding: the caller owns the protocol decision (a fused consumer must implement
    // the split second-half wait); the legacy topology gate stays so standalone callers keep prior behavior.
    const bool effective_split_forwarding =
        split_forwarding_enabled && topology == ttnn::ccl::Topology::Ring && ring_size % 2 == 0 && ring_size > 2;
    constexpr const char* exchange_reader_kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/kernels/"
        "ring_attention_all_gather_reader.cpp";
    constexpr const char* exchange_writer_kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/kernels/"
        "ring_attention_all_gather_writer.cpp";

    const auto make_reader_compile_time_args = [&](uint32_t cb_index, bool worker_direction) {
        // The per-chip slots (rank, targets) are 0: the kernel reads them from its common runtime args, so every chip
        // compiles the same binary.
        std::vector<uint32_t> args = {
            0,                                                  // kMyTransportRank (common arg 0)
            cb_index,                                           // kCbOutputId
            num_pages_per_packet,                               // kPacketSizeInPages
            op_config.get_page_size(),                          // kInputTensorPageSize
            0,                                                  // kNumTargetsForwardDirection (common arg 1)
            0,                                                  // kNumTargetsBackwardDirection (common arg 2)
            static_cast<uint32_t>(topology),                    // kTopology
            kContiguousPagesAdvanced,                           // kContigPagesAdvanced
            num_inputs,                                         // kNumInputs
            static_cast<uint32_t>(worker_direction),            // kDirection
            static_cast<uint32_t>(fuse_op),                     // kFuseOp
            static_cast<uint32_t>(has_metadata),                // kHasMetadata
            num_links,                                          // kNumLinks
            static_cast<uint32_t>(effective_split_forwarding),  // kSplitForwardingEnabled
            rank_mapping_compile_time_arg(rank_mapping),        // kFullMeshRankMapping
            static_cast<uint32_t>(rank_mapping.orientation),    // kSnakeOrientation
            rank_mapping.mesh_rows,                             // kMeshRows
            rank_mapping.mesh_cols,                             // kMeshCols
            static_cast<uint32_t>(partial_readiness_enabled),   // kPartialReadinessEnabled
            static_cast<uint32_t>(output_bank_owned_schedule),  // kOutputBankOwnedSchedule
            num_dram_banks,                                     // kNumDramBanks
            kPrefetchPackets,                                   // kPrefetchPackets
            // Appended last so main's arg order is untouched; the reader reads it as kHasSlotMetadata
            // and kReaderFixedCompileTimeArgCount (asserted just below) counts it.
            static_cast<uint32_t>(has_slot_metadata),  // kHasSlotMetadata
        };
        TT_FATAL(
            args.size() == ttnn::ring_attention_all_gather::kReaderFixedCompileTimeArgCount,
            "ring-attention reader fixed compile-time argument count changed unexpectedly");
        // TensorAccessorArgs tuples expect one page-size entry per tensor before the accessor blocks.
        args.insert(args.end(), num_inputs, op_config.get_page_size());
        for (const auto& tensor : input_tensor) {
            tt::tt_metal::TensorAccessorArgs(tensor.buffer()).append_to(args);
        }
        for (const auto& tensor : output_tensor) {
            tt::tt_metal::TensorAccessorArgs(tensor.buffer()).append_to(args);
        }
        if (has_metadata) {
            // The slot accessor block must exist whenever the metadata block does -- one reader binary
            // serves both -- but the slot itself is optional (kv_deduped gathers a BATCH-1 slab). Fall
            // back to an input buffer's accessor so the compile-time layout is fixed; the reader only
            // consults it under has_slot_metadata.
            tt::tt_metal::TensorAccessorArgs(has_slot_metadata ? slot_id->buffer() : input_tensor[0].buffer())
                .append_to(args);
            tt::tt_metal::TensorAccessorArgs(kv_actual_isl->buffer()).append_to(args);
            if (paged_kv) {
                tt::tt_metal::TensorAccessorArgs(page_table->buffer()).append_to(args);
            }
        }
        return args;
    };

    const auto make_writer_compile_time_args = [&](uint32_t cb_index,
                                                   uint32_t packet_header_cb_index,
                                                   bool worker_direction) {
        // The per-chip slots (rank, targets, route) are 0: the kernel reads them from its common runtime args.
        std::vector<uint32_t> args = {
            0,                                                  // kMyTransportRank (common arg 0)
            packet_header_cb_index,                             // kReservedPacketHeaderCbId
            cb_index,                                           // kCbOutputId
            num_pages_per_packet,                               // kPacketSizeInPages
            op_config.get_page_size(),                          // kOutputPageSize
            0,                                                  // kNumTargetsForwardDirection (common arg 1)
            0,                                                  // kNumTargetsBackwardDirection (common arg 2)
            static_cast<uint32_t>(fuse_op),                     // kFuseOp
            static_cast<uint32_t>(topology),                    // kTopology
            num_inputs,                                         // kNumInputs
            static_cast<uint32_t>(worker_direction),            // kDirection
            0,                                                  // kUnicastRouteArg0 (common arg 3)
            0,                                                  // kUnicastRouteArg1 (common arg 4)
            static_cast<uint32_t>(has_metadata),                // kHasMetadata
            meta_cb_index,                                      // kCbMetaId
            num_links,                                          // kNumLinks
            static_cast<uint32_t>(effective_split_forwarding),  // kSplitForwardingEnabled
            rank_mapping_compile_time_arg(rank_mapping),        // kFullMeshRankMapping
            static_cast<uint32_t>(rank_mapping.orientation),    // kSnakeOrientation
            rank_mapping.mesh_rows,                             // kMeshRows
            rank_mapping.mesh_cols,                             // kMeshCols
            static_cast<uint32_t>(partial_readiness_enabled),   // kPartialReadinessEnabled
            static_cast<uint32_t>(output_bank_owned_schedule),  // kOutputBankOwnedSchedule
            num_dram_banks,                                     // kNumDramBanks
        };
        TT_FATAL(
            args.size() == ttnn::ring_attention_all_gather::kWriterFixedCompileTimeArgCount,
            "ring-attention writer fixed compile-time argument count changed unexpectedly");
        // TensorAccessorArgs tuples expect one page-size entry per tensor before the accessor blocks.
        args.insert(args.end(), num_inputs, op_config.get_page_size());
        for (const auto& tensor : output_tensor) {
            tt::tt_metal::TensorAccessorArgs(tensor.buffer()).append_to(args);
        }
        if (has_metadata) {
            tt::tt_metal::TensorAccessorArgs(kv_actual_isl->buffer()).append_to(args);
        }
        if (has_balance) {
            for (tt::tt_metal::Buffer* const buf :
                 {balance->table, balance->partner, balance->q, balance->mask, balance->out}) {
                tt::tt_metal::TensorAccessorArgs(buf).append_to(args);
            }
        }
        return args;
    };

    // KERNEL CREATION
    // Forward Direction
    // Reader
    KernelDescriptor sender_reader_forward_kernel{};
    sender_reader_forward_kernel.kernel_source = exchange_reader_kernel_source;
    sender_reader_forward_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    sender_reader_forward_kernel.core_ranges = sender_forward_core_ranges;
    sender_reader_forward_kernel.config = WriterConfigDescriptor{};
    sender_reader_forward_kernel.compile_time_args =
        make_reader_compile_time_args(sender_forward_cb_index, kForwardDirection);
    sender_reader_forward_kernel.common_runtime_args = {ring_index, num_targets_forward, num_targets_backward};

    // Writer
    KernelDescriptor sender_writer_forward_kernel{};
    sender_writer_forward_kernel.kernel_source = exchange_writer_kernel_source;
    sender_writer_forward_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    sender_writer_forward_kernel.core_ranges = sender_forward_core_ranges;
    sender_writer_forward_kernel.config = ReaderConfigDescriptor{};
    sender_writer_forward_kernel.compile_time_args = make_writer_compile_time_args(
        sender_forward_cb_index, reserved_packet_header_forward_CB_index, kForwardDirection);
    if (has_balance) {
        sender_writer_forward_kernel.defines.emplace_back("RING_ATTENTION_BALANCE", "1");
    }
    sender_writer_forward_kernel.common_runtime_args = {
        ring_index, num_targets_forward, num_targets_backward, unicast_backward_args[0], unicast_backward_args[1]};
    // Backward Direction
    // Reader
    KernelDescriptor sender_reader_backward_kernel{};
    sender_reader_backward_kernel.kernel_source = exchange_reader_kernel_source;
    sender_reader_backward_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    sender_reader_backward_kernel.core_ranges = sender_backward_core_ranges;
    sender_reader_backward_kernel.config = WriterConfigDescriptor{};
    sender_reader_backward_kernel.compile_time_args =
        make_reader_compile_time_args(sender_backward_cb_index, kBackwardDirection);
    sender_reader_backward_kernel.common_runtime_args = {ring_index, num_targets_forward, num_targets_backward};
    // Paged KV: block rows in tiles (0 = unpaged), pool blocks and the row's CB.
    for (auto* reader_kernel : {&sender_reader_forward_kernel, &sender_reader_backward_kernel}) {
        reader_kernel->named_compile_time_args = {
            {"paged_kv_block_t",
             paged_kv ? input_tensor[0].padded_shape()[kSequenceDimension] / tt::constants::TILE_HEIGHT : 0u},
            {"paged_kv_pool_blocks",
             paged_kv ? input_tensor[0].padded_shape()[kBatchDimension] / kv_cache_num_layers : 0u},
            {"cb_page_table", page_table_cb_index},
        };
    }

    // Writer
    KernelDescriptor sender_writer_backward_kernel{};
    sender_writer_backward_kernel.kernel_source = exchange_writer_kernel_source;
    sender_writer_backward_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    sender_writer_backward_kernel.core_ranges = sender_backward_core_ranges;
    sender_writer_backward_kernel.config = ReaderConfigDescriptor{};
    sender_writer_backward_kernel.compile_time_args = make_writer_compile_time_args(
        sender_backward_cb_index, reserved_packet_header_backward_CB_index, kBackwardDirection);
    if (has_balance) {
        sender_writer_backward_kernel.defines.emplace_back("RING_ATTENTION_BALANCE", "1");
    }
    sender_writer_backward_kernel.common_runtime_args = {
        ring_index, num_targets_forward, num_targets_backward, unicast_forward_args[0], unicast_forward_args[1]};

    /* All gather fusion */
    // Inline equivalent of AllGatherFusedOpSignaler::init_all_gather for the descriptor
    // pattern. The original init_all_gather mutates a Program; here we instead append
    // to `desc.semaphores` and update the signaler's noc-coord and semaphore-id state
    // directly. Semaphore IDs are sequential and start at the current desc.semaphores.size().
    if (fuse_op) {
        auto sender_workers_backward = corerange_to_cores(sender_backward_core_ranges, std::nullopt, true);

        auto init_all_gather_descriptor =
            [&](std::optional<ttnn::experimental::ccl::AllGatherFusedOpSignaler>& signaler,
                const CoreRangeSet& workers_range,
                const std::vector<CoreCoord>& worker_cores) {
                // Mirror AllGatherFusedOpSignaler::init_all_gather: only allocate the sync semaphore
                // when there is more than one worker core (otherwise no inter-worker sync is needed).
                if (worker_cores.size() > 1) {
                    const uint32_t sem_id = static_cast<uint32_t>(desc.semaphores.size());
                    desc.semaphores.push_back(SemaphoreDescriptor{
                        .id = sem_id,
                        .core_type = tt::CoreType::WORKER,
                        .core_ranges = workers_range,
                        .initial_value = 0,
                    });
                    signaler->all_gather_worker_sync_semaphore = sem_id;
                }
                signaler->all_gather_worker_cores_noc.clear();
                for (const auto& core : worker_cores) {
                    signaler->all_gather_worker_cores_noc.push_back(mesh_device->worker_core_from_logical_core(core));
                }
                signaler->initialized_all_gather = true;
            };

        init_all_gather_descriptor(fused_op_signaler_backward, sender_backward_core_ranges, sender_workers_backward);
        auto sender_workers_forward = corerange_to_cores(sender_forward_core_ranges, std::nullopt, true);
        init_all_gather_descriptor(fused_op_signaler_forward, sender_forward_core_ranges, sender_workers_forward);
        init_all_gather_descriptor(
            fused_op_signaler_sender_workers, sender_forward_core_ranges, sender_workers_forward);
    }
    // Kernel Runtime Args
    const auto build_tensor_descriptor_args = [&](const WorkerPlacement& placement) {
        std::vector<uint32_t> tensor_descriptor_args;
        for (uint32_t i = 0; i < num_inputs; i++) {
            const auto input_tensor_shape = input_tensor[i].padded_shape();
            const auto output_tensor_shape = output_tensor[i].padded_shape();
            const uint32_t num_heads = input_tensor_shape[kHeadDimension];
            // single_batch_head_num_pages is always pages-per-(batch,head); independent of slicing.
            const uint32_t full_batch_head_size = input_tensor_shape[kBatchDimension] * num_heads;

            const uint32_t input_tensor_Wt = input_tensor_shape[kWidthDimension] / tt::constants::TILE_WIDTH;
            // A paged input's height is the slot's logical extent: max_blocks pool blocks.
            const uint32_t input_tensor_Ht = input_tensor_shape[kSequenceDimension] / tt::constants::TILE_HEIGHT *
                                             (paged_kv ? page_table->logical_shape()[-1] : 1u);
            const uint32_t output_tensor_Wt = output_tensor_shape[kWidthDimension] / tt::constants::TILE_WIDTH;
            const uint32_t output_tensor_Ht = output_tensor_shape[kSequenceDimension] / tt::constants::TILE_HEIGHT;
            TT_ASSERT(!(input_tensor_shape[kWidthDimension] % tt::constants::TILE_WIDTH));
            TT_ASSERT(!(output_tensor_shape[kWidthDimension] % tt::constants::TILE_WIDTH));

            // TensorAccessor page IDs address the logical padded tensor volume. For ND-sharded buffers,
            // buffer()->num_pages() can additionally include physical padding in the final shard; treating
            // those pages as tensor data would overrun a selected batch/head slice and can write past the
            // corresponding logical output band.
            const uint32_t single_batch_head_num_pages = input_tensor_Ht * input_tensor_Wt;

            // Single-slot gather: read only slot `input_batch_slice_idx`'s `num_heads` blocks (from
            // `input_batch_base`); the writer emits them to output slot 0. A batch-1 output suffices,
            // but a full-batch output also works (only slot 0 written). std::nullopt => full batch.
            uint32_t batch_head_size = full_batch_head_size;
            uint32_t input_batch_base = 0;
            if (input_batch_slice_idx.has_value()) {
                TT_FATAL(
                    *input_batch_slice_idx < input_tensor_shape[kBatchDimension],
                    "input_batch_slice_idx={} out of range for input batch={}",
                    *input_batch_slice_idx,
                    input_tensor_shape[kBatchDimension]);
                batch_head_size = num_heads;
                input_batch_base = ttnn::ring_attention_all_gather_async_detail::input_batch_base_pages(
                    *input_batch_slice_idx, num_heads, input_tensor_Ht, input_tensor_Wt);
            }

            tensor_descriptor_args.push_back(input_tensor_Wt);   // 0 == input_tensor_Wt
            tensor_descriptor_args.push_back(input_tensor_Ht);   // 1 == input_tensor_Ht
            tensor_descriptor_args.push_back(output_tensor_Wt);  // 2 == output_tensor_Wt
            tensor_descriptor_args.push_back(output_tensor_Ht);  // 3 == output_tensor_Ht
            tensor_descriptor_args.push_back(batch_head_size);   // 4 == batch_head_size (bh-loop count)
            tensor_descriptor_args.push_back(input_batch_base);  // 5 == single-slot input page offset
            // 6 == valid pages per (batch,head) to gather. Default: full input slab (no clamp). When
            // gather_valid_Ht is set (fused ring_joint_sdpa with an oversized cache), bound it to the
            // first gather_valid_Ht tile-rows so only kv_actual-sized data moves. The fused path also
            // re-patches this per dispatch on cache hits (apply_ring_joint_scalar_runtime_args); setting
            // it here makes the cache-miss (first) dispatch bounded too.
            const uint32_t valid_pages_per_batch_head =
                gather_valid_Ht.has_value() ? std::min(*gather_valid_Ht, input_tensor_Ht) * input_tensor_Wt
                                            : single_batch_head_num_pages;
            tensor_descriptor_args.push_back(valid_pages_per_batch_head);  // 6 == valid_pages_per_batch_head
            tensor_descriptor_args.push_back(placement.link);              // 7 == worker_link
            if (has_metadata) {
                // 8 == input_cache_batch_extent: the logical (slot, layer) extent when paged.
                tensor_descriptor_args.push_back(
                    paged_kv ? page_table->logical_shape()[0] * kv_cache_num_layers
                             : input_tensor_shape[kBatchDimension]);
            }
        }
        return tensor_descriptor_args;
    };

    const auto forward_signaler_cores = corerange_to_cores(sender_forward_core_ranges, std::nullopt, true);
    const auto backward_signaler_cores = corerange_to_cores(sender_backward_core_ranges, std::nullopt, true);
    const auto signaler_index = [](const std::vector<CoreCoord>& cores, const CoreCoord& core) {
        const auto it = std::find(cores.begin(), cores.end(), core);
        TT_FATAL(it != cores.end(), "Ring attention worker core is missing from its signaler core range");
        return static_cast<uint32_t>(std::distance(cores.begin(), it));
    };
    const auto emit_worker_runtime_args = [&](const WorkerPlacement& placement, bool is_forward) {
        const auto tensor_descriptor_args = build_tensor_descriptor_args(placement);
        const uint32_t sem_index =
            is_forward ? ttnn::experimental::prim::ring_attention_all_gather_async_dynamic::kForwardSemaphoreIdx
                       : ttnn::experimental::prim::ring_attention_all_gather_async_dynamic::kBackwardSemaphoreIdx;
        const auto& direction_signaler_cores = is_forward ? forward_signaler_cores : backward_signaler_cores;
        const uint32_t worker_signaler_index = signaler_index(direction_signaler_cores, placement.core);

        KernelDescriptor::RTArgList reader_args;
        reader_args.push_back(static_cast<uint32_t>(dim));
        reader_args.push_back(ring_size);
        reader_args.push_back(static_cast<uint32_t>(
            semaphore.at(sem_index).address()));  // smuggled-rta-ok: re-applied via override_runtime_arguments()
        reader_args.append(tensor_descriptor_args);
        for (uint32_t input_idx = 0; input_idx < num_inputs; ++input_idx) {
            reader_args.push_back(input_tensor[input_idx].buffer());
        }
        for (uint32_t input_idx = 0; input_idx < num_inputs; ++input_idx) {
            reader_args.push_back(output_tensor[input_idx].buffer());
        }
        if (has_metadata) {
            // Slot is optional even when the extent is present (kv_deduped gathers a BATCH-1 slab), so
            // push a placeholder rather than dereferencing an empty optional. The layout stays 5 words
            // wide either way; the reader ignores word 0 unless has_slot_metadata.
            if (has_slot_metadata) {
                reader_args.push_back(slot_id->buffer());
            } else {
                reader_args.push_back(0u);
            }
            reader_args.push_back(kv_actual_isl->buffer());
            reader_args.push_back(chunk_local_tiles);
            reader_args.push_back(kv_cache_num_layers);
            reader_args.push_back(kv_cache_layer_idx);
            if (paged_kv) {
                reader_args.push_back(page_table->buffer());
                reader_args.push_back(page_table_stick_size);
            }
        }
        if (fuse_op) {
            std::vector<uint32_t> signaler_args;
            auto& signaler = is_forward ? fused_op_signaler_forward : fused_op_signaler_backward;
            signaler->push_all_gather_fused_op_rt_args(
                signaler_args,
                static_cast<uint32_t>(direction_signaler_cores.size()),
                worker_signaler_index,
                is_forward ? 1 : 0);
            reader_args.append(signaler_args);
        }
        auto& reader_kernel = is_forward ? sender_reader_forward_kernel : sender_reader_backward_kernel;
        reader_kernel.emplace_runtime_args(placement.core, reader_args);

        const CoreCoord worker_virtual_core = mesh_device->worker_core_from_logical_core(placement.core);
        KernelDescriptor::RTArgList writer_args;
        writer_args.push_back(static_cast<uint32_t>(dim));
        writer_args.push_back(static_cast<uint32_t>(worker_virtual_core.x));
        writer_args.push_back(static_cast<uint32_t>(worker_virtual_core.y));
        writer_args.push_back(ring_size);
        writer_args.push_back(static_cast<uint32_t>(
            semaphore.at(sem_index).address()));  // smuggled-rta-ok: re-applied via override_runtime_arguments()
        writer_args.append(tensor_descriptor_args);
        for (uint32_t input_idx = 0; input_idx < num_inputs; ++input_idx) {
            writer_args.push_back(output_tensor[input_idx].buffer());
        }
        if (has_metadata) {
            writer_args.push_back(kv_actual_isl->buffer());
            writer_args.push_back(chunk_local_tiles);
        }
        if (has_balance) {
            // ring_attention_balance::Arg order. The forward worker sends toward rank - 1; link 0 multicasts the cost
            // page over its half of the ring (the diametric device on the minus side) or its side of a line.
            const auto& config = *balance;
            const bool ring = topology == ttnn::ccl::Topology::Ring;
            const uint32_t minus_range = ring ? ring_size / 2 : ring_index;
            const uint32_t plus_range = ring ? ring_size - 1 - ring_size / 2 : ring_size - 1 - ring_index;
            const uint32_t table_range = placement.link == 0 ? (is_forward ? minus_range : plus_range) : 0u;
            uint32_t pushed = 0;  // RTArgList has no size; buffers stay address-patched on cache hits
            const auto put = [&](auto value) {
                writer_args.push_back(value);
                ++pushed;
            };
            put(config.table);
            put(config.partner);
            put(config.q);
            put(config.import_q);
            put(config.mask);
            put(config.import_mask);
            put(config.export_out);
            put(config.out);
            put(config.tables_arrived_addr);
            put(config.imports_arrived_addr);
            put(config.returns_arrived_addr);
            put(config.tables_read_addr);
            put(static_cast<uint32_t>(config.balance_core_noc.x));
            put(static_cast<uint32_t>(config.balance_core_noc.y));
            put(config.writer_flag_semaphore);
            put(ring_index);
            put(ring_size);
            put(ring ? 1u : 0u);
            put(table_range);
            put(placement.link);
            put(num_links);
            put(config.heads);
            put(config.q_blocks);
            put(config.q_row_tiles);
            put(config.dht);
            put(config.vdht);
            put(config.block_tiles);
            put(config.mask_rows);
            put(config.mask_row_bytes);
            put(config.table_page_bytes);
            put(config.q_page_bytes);
            put(config.out_page_bytes);
            put(max_payload_size_bytes);
            put(balance_list_offset);
            TT_FATAL(
                pushed == ttnn::ring_attention_all_gather::kBalanceWriterArgCount,
                "Ring attention load-balancing args: {} words, the writer reads {}",
                pushed,
                ttnn::ring_attention_all_gather::kBalanceWriterArgCount);
            writer_args.push_back(balance_cb_index);
        }

        const auto neighbor_coord = is_forward ? backward_device_coord : forward_device_coord;
        std::vector<uint32_t> writer_extra_args;
        if (is_forward) {
            writer_args.push_back(0u);
        }
        writer_args.push_back(static_cast<uint32_t>(neighbor_coord.has_value()));
        if (neighbor_coord.has_value()) {
            tt::tt_fabric::append_fabric_connection_rt_args(
                *mesh_device,
                mesh_device->get_fabric_node_id(target_device_coord),
                mesh_device->get_fabric_node_id(*neighbor_coord),
                placement.link,
                desc,
                placement.core,
                writer_extra_args);
        }
        if (!is_forward) {
            writer_extra_args.push_back(0u);
        }
        if (fuse_op) {
            if (is_forward) {
                fused_op_signaler_sender_workers->push_all_gather_fused_op_rt_args(
                    writer_extra_args, static_cast<uint32_t>(forward_signaler_cores.size()), worker_signaler_index, 1);
            } else {
                // Backward writers never issue the local-slice signal, but retain the writer ABI.
                fused_op_signaler_sender_workers->push_all_gather_fused_op_rt_args(writer_extra_args, 1, 0, 0);
            }
        }
        writer_args.append(writer_extra_args);
        auto& writer_kernel = is_forward ? sender_writer_forward_kernel : sender_writer_backward_kernel;
        writer_kernel.emplace_runtime_args(placement.core, writer_args);
    };

    for (const auto& placement : forward_workers) {
        emit_worker_runtime_args(placement, true);
    }
    for (const auto& placement : backward_workers) {
        emit_worker_runtime_args(placement, false);
    }

    // Kernel descriptors are pushed last, with their runtime args fully populated.
    // The descriptor framework allocates KernelHandles when materializing the
    // descriptor into a Program; runtime-arg auto-patching on cache hits removes
    // the need to expose those handles back to the caller.
    desc.kernels.push_back(std::move(sender_reader_forward_kernel));
    desc.kernels.push_back(std::move(sender_writer_forward_kernel));
    desc.kernels.push_back(std::move(sender_reader_backward_kernel));
    desc.kernels.push_back(std::move(sender_writer_backward_kernel));
}

}  // namespace ttnn
