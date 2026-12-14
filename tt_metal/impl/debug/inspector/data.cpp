// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include "data.hpp"
#include "inspector.hpp"
#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <map>
#include <thread>
#include <stdexcept>
#include "rpc_server_controller.hpp"
#include "logger.hpp"
#include <tt-metalium/experimental/inspector_config.hpp>
#include "context/metal_context.hpp"
#include "distributed/mesh_device_impl.hpp"
#include <tt-metalium/utils/program_cache.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>
#include "jit_build/build_env_manager.hpp"
#include "device/device_manager.hpp"
#include "impl/kernels/kernel.hpp"
#include <llrt/tt_cluster.hpp>
#include "tt_metal/fabric/control_plane.hpp"

#include <fmt/format.h>
#include <span>
#include <enchantum/enchantum.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_distribution_spec.hpp>
#include <tt-metalium/memory/buffer/buffer_page_mapping.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/specification/kernel_hardware_types.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include "impl/buffers/buffer_impl.hpp"
#include "impl/buffers/generate_buffer_page_mapping.hpp"
#include "impl/tensor/spec/layout/tensor_layout_impl.hpp"
#include "llrt/metal_soc_descriptor.hpp"

namespace tt::tt_metal::inspector {

std::string stringify_operation_tensors(const std::vector<OperationTensorData>& tensors) {
    if (tensors.empty()) {
        return "Not captured";
    }

    constexpr size_t TENSOR_ARGS_BUFFER_SIZE = 4096;
    fmt::memory_buffer buf;
    buf.reserve(TENSOR_ARGS_BUFFER_SIZE);
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& tensor = tensors[i];
        if (i > 0) {
            fmt::format_to(std::back_inserter(buf), ", ");
        }
        // Tensor(id=12, role=input, address=0x2d4c40, size=2048, spec=TensorSpec(...)); no address without device
        // memory. size is the buffer's bytes on each device.
        fmt::format_to(
            std::back_inserter(buf),
            "[{}]: Tensor(id={}, role={}",
            i,
            tensor.tensor_id,
            tensor.is_output ? "output" : "input");
        if (tensor.address) {
            fmt::format_to(std::back_inserter(buf), ", address={:#x}, size={}", *tensor.address, tensor.size);
        } else if (tensor.per_core) {
            fmt::format_to(std::back_inserter(buf), ", address=per-core, size={}", tensor.size);
        }
        fmt::format_to(std::back_inserter(buf), ", spec={})", tensor.spec);
    }
    return std::string(buf.data(), buf.size());
}

Data::Data(std::optional<int> rank, ContextId context_id) :
    context_id(context_id), logger(MetalContext::instance().rtoptions().get_inspector_log_path(), rank) {
    // Initialize RPC server if enabled
    const auto& rtoptions = MetalContext::instance().rtoptions();
    mesh_buffer_logging_enabled = rtoptions.get_inspector_log_mesh_buffers();
    // Only the RPC server reads the tensors; saving on a dispatch timeout saves what it answers.
    tensors_readable = rtoptions.get_inspector_rpc_server_enabled();
    mesh_socket_logging_enabled = rtoptions.get_inspector_log_mesh_sockets();
    runtime_entries_logging_enabled = rtoptions.get_inspector_log_runtime_entries();
    if (rtoptions.get_inspector_rpc_server_enabled()) {
        try {
            int port = rtoptions.get_inspector_rpc_server_port();
            std::string host = rtoptions.get_inspector_rpc_server_host();
            if (rank.has_value()) {
                port += *rank;  // Offset port by rank to allow multiple instances on the same machine
            }
            std::string address = host + ":" + std::to_string(port);
            rpc_server_controller.start(address);

            // Connect callbacks that we want to respond to
            get_rpc_server().setGetProgramsCallback([this](auto result) { this->rpc_get_programs(result); });
            get_rpc_server().setGetMeshDevicesCallback([this](auto result) { this->rpc_get_mesh_devices(result); });
            get_rpc_server().setGetSocketsCallback([this](auto result) { this->rpc_get_sockets(result); });
            get_rpc_server().setGetGlobalSemaphoresCallback(
                [this](auto result) { this->rpc_get_global_semaphores(result); });
            get_rpc_server().setGetTensorsCallback([this](auto result) { this->rpc_get_tensors(result); });
            get_rpc_server().setGetProgramNamedArgsCallback(
                [this](auto result) { this->rpc_get_program_named_args(result); });
            get_rpc_server().setGetMeshWorkloadRuntimeEntriesCallback(
                [this](auto result) { this->rpc_get_mesh_workload_runtime_entries(result); });
            get_rpc_server().setGetDevicesInUseCallback([this](auto result) { this->rpc_get_devices_in_use(result); });
            get_rpc_server().setGetKernelCallback(
                [this](auto params, auto result) { this->rpc_get_kernel(params, result); });
            get_rpc_server().setGetAllBuildEnvsCallback([this](auto result) { this->rpc_get_all_build_envs(result); });
            get_rpc_server().setGetAllDispatchCoreInfosCallback(
                [this](auto result) { this->rpc_get_all_dispatch_core_infos(result); });
            get_rpc_server().setGetBlocksByTypeCallback([this](auto result) { this->rpc_get_blocks_by_type(result); });
            get_rpc_server().setGetMetalDeviceIdMappingsCallback(
                [this](auto result) { this->rpc_get_metal_device_id_mappings(result); });
            get_rpc_server().setGetConfigurationCallback([this](auto result) { this->rpc_get_configuration(result); });
            get_rpc_server().setGetSystemMeshCallback([this](auto result) { this->rpc_get_system_mesh(result); });
        } catch (const std::exception& e) {
            TT_INSPECTOR_THROW("Failed to start Inspector RPC server: {}", e.what());
        }
    }
}

Data::~Data() {
    rpc_server_controller.stop();
}

RpcServer& Data::get_rpc_server() {
    return rpc_server_controller.get_rpc_server();
}

void Data::serialize_rpc() {
    rpc_server_controller.get_rpc_server().serialize(logger.get_logging_path());
}

void Data::rpc_get_programs(rpc::Inspector::GetProgramsResults::Builder& results) {
    std::lock_guard<std::mutex> lock(programs_mutex);
    auto programs = results.initPrograms(programs_data.size());
    uint32_t i = 0;

    for (const auto& [program_id, program_data] : programs_data) {
        auto program = programs[i++];

        // Set basic program info
        program.setProgramId(program_id);

        // Check if program is compiled (has finished compilation)
        bool compiled = program_data.compile_finished_timestamp != inspector::time_point{};
        program.setCompiled(compiled);

        // Set binary status per device
        auto binary_status_list = program.initBinaryStatusPerDevice(program_data.binary_status_per_device.size());
        uint32_t j = 0;
        for (const auto& [device_id, status] : program_data.binary_status_per_device) {
            auto device_status = binary_status_list[j++];
            device_status.setMetalDeviceId(static_cast<uint64_t>(device_id));
            device_status.setStatus(convert_binary_status(status));
        }

        // Set kernels
        auto kernels_list = program.initKernels(program_data.kernels.size());
        j = 0;
        for (const auto& [kernel_id, kernel_data] : program_data.kernels) {
            populate_kernel(kernels_list[j++], kernel_data, program_id);
        }

        auto semaphores_list = program.initSemaphores(program_data.semaphores.size());
        j = 0;
        for (const auto& semaphore_data : program_data.semaphores) {
            auto semaphore = semaphores_list[j++];
            semaphore.setId(semaphore_data.id());
            semaphore.setCoreType(
                semaphore_data.core_type() == CoreType::ETH ? rpc::SemaphoreCoreType::ETH
                                                            : rpc::SemaphoreCoreType::TENSIX);
            semaphore.setInitialValue(semaphore_data.initial_value());
            semaphore.setOffset(semaphore_data.offset());
            const auto core_ranges = semaphore_data.core_range_set();
            populate_core_ranges(semaphore.initCoreRanges(core_ranges.ranges().size()), core_ranges);
        }
    }
}

void Data::rpc_get_mesh_devices(rpc::Inspector::GetMeshDevicesResults::Builder& results) {
    std::lock_guard<std::mutex> lock(mesh_devices_mutex);
    auto mesh_devices = results.initMeshDevices(mesh_devices_data.size());
    uint32_t i = 0;
    for (const auto& [mesh_id, mesh_device_data] : mesh_devices_data) {
        auto mesh_device = mesh_devices[i++];
        mesh_device.setMeshId(mesh_id);

        uint32_t j = 0;
        auto devices_view = mesh_device_data.mesh_device->get_devices();
        auto devices = mesh_device.initDevices(devices_view.size());
        for (const auto& device : devices_view) {
            devices.set(j++, device->id());
        }

        const auto& shape_view = mesh_device_data.mesh_device->get_view().shape();
        auto shape = mesh_device.initShape(shape_view.dims());
        for (size_t k = 0; k < shape_view.dims(); ++k) {
            shape.set(k, shape_view[k]);
        }

        mesh_device.setParentMeshId(mesh_device_data.parent_mesh_id.value_or(-1));
        mesh_device.setInitialized(mesh_device_data.initialized);
        mesh_device.setProgramCacheEnabled(
            const_cast<distributed::MeshDeviceImpl*>(mesh_device_data.mesh_device)->get_program_cache().is_enabled());
    }
}

void Data::rpc_get_sockets(rpc::Inspector::GetSocketsResults::Builder& results) {
    std::lock_guard<std::mutex> lock(mesh_buffers_mutex);
    auto sockets = results.initSockets(mesh_sockets_data.size());
    uint32_t i = 0;
    for (const auto& [config_buffer, socket_data] : mesh_sockets_data) {
        auto socket = sockets[i++];
        socket.setIsSender(socket_data.is_sender);
        socket.setPeerIsHost(socket_data.peer_is_host);
        socket.setConfigBufferAddress(socket_data.config_buffer_address);
        socket.setDataBufferAddress(socket_data.data_buffer_address);
        socket.setFifoSize(socket_data.fifo_size);
        socket.setBytesAckedOffsetBytes(socket_data.bytes_acked_offset_bytes);
        socket.setBytesAckedStrideBytes(socket_data.bytes_acked_stride_bytes);
        socket.setLocalMeshId(socket_data.local_mesh_id);
        socket.setPeerMeshId(socket_data.peer_mesh_id);
        auto local_cores = socket.initLocalCores(socket_data.local_cores.size());
        uint32_t j = 0;
        for (const auto& c : socket_data.local_cores) {
            auto local_core = local_cores[j++];
            local_core.setChipId(c.chip_id);
            auto core = local_core.initCore();
            core.setCoreX(c.core.core_x);
            core.setCoreY(c.core.core_y);
            core.setFabricChipId(c.core.fabric_chip_id);
            auto peers = local_core.initPeers(c.peers.size());
            uint32_t k = 0;
            for (const auto& p : c.peers) {
                auto peer = peers[k++];
                peer.setFabricChipId(p.fabric_chip_id);
                peer.setCoreX(p.core_x);
                peer.setCoreY(p.core_y);
            }
        }
    }
}

void Data::rpc_get_global_semaphores(rpc::Inspector::GetGlobalSemaphoresResults::Builder& results) {
    std::lock_guard<std::mutex> lock(mesh_buffers_mutex);
    auto semaphores = results.initSemaphores(global_semaphores_data.size());
    uint32_t i = 0;
    for (const auto& [buffer, semaphore_data] : global_semaphores_data) {
        auto semaphore = semaphores[i++];
        semaphore.setAddress(semaphore_data.address);
        populate_core_ranges(semaphore.initCoreRanges(semaphore_data.cores.ranges().size()), semaphore_data.cores);
        auto chip_ids = semaphore.initChipIds(semaphore_data.chip_ids.size());
        for (uint32_t j = 0; j < semaphore_data.chip_ids.size(); ++j) {
            chip_ids.set(j, semaphore_data.chip_ids[j]);
        }
        semaphore.setResetValue(semaphore_data.reset_value ? int64_t{*semaphore_data.reset_value} : -1);
    }
}

namespace {

template <typename ListBuilder, typename Container>
void populate_uint32_list(ListBuilder list, const Container& values) {
    uint32_t i = 0;
    for (const auto value : values) {
        list.set(i++, value);
    }
}

void populate_tensor_regions(::capnp::List<rpc::TensorRegion>::Builder list, const std::vector<TensorRegion>& regions) {
    uint32_t i = 0;
    for (const auto& region_data : regions) {
        auto region = list[i++];
        region.setCoreX(region_data.core_x);
        region.setCoreY(region_data.core_y);
        region.setIsDram(region_data.is_dram);
        region.setAddress(region_data.address);
        region.setHostPageStart(region_data.host_page_start);
        region.setNumPages(region_data.num_pages);
        region.setHostPageStride(region_data.host_page_stride);
        region.setHasShardCore(region_data.shard_core.has_value());
        if (region_data.shard_core.has_value()) {
            auto shard_core = region.initShardCore();
            shard_core.setX(region_data.shard_core->x);
            shard_core.setY(region_data.shard_core->y);
        }
        region.setNoc1CoreX(region_data.noc1_core_x);
        region.setNoc1CoreY(region_data.noc1_core_y);
        region.setDevicePage(region_data.device_page);
    }
}

// The core a bank is read through and the address of its first page.
struct BankAccess {
    CoreCoord core;       // logical for L1; DRAM: the bank's endpoint for NOC0
    CoreCoord noc1_core;  // DRAM: the bank's endpoint for NOC1
    bool is_dram = false;
    uint64_t base_address = 0;
};

// Same address math as slow dispatch (host_device_transfer.cpp).
BankAccess bank_access(const Buffer& buffer, IDevice* device, uint32_t bank_id, uint64_t buffer_address) {
    if (buffer.is_dram()) {
        const auto& soc_desc =
            MetalContext::instance(extract_context_id(device)).get_cluster().get_soc_desc(device->id());
        // A bank has an endpoint per NOC. On Blackhole they differ, and a NOC must not use the other's (SYS-1419).
        // In NOC0 coordinates: tt-metal and tt-exalens disagree on the TRANSLATED coordinates of DRAM cores.
        const auto endpoint = [&](uint8_t noc) {
            const CoreCoord translated = soc_desc.get_preferred_worker_core_for_dram_view(bank_id, noc);
            const tt::umd::CoreCoord noc0 = soc_desc.translate_coord_to(
                tt::umd::CoreCoord(translated.x, translated.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED),
                tt::CoordSystem::NOC0);
            return CoreCoord(noc0.x, noc0.y);
        };
        return BankAccess{
            .core = endpoint(NOC::NOC_0),
            .noc1_core = endpoint(NOC::NOC_1),
            .is_dram = true,
            .base_address = buffer_address + soc_desc.get_address_offset(bank_id),
        };
    }
    if (!buffer.is_l1()) {
        throw std::invalid_argument("only DRAM and L1 tensors are supported");
    }
    return BankAccess{
        .core = buffer.allocator()->get_logical_core_from_bank_id(bank_id),
        .is_dram = false,
        .base_address = buffer_address + buffer.allocator()->get_bank_offset(buffer.buffer_type(), bank_id),
    };
}

TensorRegion make_region(const BankAccess& access, uint64_t address) {
    TensorRegion region;
    region.core_x = access.core.x;
    region.core_y = access.core.y;
    region.is_dram = access.is_dram;
    region.address = address;
    region.noc1_core_x = access.noc1_core.x;
    region.noc1_core_y = access.noc1_core.y;
    return region;
}

// One region per bank: page p is page p / num_banks of bank p % num_banks.
std::vector<TensorRegion> interleaved_regions(const Buffer& buffer, IDevice* device) {
    const uint32_t num_banks = buffer.allocator()->get_num_banks(buffer.buffer_type());
    const uint32_t num_pages = buffer.num_pages();
    std::vector<TensorRegion> regions;
    for (uint32_t bank_id = 0; bank_id < num_banks && bank_id < num_pages; ++bank_id) {
        const BankAccess access = bank_access(buffer, device, bank_id, buffer.address());
        TensorRegion region = make_region(access, access.base_address);
        region.host_page_start = bank_id;
        region.num_pages = (num_pages - bank_id + num_banks - 1) / num_banks;
        region.host_page_stride = num_banks;
        regions.push_back(region);
    }
    return regions;
}

// One region per run of consecutive tensor pages on a core. Padding pages of a shard are skipped.
std::vector<TensorRegion> sharded_regions(Buffer& buffer, IDevice* device) {
    // A view of another Buffer has its own mapping, set before it is shared. Any other Buffer may fill its cached one
    // on the app's thread at any time, so a new one is made instead.
    std::shared_ptr<const BufferPageMapping> mapping =
        buffer.impl().root_buffer_ ? buffer.impl().buffer_page_mapping_ : nullptr;
    if (!mapping) {
        mapping = std::make_shared<const BufferPageMapping>(generate_buffer_page_mapping(buffer));
    }
    const BufferPageMapping& page_mapping = *mapping;
    const uint64_t aligned_page_size = buffer.aligned_page_size();
    std::vector<TensorRegion> regions;
    for (size_t core_id = 0; core_id < page_mapping.all_cores.size(); ++core_id) {
        // A core without data may have no address of its own, like the spare cores of a per-core view.
        const auto& core_page_mappings = page_mapping.core_page_mappings[core_id];
        if (std::ranges::all_of(core_page_mappings, [](const auto& mapping) { return mapping.host_ranges.empty(); })) {
            continue;
        }
        const CoreCoord& core = page_mapping.all_cores[core_id];
        const uint32_t bank_id = buffer.allocator()->get_bank_ids_from_logical_core(buffer.buffer_type(), core)[0];
        // A per-core allocated buffer has its own address on each core.
        const uint64_t shard_address =
            buffer.is_l1() ? experimental::per_core_allocation::get_shard_base_address(buffer, core) : buffer.address();
        const BankAccess access = bank_access(buffer, device, bank_id, shard_address);
        for (const auto& core_page_mapping : core_page_mappings) {
            for (const auto& host_range : core_page_mapping.host_ranges) {
                const uint64_t device_page = core_page_mapping.device_start_page + host_range.device_page_offset;
                TensorRegion region = make_region(access, access.base_address + device_page * aligned_page_size);
                region.host_page_start = host_range.host_page_start;
                region.num_pages = host_range.num_pages;
                region.host_page_stride = 1;
                region.shard_core = core;
                region.device_page = static_cast<uint32_t>(device_page);
                regions.push_back(region);
            }
        }
    }
    return regions;
}

std::vector<TensorRegion> device_regions(Buffer& buffer, IDevice* device) {
    return is_sharded(buffer.buffer_layout()) ? sharded_regions(buffer, device) : interleaved_regions(buffer, device);
}

std::vector<uint32_t> to_vector(const Shape& shape) {
    std::vector<uint32_t> result;
    result.reserve(shape.rank());
    for (size_t i = 0; i < shape.rank(); ++i) {
        result.push_back(shape[i]);
    }
    return result;
}

// A shard's shape in pages, in the order of its pages on a core: N-D and not squeezed, unlike the buffer's
// distribution spec. Empty if it cannot be told.
std::vector<uint32_t> shard_shape_in_pages(const TensorSpec& spec, const Buffer& buffer) {
    const auto& nd_shard_spec = spec.memory_config().nd_shard_spec();
    const auto& distribution = buffer.buffer_distribution_spec();
    if (nd_shard_spec && distribution) {
        const Shape2D page = spec.tensor_layout().impl().compute_page_shape(spec.physical_shape());
        const auto to_pages = [&](Shape shape) {
            shape[-1] = (shape[-1] + page.width() - 1) / page.width();
            if (shape.rank() >= 2) {
                shape[-2] = (shape[-2] + page.height() - 1) / page.height();
            }
            return shape;
        };
        const Shape shard = to_pages(nd_shard_spec->shard_shape);
        const Shape tensor = to_pages(spec.padded_shape());
        // Only if these are the pages the buffer was made with: a view's spec may describe others.
        if (tensor.rank() >= shard.rank()) {
            const auto [squeezed_tensor, squeezed_shard] = detail::squeeze_shape_ranks(tensor, shard);
            if (squeezed_tensor == distribution->tensor_shape_in_pages() &&
                squeezed_shard == distribution->shard_shape_in_pages()) {
                return to_vector(shard);
            }
        }
    }
    if (buffer.has_shard_spec()) {
        const auto shape = buffer.shard_spec().shape_in_pages();
        return {shape[0], shape[1]};
    }
    return {};
}

// The devices the tensor is on: `device_coords`, or every device of its mesh.
std::vector<distributed::MeshCoordinate> tensor_devices(
    const distributed::MeshBuffer& mesh_buffer, std::span<const distributed::MeshCoordinate> device_coords) {
    if (!device_coords.empty()) {
        return {device_coords.begin(), device_coords.end()};
    }
    std::vector<distributed::MeshCoordinate> every_device;
    for (const auto& coord : distributed::MeshCoordinateRange(mesh_buffer.device()->shape())) {
        every_device.push_back(coord);
    }
    return every_device;
}

// Where the pages of the tensor are on each of its devices that this host drives; nullopt if there are none.
// Throws std::invalid_argument for a tensor whose pages cannot be told, such as one with no device memory.
std::optional<TensorPagesData> build_tensor_pages(
    uint64_t tensor_id,
    const distributed::MeshBuffer& mesh_buffer,
    const TensorSpec& spec,
    std::span<const distributed::MeshCoordinate> device_coords) {
    // Expected cases, not bugs: no TT_FATAL, which logs CRITICAL with a backtrace and can abort.
    if (!mesh_buffer.is_allocated()) {
        throw std::invalid_argument("it is not allocated");
    }
    // Before any Buffer is touched: a closed device's allocator is gone.
    distributed::MeshDevice* mesh_device = mesh_buffer.device();
    if (mesh_device->impl().is_closed()) {
        throw std::invalid_argument("its device is closed");
    }
    std::vector<distributed::MeshCoordinate> local_devices;
    for (const auto& coord : tensor_devices(mesh_buffer, device_coords)) {
        if (mesh_device->impl().is_local(coord)) {
            local_devices.push_back(coord);
        }
    }
    if (local_devices.empty()) {
        return std::nullopt;  // the ranks that hold its devices list it
    }
    Buffer* reference_buffer = mesh_buffer.get_device_buffer(local_devices.front());
    const bool per_core = experimental::per_core_allocation::is_per_core_allocation(*reference_buffer);
    // Under graph capture with NO_DISPATCH, buffers get no device memory: address 0, or no per-core addresses.
    if (per_core ? experimental::per_core_allocation::get_per_core_addresses(*reference_buffer).empty()
                 : mesh_buffer.address() == 0) {
        throw std::invalid_argument("it has no device memory, as when allocated under graph capture");
    }

    TensorPagesData data;
    data.tensor_id = tensor_id;
    data.address = per_core ? 0 : mesh_buffer.address();  // each core has its own, in the regions
    data.data_type = enchantum::to_string(spec.data_type());
    data.layout = enchantum::to_string(spec.layout());
    data.buffer_type = enchantum::to_string(reference_buffer->buffer_type());
    data.memory_layout = enchantum::to_string(reference_buffer->buffer_layout());
    data.logical_shape = to_vector(spec.logical_shape());
    data.padded_shape = to_vector(spec.padded_shape());
    data.physical_shape = {
        static_cast<uint32_t>(spec.physical_shape().height()), static_cast<uint32_t>(spec.physical_shape().width())};
    data.tile_shape = spec.tile().get_tile_shape();
    data.face_shape = spec.tile().get_face_shape();
    data.transpose_within_face = spec.tile().get_transpose_within_face();
    data.transpose_of_faces = spec.tile().get_transpose_of_faces();
    data.page_size = reference_buffer->page_size();
    data.aligned_page_size = reference_buffer->aligned_page_size();
    data.num_pages = reference_buffer->num_pages();
    if (is_sharded(reference_buffer->buffer_layout())) {
        data.shard_shape_in_pages = shard_shape_in_pages(spec, *reference_buffer);
    }

    // Only the devices the tensor is on: another one may have no buffer for it, or one holding other data.
    for (const auto& coord : local_devices) {
        Buffer* buffer = mesh_buffer.get_device_buffer(coord);
        IDevice* device = buffer->device();
        data.chip_ids.push_back(device->id());
        data.chip_regions.push_back(TensorChipRegions{
            .chip_id = static_cast<uint32_t>(device->id()),
            .regions = device_regions(*buffer, device),
        });
    }
    // Stored once if every device has the same regions.
    const bool same_on_every_device = std::ranges::all_of(data.chip_regions, [&](const TensorChipRegions& chip) {
        return chip.regions == data.chip_regions.front().regions;
    });
    if (same_on_every_device) {
        data.regions = std::move(data.chip_regions.front().regions);
        data.chip_regions.clear();
    }
    return data;
}

// The names metal gives a kernel's args: of its compile-time words, its named compile-time args with their values,
// and of its runtime and common runtime words. A word without a name has an empty one.
struct KernelArgNames {
    std::vector<std::string> compile_time;
    std::map<std::string, uint32_t> named_compile_time;
    std::vector<std::string> runtime;
    std::vector<std::string> common_runtime;
};

KernelArgNames kernel_arg_names(Kernel& kernel) {
    KernelArgNames names;
    auto& compile_time_arg_names = names.compile_time;
    compile_time_arg_names.resize(kernel.compile_time_args().size());
    const auto named = kernel.named_compile_time_args();
    auto& named_compile_time_args = names.named_compile_time;
    named_compile_time_args.insert(named.begin(), named.end());
    // Metal 2.0 names words as the kernel does: by arg name, tensor::<accessor> or scratch::<accessor>.
    // Varargs have no name.
    auto& rta_names = names.runtime;
    rta_names = kernel.get_runtime_arg_names();
    rta_names.resize(kernel.get_rta_layout().vararg_section_offset);
    auto& crta_names = names.common_runtime;
    crta_names = kernel.get_common_runtime_arg_names();
    crta_names.resize(kernel.get_crta_layout().vararg_section_offset);
    for (const auto& binding : kernel.tensor_binding_handles()) {
        const std::string name = "tensor::" + binding.accessor_name;
        // A tensor's CTA words run up to the next tensor's.
        auto cta_end = static_cast<uint32_t>(compile_time_arg_names.size());
        for (const auto& other : kernel.tensor_binding_handles()) {
            if (other.cta_offset > binding.cta_offset) {
                cta_end = std::min(cta_end, other.cta_offset);
            }
        }
        for (uint32_t i = binding.cta_offset; i < cta_end; i++) {
            compile_time_arg_names.at(i) = fmt::format("{}[{}]", name, i - binding.cta_offset);
        }
        if (binding.is_per_node) {
            rta_names.at(binding.addr_rta_offset / sizeof(uint32_t)) = name;
            continue;
        }
        const uint32_t word = binding.addr_crta_offset / sizeof(uint32_t);
        crta_names.at(word) = name;
        for (uint32_t i = 0; i < binding.num_runtime_field_crta_words; i++) {
            crta_names.at(word + 1 + i) =
                binding.runtime_field_is_page_size ? name + ".page_size" : fmt::format("{}.shape[{}]", name, i);
        }
    }
    for (const auto& scratchpad : kernel.scratchpad_binding_handles()) {
        crta_names.at(scratchpad.addr_crta_word) = "scratch::" + scratchpad.accessor_name;
    }

    // Blaze-only experimental named args (removal tracked by issue #50953)
    for (const auto& [ns, fields] : kernel.named_ct_arg_namespaces()) {
        for (const auto& [field, value] : fields) {
            named_compile_time_args[ns.empty() ? field : ns + "." + field] = value;
        }
    }
    for (const auto& [ns, entries] : kernel.named_runtime_arg_namespaces()) {
        for (const auto& entry : entries) {
            auto& word_names = entry.dispatch == RuntimeArgDispatch::COMMON ? crta_names : rta_names;
            const std::string name = ns.empty() ? entry.field : ns + "." + entry.field;
            word_names.resize(std::max<size_t>(word_names.size(), entry.index + entry.length));
            for (uint32_t i = 0; i < entry.length; i++) {
                word_names[entry.index + i] = entry.length == 1 ? name : fmt::format("{}[{}]", name, i);
            }
        }
    }

    return names;
}

}  // namespace

void Data::rpc_get_program_named_args(rpc::Inspector::GetProgramNamedArgsResults::Builder& results) {
    struct Arg {
        std::string name;
        uint32_t value{};
        bool is_runtime{};
        std::vector<CoreCoord> cores;
    };
    struct KernelArgs {
        int watcher_kernel_id{};
        std::vector<CoreRange> core_ranges;
        std::vector<Arg> args;
    };
    struct ProgramArgs {
        uint64_t program_id{};
        uint64_t runtime_id{};
        uint64_t tensor_id_counter{};
        int mesh_id = -1;
        std::vector<KernelArgs> kernels;
    };
    // Runtime args are read where the kernel's dispatch keeps them, which holds the values of the last launch. Like
    // the tensors, they are read while the threads that set them wait, as on a hang.
    std::vector<ProgramArgs> programs;
    {
        std::lock_guard<std::mutex> lock(programs_mutex);
        for (const auto& [program_id, program_data] : programs_data) {
            if (!program_data.last_tensor_id_counter.has_value()) {
                continue;  // ttnn has not launched it
            }
            auto& program = programs.emplace_back(ProgramArgs{
                .program_id = program_id,
                .runtime_id = program_data.last_runtime_id,
                .tensor_id_counter = *program_data.last_tensor_id_counter,
                .mesh_id = program_data.last_mesh_id});
            for (const auto& [kernel_id, kernel_data] : program_data.kernels) {
                const auto kernel = kernel_data.kernel.lock();
                if (!kernel) {
                    continue;
                }
                try {
                    const auto names = kernel_arg_names(*kernel);
                    KernelArgs kernel_args{
                        .watcher_kernel_id = kernel_data.watcher_kernel_id,
                        .core_ranges = kernel->logical_coreranges()};
                    for (const auto& [name, value] : names.named_compile_time) {
                        kernel_args.args.push_back({.name = name, .value = value});
                    }
                    // The views start after the count word that watcher asserts add.
                    const auto& common = kernel->common_runtime_args_data();
                    for (size_t i = 0; i < names.common_runtime.size() && i < common.size(); i++) {
                        if (!names.common_runtime[i].empty()) {
                            kernel_args.args.push_back(
                                {.name = names.common_runtime[i], .value = common[i], .is_runtime = true});
                        }
                    }
                    // One entry per name and value, with the cores that have it.
                    std::map<std::pair<size_t, uint32_t>, std::vector<CoreCoord>> runtime_values;
                    for (const auto& core : kernel->cores_with_runtime_args()) {
                        const auto& values = kernel->runtime_args_data(core);
                        for (size_t i = 0; i < names.runtime.size() && i < values.size(); i++) {
                            if (!names.runtime[i].empty()) {
                                runtime_values[{i, values[i]}].push_back(core);
                            }
                        }
                    }
                    for (auto& [word_value, cores] : runtime_values) {
                        kernel_args.args.push_back(
                            {.name = names.runtime[word_value.first],
                             .value = word_value.second,
                             .is_runtime = true,
                             .cores = std::move(cores)});
                    }
                    if (!kernel_args.args.empty()) {
                        program.kernels.push_back(std::move(kernel_args));
                    }
                } catch (const std::exception& e) {
                    TT_INSPECTOR_LOG("Failed to read the named args of kernel {}: {}", kernel_data.name, e.what());
                }
            }
        }
    }

    auto list = results.initPrograms(programs.size());
    for (size_t p = 0; p < programs.size(); p++) {
        const auto& program = programs[p];
        auto out = list[p];
        out.setProgramId(program.program_id);
        out.setRuntimeId(program.runtime_id);
        out.setTensorIdCounter(program.tensor_id_counter);
        out.setMeshId(program.mesh_id);
        auto kernels = out.initKernels(program.kernels.size());
        for (size_t k = 0; k < program.kernels.size(); k++) {
            const auto& kernel = program.kernels[k];
            auto kernel_out = kernels[k];
            kernel_out.setWatcherKernelId(kernel.watcher_kernel_id);
            auto ranges = kernel_out.initCoreRanges(kernel.core_ranges.size());
            for (size_t r = 0; r < kernel.core_ranges.size(); r++) {
                auto start = ranges[r].initStart();
                start.setX(kernel.core_ranges[r].start_coord.x);
                start.setY(kernel.core_ranges[r].start_coord.y);
                auto end = ranges[r].initEnd();
                end.setX(kernel.core_ranges[r].end_coord.x);
                end.setY(kernel.core_ranges[r].end_coord.y);
            }
            auto args = kernel_out.initArgs(kernel.args.size());
            for (size_t a = 0; a < kernel.args.size(); a++) {
                const auto& arg = kernel.args[a];
                auto arg_out = args[a];
                arg_out.setName(arg.name);
                arg_out.setValue(arg.value);
                arg_out.setIsRuntime(arg.is_runtime);
                auto cores = arg_out.initCores(arg.cores.size());
                for (size_t c = 0; c < arg.cores.size(); c++) {
                    cores[c].setX(arg.cores[c].x);
                    cores[c].setY(arg.cores[c].y);
                }
            }
        }
    }
}

std::unique_lock<std::mutex> Data::lock_tensors_for_ttnn() {
    tensors_mutex_waiters.fetch_add(1, std::memory_order_relaxed);
    try {
        std::unique_lock<std::mutex> lock(tensors_mutex);
        tensors_mutex_waiters.fetch_sub(1, std::memory_order_relaxed);
        return lock;
    } catch (...) {
        tensors_mutex_waiters.fetch_sub(1, std::memory_order_relaxed);  // else getTensors would wait for it forever
        throw;
    }
}

void Data::rpc_get_tensors(rpc::Inspector::GetTensorsResults::Builder& results) {
    // A closed mesh's memory is freed, while its tensors may live on.
    std::unordered_set<int> open_meshes;
    {
        std::lock_guard<std::mutex> lock(mesh_devices_mutex);
        for (const auto& [mesh_id, mesh_device_data] : mesh_devices_data) {
            if (mesh_device_data.mesh_device != nullptr && mesh_device_data.mesh_device->is_initialized()) {
                open_meshes.insert(mesh_id);
            }
        }
    }
    // One tensor at a time, so ttnn's TensorDestroyed waits at most for one tensor's pages. Not guarded: ttnn freeing
    // memory a recorded tensor shares (a view, an out= op, release_mesh_tensor) while its pages are found; that needs
    // the app to keep running while tt-triage reads, unlike on a hang.
    std::vector<const void*> keys;
    {
        std::lock_guard<std::mutex> lock(tensors_mutex);
        keys.reserve(live_tensors_data.size());
        for (const auto& [key, tensor] : live_tensors_data) {
            keys.push_back(key);
        }
    }
    const auto lookup = Inspector::get_tensor_lookup();
    std::vector<TensorPagesData> listed;
    for (const void* key : keys) {
        // ttnn's threads first: letting go of the lock alone would not let them in before this loop takes it again.
        while (tensors_mutex_waiters.load(std::memory_order_relaxed) > 0) {
            std::this_thread::yield();
        }
        std::lock_guard<std::mutex> lock(tensors_mutex);
        const auto it = live_tensors_data.find(key);
        if (it == live_tensors_data.end() || lookup == nullptr || !open_meshes.contains(it->second.mesh_id)) {
            continue;  // gone since, or on a closed mesh
        }
        const LiveTensorData& tensor = it->second;
        try {
            // What it holds now: a write from the host, or an op, may have given it new memory.
            const auto held = lookup(key);
            if (!held) {
                continue;  // its memory is freed
            }
            const MeshTensor& mesh_tensor = *held->mesh_tensor;
            if (auto pages = build_tensor_pages(
                    tensor.tensor_id, mesh_tensor.mesh_buffer(), mesh_tensor.tensor_spec(), held->device_coords)) {
                pages->mesh_id = tensor.mesh_id;
                pages->view_of = tensor.view_of;
                listed.push_back(std::move(*pages));
            }
        } catch (const std::invalid_argument&) {
            // Expected, as for a tensor allocated under graph capture: nothing to read.
        } catch (const std::exception& e) {
            TT_INSPECTOR_LOG("Failed to find the pages of tensor {}: {}", tensor.tensor_id, e.what());
        }
    }
    std::ranges::sort(listed, {}, &TensorPagesData::tensor_id);

    auto tensors = results.initTensors(listed.size());
    uint32_t i = 0;
    for (const TensorPagesData& tensor_data : listed) {
        auto tensor = tensors[i++];
        tensor.setTensorId(tensor_data.tensor_id);
        tensor.setMeshId(tensor_data.mesh_id);
        if (tensor_data.view_of) {
            tensor.setViewOf(*tensor_data.view_of);
        }
        tensor.setAddress(tensor_data.address);
        tensor.setDataType(tensor_data.data_type);
        tensor.setLayout(tensor_data.layout);
        tensor.setBufferType(tensor_data.buffer_type);
        tensor.setMemoryLayout(tensor_data.memory_layout);
        populate_uint32_list(tensor.initLogicalShape(tensor_data.logical_shape.size()), tensor_data.logical_shape);
        populate_uint32_list(tensor.initPaddedShape(tensor_data.padded_shape.size()), tensor_data.padded_shape);
        populate_uint32_list(tensor.initPhysicalShape(tensor_data.physical_shape.size()), tensor_data.physical_shape);
        populate_uint32_list(tensor.initTileShape(tensor_data.tile_shape.size()), tensor_data.tile_shape);
        populate_uint32_list(tensor.initFaceShape(tensor_data.face_shape.size()), tensor_data.face_shape);
        tensor.setTransposeWithinFace(tensor_data.transpose_within_face);
        tensor.setTransposeOfFaces(tensor_data.transpose_of_faces);
        tensor.setPageSize(tensor_data.page_size);
        tensor.setAlignedPageSize(tensor_data.aligned_page_size);
        tensor.setNumPages(tensor_data.num_pages);
        populate_uint32_list(
            tensor.initShardShapeInPages(tensor_data.shard_shape_in_pages.size()), tensor_data.shard_shape_in_pages);
        populate_uint32_list(tensor.initChipIds(tensor_data.chip_ids.size()), tensor_data.chip_ids);
        populate_tensor_regions(tensor.initRegions(tensor_data.regions.size()), tensor_data.regions);
        auto chip_regions = tensor.initChipRegions(tensor_data.chip_regions.size());
        uint32_t j = 0;
        for (const auto& chip_data : tensor_data.chip_regions) {
            auto chip = chip_regions[j++];
            chip.setChipId(chip_data.chip_id);
            populate_tensor_regions(chip.initRegions(chip_data.regions.size()), chip_data.regions);
        }
    }
}

void Data::rpc_get_mesh_workload_runtime_entries(
    rpc::Inspector::GetMeshWorkloadRuntimeEntriesResults::Builder& results) {
    std::lock_guard<std::mutex> ring_lock(runtime_entries_mutex);
    std::lock_guard<std::mutex> trace_lock(trace_runtime_entries_mutex);

    const size_t ring_count = std::min(runtime_entries_write_pos, kRuntimeEntriesCapacity);
    const size_t ring_start = runtime_entries_write_pos - ring_count;

    size_t trace_count = 0;
    for (const auto& [_, bucket] : trace_runtime_entries) {
        trace_count += bucket.size();
    }

    // Sentinel matches the default in rpc.capnp (UInt32 max == "not traced"). Capnp has no native null.
    constexpr uint32_t kNoTraceId = 0xFFFFFFFFu;
    auto all_runtime_entries = results.initRuntimeEntries(ring_count + trace_count);
    size_t out_idx = 0;
    auto fill = [&](const inspector::MeshWorkloadRuntimeEntry& re) {
        auto entry = all_runtime_entries[out_idx++];
        entry.setWorkloadId(re.workload_id);
        entry.setRuntimeId(re.runtime_id);
        entry.setOperationName(std::string(re.operation_name));
        entry.setOperationParameters(stringify_operation_tensors(re.tensors));
        auto tensors = entry.initTensors(re.tensors.size());
        for (uint32_t i = 0; i < re.tensors.size(); ++i) {
            tensors[i].setTensorId(re.tensors[i].tensor_id);
            tensors[i].setIsOutput(re.tensors[i].is_output);
            tensors[i].setPosition(re.tensors[i].position);
        }
        entry.setTraceId(re.trace_id.has_value() ? **re.trace_id : kNoTraceId);
        entry.setTensorIdCounter(re.tensor_id_counter.value_or(0));
    };

    for (size_t i = 0; i < ring_count; ++i) {
        fill(runtime_entries[(ring_start + i) % kRuntimeEntriesCapacity]);
    }
    for (const auto& [_, bucket] : trace_runtime_entries) {
        for (const auto& re : bucket) {
            fill(re);
        }
    }
}

void Data::rpc_get_devices_in_use(rpc::Inspector::GetDevicesInUseResults::Builder& results) {
    // Get all active device ids
    auto device_ids = tt_metal::MetalContext::instance().device_manager()->get_all_active_device_ids();

    // Write result
    auto result_device_ids = results.initMetalDeviceIds(device_ids.size());
    size_t i = 0;
    for (const auto& device_id : device_ids) {
        result_device_ids.set(i++, device_id);
    }
}

void Data::rpc_get_kernel(rpc::Inspector::GetKernelParams::Reader params, rpc::Inspector::GetKernelResults::Builder results) {
    std::lock_guard<std::mutex> lock(programs_mutex);
    auto kernel_id = params.getWatcherKernelId();
    auto program_id_it = kernel_id_to_program_id.find(kernel_id);
    if (program_id_it == kernel_id_to_program_id.end()) {
        throw std::runtime_error("Kernel not found");
    }
    auto program_id = program_id_it->second;
    auto program_data = programs_data.find(program_id);
    if (program_data == programs_data.end()) {
        throw std::runtime_error("Program not found");
    }
    auto kernel_data_it = program_data->second.kernels.find(kernel_id);
    if (kernel_data_it == program_data->second.kernels.end()) {
        throw std::runtime_error("Kernel not found inside the program");
    }
    populate_kernel(results.initKernel(), kernel_data_it->second, program_id);
}

// Get build environment information for all devices
// This allows Inspector clients (e.g. tt-triage) to get the correct firmware path
// for each device and build config, enabling correct firmware path resolution
// without relying on relative paths
// Declared here in Data to centralize Inspector RPC callback registration and
// tie it to Inspector Data's lifetime
void Data::rpc_get_all_build_envs(rpc::Inspector::GetAllBuildEnvsResults::Builder results) {
    // Get build environment info for all devices in this Inspector's owning MetalContext.
    // Calls to BuildEnvManager::get_all_build_envs_info are thread-safe as it's protected by an internal mutex.
    const auto& build_envs_info =
        tt::tt_metal::MetalContext::instance(context_id).build_env_manager().get_all_build_envs_info();
    // Populate RPC response with build environment info for all devices
    auto result_build_envs = results.initBuildEnvs(build_envs_info.size());
    const auto fw_compile_hash = this->fw_compile_hash.load(std::memory_order_acquire);
    const auto tensix_fw_launch_addr_value = [] {
        const auto& hal = tt::tt_metal::MetalContext::instance().hal();
        const auto tensix_core_type_idx = hal.get_programmable_core_type_index(HalProgrammableCoreType::TENSIX);
        return hal.get_jit_build_config(tensix_core_type_idx, 0, 0).fw_launch_addr_value;
    }();

    size_t i = 0;
    for (const auto& build_env : build_envs_info) {
        auto item = result_build_envs[i++];
        item.setMetalDeviceId(build_env.device_id);
        // Populate RPC response with build environment info
        auto build_info = item.initBuildInfo();
        build_info.setBuildKey(build_env.build_key);
        build_info.setFirmwarePath(build_env.firmware_root_path);
        build_info.setFwCompileHash(fw_compile_hash);
        // Surface whether DRAM programmable RISC cores are enabled (Blackhole only).
        // Reflects what the HAL registered at init; see MetalEnvImpl for the enable conditions.
        build_info.setDramProgrammableCoresEnabled(
            tt::tt_metal::MetalContext::instance().hal().has_programmable_core_type(HalProgrammableCoreType::DRAM));
        build_info.setTensixFwLaunchAddrValue(tensix_fw_launch_addr_value);
    }
}

// Get all dispatch core infos for all active devices
// Do an on-demand snapshot of the command queue event info
// Populate the results with the dispatch core info and corresponding cq_id event info
void Data::rpc_get_all_dispatch_core_infos(rpc::Inspector::GetAllDispatchCoreInfosResults::Builder results) {
    if (!tt_metal::MetalContext::instance().rtoptions().get_fast_dispatch()) {
        // Fast dispatch is not enabled, no dispatch core info to return
        results.initCoresByCategory(0);
        return;
    }
    // This returns a map of command queue id to event id for all active devices
    auto cq_to_event_by_device =
        tt_metal::MetalContext::instance().device_manager()->get_all_command_queue_event_infos();
    // In a single lock, get the number of non-empty categories and initialize the results
    std::scoped_lock locks(dispatch_core_info_mutex, dispatch_s_core_info_mutex, prefetcher_core_info_mutex);

    // Get the number of non-empty categories
    size_t non_empty_categories = 0;
    if (!dispatch_core_info.empty()) {
        non_empty_categories++;
    }
    if (!dispatch_s_core_info.empty()) {
        non_empty_categories++;
    }
    if (!prefetcher_core_info.empty()) {
        non_empty_categories++;
    }

    // Initialize the results with the number of non-empty categories
    auto list = results.initCoresByCategory(non_empty_categories);

    size_t category_index = 0;
    // Populate the dispatch core info
    if (!dispatch_core_info.empty()) {
        auto category = list[category_index++];
        Data::populate_core_entries_by_category(
            category, rpc::CoreCategory::DISPATCH, dispatch_core_info, cq_to_event_by_device);
    }
    // Populate the dispatch_s core info
    if (!dispatch_s_core_info.empty()) {
        auto category = list[category_index++];
        Data::populate_core_entries_by_category(
            category, rpc::CoreCategory::DISPATCH_S, dispatch_s_core_info, cq_to_event_by_device);
    }
    // Populate the prefetcher core info
    if (!prefetcher_core_info.empty()) {
        auto category = list[category_index++];
        Data::populate_core_entries_by_category(
            category, rpc::CoreCategory::PREFETCH, prefetcher_core_info, cq_to_event_by_device);
    }
}

void Data::rpc_get_blocks_by_type(rpc::Inspector::GetBlocksByTypeResults::Builder results) {
    auto& control_plane = tt_metal::MetalContext::instance().get_control_plane();
    auto& cluster = tt_metal::MetalContext::instance().get_cluster();
    auto device_ids = tt_metal::MetalContext::instance().device_manager()->get_all_active_device_ids();

    auto chips_builder = results.initChips(device_ids.size());
    size_t chip_idx = 0;

    for (ChipId device_id : device_ids) {
        auto chip_entry = chips_builder[chip_idx++];
        chip_entry.setChipId(static_cast<uint64_t>(device_id));

        std::vector<std::pair<uint32_t, uint32_t>> active_eth_xy;
        std::vector<std::pair<uint32_t, uint32_t>> idle_eth_xy;

        const auto active_eth_cores = control_plane.get_active_ethernet_cores(device_id);
        active_eth_xy.reserve(active_eth_cores.size());
        for (const CoreCoord& logical_core : active_eth_cores) {
            active_eth_xy.emplace_back(logical_core.x, logical_core.y);
        }

        const auto idle_eth_cores = control_plane.get_inactive_ethernet_cores(device_id);
        idle_eth_xy.reserve(idle_eth_cores.size());
        for (const CoreCoord& logical_core : idle_eth_cores) {
            idle_eth_xy.emplace_back(logical_core.x, logical_core.y);
        }

        auto blocks = chip_entry.initBlocks();
        auto set_coords = [](auto list_builder, const std::vector<std::pair<uint32_t, uint32_t>>& xy) {
            auto list = list_builder(xy.size());
            for (size_t i = 0; i < xy.size(); ++i) {
                list[i].setX(xy[i].first);
                list[i].setY(xy[i].second);
            }
        };
        set_coords([&blocks](size_t n) { return blocks.initActiveEth(n); }, active_eth_xy);
        set_coords([&blocks](size_t n) { return blocks.initIdleEth(n); }, idle_eth_xy);

        // DRAM cores Metal manages (TRANSLATED coords), reported only when DRAM programmable cores are
        // available. get_metal_dram_cores omits the syseng-owned NOC0 worker endpoints (CMFW DRAM
        // telemetry), where Metal runs no DRISC firmware, so tools dump only these cores.
        std::vector<std::pair<uint32_t, uint32_t>> dram_cores_xy;
        if (MetalContext::instance().hal().has_programmable_core_type(HalProgrammableCoreType::DRAM)) {
            for (const auto& dram_core :
                 cluster.get_soc_desc(device_id).get_metal_dram_cores(CoordSystem::TRANSLATED)) {
                dram_cores_xy.emplace_back(dram_core.x, dram_core.y);
            }
        }
        set_coords([&chip_entry](size_t n) { return chip_entry.initDramCores(n); }, dram_cores_xy);
    }
}

void Data::rpc_get_metal_device_id_mappings(rpc::Inspector::GetMetalDeviceIdMappingsResults::Builder results) {
    // Get cluster descriptor from MetalContext
    auto& cluster = MetalContext::instance().get_cluster();
    const auto& chip_id_to_unique_id = cluster.get_cluster_desc()->get_chip_unique_ids();

    // Populate RPC response
    auto result_mappings = results.initMappings(chip_id_to_unique_id.size());
    size_t i = 0;
    for (const auto& [chip_id, unique_id] : chip_id_to_unique_id) {
        auto entry = result_mappings[i++];
        entry.setMetalDeviceId(static_cast<uint64_t>(chip_id));
        entry.setUniqueId(unique_id);
    }
}

// Helper function to convert internal enum to Cap'n Proto enum
rpc::BinaryStatus Data::convert_binary_status(ProgramBinaryStatus status) {
    switch (status) {
        case ProgramBinaryStatus::NotSent:
            return rpc::BinaryStatus::NOT_SENT;
        case ProgramBinaryStatus::InFlight:
            return rpc::BinaryStatus::IN_FLIGHT;
        case ProgramBinaryStatus::Committed:
            return rpc::BinaryStatus::COMMITTED;
        default:
            return rpc::BinaryStatus::NOT_SENT;
    }
}

void Data::populate_kernel(rpc::KernelData::Builder out, const KernelData& kernel_data, uint64_t program_id) {
    auto fill = [](auto list, const auto& values) {
        for (size_t i = 0; i < values.size(); ++i) {
            list.set(i, values[i]);
        }
    };
    out.setWatcherKernelId(kernel_data.watcher_kernel_id);
    out.setName(kernel_data.name);
    out.setPath(kernel_data.path);
    out.setSource(kernel_data.source);
    out.setProgramId(program_id);
    fill(out.initProcessorElfPaths(kernel_data.processor_elf_paths.size()), kernel_data.processor_elf_paths);

    // program_destroyed erases this entry before the program's kernels are destroyed.
    const auto kernel = kernel_data.kernel.lock();
    const auto names = kernel_arg_names(*kernel);
    const auto& compile_time_arg_names = names.compile_time;
    const auto& named_compile_time_args = names.named_compile_time;
    const auto& rta_names = names.runtime;
    const auto& crta_names = names.common_runtime;

    auto compile_time_args = out.initCompileTimeArgs(compile_time_arg_names.size() + named_compile_time_args.size());
    uint32_t i = 0;
    for (const uint32_t value : kernel->compile_time_args()) {
        auto compile_time_arg = compile_time_args[i];
        compile_time_arg.setName(compile_time_arg_names[i]);
        compile_time_arg.setValue(value);
        i++;
    }
    for (const auto& [name, value] : named_compile_time_args) {
        auto compile_time_arg = compile_time_args[i++];
        compile_time_arg.setName(name);
        compile_time_arg.setValue(value);
    }

    auto runtime_args = out.initRuntimeArgs();
    fill(runtime_args.initNames(rta_names.size()), rta_names);
    const auto& cores = kernel->cores_with_runtime_args();
    auto counts = runtime_args.initCounts(cores.size());
    i = 0;
    for (const auto& core : cores) {
        auto runtime_arg_count = counts[i++];
        auto logical_core = runtime_arg_count.initCore();
        logical_core.setX(core.x);
        logical_core.setY(core.y);
        runtime_arg_count.setCount(kernel->logical_runtime_arg_count(core));
    }

    auto common_runtime_args = out.initCommonRuntimeArgs();
    fill(common_runtime_args.initNames(crta_names.size()), crta_names);
    common_runtime_args.setCount(kernel->logical_common_runtime_arg_count());
}

// Helper function to populate the core info
void Data::populate_core_ranges(
    ::capnp::List<rpc::LogicalCoreRange>::Builder list, const CoreRangeSet& core_range_set) {
    const auto& ranges = core_range_set.ranges();
    for (size_t i = 0; i < ranges.size(); ++i) {
        auto start = list[i].initStart();
        start.setX(ranges[i].start_coord.x);
        start.setY(ranges[i].start_coord.y);
        auto end = list[i].initEnd();
        end.setX(ranges[i].end_coord.x);
        end.setY(ranges[i].end_coord.y);
    }
}

void Data::populate_core_info(rpc::CoreInfo::Builder& out, const CoreInfo& info, uint32_t event_id) {
    out.setMetalDeviceId(info.device_id);
    out.setServicingMetalDeviceId(info.servicing_device_id);
    // Convert enum to string
    std::string worker_type_str(enchantum::to_string(info.worker_type));
    out.setWorkType(worker_type_str);
    out.setEventID(event_id);
    out.setCqId(info.cq_id);
}

// Helper function to get the event id for a core
// If not found, return std::numeric_limits<uint32_t>::max()
uint32_t Data::get_event_id_for_core(
    const CoreInfo& info, const std::unordered_map<ChipId, std::vector<uint32_t>>& cq_to_event_by_device) {
    auto device_it = cq_to_event_by_device.find(info.device_id);
    if (device_it != cq_to_event_by_device.end() && info.cq_id < device_it->second.size()) {
        return device_it->second[info.cq_id];
    }
    return std::numeric_limits<uint32_t>::max();
}

// Helper function to populate the core entry
void Data::populate_core_entry(
    rpc::CoreEntry::Builder& entry, const tt_cxy_pair& k, const CoreInfo& info, uint32_t event_id) {
    // Populate the key
    auto key = entry.initKey();
    key.setChip(k.chip);
    key.setX(k.x);
    key.setY(k.y);
    // Populate the info
    auto out = entry.initInfo();
    Data::populate_core_info(out, info, event_id);
}

// Helper function to populate the core entries by category
void Data::populate_core_entries_by_category(
    rpc::CoreEntriesByCategory::Builder& category_builder,
    rpc::CoreCategory category_type,
    const std::unordered_map<tt_cxy_pair, CoreInfo>& core_info,
    const std::unordered_map<ChipId, std::vector<uint32_t>>& cq_to_event_by_device) {
    // Set the category type
    category_builder.setCategory(category_type);
    // Initialize the entries
    auto entries = category_builder.initEntries(core_info.size());
    size_t i = 0;
    for (const auto& kv : core_info) {
        // Get key, value from core_info
        const tt_cxy_pair& k = kv.first;
        const auto& info = kv.second;
        // Get the event id for the core's command queue
        uint32_t event_id = Data::get_event_id_for_core(info, cq_to_event_by_device);
        // Populate the core entry with the key, info, and event id
        auto entry = entries[i++];
        Data::populate_core_entry(entry, k, info, event_id);
    }
}

static std::vector<ConfigCallback>& get_config_callbacks() {
    static std::vector<ConfigCallback> callbacks;
    return callbacks;
}

void add_config_callback(ConfigCallback callback) { get_config_callbacks().push_back(std::move(callback)); }

template <typename T>
void add_rt_entry(std::vector<ConfigurationEntry>& entries, std::string name, const T& value) {
    entries.push_back({std::move(name), fmt::format("{}", value), ConfigScope::RtOptions});
}

template <typename T>
void add_rt_entry(std::vector<ConfigurationEntry>& entries, std::string name, const std::optional<T>& value) {
    entries.push_back(
        {std::move(name), value.has_value() ? fmt::format("{}", value.value()) : "(unset)", ConfigScope::RtOptions});
}

#define RT(x) add_rt_entry(entries, #x, rt.get_##x())
#define RT_CUSTOM(name_str, expr) add_rt_entry(entries, name_str, expr)
#define RT_GUARDED(x, check)                  \
    if (check) {                              \
        RT(x);                                \
    } else {                                  \
        add_rt_entry(entries, #x, "(unset)"); \
    }

void collect_environment_entries(std::vector<ConfigurationEntry>& entries) {
    for (char** env = environ; *env != nullptr; ++env) {
        std::string_view entry(*env);
        auto eq = entry.find('=');
        if (eq == std::string_view::npos) {
            continue;
        }
        auto name = entry.substr(0, eq);
        if (name.starts_with("TT_") || name.starts_with("TTNN_")) {
            entries.push_back({std::string(name), std::string(entry.substr(eq + 1)), ConfigScope::Environment});
        }
    }
}

void collect_rtoptions_entries(std::vector<ConfigurationEntry>& entries, const tt::llrt::RunTimeOptions& rt) {
    // clang-format off
    // Path configuration
    RT(root_dir);
    // These getters TT_THROW (which logs a critical message) when unset, so guard them
    RT_GUARDED(cache_dir, rt.is_cache_dir_specified());
    RT(logs_dir);
    RT_GUARDED(kernel_dir, rt.is_kernel_dir_specified());
    RT(system_kernel_dir);
    RT_GUARDED(core_grid_override_todeprecate, rt.is_core_grid_override_todeprecate());

    // General
    RT(build_map_enabled);
    RT(fast_dispatch);
    RT(num_hw_cqs);
    RT(dram_backed_cq);
    RT(numa_based_affinity);
    RT_CUSTOM("target_device", static_cast<int>(rt.get_target_device()));
    RT(simulator_enabled);
    RT_CUSTOM("simulator_path", rt.get_simulator_path().string());
    RT(simulator_serve_over_sockets);
    RT(mock_enabled);
    RT(mock_cluster_desc_path);
    RT(visible_devices);
    RT(arch_name);

    // Kernel execution
    RT(kernels_nullified);
    RT(kernels_early_return);
    RT(skip_loading_fw);
    RT(disable_precompiled_fw);
    RT(force_jit_compile);
    RT(force_context_reinit);
    RT(log_kernels_compilation_commands);
    RT(dump_build_commands);
    RT(compile_hash_string);
    RT(erisc_iram_enabled);

    // Memory
    RT(clear_l1);
    RT(clear_dram);

    // Hardware
    RT(hw_cache_invalidation_enabled);
    RT(relaxed_memory_ordering_disabled);
    RT(gathering_enabled);
    RT(enable_2_erisc_mode);
    RT(disable_fabric_2_erisc_mode);
    RT(disable_dma_ops);
    RT(disable_sfploadmacro);
    RT(skip_eth_cores_with_retrain);
    RT(use_mesh_graph_descriptor_2_0);
    RT(custom_fabric_mesh_graph_desc_path);
    RT(arc_debug_buffer_size);
    RT(validate_kernel_binaries);
    RT(record_noc_transfers);

    // Timeouts
    RT_CUSTOM("timeout_duration_for_operations", fmt::format("{}s", rt.get_timeout_duration_for_operations().count()));
    RT(dispatch_timeout_command_to_execute);
    RT(dispatch_progress_update_ms);

    // Fabric
    RT(enable_fabric_telemetry);
    RT(enable_fabric_bw_telemetry);
    RT(enable_fabric_code_profiling_rx_ch_fwd);
    RT(enable_channel_trimming_capture);
    RT(fabric_trimming_profile_path);
    RT(fabric_trimming_override_path);
    RT(enable_fabric_vc2);
    RT(enable_fabric_mesh_pass_through);
    RT(fabric_router_sync_timeout_ms);
    RT(fabric_kernel_opt_level);
    RT(reliability_mode);

    // Profiler
    RT(profiler_enabled);
    RT(profiler_do_dispatch_cores);
    RT(profiler_sync_enabled);
    RT(profiler_trace_only);
    RT(profiler_trace_tracking);
    RT(profiler_mid_run_dump);
    RT(profiler_cpp_post_process);
    RT(profiler_sum);
    RT(profiler_program_support_count);
    RT(profiler_buffer_usage_enabled);
    RT(profiler_noc_events_enabled);
    RT(profiler_perf_counter_mode);
    RT(profiler_noc_events_report_path);
    RT(profiler_disable_dump_to_files);
    RT(profiler_disable_push_to_tracy);
    RT(experimental_noc_debug_dump_enabled);
    RT(tracy_mid_run_push);

    // Watcher
    RT(watcher_enabled);
    RT(watcher_hash);
    RT(watcher_interval);
    RT(watcher_dump_all);
    RT(watcher_append);
    RT(watcher_auto_unpause);
    RT(watcher_noinline);
    RT(watcher_phys_coords);
    RT(watcher_text_start);
    RT(watcher_skip_logging);
    RT(watcher_noc_sanitize_linked_transaction);
    RT(watcher_debug_delay);
    {
        const auto& disabled = rt.get_watcher_disabled_features();
        std::string joined;
        for (const auto& s : disabled) {
            if (!joined.empty()) {
                joined += ", ";
            }
            joined += s;
        }
        RT_CUSTOM("watcher_disabled_features", joined.empty() ? "(empty)" : joined);
    }

    // Inspector
    RT(inspector_enabled);
    RT(inspector_initialization_is_important);
    RT(inspector_warn_on_write_exceptions);
    RT(inspector_rpc_server_enabled);
    RT(inspector_rpc_server_host);
    RT(inspector_rpc_server_port);
    RT(inspector_capture_tensor_specs);
    RT(inspector_log_runtime_entries);
    RT(inspector_log_mesh_buffers);
    RT(inspector_log_mesh_sockets);
    RT_CUSTOM("inspector_log_path", rt.get_inspector_log_path().string());
    RT(serialize_inspector_on_dispatch_timeout);
    RT(riscv_debug_info_enabled);
    RT(jit_analytics_enabled);
    RT(lightweight_kernel_asserts);
    RT(llk_asserts);

    // Dispatch data / testing
    RT(dispatch_data_collection_enabled);
    RT(host_transfer_stats_enabled);
    RT(test_mode_enabled);

    // DispatchCoreConfig
    {
        static const char* dispatch_core_types[] = {"WORKER", "ETH"};
        auto type_idx = static_cast<int>(
            rt.get_dispatch_core_type_override().value_or(tt::tt_metal::DispatchCoreType::WORKER));
        RT_CUSTOM("dispatch_core_config_type", (type_idx < 2) ? dispatch_core_types[type_idx] : fmt::format("{}", type_idx));
    }

    // FabricTelemetrySettings
    {
        const auto& fts = rt.get_fabric_telemetry_settings();
        RT_CUSTOM("fabric_telemetry_enabled", fts.enabled);
        RT_CUSTOM("fabric_telemetry_chips_monitor_all", fts.chips.monitor_all);
        RT_CUSTOM("fabric_telemetry_channels_monitor_all", fts.channels.monitor_all);
        RT_CUSTOM("fabric_telemetry_eriscs_monitor_all", fts.eriscs.monitor_all);
        RT_CUSTOM("fabric_telemetry_stats_mask", fts.stats_mask);
    }

    // Per-feature debug settings
    {
        for (int i = 0; i < tt::llrt::RunTimeDebugFeatureCount; ++i) {
            auto feature = static_cast<tt::llrt::RunTimeDebugFeatures>(i);
            const char* fname = tt::llrt::RunTimeDebugFeatureNames[i];
            RT_CUSTOM(fmt::format("feature_{}_enabled", fname), rt.get_feature_enabled(feature));
            RT_CUSTOM(fmt::format("feature_{}_file_name", fname), rt.get_feature_file_name(feature));
            RT_CUSTOM(fmt::format("feature_{}_one_file_per_risc", fname), rt.get_feature_one_file_per_risc(feature));
            RT_CUSTOM(fmt::format("feature_{}_prepend_device_core_risc", fname), rt.get_feature_prepend_device_core_risc(feature));
            RT_CUSTOM(fmt::format("feature_{}_all_chips", fname), rt.get_feature_all_chips(feature));
        }
    }
    // clang-format on
}

#undef RT
#undef RT_CUSTOM
#undef RT_GUARDED

void Data::rpc_get_system_mesh(rpc::Inspector::GetSystemMeshResults::Builder& results) {
    auto& system_mesh = MetalContext::instance().get_system_mesh();
    auto system_mesh_builder = results.initSystemMesh();

    const auto& global_shape = system_mesh.shape();
    auto global_shape_builder = system_mesh_builder.initGlobalShape(global_shape.dims());
    for (size_t i = 0; i < global_shape.dims(); ++i) {
        global_shape_builder.set(i, global_shape[i]);
    }

    const auto& local_shape = system_mesh.local_shape();
    auto local_shape_builder = system_mesh_builder.initLocalShape(local_shape.dims());
    for (size_t i = 0; i < local_shape.dims(); ++i) {
        local_shape_builder.set(i, local_shape[i]);
    }

    const auto local_offset = MetalContext::instance().get_control_plane().get_local_mesh_offset();
    auto local_offset_builder = system_mesh_builder.initLocalOffset(local_offset.dims());
    for (size_t i = 0; i < local_offset.dims(); ++i) {
        local_offset_builder.set(i, local_offset[i]);
    }

    const auto mapped = system_mesh.get_mapped_devices(std::nullopt);
    auto mapped_builder = system_mesh_builder.initMappedDevices(mapped.fabric_node_ids.size());
    for (size_t i = 0; i < mapped.fabric_node_ids.size(); ++i) {
        auto entry = mapped_builder[i];
        const auto& fabric_node_id = mapped.fabric_node_ids[i];
        entry.setFabricMeshId(*fabric_node_id.mesh_id);
        entry.setFabricChipId(fabric_node_id.chip_id);

        const auto& device_id = mapped.device_ids[i];
        const bool is_local = device_id.is_local();
        entry.setIsLocal(is_local);
        if (is_local) {
            entry.setLocalChipId(static_cast<uint32_t>(*device_id));
        }
    }
}

void Data::rpc_get_configuration(rpc::Inspector::GetConfigurationResults::Builder& results) {
    std::vector<ConfigurationEntry> all_entries;

    // 1. Environment variables
    collect_environment_entries(all_entries);

    // 2. RtOptions
    const auto& rt = MetalContext::instance().rtoptions();
    collect_rtoptions_entries(all_entries, rt);

    // 3. External config providers (e.g. TTNN, registered at library load time)
    for (const auto& cb : get_config_callbacks()) {
        auto cb_entries = cb();
        all_entries.insert(
            all_entries.end(), std::make_move_iterator(cb_entries.begin()), std::make_move_iterator(cb_entries.end()));
    }

    // Serialize into Cap'n Proto
    auto entries = results.initEntries(all_entries.size());
    for (size_t i = 0; i < all_entries.size(); ++i) {
        auto entry = entries[i];
        entry.setName(all_entries[i].name);
        entry.setValue(all_entries[i].value);

        switch (all_entries[i].scope) {
            case ConfigScope::Environment: entry.setScope(rpc::ConfigurationScope::ENVIRONMENT); break;
            case ConfigScope::RtOptions: entry.setScope(rpc::ConfigurationScope::RT_OPTIONS); break;
            case ConfigScope::TtnnConfig: entry.setScope(rpc::ConfigurationScope::TTNN_CONFIG); break;
        }
    }
}

}  // namespace tt::tt_metal::inspector
