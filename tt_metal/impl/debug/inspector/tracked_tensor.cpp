// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/debug/inspector/tracked_tensor.hpp"

#include <algorithm>
#include <stdexcept>

#include <enchantum/enchantum.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_distribution_spec.hpp>
#include <tt-metalium/memory/buffer/buffer_page_mapping.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/specification/kernel_hardware_types.hpp>
#include <tt_stl/assert.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/context/context_types.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/tensor/spec/layout/tensor_layout_impl.hpp"
#include "llrt/metal_soc_descriptor.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal::inspector {

namespace {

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
        throw std::invalid_argument("only DRAM and L1 tensors can be tracked");
    }
    return BankAccess{
        .core = buffer.allocator()->get_logical_core_from_bank_id(bank_id),
        .is_dram = false,
        .base_address = buffer_address + buffer.allocator()->get_bank_offset(buffer.buffer_type(), bank_id),
    };
}

TrackedTensorRegion make_region(const BankAccess& access, uint64_t address) {
    TrackedTensorRegion region;
    region.core_x = access.core.x;
    region.core_y = access.core.y;
    region.is_dram = access.is_dram;
    region.address = address;
    region.noc1_core_x = access.noc1_core.x;
    region.noc1_core_y = access.noc1_core.y;
    return region;
}

// One region per bank: page p is page p / num_banks of bank p % num_banks.
std::vector<TrackedTensorRegion> interleaved_regions(const Buffer& buffer, IDevice* device) {
    const uint32_t num_banks = buffer.allocator()->get_num_banks(buffer.buffer_type());
    const uint32_t num_pages = buffer.num_pages();
    std::vector<TrackedTensorRegion> regions;
    for (uint32_t bank_id = 0; bank_id < num_banks && bank_id < num_pages; ++bank_id) {
        const BankAccess access = bank_access(buffer, device, bank_id, buffer.address());
        TrackedTensorRegion region = make_region(access, access.base_address);
        region.host_page_start = bank_id;
        region.num_pages = (num_pages - bank_id + num_banks - 1) / num_banks;
        region.host_page_stride = num_banks;
        regions.push_back(region);
    }
    return regions;
}

// One region per run of consecutive tensor pages on a core. Padding pages of a shard are skipped.
std::vector<TrackedTensorRegion> sharded_regions(Buffer& buffer, IDevice* device) {
    const auto& page_mapping = *buffer.get_buffer_page_mapping();
    const uint64_t aligned_page_size = buffer.aligned_page_size();
    std::vector<TrackedTensorRegion> regions;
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
                TrackedTensorRegion region = make_region(access, access.base_address + device_page * aligned_page_size);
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

std::vector<TrackedTensorRegion> device_regions(Buffer& buffer, IDevice* device) {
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

}  // namespace

TrackedTensorKey tracked_tensor_key(
    const MeshTensor& tensor,
    std::optional<uint64_t> allocation_id,
    std::span<const distributed::MeshCoordinate> device_coords) {
    const distributed::MeshBuffer& mesh_buffer = tensor.mesh_buffer();
    const TensorSpec& spec = tensor.tensor_spec();
    TrackedTensorKey key;
    // The MeshBuffer's own allocation if it has one, else the one given for a view.
    key.allocation_id = mesh_buffer.unique_id() ? mesh_buffer.unique_id() : allocation_id;
    key.mesh_buffer = key.allocation_id ? nullptr : &mesh_buffer;
    key.address = mesh_buffer.address();
    key.logical_shape = to_vector(spec.logical_shape());
    key.data_type = enchantum::to_string(spec.data_type());
    key.layout = enchantum::to_string(spec.layout());
    key.device_coords = tensor_devices(mesh_buffer, device_coords);
    return key;
}

std::optional<TrackedTensorData> build_tracked_tensor_data(
    const MeshTensor& tensor,
    std::string_view name,
    std::optional<uint64_t> allocation_id,
    std::span<const distributed::MeshCoordinate> device_coords) {
    // Expected cases, not bugs: no TT_FATAL, which logs CRITICAL with a backtrace and can abort.
    const auto cannot_track = [](const char* reason) { return std::invalid_argument(reason); };
    const distributed::MeshBuffer& mesh_buffer = tensor.mesh_buffer();
    if (!mesh_buffer.is_allocated()) {
        throw cannot_track("it is not allocated");
    }
    // Before any Buffer is touched: a closed device's allocator is gone.
    distributed::MeshDevice* mesh_device = mesh_buffer.device();
    if (mesh_device->impl().is_closed()) {
        throw cannot_track("its device is closed");
    }
    std::vector<distributed::MeshCoordinate> local_devices;
    for (const auto& coord : tensor_devices(mesh_buffer, device_coords)) {
        if (mesh_device->impl().is_local(coord)) {
            local_devices.push_back(coord);
        }
    }
    if (local_devices.empty()) {
        return std::nullopt;  // the ranks that hold its devices record it
    }
    const TensorSpec& spec = tensor.tensor_spec();
    Buffer* reference_buffer = mesh_buffer.get_device_buffer(local_devices.front());
    // Under graph capture with NO_DISPATCH, buffers get no device memory: address 0, or no per-core addresses.
    if (experimental::per_core_allocation::is_per_core_allocation(*reference_buffer)
            ? experimental::per_core_allocation::get_per_core_addresses(*reference_buffer).empty()
            : mesh_buffer.address() == 0) {
        throw cannot_track("it has no device memory, as when allocated under graph capture");
    }

    TrackedTensorData data;
    data.key = tracked_tensor_key(tensor, allocation_id, device_coords);
    data.mesh_id = mesh_device->id();
    data.name = std::string(name);
    data.address = mesh_buffer.address();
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
        data.chip_regions.push_back(TrackedTensorChipData{
            .chip_id = static_cast<uint32_t>(device->id()),
            .regions = device_regions(*buffer, device),
        });
    }
    // Stored once if every device has the same regions.
    const bool same_on_every_device = std::ranges::all_of(data.chip_regions, [&](const TrackedTensorChipData& chip) {
        return chip.regions == data.chip_regions.front().regions;
    });
    if (same_on_every_device) {
        data.regions = std::move(data.chip_regions.front().regions);
        data.chip_regions.clear();
    }
    return data;
}

}  // namespace tt::tt_metal::inspector
