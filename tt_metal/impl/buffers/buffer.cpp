// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/mesh/allocator.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/observability/capture_hooks.hpp>
#include <enchantum/enchantum.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt_stl/reflection.hpp>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include "context/context_types.hpp"
#include "fmt/base.h"
#include "lightmetal/host_api_capture_helpers.hpp"
#include <tt_stl/strong_type.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/internal/service/service_core_manager_impl.hpp"
#include <internal/service/service_core_manager.hpp>
#include "tt-metalium/mesh/mesh_device.hpp"
#include "llrt/tt_cluster.hpp"
#include "tracy/Tracy.hpp"

#include "impl/emulation/emule_live_ranges.hpp"
#include "impl/buffers/buffer_impl.hpp"
#include "impl/buffers/buffer_sharding_args_impl.hpp"
#include "impl/buffers/generate_buffer_page_mapping.hpp"
#include <tt-metalium/experimental/addressed_allocation/buffer.hpp>
#include "impl/addressed_allocation/spanning_meshes.hpp"
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/range_lockstep_allocation/buffer.hpp>

namespace tt::tt_metal {
namespace {

BufferShardingArgsImpl make_sharding_args_impl(std::optional<BufferDistributionSpec> spec) {
    const auto layout = spec.has_value() ? TensorMemoryLayout::ND_SHARDED : TensorMemoryLayout::INTERLEAVED;
    return BufferShardingArgsImpl{std::move(spec), std::nullopt, layout};
}

}  // namespace

BufferShardingArgs::BufferShardingArgs(BufferShardingArgsImpl impl) :
    impl_(std::make_unique<BufferShardingArgsImpl>(std::move(impl))) {}

BufferShardingArgs::BufferShardingArgs() : BufferShardingArgs(BufferShardingArgsImpl{}) {}

BufferShardingArgs::BufferShardingArgs(std::nullopt_t) : BufferShardingArgs(BufferShardingArgsImpl{}) {}

BufferShardingArgs::BufferShardingArgs(BufferDistributionSpec buffer_distribution_spec) :
    BufferShardingArgs(
        BufferShardingArgsImpl{std::move(buffer_distribution_spec), std::nullopt, TensorMemoryLayout::ND_SHARDED}) {}

BufferShardingArgs::BufferShardingArgs(std::optional<BufferDistributionSpec> buffer_distribution_spec) :
    BufferShardingArgs(make_sharding_args_impl(std::move(buffer_distribution_spec))) {}

BufferShardingArgs::BufferShardingArgs(ShardSpecBuffer shard_spec, TensorMemoryLayout buffer_layout) :
    BufferShardingArgs(BufferShardingArgsImpl{std::nullopt, std::move(shard_spec), buffer_layout}) {}

BufferShardingArgs::BufferShardingArgs(std::optional<ShardSpecBuffer> shard_spec, TensorMemoryLayout buffer_layout) :
    BufferShardingArgs(BufferShardingArgsImpl{std::nullopt, std::move(shard_spec), buffer_layout}) {}

BufferShardingArgs::BufferShardingArgs(
    std::optional<BufferDistributionSpec> buffer_distribution_spec,
    std::optional<ShardSpecBuffer> shard_spec,
    TensorMemoryLayout buffer_layout) :
    BufferShardingArgs(
        BufferShardingArgsImpl{std::move(buffer_distribution_spec), std::move(shard_spec), buffer_layout}) {}

BufferShardingArgs::BufferShardingArgs(const BufferShardingArgs& other) : BufferShardingArgs(other.impl()) {}

BufferShardingArgs& BufferShardingArgs::operator=(const BufferShardingArgs& other) {
    if (this != &other) {
        impl_ = std::make_unique<BufferShardingArgsImpl>(other.impl());
    }
    return *this;
}

BufferShardingArgs::BufferShardingArgs(BufferShardingArgs&&) noexcept = default;
BufferShardingArgs& BufferShardingArgs::operator=(BufferShardingArgs&&) noexcept = default;
BufferShardingArgs::~BufferShardingArgs() = default;

const std::optional<BufferDistributionSpec>& BufferShardingArgs::buffer_distribution_spec() const {
    return impl().buffer_distribution_spec_;
}

const std::optional<ShardSpecBuffer>& BufferShardingArgs::shard_spec() const { return impl().shard_spec_; }

TensorMemoryLayout BufferShardingArgs::buffer_layout() const { return impl().buffer_layout_; }

const BufferShardingArgsImpl& BufferShardingArgs::impl() const {
    TT_FATAL(impl_ != nullptr, "BufferShardingArgs is in a moved-from state.");
    return *impl_;
}

BufferShardingArgsImpl& BufferShardingArgs::impl() {
    TT_FATAL(impl_ != nullptr, "BufferShardingArgs is in a moved-from state.");
    return *impl_;
}

namespace {

#if defined(TRACY_ENABLE)

std::unordered_map<int, std::string> global_mempool_names;
std::mutex global_mempool_names_mutex;

const char* get_buffer_location_name(BufferType buffer_type, int device_id) {
    std::scoped_lock<std::mutex> lock(global_mempool_names_mutex);
    int name_combo = (int)buffer_type * 1000 + device_id;
    if (!global_mempool_names.contains(name_combo)) {
        std::string global_mempool_name = fmt::format("Device {} {}", device_id, enchantum::to_string(buffer_type));
        global_mempool_names.emplace(name_combo, global_mempool_name);
    }
    return global_mempool_names[name_combo].c_str();
}
#endif

bool is_l1_impl(BufferType buffer_type) { return buffer_type == BufferType::L1 or buffer_type == BufferType::L1_SMALL; }

// The emule sanitizers track every live L1/DRAM buffer range so the kernel-side
// out-of-bounds checks know what is legitimately allocated. Those ranges are only
// consumed when a program runs on an emulated device, so the registration calls in
// this file are gated on the device's RUNTIME target type rather than on the
// TT_METAL_USE_EMULE build flag (which previously wrapped them in #ifdef). On
// hardware this returns false, so registration is skipped; the LiveL1Ranges /
// LiveDramRanges symbols are always linked but never touched. Uses the device's own
// context (matching the Tracy lookups below) so it is correct under multiple contexts.
//
// extract_context_id() calls MeshDevice::get_mesh_device() -> shared_from_this(), which
// throws std::bad_weak_ptr when the MeshDevice is mid-destruction (e.g. buffers freed from
// ~ProgramImpl during device teardown). This runs inside ~Buffer (noexcept), so an escaping
// throw would std::terminate. Treat that case as non-emule: the range registry is being torn
// down anyway, so skipping the removal is harmless (and hardware already returns false here).
// Latched true the first time an emule device is seen (always via a valid device). A process is
// emule xor hardware, so deallocate() can read this instead of dereferencing a device_ that may
// already be dangling at teardown. See Buffer::deallocate().
std::atomic<bool> emule_device_seen{false};

inline bool is_emule_device(const IDevice* device) {
    try {
        bool emule = MetalContext::instance(extract_context_id(device)).get_cluster().get_target_device_type() ==
                     tt::TargetDevice::Emule;
        if (emule) {
            emule_device_seen.store(true, std::memory_order_relaxed);
        }
        return emule;
    } catch (const std::bad_weak_ptr&) {
        return false;
    }
}

// Cores claimed through ServiceCoreManager, or an empty set when no service is running.
// A claimed core is a free FD dispatch-column core: it has real L1, but the allocator gives it no
// bank because it sits outside the compute grid, so the bank lookup below cannot speak for it.
// MeshSocket puts its config buffer on such cores and then reserves that span in the core's own
// allocator (ServiceCoreManager::reserve_l1_to_top), which is what keeps the two allocators from
// handing out the same address -- so a shard there is deliberate, not a bad grid.
//
// ServiceCoreManager is keyed by ChipId, so a MeshDevice -- the usual caller -- has to be flattened
// to its local physical devices, the same way validate_circular_buffer_core_ranges() does it. The
// union produces an answer for the mesh as a whole rather than for one chip, which is as precise
// as a mesh-wide shard grid can be asked to be; MeshBuffer then re-creates a Buffer per coordinate
// against that coordinate's own device, and those get an exact per-chip answer.
std::unordered_set<CoreCoord> claimed_service_cores(const IDevice* device) {
    const auto& service_cores = MetalContext::instance(extract_context_id(device)).get_service_core_manager().impl();
    std::unordered_set<CoreCoord> claimed;
    if (!service_cores.has_any_claims()) {
        return claimed;
    }
    if (const auto* mesh = dynamic_cast<const distributed::MeshDevice*>(device)) {
        for (auto chip_id : mesh->get_device_ids()) {
            const auto chip_claimed = service_cores.claimed_cores(chip_id);
            claimed.insert(chip_claimed.begin(), chip_claimed.end());
        }
    } else {
        claimed = service_cores.claimed_cores(device->id());
    }
    return claimed;
}

void validate_buffer_parameters(
    DeviceAddr size,
    DeviceAddr page_size,
    const BufferType& buffer_type,
    const TensorMemoryLayout& buffer_layout,
    const std::optional<ShardSpecBuffer>& shard_spec,
    const std::optional<BufferDistributionSpec>& buffer_distribution_spec,
    const AllocatorImpl& allocator,
    const IDevice* device) {
    if (is_sharded(buffer_layout)) {
        TT_FATAL(
            shard_spec.has_value() || buffer_distribution_spec.has_value(),
            "Buffer was specified as sharded but does not have shard_spec or buffer_distribution_spec specified");

        // Kernels compute a CONTIGUOUS_1D shard's bank as shard_id / (num_shards / num_cores), which is only valid for
        // a whole number of shards per node. The spec itself may describe an uneven count, as ops compare candidates.
        if (buffer_distribution_spec.has_value() &&
            buffer_distribution_spec->shard_distribution_strategy() == ShardDistributionStrategy::CONTIGUOUS_1D &&
            buffer_distribution_spec->num_shards() != 0) {
            TT_FATAL(
                buffer_distribution_spec->num_shards() % buffer_distribution_spec->num_cores() == 0,
                "CONTIGUOUS_1D distribution requires the number of shards ({}) to be a multiple of the number of "
                "nodes ({})",
                buffer_distribution_spec->num_shards(),
                buffer_distribution_spec->num_cores());
        }

        // Every shard core must own a bank of this buffer type. Nothing else on the allocation path
        // checks this: the allocator is handed a shard *count*, not the coordinates, so an invalid
        // core survives construction and is only caught later by whichever op happens to resolve a
        // bank id for it -- or not caught at all, in which case the shard lands on a bank that does
        // not exist. Applies to both the ND (BufferDistributionSpec) and legacy (ShardSpecBuffer)
        // paths. The one exception is a core claimed via ServiceCoreManager -- see
        // claimed_service_cores() above.
        //
        // L1_SMALL is checked against the L1 bank map. The two are filled by the same loop over the
        // same logical cores, so they agree on which coordinates are legal, but the L1_SMALL map is
        // left empty entirely when the device is opened without a small region -- the default -- so
        // asking it directly would reject every core on such a device. Whether a small region
        // exists is the allocator's business and it reports that itself; it is not a bad shard grid,
        // and buffers that are never allocated (graph capture hooks the allocation out) legitimately
        // never ask.
        const BufferType bank_type = buffer_type == BufferType::L1_SMALL ? BufferType::L1 : buffer_type;
        const bool bank_backed = bank_type == BufferType::DRAM || bank_type == BufferType::L1;
        if (bank_backed) {
            std::vector<CoreCoord> shard_cores;
            if (buffer_distribution_spec.has_value()) {
                shard_cores = buffer_distribution_spec->cores();
            } else if (shard_spec.has_value()) {
                shard_cores = corerange_to_cores(shard_spec->grid());
            }

            // Reached only for a core the allocator has no bank for, so the ServiceCoreManager
            // lookup stays off the buffer-construction path every valid shard grid takes.
            std::optional<std::unordered_set<CoreCoord>> service_cores;
            auto is_claimed_service_core = [&](const CoreCoord& core) {
                // Service cores are Tensix, so only L1 can have one. A DRAM coordinate that happens
                // to match a claimed core is still a DRAM core with no bank behind it.
                if (bank_type != BufferType::L1) {
                    return false;
                }
                if (!service_cores.has_value()) {
                    service_cores = claimed_service_cores(device);
                }
                return service_cores->contains(core);
            };
            for (const auto& core : shard_cores) {
                // Checked separately from the bank lookup below because a DRAM core off row 0 is a
                // real coordinate -- logical y indexes a DRAM view's subchannels -- it is just not a
                // bank. The allocator keys DRAM banks as {bank_id, 0}, so such a core aliases onto
                // bank x and corrupts it, which a bare "no bank here" message would not explain.
                if (buffer_type == BufferType::DRAM) {
                    TT_FATAL(
                        core.y == 0,
                        "Invalid DRAM shard grid: shard core ({}, {}) is not on row 0. DRAM banks are 1D "
                        "(bank_id == logical x-coordinate), so every shard core must have y == 0.",
                        core.x,
                        core.y);
                }
                TT_FATAL(
                    allocator.has_bank(bank_type, core) || is_claimed_service_core(core),
                    "Invalid shard grid: shard core ({}, {}) has no {} bank on this device, which has "
                    "{} of them. Derive the shard grid from the device (dram_grid_size() for DRAM, "
                    "compute_with_storage_grid_size() for L1) rather than assuming a fixed size -- a "
                    "harvested device exposes fewer banks than an unharvested one of the same type. An "
                    "L1 shard core outside the compute grid is legal only while it is claimed via "
                    "ServiceCoreManager.",
                    core.x,
                    core.y,
                    enchantum::to_string(bank_type),
                    allocator.get_num_banks(bank_type));
            }
        }
    } else {
        TT_FATAL(
            shard_spec == std::nullopt && buffer_distribution_spec == std::nullopt,
            "Buffer was specified as not sharded but has shard_spec or buffer_distribution_spec specified");
    }

    if (size == 0) {
        return;
    }

    TT_FATAL(page_size != 0, "Page size must not be 0 for a buffer of size {}", size);
    TT_FATAL(
        size % page_size == 0,
        "For valid non-interleaved buffers page size {} must equal buffer size {}. For interleaved-buffers, "
        "buffer size should be divisible by the page size",
        page_size,
        size);
}

std::tuple<std::vector<std::vector<uint32_t>>, std::vector<std::array<uint32_t, 2>>> core_to_host_pages(
    const uint32_t /*total_pages*/,
    const uint32_t pages_per_shard,
    const uint32_t num_shards,
    const TensorMemoryLayout layout,
    const std::array<uint32_t, 2>& page_shape,
    const std::array<uint32_t, 2>& shard_shape,
    const std::array<uint32_t, 2>& tensor2d_size) {
    // A partial page takes a whole page, as in BufferDistributionSpec.
    std::array<uint32_t, 2> shard_in_pages = {
        page_shape[0] == 0 ? 0 : div_up(shard_shape[0], page_shape[0]),
        page_shape[1] == 0 ? 0 : div_up(shard_shape[1], page_shape[1])};
    std::vector<std::vector<uint32_t>> ret_vec(num_shards);
    std::vector<std::array<uint32_t, 2>> ret_shard_shape(num_shards, shard_in_pages);

    if (layout == TensorMemoryLayout::HEIGHT_SHARDED) {
        uint32_t rem_pages = tensor2d_size[0] * tensor2d_size[1];
        uint32_t page_id = 0;
        for (uint32_t i = 0; i < num_shards; i++) {
            if (rem_pages == 0) {
                ret_shard_shape[i] = {0, 0};
            } else {
                uint32_t num_cols = std::min(pages_per_shard, rem_pages);
                if (pages_per_shard > rem_pages) {
                    ret_shard_shape[i] = {rem_pages / ret_shard_shape[i][1], ret_shard_shape[i][1]};
                }
                ret_vec[i].reserve(num_cols);
                for (uint32_t j = 0; j < num_cols; j++) {
                    ret_vec[i].push_back(page_id++);
                }
                rem_pages -= num_cols;
            }
        }
    } else if (layout == TensorMemoryLayout::WIDTH_SHARDED or layout == TensorMemoryLayout::BLOCK_SHARDED) {
        uint32_t i_offset = 0;
        uint32_t j_offset = 0;
        uint32_t num_shard_columns = shard_in_pages[1] == 0 ? 0 : div_up(tensor2d_size[1], shard_in_pages[1]);
        uint32_t shard_in_row = 0;

        for (uint32_t shard_idx = 0; shard_idx < num_shards; shard_idx++) {
            ret_vec[shard_idx].reserve(pages_per_shard);

            uint32_t i = 0;
            uint32_t j = 0;
            for (i = i_offset; i < (shard_in_pages[0] + i_offset); i++) {
                if (i >= tensor2d_size[0]) {
                    break;
                }
                for (j = j_offset; j < (shard_in_pages[1] + j_offset) and (j < (tensor2d_size[1])); j++) {
                    uint32_t host_page = (i * tensor2d_size[1]) + j;
                    ret_vec[shard_idx].push_back(host_page);
                }
            }
            ret_shard_shape[shard_idx] = {i - i_offset, j - j_offset};
            if (((shard_in_row + 1) == (num_shard_columns))) {
                shard_in_row = 0;
                j_offset = 0;
                i_offset += shard_in_pages[0];
            } else {
                shard_in_row++;
                j_offset += shard_in_pages[1];
            }
        }
    }
    return {ret_vec, ret_shard_shape};
}

void validate_sub_device_id(
    std::optional<SubDeviceId> sub_device_id,
    IDevice* device,
    BufferType buffer_type,
    const std::optional<ShardSpecBuffer>& shard_spec) {
    // No need to validate if we're using the global allocator or not sharding
    if (!sub_device_id.has_value()) {
        return;
    }
    TT_FATAL(shard_spec.has_value(), "Specifying sub-device for buffer requires buffer to be sharded");
    TT_FATAL(is_l1_impl(buffer_type), "Specifying sub-device for buffer requires buffer to be L1");
    const auto& sub_device_cores = device->worker_cores(HalProgrammableCoreType::TENSIX, sub_device_id.value());
    const auto& shard_cores = shard_spec->grid();
    TT_FATAL(
        sub_device_cores.contains(shard_cores),
        "Shard cores specified {} do not match sub-device cores {}",
        shard_cores,
        sub_device_cores);
}

void validate_sub_device_manager_id(std::optional<SubDeviceManagerId> sub_device_manager_id, IDevice* device) {
    if (sub_device_manager_id.has_value()) {
        TT_FATAL(
            sub_device_manager_id.value() == device->get_active_sub_device_manager_id(),
            "Sub-device manager id mismatch. Buffer sub-device manager id: {}, Device active sub-device manager id: {}",
            sub_device_manager_id.value(),
            device->get_active_sub_device_manager_id());
    }
}

}  // namespace

std::atomic<size_t> BufferImpl::next_unique_id = 0;

std::ostream& operator<<(std::ostream& os, const ShardSpec& spec) {
    os << "ShardSpec{";
    os << "grid=[";

    // Format grid as proper JSON array of ranges
    const auto& ranges = spec.grid.ranges();
    for (size_t i = 0; i < ranges.size(); ++i) {
        const auto& range = ranges[i];
        os << "{";
        os << R"("start":{"x":)" << range.start_coord.x << R"(,"y":)" << range.start_coord.y << R"(},)";
        os << R"("end":{"x":)" << range.end_coord.x << R"(,"y":)" << range.end_coord.y << R"()";
        os << "}";
        if (i < ranges.size() - 1) {
            os << ", ";
        }
    }
    os << "], ";

    os << "shape=[" << spec.shape[0] << ", " << spec.shape[1] << "], ";

    // Serialize orientation
    os << "orientation=";
    switch (spec.orientation) {
        case ShardOrientation::ROW_MAJOR: os << "ShardOrientation::ROW_MAJOR"; break;
        case ShardOrientation::COL_MAJOR: os << "ShardOrientation::COL_MAJOR"; break;
    }

    os << "}";
    return os;
}

bool is_sharded(const TensorMemoryLayout& layout) {
    return (
        layout == TensorMemoryLayout::HEIGHT_SHARDED || layout == TensorMemoryLayout::WIDTH_SHARDED ||
        layout == TensorMemoryLayout::BLOCK_SHARDED || layout == TensorMemoryLayout::ND_SHARDED);
}

UncompressedBufferPageMapping generate_buffer_page_mapping(const Buffer& buffer) {
    UncompressedBufferPageMapping buffer_page_mapping;

    if (buffer.size() == 0) {
        return buffer_page_mapping;
    }

    if (buffer.buffer_distribution_spec().has_value()) {
        return buffer.buffer_distribution_spec()->compute_page_mapping();
    }

    uint32_t num_cores = buffer.num_cores().value();

    auto shard_spec = buffer.shard_spec();
    bool row_major = shard_spec.orientation() == ShardOrientation::ROW_MAJOR;
    buffer_page_mapping.all_cores = corerange_to_cores(shard_spec.grid(), num_cores, row_major);
    TT_FATAL(
        num_cores == buffer_page_mapping.all_cores.size(),
        "Buffer has {} cores, but page mapping expects {} cores",
        num_cores,
        buffer_page_mapping.all_cores.size());

    uint32_t num_dev_pages = buffer.num_dev_pages();
    auto [core_host_page_indices, shard_shape] = core_to_host_pages(
        num_dev_pages,
        shard_spec.num_pages(),
        num_cores,
        buffer.buffer_layout(),
        shard_spec.page_shape,
        shard_spec.shape(),
        shard_spec.tensor2d_shape_in_pages);

    buffer_page_mapping.core_host_page_indices = std::vector<std::vector<uint32_t>>(num_cores);

    auto shape_in_pages = shard_spec.shape_in_pages();
    for (uint32_t core_index = 0; core_index < core_host_page_indices.size(); core_index++) {
        uint32_t valid_shard_page = 0;
        buffer_page_mapping.core_host_page_indices[core_index].resize(
            shard_spec.num_pages(), UncompressedBufferPageMapping::PADDING);
        for (uint32_t shard_page_x = 0; shard_page_x < shape_in_pages[0]; shard_page_x++) {
            for (uint32_t shard_page_y = 0; shard_page_y < shape_in_pages[1]; shard_page_y++) {
                if (shard_page_x < shard_shape[core_index][0] && shard_page_y < shard_shape[core_index][1]) {
                    uint32_t host_page = core_host_page_indices[core_index][valid_shard_page];
                    size_t core_page_idx = (shard_page_x * shape_in_pages[1]) + shard_page_y;
                    buffer_page_mapping.core_host_page_indices[core_index][core_page_idx] = host_page;
                    valid_shard_page++;
                }
            }
        }
    }

    return buffer_page_mapping;
}

BufferImpl::BufferImpl(
    IDevice* device,
    DeviceAddr size,
    DeviceAddr page_size,
    const BufferType buffer_type,
    const BufferShardingArgs& sharding_args,
    const std::optional<bool> bottom_up,
    const std::optional<SubDeviceId> sub_device_id,
    const bool owns_data,
    const std::optional<size_t> unique_id) :
    device_(device),
    size_(size),
    buffer_type_(buffer_type),
    buffer_layout_(sharding_args.buffer_layout()),
    bottom_up_(bottom_up.value_or(buffer_type == BufferType::DRAM || buffer_type == BufferType::TRACE)),
    sub_device_id_(sub_device_id),
    owns_data_(owns_data),
    page_size_(page_size),
    shard_spec_(sharding_args.shard_spec()),
    buffer_distribution_spec_(sharding_args.buffer_distribution_spec()),
    per_core_allocation_(experimental::per_core_allocation::is_per_core_allocation(sharding_args)),
    range_lockstep_allocation_(experimental::range_lockstep_allocation::is_range_lockstep_allocation(sharding_args)),
    requested_address_(experimental::addressed_allocation::get_allocation_address(sharding_args)),
    requested_per_core_addresses_(
        experimental::addressed_allocation::get_per_core_allocation_addresses(sharding_args)) {
    TT_FATAL(this->device_ != nullptr, "Device needs to not be null.");
    // BufferShardingArgs does not know the buffer type; this is the first point where both are visible.
    TT_FATAL(
        !this->range_lockstep_allocation_ || buffer_type == BufferType::L1,
        "range_lockstep_allocation is only supported for L1 buffers, but this buffer is {}",
        enchantum::to_string(buffer_type));
    // BufferImpl::create checks a buffer over memory it does not own before it gets here.
    if (owns_data) {
        validate_requested_addresses(buffer_type, sharding_args, size, /*view_address=*/std::nullopt);
    }
    if (this->sub_device_id_.has_value()) {
        validate_sub_device_id(this->sub_device_id_, this->device_, buffer_type, shard_spec_);
        this->sub_device_manager_id_ = this->device_->get_active_sub_device_manager_id();
        this->allocator_ = device->allocator_impl(*this->sub_device_id_).get();
    } else {
        this->allocator_ = device->allocator_impl().get();
    }
    validate_buffer_parameters(
        size,
        page_size,
        buffer_type,
        buffer_layout_,
        shard_spec_,
        buffer_distribution_spec_,
        *this->allocator_,
        this->device_);
    unique_id_ = unique_id.has_value() ? *unique_id : allocate_unique_id();
}

Buffer::Buffer(BufferImpl impl) : impl_(std::make_unique<BufferImpl>(std::move(impl))) {}

const BufferImpl& Buffer::impl() const {
    TT_FATAL(impl_ != nullptr, "Buffer is in a moved-from state.");
    return *impl_;
}

BufferImpl& Buffer::impl() {
    TT_FATAL(impl_ != nullptr, "Buffer is in a moved-from state.");
    return *impl_;
}

std::shared_ptr<Buffer> BufferImpl::create(
    IDevice* device,
    DeviceAddr size,
    DeviceAddr page_size,
    const BufferType buffer_type,
    const BufferShardingArgs& sharding_args,
    const std::optional<bool> bottom_up,
    const std::optional<SubDeviceId> sub_device_id) {
    return create_owning(
        device,
        size,
        page_size,
        buffer_type,
        sharding_args,
        bottom_up,
        sub_device_id,
        /*unique_id=*/std::nullopt);
}

std::shared_ptr<Buffer> BufferImpl::create_for_mesh_buffer(
    IDevice* device,
    DeviceAddr size,
    DeviceAddr page_size,
    const BufferType buffer_type,
    const BufferShardingArgs& sharding_args,
    const std::optional<bool> bottom_up,
    const std::optional<SubDeviceId> sub_device_id,
    const size_t unique_id) {
    return create_owning(device, size, page_size, buffer_type, sharding_args, bottom_up, sub_device_id, unique_id);
}

void BufferImpl::validate_requested_addresses(
    BufferType buffer_type,
    const BufferShardingArgs& sharding_args,
    DeviceAddr size,
    std::optional<DeviceAddr> view_address) {
    const bool lockstep_request = experimental::addressed_allocation::get_allocation_address(sharding_args).has_value();
    if (!lockstep_request &&
        experimental::addressed_allocation::get_per_core_allocation_addresses(sharding_args).empty()) {
        return;
    }
    TT_FATAL(
        !view_address.has_value(),
        "A buffer at {:#x} over memory it does not own is not allocated, so it cannot be allocated at a given address",
        view_address.value_or(0));
    TT_FATAL(
        buffer_type == BufferType::L1 || buffer_type == BufferType::DRAM,
        "Allocation at a given address is only supported for L1 and DRAM buffers, but this buffer is {}",
        enchantum::to_string(buffer_type));
    TT_FATAL(
        buffer_type == BufferType::L1 || lockstep_request,
        "A DRAM buffer takes one address on every bank (set_allocation_address), not one per core");
    TT_FATAL(
        experimental::per_core_allocation::is_per_core_allocation(sharding_args) != lockstep_request,
        "A per-core buffer takes an address per core (set_per_core_allocation_addresses), and a lockstep buffer one "
        "address (set_allocation_address)");
    TT_FATAL(size != 0, "A buffer of size 0 takes no memory, so it cannot be allocated at a given address");
}

std::shared_ptr<Buffer> BufferImpl::create_owning(
    IDevice* device,
    DeviceAddr size,
    DeviceAddr page_size,
    const BufferType buffer_type,
    const BufferShardingArgs& sharding_args,
    const std::optional<bool> bottom_up,
    const std::optional<SubDeviceId> sub_device_id,
    const std::optional<size_t> unique_id) {
    LIGHT_METAL_TRACE_FUNCTION_ENTRY();

    auto buffer = std::make_shared<Buffer>(BufferImpl(
        device,
        size,
        page_size,
        buffer_type,
        sharding_args,
        bottom_up,
        sub_device_id,
        true /* owns data */,
        unique_id));

    if (buffer->impl().size_ == 0) {
        buffer->impl().allocation_status_ = BufferImpl::AllocationStatus::ALLOCATED;
        return buffer;
    }

    buffer->impl().allocate_impl(*buffer);

    LIGHT_METAL_TRACE_FUNCTION_CALL(
        CaptureBufferCreate,
        buffer,
        device,
        std::nullopt,
        size,
        page_size,
        buffer_type,
        sharding_args,
        bottom_up,
        sub_device_id);

    return buffer;
}

std::shared_ptr<Buffer> BufferImpl::create(
    IDevice* device,
    DeviceAddr address,
    DeviceAddr size,
    DeviceAddr page_size,
    const BufferType buffer_type,
    const BufferShardingArgs& sharding_args,
    const std::optional<bool> bottom_up,
    const std::optional<SubDeviceId> sub_device_id) {
    LIGHT_METAL_TRACE_FUNCTION_ENTRY();
    validate_requested_addresses(buffer_type, sharding_args, size, address);
    auto buffer = std::make_shared<Buffer>(BufferImpl(
        device, size, page_size, buffer_type, sharding_args, bottom_up, sub_device_id, false /* owns data */));

    buffer->impl().address_ = address;
    buffer->impl().allocation_status_ = BufferImpl::AllocationStatus::ALLOCATED;

    // Explicit-address (non-owning) buffers skip allocate_impl(), so register their
    // extent here (removed in deallocate()): per-core for L1,
    // full size for DRAM — mirroring the allocate_impl() registration.
    if (is_emule_device(device) && buffer->impl().size_ != 0) {
        if (buffer_type == BufferType::L1 || buffer_type == BufferType::L1_SMALL) {
            tt::tt_metal::emule::LiveL1Ranges::add(
                device->id(),
                static_cast<uint32_t>(address),
                static_cast<uint32_t>(address + buffer->aligned_size_per_bank()),
                buffer->impl().unique_id_);
        } else if (buffer_type == BufferType::DRAM) {
            tt::tt_metal::emule::LiveDramRanges::add(
                device->id(),
                static_cast<uint32_t>(address),
                static_cast<uint32_t>(address + size),
                buffer->impl().unique_id_);
        }
    }

    LIGHT_METAL_TRACE_FUNCTION_CALL(
        CaptureBufferCreate,
        buffer,
        device,
        address,
        size,
        page_size,
        buffer_type,
        sharding_args,
        bottom_up,
        sub_device_id);

    return buffer;
}

std::shared_ptr<Buffer> BufferImpl::view(Buffer& self, const BufferRegion& region) {
    TT_FATAL(region.offset % self.page_size() == 0, "Region offset must be a multiple of page size");
    TT_FATAL(region.size % self.page_size() == 0, "Region size must be a multiple of page size");
    TT_FATAL(region.offset + region.size <= self.size(), "Region must be within buffer");

    if (region.offset == 0 && region.size == self.size()) {
        return self.shared_from_this();
    }

    TT_FATAL(!per_core_allocation_, "Buffer::view() with sub-regions is not supported for per-core allocated buffers");

    // A view takes the parent's address rather than allocating, so the flag changes nothing about
    // placement here. It is carried anyway so is_range_lockstep_allocation() agrees on a buffer and
    // its views; the parent's specs come along unchanged, so the setter's guards still hold.
    auto sharding_args = BufferShardingArgs(buffer_distribution_spec_, shard_spec_, buffer_layout_);
    if (range_lockstep_allocation_) {
        experimental::range_lockstep_allocation::set_range_lockstep_allocation(sharding_args, true);
    }

    auto buffer = BufferImpl::create(
        device_, address_, region.size, page_size_, buffer_type_, sharding_args, bottom_up_, sub_device_id_);

    std::shared_ptr<const BufferPageMapping> new_page_mapping;
    if (is_sharded(buffer_layout_)) {
        new_page_mapping =
            std::make_shared<const BufferPageMapping>(self.get_buffer_page_mapping()->filter_by_host_range(
                region.offset / self.page_size(), (region.offset + region.size) / self.page_size()));
    }

    buffer->impl().root_buffer_ = root_buffer(self);
    buffer->impl().root_buffer_offset_ = root_buffer_offset_ + region.offset;
    buffer->impl().buffer_page_mapping_ = new_page_mapping;

    return buffer;
}

Allocator* Buffer::allocator() const { return impl_->allocator_->view().get(); }

void BufferImpl::allocate_impl(Buffer& self) {
    if (GraphTracker::instance().hook_allocate(&self)) {
        if (requested_address_.has_value() || !requested_per_core_addresses_.empty()) {
            GraphTracker::instance().hook_deallocate(&self);
            TT_THROW(
                "A graph capture hook skips allocation, so buffer {} cannot be allocated at a given address",
                unique_id_);
        }
        address_ = 0;
        hooked_allocation_ = true;
    } else {
        validate_sub_device_manager_id(sub_device_manager_id_, device_);

        if (requested_address_.has_value() || !requested_per_core_addresses_.empty()) {
            // The chips' memory is also tracked by the other allocators over it (the chips' own, every MeshDevice
            // spanning them), whose L1 and DRAM this allocator does not hold, so pass them in. Sub-device allocators
            // own L1 none of them reports, so a placement cannot be checked while a sub-device manager is loaded.
            TT_FATAL(
                device_->get_active_sub_device_manager_id() == device_->get_default_sub_device_manager_id(),
                "Allocation at a given address does not support a loaded sub-device manager");
            const CrossAllocatorPlacement placement(*device_, allocator_, "Allocation at a given address");
            address_ = allocator_->allocate_buffer(&self, placement.others());
            requested_address_.reset();
        } else {
            address_ = allocator_->allocate_buffer(&self);
        }

        // Assertion here because buffer class returns a u32 when address is queried
        // Requires updating all use cases of buffer address to accept a u64 to remove
        TT_ASSERT(address_ <= std::numeric_limits<uint32_t>::max());

        if (is_emule_device(device_)) {
            if (buffer_type_ == BufferType::L1 || buffer_type_ == BufferType::L1_SMALL) {
                // Per-core footprint, not the aggregate size_ (spans all banks).
                tt::tt_metal::emule::LiveL1Ranges::add(
                    device_->id(),
                    static_cast<uint32_t>(address_),
                    static_cast<uint32_t>(address_ + self.aligned_size_per_bank()),
                    unique_id_);
            } else if (buffer_type_ == BufferType::DRAM) {
                tt::tt_metal::emule::LiveDramRanges::add(
                    device_->id(),
                    static_cast<uint32_t>(address_),
                    static_cast<uint32_t>(address_ + size_),
                    unique_id_);
            }
        }

#if defined(TRACY_ENABLE)
        if (tt::tt_metal::MetalContext::instance(extract_context_id(device_))
                .rtoptions()
                .get_profiler_buffer_usage_enabled()) {
            TracyAllocN(
                reinterpret_cast<const void*>(address_), size_, get_buffer_location_name(buffer_type_, device_->id()));
        }
#endif
    }

    // Important! Graph tracker must called after the allocation status is updated.
    allocation_status_ = AllocationStatus::ALLOCATED;

    GraphTracker::instance().track_allocate(&self);
}

void BufferImpl::deallocate(Buffer& self) {
    if (!owns_data_) {
        // device_ may be dangling here during teardown, so read the latch instead of touching it.
        if (emule_device_seen.load(std::memory_order_relaxed)) {
            // Mirror the Buffer::create registration; non-owning buffers skip deallocate_impl().
            // Guard on status: the explicit-call + destructor double-deallocate must remove once.
            if (allocation_status_ == AllocationStatus::ALLOCATED && size_ != 0) {
                if (buffer_type_ == BufferType::L1 || buffer_type_ == BufferType::L1_SMALL) {
                    tt::tt_metal::emule::LiveL1Ranges::remove(device_->id(), unique_id_);
                } else if (buffer_type_ == BufferType::DRAM) {
                    tt::tt_metal::emule::LiveDramRanges::remove(device_->id(), unique_id_);
                }
            }
            allocation_status_ = AllocationStatus::DEALLOCATED;
        }
        return;
    }
    this->deallocate_impl(self);
}

void BufferImpl::deallocate_impl(Buffer& self) {
    if (allocation_status_ != AllocationStatus::ALLOCATED) {
        return;
    }

    if (device_->is_initialized() && size_ != 0) {
        // address_ is only modified from this thread, no sync required
        GraphTracker::instance().track_deallocate(&self);
        if (!GraphTracker::instance().hook_deallocate(&self) && !hooked_allocation_) {
#if defined(TRACY_ENABLE)
            if (tt::tt_metal::MetalContext::instance(extract_context_id(device_))
                    .rtoptions()
                    .get_profiler_buffer_usage_enabled()) {
                TracyFreeN(
                    reinterpret_cast<const void*>(self.address()),
                    get_buffer_location_name(buffer_type_, device_->id()));
            }
#endif
            validate_sub_device_manager_id(sub_device_manager_id_, device_);
            if (is_emule_device(device_)) {
                if (buffer_type_ == BufferType::L1 || buffer_type_ == BufferType::L1_SMALL) {
                    tt::tt_metal::emule::LiveL1Ranges::remove(device_->id(), unique_id_);
                    tt::tt_metal::emule::LiveL1PaddingRanges::clear(device_->id(), static_cast<uint32_t>(address_));
                } else if (buffer_type_ == BufferType::DRAM) {
                    tt::tt_metal::emule::LiveDramRanges::remove(device_->id(), unique_id_);
                }
            }
            allocator_->deallocate_buffer(&self);
        }

        // Capture deallocates here instead of higher levels.
        LIGHT_METAL_TRACE_FUNCTION_ENTRY();
        LIGHT_METAL_TRACE_FUNCTION_CALL(CaptureBufferDeallocate, self);
    }

    allocation_status_ = AllocationStatus::DEALLOCATED;
}

Buffer::~Buffer() {
    LIGHT_METAL_TRACE_FUNCTION_ENTRY();
    LIGHT_METAL_TRACE_FUNCTION_CALL(CaptureBufferDelete, *this);
    if (impl_ && impl_->allocation_status_ != BufferImpl::AllocationStatus::DEALLOCATED) {
        impl_->deallocate(*this);
    }
}

IDevice* Buffer::device() const { return impl_->device_; }
DeviceAddr Buffer::size() const { return impl_->size_; }
bool Buffer::is_allocated() const { return impl_->is_allocated(); }
BufferType Buffer::buffer_type() const { return impl_->buffer_type_; }
TensorMemoryLayout Buffer::buffer_layout() const { return impl_->buffer_layout_; }
bool Buffer::has_shard_spec() const { return impl_->shard_spec_.has_value(); }
size_t Buffer::unique_id() const { return impl_->unique_id_; }

uint32_t Buffer::address() const {
    TT_FATAL(
        impl_->allocation_status_ != BufferImpl::AllocationStatus::ALLOCATION_REQUESTED,
        "Can only query the address of a buffer that has been allocated");
    return impl_->address_;
}

DeviceAddr Buffer::page_size() const { return impl_->page_size_; }

uint32_t Buffer::num_pages() const { return page_size() == 0 ? 0 : size() / page_size(); }

std::optional<uint32_t> num_nodes_with_data(
    TensorMemoryLayout buffer_layout,
    const std::optional<ShardSpecBuffer>& shard_spec,
    const std::optional<BufferDistributionSpec>& buffer_distribution_spec) {
    if (!is_sharded(buffer_layout)) {
        return std::nullopt;
    }
    if (buffer_distribution_spec.has_value()) {
        return buffer_distribution_spec->num_cores_with_data();
    }
    TT_FATAL(shard_spec.has_value(), "A sharded buffer needs a shard spec or a buffer distribution spec");
    return shard_spec->tensor_shard_spec.grid.num_cores();
}

uint32_t num_dev_pages(
    uint32_t num_pages,
    TensorMemoryLayout buffer_layout,
    const std::optional<ShardSpecBuffer>& shard_spec,
    const std::optional<BufferDistributionSpec>& buffer_distribution_spec) {
    if (!is_sharded(buffer_layout)) {
        return num_pages;
    }
    const uint32_t num_nodes = num_nodes_with_data(buffer_layout, shard_spec, buffer_distribution_spec).value();
    // Prefer the distribution spec: ShardSpecBuffer assumes one shard per node, which undercounts a node holding
    // several.
    if (buffer_distribution_spec.has_value()) {
        return buffer_distribution_spec->max_num_dev_pages_per_core() * num_nodes;
    }
    return shard_spec->num_pages() * num_nodes;
}

uint32_t Buffer::num_dev_pages() const {
    return tt::tt_metal::num_dev_pages(
        this->num_pages(), impl_->buffer_layout_, impl_->shard_spec_, impl_->buffer_distribution_spec_);
}

HalMemType BufferImpl::memory_type() const {
    if (buffer_type_ == BufferType::DRAM || buffer_type_ == BufferType::TRACE) {
        return HalMemType::DRAM;
    }
    if (is_l1_impl(buffer_type_)) {
        return HalMemType::L1;
    }
    TT_THROW("Unknown HAL memory type for {} buffer type", buffer_type_);
}

CoreType Buffer::core_type() const {
    switch (impl_->buffer_type_) {
        case BufferType::DRAM: return CoreType::DRAM;
        case BufferType::L1:
        case BufferType::L1_SMALL: return CoreType::WORKER;
        default: TT_THROW("Unknown CoreType {} for buffer", impl_->buffer_type_);
    }
}

bool Buffer::is_l1() const { return is_l1_impl(buffer_type()); }
bool Buffer::is_dram() const { return buffer_type() == BufferType::DRAM || buffer_type() == BufferType::TRACE; }

bool BufferImpl::is_valid_region(const BufferRegion& region) const { return region.offset + region.size <= size_; }

bool BufferImpl::is_valid_partial_region(const BufferRegion& region) const {
    return is_valid_region(region) && (region.offset > 0 || region.size != size_);
}

DeviceAddr Buffer::page_address(DeviceAddr bank_id, DeviceAddr page_index) const {
    DeviceAddr num_banks = static_cast<DeviceAddr>(impl_->allocator_->get_num_banks(impl_->buffer_type_));
    TT_FATAL(bank_id < num_banks, "Invalid Bank ID: {} exceeds total numbers of banks ({})!", bank_id, num_banks);
    DeviceAddr pages_offset_within_bank = page_index / num_banks;
    auto offset = (round_up(this->page_size(), static_cast<DeviceAddr>(this->alignment())) * pages_offset_within_bank);
    return impl_->translate_page_address(*this, offset, bank_id);
}

uint32_t Buffer::alignment() const { return impl_->allocator_->get_alignment(this->buffer_type()); }

DeviceAddr Buffer::aligned_page_size() const { return align(page_size(), this->alignment()); }
DeviceAddr Buffer::aligned_size() const { return this->num_dev_pages() * this->aligned_page_size(); }

DeviceAddr Buffer::aligned_size_per_bank() const {
    uint32_t num_banks = is_sharded(impl_->buffer_layout_) ? this->num_cores().value()
                                                           : impl_->allocator_->get_num_banks(this->buffer_type());
    return tt::tt_metal::detail::calculate_bank_size_spread(
        this->aligned_size(), this->aligned_page_size(), num_banks, this->alignment());
}

ShardSpecBuffer Buffer::shard_spec() const {
    TT_FATAL(is_sharded(impl_->buffer_layout_), "Buffer not sharded");
    TT_FATAL(impl_->shard_spec_.has_value(), "Buffer is sharded, but no shard parameters specified");
    return impl_->shard_spec_.value();
}

std::optional<uint32_t> Buffer::num_cores() const {
    return num_nodes_with_data(impl_->buffer_layout_, impl_->shard_spec_, impl_->buffer_distribution_spec_);
}

DeviceAddr BufferImpl::translate_page_address(const Buffer& self, DeviceAddr offset, uint32_t bank_id) const {
    DeviceAddr base_page_address = self.address() + allocator_->get_bank_offset(buffer_type_, bank_id);
    return base_page_address + offset;
}

const std::shared_ptr<const BufferPageMapping>& Buffer::get_buffer_page_mapping() {
    TT_FATAL(is_sharded(impl_->buffer_layout_), "Buffer not sharded");
    if (!impl_->buffer_page_mapping_) {
        impl_->buffer_page_mapping_ = std::make_shared<const BufferPageMapping>(generate_buffer_page_mapping(*this));
    }
    return impl_->buffer_page_mapping_;
}

std::shared_ptr<Buffer> BufferImpl::root_buffer(Buffer& self) {
    if (root_buffer_) {
        return root_buffer_;
    }
    return self.shared_from_this();
}

const std::optional<BufferDistributionSpec>& Buffer::buffer_distribution_spec() const {
    return impl_->buffer_distribution_spec_;
}

bool ShardSpec::operator==(const ShardSpec&) const = default;
bool ShardSpec::operator!=(const ShardSpec&) const = default;

std::array<uint32_t, 2> ShardSpecBuffer::shape_in_pages() const {
    // A partial page takes a whole page, as in BufferDistributionSpec.
    auto height_in_pages = page_shape[0] == 0 ? 0 : div_up(tensor_shard_spec.shape[0], page_shape[0]);
    auto width_in_pages = page_shape[1] == 0 ? 0 : div_up(tensor_shard_spec.shape[1], page_shape[1]);
    return {height_in_pages, width_in_pages};
}

DeviceAddr ShardSpecBuffer::num_pages() const {
    auto shape_in_pages_ = this->shape_in_pages();
    return static_cast<DeviceAddr>(shape_in_pages_[0]) * static_cast<DeviceAddr>(shape_in_pages_[1]);
}

}  // namespace tt::tt_metal

namespace ttsl::json {
tt::tt_metal::ShardSpec from_json_t<tt::tt_metal::ShardSpec>::operator()(const nlohmann::json& json_object) const {
    return tt::tt_metal::ShardSpec{
        from_json<tt::tt_metal::CoreRangeSet>(json_object.at("grid")),
        from_json<std::array<uint32_t, 2>>(json_object.at("shape")),
        from_json<tt::tt_metal::ShardOrientation>(json_object.at("orientation")),
    };
}
}  // namespace ttsl::json
