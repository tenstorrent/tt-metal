
// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/workload/legacy/host_api.hpp>
#include "impl/buffers/buffer_impl.hpp"
#include "impl/buffers/buffer_sharding_args_impl.hpp"
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt_stl/overloaded.hpp>
#include <vector>

#include <tt_stl/assert.hpp>
#include <enchantum/enchantum.hpp>
#include <fmt/format.h>
#include <tt-metalium/experimental/addressed_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/allocator_mode.hpp>
#include <tt-metalium/discovery/metal_env.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/utils/math.hpp>
#include "tt-metalium/mesh/legacy/device.hpp"
#include "impl/allocator/allocator.hpp"
#include "mesh_buffer_placement.hpp"
#include "mesh_device_impl.hpp"
#include "mesh_device_view_impl.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/debug/inspector/inspector.hpp"
#include "impl/lightmetal/host_api_capture_helpers.hpp"
#include <tt-metalium/mesh/multihost/distributed_context.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

namespace per_core_allocation = tt::tt_metal::experimental::per_core_allocation;

namespace tt::tt_metal::distributed {
namespace {

// HYBRID lockstep placement on a submesh co-owned by several ranks.
//
// A lockstep address is chosen by subtracting the per-bank (per-core) reservations from the free
// list, but MeshDeviceView::get_devices() returns only local devices. On a co-owned submesh each
// co-owner therefore subtracts a different set and places one replicated buffer at a different
// address over the same physical L1, silently.
//
// The reservations are all-gathered over the co-owning ranks so every rank subtracts the same set
// and picks the same address. Co-owners also then fail together rather than one OOMing alone.

// Holds the mesh allocator's HYBRID allocation span open for one MeshBuffer, and fails loudly if
// another is already open (see AllocatorImpl::try_begin_hybrid_allocation).
class HybridAllocationScope {
public:
    HybridAllocationScope(AllocatorImpl* allocator, const std::vector<AllocatorImpl*>& device_allocators) :
        allocator_(allocator) {
        TT_FATAL(
            allocator_->try_begin_hybrid_allocation(device_allocators),
            "A per-core (HYBRID) allocation is already in progress on this mesh. Per-core allocation passes "
            "state into the allocator around each allocation, so allocations on one mesh must be serialized -- "
            "issue them from a single thread.");
    }
    ~HybridAllocationScope() { allocator_->end_hybrid_allocation(); }

    HybridAllocationScope(const HybridAllocationScope&) = delete;
    HybridAllocationScope& operator=(const HybridAllocationScope&) = delete;
    HybridAllocationScope(HybridAllocationScope&&) = delete;
    HybridAllocationScope& operator=(HybridAllocationScope&&) = delete;

private:
    AllocatorImpl* allocator_;
};

// This rank's per-bank (per-core) reservations across the devices it drives, flattened to
// [start, end, start, end, ...].
std::vector<DeviceAddr> local_per_core_ranges(
    const std::vector<AllocatorImpl*>& device_allocators, uint32_t num_banks) {
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    std::vector<DeviceAddr> flat;
    for (auto* dev_alloc : device_allocators) {
        for (uint32_t bank_id = 0; bank_id < num_banks; bank_id++) {
            for (const auto& [start, end] : dev_alloc->get_l1_allocated_ranges(AllocatorID{bank_id + 1})) {
                flat.push_back(start);
                flat.push_back(end);
            }
        }
    }
    return flat;
}

// All-gather `local` over `ctx` and return every OTHER rank's entries as ranges.
//
// all_gather requires equal-sized contributions but rank counts differ, so gather the counts and
// pad to the maximum. Every member issues the same two collectives regardless of its own count.
std::vector<std::pair<DeviceAddr, DeviceAddr>> allgather_remote_ranges(
    const std::vector<DeviceAddr>& local, const std::vector<int>& ranks, const multihost::DistributedContext& ctx) {
    const auto world = static_cast<size_t>(*ctx.size());
    const auto my_index = static_cast<size_t>(*ctx.rank());

    uint64_t my_count = local.size();
    std::vector<uint64_t> counts(world, 0);
    ctx.all_gather(
        ttsl::Span<std::byte>(reinterpret_cast<std::byte*>(&my_count), sizeof(my_count)),
        ttsl::Span<std::byte>(reinterpret_cast<std::byte*>(counts.data()), counts.size() * sizeof(uint64_t)));

    const uint64_t max_count = *std::max_element(counts.begin(), counts.end());
    if (max_count == 0) {
        return {};
    }

    std::vector<DeviceAddr> padded(max_count, 0);
    std::copy(local.begin(), local.end(), padded.begin());
    std::vector<DeviceAddr> gathered(world * max_count, 0);
    ctx.all_gather(
        ttsl::Span<std::byte>(reinterpret_cast<std::byte*>(padded.data()), padded.size() * sizeof(DeviceAddr)),
        ttsl::Span<std::byte>(reinterpret_cast<std::byte*>(gathered.data()), gathered.size() * sizeof(DeviceAddr)));

    std::vector<std::pair<DeviceAddr, DeviceAddr>> remote;
    for (size_t r = 0; r < world; r++) {
        if (r == my_index) {
            continue;  // the caller already has its own, gathered from live allocators
        }
        for (uint64_t i = 0; i + 1 < counts[r]; i += 2) {
            const DeviceAddr start = gathered[r * max_count + i];
            const DeviceAddr end = gathered[r * max_count + i + 1];
            if (end > start) {
                remote.emplace_back(start, end);
            }
        }
    }
    log_debug(
        tt::LogMetal,
        "[hybrid-coowner] rank {} contributed {} range(s), received {} from the other {} co-owner(s) of this mesh",
        *multihost::DistributedContext::get_current_world()->rank(),
        local.size() / 2,
        remote.size(),
        ranks.size() - 1);
    return remote;
}

void validate_mesh_buffer_config(const MeshBufferConfig& config, const MeshDevice& mesh_device) {
    if (std::holds_alternative<ReplicatedBufferConfig>(config)) {
        // Nothing to validate.
        return;
    }

    const auto& sharded_config = std::get<ShardedBufferConfig>(config);
    const auto [global_buffer_height, global_buffer_width] = sharded_config.global_buffer_shape;
    const auto [shard_height, shard_width] = sharded_config.physical_shard_shape();

    TT_FATAL(
        (global_buffer_height % shard_height == 0) and (global_buffer_width % shard_width == 0),
        "Global buffer shape must be aligned with the shard shape: requested buffer shape: ({}, {}), shard "
        "shape: ({}, {})",
        global_buffer_height,
        global_buffer_width,
        shard_height,
        shard_width);

    const auto num_shard_rows = global_buffer_height / shard_height;
    const auto num_shard_cols = global_buffer_width / shard_width;
    auto num_shards = num_shard_rows * num_shard_cols;

    // The following check needs to account for shard orientation. The scaling factor for
    // replication depends on which orientation we shard/replicate to when writing to device.
    const auto& [height_replicated, width_replicated] = sharded_config.replicated_dims();
    if (height_replicated and width_replicated) {
        // Pure replication
        num_shards *= mesh_device.num_cols() * mesh_device.num_rows();
    } else if (height_replicated or width_replicated) {
        // Replication along row or column dim.
        num_shards *=
            ((sharded_config.shard_orientation == ShardOrientation::ROW_MAJOR) * (mesh_device.num_rows()) +
             (sharded_config.shard_orientation == ShardOrientation::COL_MAJOR) * (mesh_device.num_cols()));
    }
    TT_FATAL(
        num_shards <= mesh_device.num_devices(),
        "The sharded tensor does not fit on the Mesh. Num shards in buffer {}, Num Devices {}",
        num_shards,
        mesh_device.num_devices());
}

// Device buffers are built lazily, except where creating one does more than wrap the address: Emule registers each
// device's live ranges, and light-metal capture records buffers in allocation order. Per-core allocations never get
// here: create() builds all their device buffers, each at its own addresses.
bool build_all_device_buffers_at_allocation(MeshDevice& mesh_device) {
    return mesh_device.impl().metal_env().get_cluster().get_target_device_type() == tt::TargetDevice::Emule ||
           LightMetalCaptureContext::get().is_tracing();
}

// Builds the non-owning Buffer for one device of `mesh_buffer`, at the mesh buffer's lockstep address.
std::shared_ptr<Buffer> create_device_buffer_at_lockstep_address(const MeshBuffer& mesh_buffer, IDevice* device) {
    const auto& config = mesh_buffer.device_local_config();
    return BufferImpl::create(
        device,
        mesh_buffer.address(),
        mesh_buffer.device_local_size(),
        config.page_size,
        config.buffer_type,
        config.sharding_args,
        config.bottom_up,
        /*sub_device_id=*/std::nullopt);  // TODO: sub_device_id is unsupported
}

// Guards the lazily built entries of MeshBuffer::buffers_ and the change of MeshBuffer::state_ in deallocate(). A pool
// keyed by address keeps the lock out of the class. Nothing done under it takes another of these locks, so MeshBuffers
// that share a mutex cannot deadlock.
std::mutex& lazy_device_buffer_mutex(const MeshBuffer* mesh_buffer) {
    constexpr int kNumMutexBits = 6;
    static std::array<std::mutex, 1 << kNumMutexBits> mutexes;
    // Heap addresses are aligned, so take the high bits of a multiplicative hash.
    const auto key = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(mesh_buffer));
    return mutexes[(key * 0x9E3779B97F4A7C15ULL) >> (64 - kNumMutexBits)];
}

// The ranks that share `mesh_device`'s devices, or nullopt when this rank drives all of them.
std::optional<MeshCoOwners> coowners_of(const MeshDevice& mesh_device) {
    const auto& ranks = mesh_device.impl().coowner_ranks();
    if (ranks.empty()) {
        return std::nullopt;
    }
    return MeshCoOwners{ranks, *mesh_device.impl().coowner_context()};
}

// Ends a placement at caller-given addresses on a co-owned mesh. Each co-owner sees only the devices it drives, so each
// places its part against what they hold, and the co-owners keep it only if every one of them placed the same request:
// the same answer on every rank, for the union of their devices. Called with this rank's part placed, or with the
// `error` that refused it. Throws on every co-owner unless all keep it, and the caller then frees its part before any
// later collective. `requested` is equal on two ranks when they ask for the same addresses; with
// `requested_is_address` it is the one address each asks for. No CrossAllocatorPlacement may be held here: a rank that
// waits for another must not hold up this process's other placements.
void require_every_coowner_placed(
    const MeshCoOwners& coowners,
    const std::string& what,
    uint64_t requested,
    bool requested_is_address,
    const std::exception_ptr& error) {
    const auto num_ranks = static_cast<size_t>(*coowners.context.size());
    // Each rank's {placed, requested}.
    std::array<uint64_t, 2> vote{error == nullptr, requested};
    std::vector<uint64_t> votes(vote.size() * num_ranks, 0);
    coowners.context.all_gather(ttsl::Span<uint64_t>(vote), ttsl::Span<uint64_t>(votes));
    std::string refused;
    std::string elsewhere;
    for (size_t index = 0; index < num_ranks; index++) {
        const int rank = index < coowners.ranks.size() ? coowners.ranks[index] : static_cast<int>(index);
        if (votes[2 * index] == 0) {
            refused += fmt::format("{}{}", refused.empty() ? "" : ", ", rank);
        }
        if (votes[2 * index + 1] != requested) {
            elsewhere += fmt::format("{}{}", elsewhere.empty() ? "" : ", ", rank);
            if (requested_is_address) {
                elsewhere += fmt::format(" (at {:#x})", votes[2 * index + 1]);
            }
        }
    }
    TT_FATAL(
        elsewhere.empty(),
        "Cannot allocate {} on a mesh its ranks co-own: rank(s) {} ask for other addresses",
        what,
        elsewhere);
    if (error) {
        std::rethrow_exception(error);
    }
    TT_FATAL(
        refused.empty(),
        "Cannot allocate {} on a mesh its ranks co-own: rank(s) {} cannot place it there, so none does",
        what,
        refused);
}

// A value equal on two ranks when `addresses` are: FNV-1a over them in core order, since the map's own order and
// std::hash may differ between processes.
uint64_t digest_of(const std::unordered_map<CoreCoord, DeviceAddr>& addresses) {
    const std::map<CoreCoord, DeviceAddr> in_core_order(addresses.begin(), addresses.end());
    uint64_t digest = 14695981039346656037ULL;
    for (const auto& [core, address] : in_core_order) {
        for (const uint64_t value : {uint64_t{core.x}, uint64_t{core.y}, uint64_t{address}}) {
            for (int byte = 0; byte < 8; byte++) {
                digest ^= (value >> (8 * byte)) & 0xFF;
                digest *= 1099511628211ULL;
            }
        }
    }
    return digest;
}

}  // namespace

std::shared_ptr<Buffer> allocate_lockstep_backing_buffer(
    MeshDevice& mesh_device, const DeviceLocalBufferConfig& config, DeviceAddr size, const MeshCoOwners* coowners) {
    const std::optional<DeviceAddr> requested_address =
        tt::tt_metal::experimental::addressed_allocation::get_allocation_address(config.sharding_args);
    // In HYBRID mode, set device-level allocators on the mesh allocator so it
    // can query their per-bank ranges and avoid regions occupied on any device.
    auto* mesh_allocator = mesh_device.allocator_impl().get();
    bool is_hybrid = mesh_allocator->get_config().allocator_mode == AllocatorMode::HYBRID;
    // Open for the whole span the allocator's hybrid state is live: set, gather, place. Also open through the vote
    // below, so that no other thread of this rank gathers on the mesh's communicator beside it.
    std::optional<HybridAllocationScope> hybrid_scope;
    if (is_hybrid) {
        std::vector<AllocatorImpl*> device_allocators;
        device_allocators.reserve(mesh_device.get_view().num_devices());
        for (auto* device : mesh_device.get_view().impl().get_devices()) {
            device_allocators.push_back(device->allocator_impl().get());
        }
        hybrid_scope.emplace(mesh_allocator, device_allocators);

        // First fit: the loop above sees only local devices, so trade per-bank reservations with
        // the co-owners and let each subtract the same occupied set. No collective on a mesh this
        // rank drives alone. Done here rather than in AllocatorImpl because allocate_buffer()
        // holds the allocator mutex, under which a collective must not run. A given address is
        // agreed on below instead.
        if (config.buffer_type == BufferType::L1 && coowners != nullptr && !requested_address.has_value()) {
            const uint32_t num_banks = mesh_allocator->get_num_banks(BufferType::L1);
            mesh_allocator->set_hybrid_remote_occupied_ranges(allgather_remote_ranges(
                local_per_core_ranges(device_allocators, num_banks), coowners->ranks, coowners->context));
        }
    }

    // Rely on the MeshDevice allocator to provide the address for the entire mesh buffer.
    // The address provided to the backing buffer is used as the address for the MeshBuffer object.
    auto create = [&] {
        return BufferImpl::create(
            &mesh_device,
            size,
            config.page_size,
            config.buffer_type,
            config.sharding_args,
            config.bottom_up,
            config.sub_device_id);
    };
    if (coowners == nullptr || !requested_address.has_value()) {
        return create();
    }

    std::shared_ptr<Buffer> buffer;
    std::exception_ptr error;
    try {
        buffer = create();
    } catch (...) {
        error = std::current_exception();
    }
    require_every_coowner_placed(
        *coowners,
        fmt::format("{} at {:#x}", enchantum::to_string(config.buffer_type), *requested_address),
        *requested_address,
        /*requested_is_address=*/true,
        error);
    return buffer;
}

std::vector<std::pair<MeshCoordinate, std::shared_ptr<Buffer>>> allocate_per_core_device_buffers(
    MeshDevice& mesh_device,
    const DeviceLocalBufferConfig& config,
    DeviceAddr size,
    size_t mesh_buffer_id,
    const MeshCoOwners* coowners) {
    std::vector<std::pair<MeshCoordinate, std::shared_ptr<Buffer>>> buffers;
    // The mesh-level lockstep allocator queries the devices' per-bank ranges at allocation time, so no explicit
    // mirroring is needed.
    auto create = [&] {
        for (const auto& coord : MeshCoordinateRange(mesh_device.shape())) {
            if (!mesh_device.impl().is_local(coord)) {
                continue;
            }
            buffers.emplace_back(
                coord,
                BufferImpl::create_for_mesh_buffer(
                    mesh_device.impl().get_device(coord),
                    size,
                    config.page_size,
                    config.buffer_type,
                    config.sharding_args,
                    config.bottom_up,
                    config.sub_device_id,
                    mesh_buffer_id));
        }
    };
    const auto& requested_addresses =
        tt::tt_metal::experimental::addressed_allocation::get_per_core_allocation_addresses(config.sharding_args);
    if (coowners == nullptr || requested_addresses.empty()) {
        create();
        return buffers;
    }

    std::exception_ptr error;
    try {
        create();
    } catch (...) {
        error = std::current_exception();
        // Free what this rank did place before it waits for the others.
        buffers.clear();
    }
    require_every_coowner_placed(
        *coowners,
        "per-core L1 at the given addresses",
        digest_of(requested_addresses),
        /*requested_is_address=*/false,
        error);
    return buffers;
}

std::weak_ptr<const void> MeshBuffer::devices_lifetime_of(MeshDevice& mesh_device) {
    return mesh_device.impl().devices_lifetime();
}

DeviceLocalBufferConfig MeshBuffer::without_requested_addresses(DeviceLocalBufferConfig config) {
    config.sharding_args.impl().allocation_address_.reset();
    config.sharding_args.impl().per_core_allocation_addresses_.clear();
    return config;
}

uint32_t ShardedBufferConfig::compute_datum_size_bytes() const {
    return global_size / (global_buffer_shape.height() * global_buffer_shape.width());
}

std::pair<bool, bool> ShardedBufferConfig::replicated_dims() const {
    return {shard_shape.height() == 0, shard_shape.width() == 0};
}

Shape2D ShardedBufferConfig::physical_shard_shape() const {
    const auto [shard_height, shard_width] = shard_shape;
    const auto [global_height, global_width] = global_buffer_shape;
    return Shape2D(shard_height == 0 ? global_height : shard_height, shard_width == 0 ? global_width : shard_width);
}

std::shared_ptr<MeshBuffer> MeshBuffer::create(
    const ReplicatedBufferConfig& replicated_config,
    const DeviceLocalBufferConfig& device_local_config,
    MeshDevice* mesh_device,
    std::optional<DeviceAddr> address) {
    return create(MeshBufferConfig(replicated_config), device_local_config, mesh_device, address);
}

std::shared_ptr<MeshBuffer> MeshBuffer::create_view(
    const MeshBuffer& source,
    const DeviceLocalBufferConfig& device_local_config,
    MeshDevice* mesh_device,
    DeviceAddr address) {
    return create(source.config_, device_local_config, mesh_device, address);
}

std::shared_ptr<MeshBuffer> MeshBuffer::create(
    const MeshBufferConfig& mesh_buffer_config,
    const DeviceLocalBufferConfig& device_local_config,
    MeshDevice* mesh_device,
    std::optional<DeviceAddr> address) {
    validate_mesh_buffer_config(mesh_buffer_config, *mesh_device);

    const DeviceAddr device_local_size = std::visit(
        ttsl::overloaded{
            [](const ReplicatedBufferConfig& c) { return c.size; },
            [](const ShardedBufferConfig& config) {
                const auto [shard_height, shard_width] = config.physical_shard_shape();
                return config.compute_datum_size_bytes() * shard_height * shard_width;
            }},
        mesh_buffer_config);

    // A MeshBuffer at `address` wraps memory it does not allocate. Checked before the early return below, which
    // creates no Buffer, so that every rank refuses the same request.
    BufferImpl::validate_requested_addresses(
        device_local_config.buffer_type, device_local_config.sharding_args, device_local_size, address);
    const std::optional<DeviceAddr> requested_address =
        tt::tt_metal::experimental::addressed_allocation::get_allocation_address(device_local_config.sharding_args);

    if (mesh_device->get_device_ids().empty()) {
        // No device here to allocate on; the address is the one the ranks that have devices allocate at.
        auto mesh_buffer = std::shared_ptr<MeshBuffer>(new MeshBuffer(
            mesh_buffer_config,
            device_local_config,
            address.value_or(requested_address.value_or(0)),
            device_local_size,
            mesh_device));
        mesh_buffer->initialize_device_buffers();
        Inspector::mesh_buffer_allocated(mesh_buffer.get());
        return mesh_buffer;
    }

    std::shared_ptr<MeshBuffer> mesh_buffer;

    // Per-core allocation path: each device allocates independently
    if (per_core_allocation::is_per_core_allocation(device_local_config.sharding_args)) {
        TT_FATAL(!address.has_value(), "Per-core allocation does not support explicit address");
        mesh_buffer = std::shared_ptr<MeshBuffer>(
            new MeshBuffer(mesh_buffer_config, device_local_config, /*address=*/0, device_local_size, mesh_device));
        mesh_buffer->unique_id_ = BufferImpl::allocate_unique_id();
        // Only a request at given addresses needs the co-owners: first fit chooses on each device alone.
        const bool at_addresses = !tt::tt_metal::experimental::addressed_allocation::get_per_core_allocation_addresses(
                                       device_local_config.sharding_args)
                                       .empty();
        const auto coowners = at_addresses ? coowners_of(*mesh_device) : std::nullopt;
        for (auto& [coord, buffer] : allocate_per_core_device_buffers(
                 *mesh_device,
                 device_local_config,
                 device_local_size,
                 *mesh_buffer->unique_id_,
                 coowners ? &*coowners : nullptr)) {
            mesh_buffer->buffers_.at(coord) = MaybeRemote<std::shared_ptr<Buffer>>::local(std::move(buffer));
        }
    } else if (!address.has_value()) {
        const bool is_hybrid = mesh_device->allocator_impl()->get_config().allocator_mode == AllocatorMode::HYBRID;
        const auto coowners =
            requested_address.has_value() || (is_hybrid && device_local_config.buffer_type == BufferType::L1)
                ? coowners_of(*mesh_device)
                : std::nullopt;
        std::shared_ptr<Buffer> backing_buffer = allocate_lockstep_backing_buffer(
            *mesh_device, device_local_config, device_local_size, coowners ? &*coowners : nullptr);

        mesh_buffer = std::shared_ptr<MeshBuffer>(new MeshBuffer(
            mesh_buffer_config, device_local_config, device_local_size, mesh_device, std::move(backing_buffer)));
        mesh_buffer->initialize_device_buffers();
    } else {
        mesh_buffer = std::shared_ptr<MeshBuffer>(
            new MeshBuffer(mesh_buffer_config, device_local_config, address.value(), device_local_size, mesh_device));
        mesh_buffer->initialize_device_buffers();
    }

    Inspector::mesh_buffer_allocated(mesh_buffer.get());
    return mesh_buffer;
}

void MeshBuffer::initialize_device_buffers() {
    auto mesh_device = mesh_device_.lock();
    if (mesh_device == nullptr) {
        return;
    }
    // Build device buffers lazily so that allocation does not scale with the mesh size. Unless all of them have to be
    // built now, only the reference (first local) buffer, which dispatch reads, is built here; get_device_buffer()
    // builds the others on first use.
    const bool build_all = build_all_device_buffers_at_allocation(*mesh_device);
    bool is_reference = true;
    for (auto& [coord, device_buffer] : buffers_) {
        if (mesh_device->impl().is_local(coord)) {
            device_buffer = MaybeRemote<std::shared_ptr<Buffer>>::local(
                build_all || is_reference
                    ? create_device_buffer_at_lockstep_address(*this, mesh_device->impl().get_device(coord))
                    : nullptr);
            is_reference = false;
        }
    }

    // In HYBRID mode, mirror the lockstep L1 allocation into each device's lockstep allocator
    // so that per-core allocations on individual devices avoid this address range.
    // Only L1 buffers need mirroring — DRAM buffers use a separate address space.
    // Note: we check HYBRID via rtoptions rather than mesh_device->allocator_impl() because
    // allocator_impl() crashes on remote-only MeshDevices (sub_device_manager_tracker_ is null).
    if (std::holds_alternative<OwnedBufferState>(state_) && device_local_config_.buffer_type == BufferType::L1 &&
        mesh_device->impl().metal_env().get_rtoptions().get_allocator_mode_hybrid()) {
        const auto& backing_buffer = *std::get<OwnedBufferState>(state_).backing_buffer;
        const auto alloc_size = backing_buffer.aligned_size_per_bank();
        for (auto* device : mesh_device->impl().get_devices()) {
            device->allocator_impl()->mirror_lockstep_allocation(address_, alloc_size, backing_buffer.unique_id());
        }
    }
}

bool MeshBuffer::is_allocated() const {
    if (std::holds_alternative<DeallocatedState>(state_)) {
        return false;
    }
    if (mesh_device_.lock() == nullptr) {
        return false;
    }
    return true;
}

MeshBuffer::~MeshBuffer() { deallocate(); }

MeshBuffer::MeshBuffer(MeshBuffer&& other) noexcept :
    config_(other.config_),
    device_local_config_(std::move(other.device_local_config_)),
    mesh_device_(std::move(other.mesh_device_)),
    devices_lifetime_(std::move(other.devices_lifetime_)),
    address_(other.address_),
    device_local_size_(other.device_local_size_),
    buffers_(std::move(other.buffers_)),
    unique_id_(std::exchange(other.unique_id_, std::nullopt)),
    state_(std::move(other.state_)),
    built_device_buffers_(std::move(other.built_device_buffers_)),
    cached_close_count_(other.cached_close_count_.load(std::memory_order_relaxed)) {
    Inspector::mesh_buffer_moved(&other, this);
    other.state_ = DeallocatedState{};
    other.address_ = 0;
    other.device_local_size_ = 0;
}

MeshBuffer& MeshBuffer::operator=(MeshBuffer&& other) noexcept {
    if (this != &other) {
        deallocate();
        config_ = other.config_;
        device_local_config_ = std::move(other.device_local_config_);
        mesh_device_ = std::move(other.mesh_device_);
        devices_lifetime_ = std::move(other.devices_lifetime_);
        address_ = other.address_;
        device_local_size_ = other.device_local_size_;
        buffers_ = std::move(other.buffers_);
        unique_id_ = std::exchange(other.unique_id_, std::nullopt);
        state_ = std::move(other.state_);
        built_device_buffers_ = std::move(other.built_device_buffers_);
        cached_close_count_.store(other.cached_close_count_.load(std::memory_order_relaxed), std::memory_order_relaxed);

        Inspector::mesh_buffer_moved(&other, this);
        other.state_ = DeallocatedState{};
        other.address_ = 0;
        other.device_local_size_ = 0;
    }
    return *this;
}

void MeshBuffer::deallocate() {
    // Guard against double reporting to Inspector if deallocate() was called explicitly and then again in the
    // destructor.
    if (!std::holds_alternative<DeallocatedState>(state_)) {
        Inspector::mesh_buffer_deallocated(this);
    }

    // get_device_buffer() checks state_ and builds device buffers under this lock, so it cannot build a device buffer
    // at an address that is being freed. The old state frees the allocation when it is destroyed, after the lock is
    // released. A MeshBuffer that is already deallocated, as in the destructor after deallocate(), has no state to
    // change. With mark_device_buffers, the per-device Buffers are also marked as deallocated under this lock, before
    // the state changes, so get_device_buffer() cannot build one that misses the marking.
    auto set_deallocated_state = [this](bool mark_device_buffers) {
        decltype(state_) old_state = DeallocatedState{};
        {
            std::lock_guard<std::mutex> lock(lazy_device_buffer_mutex(this));
            if (mark_device_buffers) {
                for (auto& device_buffer : buffers_.values()) {
                    if (device_buffer.is_local() && device_buffer.value() != nullptr) {
                        device_buffer.value()->impl().mark_as_deallocated();
                    }
                }
            }
            if (std::holds_alternative<DeallocatedState>(state_)) {
                return;
            }
            if (built_device_buffers_) {
                for (size_t i = 0; i < buffers_.shape().mesh_size(); i++) {
                    built_device_buffers_[i].store(nullptr, std::memory_order_relaxed);
                }
            }
            state_.swap(old_state);
        }
    };

    auto mesh_device = mesh_device_.lock();
    // The devices can close before this MeshBuffer is freed: a closed MeshDevice can outlive its close when something
    // still references it, such as a tensor that a Python reference cycle keeps alive, and another MeshDevice may since
    // have reopened the same chips. Their memory may then belong to the new devices, so nothing may be freed on them.
    // Whether the devices are open comes from devices_lifetime_, not MeshDevice::is_initialized(): that is also false
    // for a MeshDevice that was never initialized but whose devices are open, such as the parent create_unit_meshes()
    // builds, and while the MeshDevice is open it queries every device and throws if they disagree, which must not
    // happen in a destructor.
    const bool devices_released = devices_lifetime_.expired();
    if (mesh_device && !devices_released) {
        // Check HYBRID mode via rtoptions rather than mesh_device->allocator_impl() because:
        // 1. allocator_impl() crashes on remote-only MeshDevices (sub_device_manager_tracker_ is null).
        // 2. During teardown, device state may be partially destroyed, causing segfaults.
        if (mesh_device->impl().metal_env().get_rtoptions().get_allocator_mode_hybrid()) {
            // Unmirror lockstep L1 allocation from each device's lockstep allocator.
            // Iterate local Device* directly rather than buffers_ coordinates: MeshDevice::reshape()
            // changes the view's coordinate space while preserving the underlying Device* set.
            // Skip per-device unmirror if the device has been closed (default_allocator_ reset
            // by Device::close()). This can happen at process teardown when the mesh device is
            // closed before stray tensors are destroyed by the garbage collector. Mirrors the
            // device_->is_initialized() guard in Buffer::deallocate_impl().
            if (std::holds_alternative<OwnedBufferState>(state_) &&
                device_local_config_.buffer_type == BufferType::L1) {
                for (auto* device : mesh_device->impl().get_devices()) {
                    if (device->is_initialized()) {
                        device->allocator_impl()->unmirror_lockstep_allocation(address_);
                    }
                }
            }

            // Per-core buffers are independently owned — drop them to trigger device-level deallocation.
            if (std::holds_alternative<ExternallyOwnedState>(state_) &&
                per_core_allocation::is_per_core_allocation(device_local_config_.sharding_args)) {
                for (auto& [coord, device_buffer] : buffers_) {
                    device_buffer = MaybeRemote<std::shared_ptr<Buffer>>::remote();
                }
            }
        }

        set_deallocated_state(/*mark_device_buffers=*/false);
        return;
    }

    // Here the MeshDevice is gone or its devices are released. Either way, the allocator that held its lockstep
    // allocation is gone, so the backing Buffer is only marked as deallocated.
    if (std::holds_alternative<OwnedBufferState>(state_)) {
        auto& owned_state = std::get<OwnedBufferState>(state_);
        owned_state.backing_buffer->impl().mark_as_deallocated();
    }
    // If the devices are released, free nothing on them: mark every per-device Buffer as deallocated, so that its
    // destructor leaves its device alone. That includes each device's own allocation of a per-core MeshBuffer and the
    // Buffers an explicit deallocate() kept; a moved-from MeshBuffer has none. If only the MeshDevice is gone and the
    // devices are open, the Buffers are left as they are, and their destructors free their allocations.
    set_deallocated_state(/*mark_device_buffers=*/devices_released);
}

MeshDevice* MeshBuffer::device() const {
    auto device = mesh_device_.lock();
    TT_FATAL(device, "Can't get device from mesh buffer, already deallocated");
    return device.get();
}

Buffer* MeshBuffer::get_device_buffer(const MeshCoordinate& device_coord) const {
    // Built entries skip the lock and the MeshDevice reference while no MeshDevice has closed since they were cached.
    // A close that overlaps the call is not caught: callers keep the MeshDevice open, as they must for the result.
    const size_t index = device_coord.to_linear_index(buffers_.shape());
    const uint64_t close_count = MeshDeviceImpl::close_count();
    if (built_device_buffers_ && cached_close_count_.load(std::memory_order_acquire) == close_count) {
        Buffer* built = built_device_buffers_[index].load(std::memory_order_acquire);
        if (built != nullptr && built->device()->is_initialized()) {
            return built;
        }
    }
    // Builds the entry on first use; see initialize_device_buffers(). The entries live in the container's heap storage,
    // not in the MeshBuffer object, so filling one in from this const method is well defined.
    auto& device_buffer = const_cast<std::shared_ptr<Buffer>&>(buffers_.at(device_coord).value());
    auto mesh_device = mesh_device_.lock();
    // deallocate() changes state_ under this lock, so a deallocation cannot overlap the check and the build below.
    std::lock_guard<std::mutex> lock(lazy_device_buffer_mutex(this));

    // After deallocate() the address may already belong to another buffer, so no entry is returned, built or not.
    TT_FATAL(
        !std::holds_alternative<DeallocatedState>(state_) && mesh_device != nullptr,
        "MeshBuffer::get_device_buffer({}): the MeshBuffer is deallocated or its MeshDevice is gone",
        device_coord);
    // Checked before the device's own is_initialized(): after the devices close, another MeshDevice may have reopened
    // the chip, and the stale Device* would then report the new device as initialized.
    TT_FATAL(
        !devices_lifetime_.expired(),
        "MeshBuffer::get_device_buffer({}): the MeshBuffer's devices are closed",
        device_coord);
    // Also when only its MeshDevice is closed, such as a submesh whose parent keeps the devices open: the close
    // released the MeshBuffer's allocation, and a new MeshDevice may since have allocated the same address.
    TT_FATAL(
        !mesh_device->impl().is_closed(),
        "MeshBuffer::get_device_buffer({}): the MeshBuffer's MeshDevice is closed",
        device_coord);
    IDevice* device = mesh_device->impl().get_device(device_coord);
    TT_FATAL(
        device->is_initialized(), "MeshBuffer::get_device_buffer({}): device {} is closed", device_coord, device->id());

    if (device_buffer == nullptr) {
        // Keep lazily built buffers out of a light-metal capture that started after this allocation.
        LIGHT_METAL_TRACE_FUNCTION_ENTRY();
        device_buffer = create_device_buffer_at_lockstep_address(*this, device);
    }
    if (built_device_buffers_) {
        // Entries checked before a close are dropped, not revalidated by this one's check.
        if (cached_close_count_.load(std::memory_order_relaxed) != close_count) {
            for (size_t i = 0; i < buffers_.shape().mesh_size(); ++i) {
                built_device_buffers_[i].store(nullptr, std::memory_order_relaxed);
            }
        }
        built_device_buffers_[index].store(device_buffer.get(), std::memory_order_release);
        cached_close_count_.store(close_count, std::memory_order_release);
    }
    return device_buffer.get();
}

// These compute from the config and the device's properties rather than read a local buffer, so a MeshBuffer on a
// MeshDevice with no local devices can answer too.
uint32_t MeshBuffer::alignment() const {
    return tt::tt_metal::experimental::get_device_properties(*device()).alignment(device_local_config_.buffer_type);
}
// num_pages() and aligned_page_size() read the configured DeviceAddr page size: page_size() returns uint32_t and would
// truncate it.
uint32_t MeshBuffer::num_pages() const {
    return device_local_config_.page_size == 0 ? 0 : device_local_size_ / device_local_config_.page_size;
}
DeviceAddr MeshBuffer::aligned_page_size() const { return tt::align(device_local_config_.page_size, alignment()); }
uint32_t MeshBuffer::num_dev_pages() const {
    const auto& sharding_args = device_local_config_.sharding_args;
    return tt::tt_metal::num_dev_pages(
        num_pages(),
        sharding_args.buffer_layout(),
        sharding_args.shard_spec(),
        sharding_args.buffer_distribution_spec());
}
DeviceAddr MeshBuffer::aligned_size() const { return num_dev_pages() * aligned_page_size(); }
DeviceAddr MeshBuffer::aligned_size_per_bank() const { return get_reference_buffer()->aligned_size_per_bank(); }

Buffer* MeshBuffer::get_reference_buffer() const {
    for (const auto& buffer : buffers_.values()) {
        if (buffer.is_local()) {
            return buffer.value().get();
        }
    }
    TT_THROW("MeshBuffer: Tried to get reference buffer, but no local buffer found");
}

Buffer* MeshBuffer::get_backing_buffer() const {
    if (const auto* owned_state = std::get_if<OwnedBufferState>(&state_)) {
        return owned_state->backing_buffer.get();
    }
    return nullptr;
}

DeviceAddr MeshBuffer::size() const {
    return std::visit(
        ttsl::overloaded{
            [&](const ReplicatedBufferConfig& config) { return config.size; },
            [&](const ShardedBufferConfig& config) { return config.global_size; }},
        config_);
}

MeshBufferLayout MeshBuffer::global_layout() const {
    return std::holds_alternative<ReplicatedBufferConfig>(config_) ? MeshBufferLayout::REPLICATED
                                                                   : MeshBufferLayout::SHARDED;
}

const ReplicatedBufferConfig& MeshBuffer::replicated_config() const {
    const auto* replicated_config = std::get_if<ReplicatedBufferConfig>(&config_);
    TT_FATAL(replicated_config != nullptr, "Can only query the replicated config for a replicated MeshBuffer");
    return *replicated_config;
}

const ShardedBufferConfig& MeshBuffer::global_shard_spec() const {
    TT_FATAL(
        (global_layout() == MeshBufferLayout::SHARDED),
        "Can only query the global shard spec for a sharded MeshBuffer");
    return std::get<ShardedBufferConfig>(config_);
}

uint32_t MeshBuffer::datum_size_bytes() const {
    // Limitation for now.
    TT_FATAL(
        this->global_layout() == MeshBufferLayout::SHARDED,
        "Can only query datum size for buffers sharded across the Mesh");
    return this->global_shard_spec().compute_datum_size_bytes();
}

Shape2D MeshBuffer::physical_shard_shape() const {
    TT_FATAL(
        this->global_layout() == MeshBufferLayout::SHARDED,
        "Can only query physical shard shape for buffers sharded across the Mesh");
    auto sharded_config = std::get<ShardedBufferConfig>(config_);
    return sharded_config.physical_shard_shape();
}

std::pair<bool, bool> MeshBuffer::replicated_dims() const {
    TT_FATAL(
        this->global_layout() == MeshBufferLayout::SHARDED,
        "Can only query replicated dims for buffers sharded across the Mesh");
    return this->global_shard_spec().replicated_dims();
}

}  // namespace tt::tt_metal::distributed
