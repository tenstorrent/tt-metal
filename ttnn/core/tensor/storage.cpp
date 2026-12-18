// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <functional>
#include <tt-logger/tt-logger.hpp>
#include <set>
#include <vector>

#include <tt_stl/overloaded.hpp>
#include <ttnn/tensor/layout/layout.hpp>
#include <ttnn/distributed/types.hpp>
#include "tt-metalium/vocabulary/mesh_coord.hpp"

#include "ttnn/tensor/storage.hpp"
#include "storage_checks.hpp"
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>

#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>

namespace ttnn {

using tt::tt_metal::Buffer;
using tt::tt_metal::DistributedHostBuffer;
using tt::tt_metal::HostBuffer;
using tt::tt_metal::HostTensor;
using tt::tt_metal::MeshTensor;
using tt::tt_metal::TensorSpec;
using tt::tt_metal::TensorTopology;

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {
std::vector<tt::tt_metal::distributed::MeshCoordinate> get_all_mesh_coordinates(
    const tt::tt_metal::distributed::MeshDevice& device) {
    std::vector<tt::tt_metal::distributed::MeshCoordinate> coordinates;
    coordinates.reserve(device.num_devices());
    for (const auto& coord : tt::tt_metal::distributed::MeshCoordinateRange(device.shape())) {
        coordinates.push_back(coord);
    }
    return coordinates;
}

void validate_mesh_coordinates(
    const std::vector<tt::tt_metal::distributed::MeshCoordinate>& coords,
    const tt::tt_metal::distributed::MeshDevice& device) {
    const tt::tt_metal::distributed::MeshCoordinateRange valid_range(device.shape());
    for (const auto& coord : coords) {
        TT_FATAL(
            valid_range.contains(coord),
            "DeviceStorage coordinate {} is out of bounds for mesh device shape {}",
            coord,
            device.shape());
    }
}

MeshTensor reject_per_core_source(const DeviceStorage& owning_storage, MeshTensor reinterpreted_mesh_tensor) {
    validate_reinterpretable(owning_storage);
    return reinterpreted_mesh_tensor;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

HostStorage::HostStorage(HostTensor tensor) : tensor(std::move(tensor)) {}

const DistributedHostBuffer& HostStorage::buffer() const { return tensor.buffer(); }

const HostTensor& HostStorage::host_tensor() const { return tensor; }
HostTensor& HostStorage::host_tensor() { return tensor; }

HostStorage HostStorage::transform(const std::function<HostBuffer(const HostBuffer&)>& callable) const {
    return HostStorage(tensor.transform(callable));
}

// MeshTensor lifetime holder:
// This holder type has two states:
// - Allocated: actively holding a MeshTensor.
// - Deallocated: the MeshTensor was deallocated by any of the DeviceStorage instances.
//
// To ease transition, we keep a tombstone of the MeshTensor's spec and topology when the MeshTensor is
// deallocated.
struct DeviceStorage::MeshTensorHolder {
    struct DeallocatedDefaultConstructed {};

    struct Allocated {
        MeshTensor mesh_tensor_;
    };

    struct DeallocatedTombStone {
        TensorSpec tensor_spec_;
        TensorTopology tensor_topology_;
    };

    using States = std::variant<DeallocatedDefaultConstructed, Allocated, DeallocatedTombStone>;
    States state_;

    MeshTensorHolder() : state_(DeallocatedDefaultConstructed{}) {}
    MeshTensorHolder(MeshTensor mesh_tensor) {
        TT_FATAL(!mesh_tensor.is_valueless_after_move(), "MeshTensor must not be in a moved-from state.");
        state_ = Allocated{std::move(mesh_tensor)};
    }

    bool is_allocated() const { return std::holds_alternative<Allocated>(state_); }

    void deallocate() {
        if (auto* allocated = std::get_if<Allocated>(&state_)) {
            // Capture spec/topology, then replace the Allocated state. The MeshTensor is destroyed by this
            // assignment, and its destructor releases the underlying device memory.
            state_ = DeallocatedTombStone{
                allocated->mesh_tensor_.tensor_spec(), tt::tt_metal::get_tensor_topology(allocated->mesh_tensor_)};
        }
    }
};

DeviceStorage::DeviceStorage() : mesh_tensor_holder_(std::make_shared<MeshTensorHolder>()) {}

DeviceStorage::DeviceStorage(DeviceStorage&& other) noexcept :
    mesh_tensor_holder_(std::move(other.mesh_tensor_holder_)),
    coords_(std::move(other.coords_)),
    tensor_topology_(std::move(other.tensor_topology_)),
    root_mesh_tensor_holder_(std::move(other.root_mesh_tensor_holder_)) {
    other.mesh_tensor_holder_ = std::make_shared<MeshTensorHolder>();
    other.tensor_topology_.reset();
}

DeviceStorage& DeviceStorage::operator=(DeviceStorage&& other) noexcept {
    if (this != &other) {
        mesh_tensor_holder_ = std::move(other.mesh_tensor_holder_);
        coords_ = std::move(other.coords_);
        tensor_topology_ = std::move(other.tensor_topology_);
        root_mesh_tensor_holder_ = std::move(other.root_mesh_tensor_holder_);
        other.mesh_tensor_holder_ = std::make_shared<MeshTensorHolder>();
        other.tensor_topology_.reset();
    }
    return *this;
}

DeviceStorage::DeviceStorage(MeshTensor mesh_tensor) :
    mesh_tensor_holder_(std::make_shared<MeshTensorHolder>(std::move(mesh_tensor))),
    coords_(CMAKE_UNIQUE_NAMESPACE::get_all_mesh_coordinates(get_mesh_tensor().device())) {}

DeviceStorage::DeviceStorage(MeshTensor mesh_tensor_, std::vector<tt::tt_metal::distributed::MeshCoordinate> coords) :
    DeviceStorage(std::make_shared<MeshTensorHolder>(std::move(mesh_tensor_)), std::move(coords), nullptr) {}

DeviceStorage::DeviceStorage(
    const DeviceStorage& other, std::vector<tt::tt_metal::distributed::MeshCoordinate> coords) :
    DeviceStorage(other.mesh_tensor_holder_, std::move(coords), other.root_mesh_tensor_holder_) {
    if (coords_ == other.coords_) {
        tensor_topology_ = other.tensor_topology_;
    }
}

DeviceStorage DeviceStorage::single_shard(
    const DeviceStorage& other, const tt::tt_metal::distributed::MeshCoordinate& coord) {
    DeviceStorage shard(other, std::vector<tt::tt_metal::distributed::MeshCoordinate>{coord});
    shard.tensor_topology_ = TensorTopology(
        tt::tt_metal::distributed::MeshShape(1),
        {tt::tt_metal::distributed::MeshMapperConfig::Replicate{}},
        std::vector<tt::tt_metal::distributed::MeshCoordinate>{coord});
    return shard;
}

void validate_reinterpretable(const DeviceStorage& storage) {
    TT_FATAL(
        !(storage.is_allocated() && tt::tt_metal::experimental::per_core_allocation::is_per_core_allocation(
                                        storage.get_mesh_buffer().device_local_config().sharding_args)),
        "Cannot reinterpret (view / reshape / narrow) a per-core allocated tensor: its shards have per-core "
        "addresses, which the reinterpreted buffer cannot carry");
}

DeviceStorage::DeviceStorage(const DeviceStorage& owning_storage, MeshTensor reinterpreted_mesh_tensor) :
    DeviceStorage(
        std::make_shared<MeshTensorHolder>(
            CMAKE_UNIQUE_NAMESPACE::reject_per_core_source(owning_storage, std::move(reinterpreted_mesh_tensor))),
        owning_storage.coords_,
        owning_storage.get_root_mesh_tensor()) {}

DeviceStorage::DeviceStorage(
    std::shared_ptr<MeshTensorHolder> mesh_tensor_holder,
    std::vector<tt::tt_metal::distributed::MeshCoordinate> coords,
    std::shared_ptr<MeshTensorHolder> root_mesh_tensor_holder) :
    mesh_tensor_holder_(std::move(mesh_tensor_holder)),
    coords_(std::move(coords)),
    root_mesh_tensor_holder_(std::move(root_mesh_tensor_holder)) {
    if (is_allocated()) {
        CMAKE_UNIQUE_NAMESPACE::validate_mesh_coordinates(coords_, get_mesh_tensor().device());
    }
}

Buffer* DeviceStorage::get_buffer() const {
    const auto& mesh_buffer = get_mesh_buffer();
    // A storage on one device (a get_device_tensors() shard) gives that device's buffer. A per-core buffer can sit
    // at a different address on each device, so the reference buffer's address need not be this device's.
    if (coords_.size() == 1 && mesh_buffer.device()->is_local(coords_.front())) {
        return mesh_buffer.get_device_buffer(coords_.front());
    }
    return mesh_buffer.get_reference_buffer();
}

const tt::tt_metal::distributed::MeshBuffer& DeviceStorage::get_mesh_buffer() const {
    return std::visit(
        ttsl::overloaded{
            [](const MeshTensorHolder::Allocated& allocated) -> const tt::tt_metal::distributed::MeshBuffer& {
                return allocated.mesh_tensor_.mesh_buffer();
            },
            [](const auto&) -> const tt::tt_metal::distributed::MeshBuffer& { TT_THROW("Tensor is not allocated"); }},
        mesh_tensor_holder_->state_);
}

const tt::tt_metal::distributed::MeshBuffer& DeviceStorage::get_root_mesh_buffer() const {
    return std::visit(
        ttsl::overloaded{
            [](const MeshTensorHolder::Allocated& allocated) -> const tt::tt_metal::distributed::MeshBuffer& {
                return allocated.mesh_tensor_.mesh_buffer();
            },
            [](const auto&) -> const tt::tt_metal::distributed::MeshBuffer& { TT_THROW("Tensor is not allocated"); }},
        get_root_mesh_tensor()->state_);
}

bool DeviceStorage::is_sole_owner_of_device_memory() const {
    if (!is_allocated()) {
        return false;
    }
    return mesh_tensor_holder_.use_count() == 1 && get_root_mesh_tensor().use_count() == 1;
}

const MeshTensor& DeviceStorage::get_mesh_tensor() const {
    return std::visit(
        ttsl::overloaded{
            [](const MeshTensorHolder::Allocated& allocated) -> const MeshTensor& { return allocated.mesh_tensor_; },
            [](const auto&) -> const MeshTensor& { TT_THROW("Tensor is not allocated"); }},
        mesh_tensor_holder_->state_);
}

MeshTensor DeviceStorage::release_mesh_tensor() {
    auto result = std::visit(
        ttsl::overloaded{
            [](MeshTensorHolder::Allocated& allocated) -> MeshTensor { return std::move(allocated.mesh_tensor_); },
            [](const auto&) -> MeshTensor { TT_THROW("Tensor is not allocated"); }},
        mesh_tensor_holder_->state_);
    mesh_tensor_holder_->state_ = MeshTensorHolder::DeallocatedDefaultConstructed{};
    return result;
}

MeshTensor& DeviceStorage::get_mesh_tensor() {
    return std::visit(
        ttsl::overloaded{
            [](MeshTensorHolder::Allocated& allocated) -> MeshTensor& { return allocated.mesh_tensor_; },
            [](const auto&) -> MeshTensor& { TT_THROW("Tensor is not allocated"); }},
        mesh_tensor_holder_->state_);
}

const std::shared_ptr<DeviceStorage::MeshTensorHolder>& DeviceStorage::get_root_mesh_tensor() const {
    return root_mesh_tensor_holder_ ? root_mesh_tensor_holder_ : mesh_tensor_holder_;
}

void DeviceStorage::deallocate() {
    if (!is_allocated()) {
        return;
    }

    get_root_mesh_tensor()->deallocate();
    mesh_tensor_holder_->deallocate();
}

bool DeviceStorage::is_allocated() const { return mesh_tensor_holder_->is_allocated(); }

bool DeviceStorage::is_root_allocated() const { return get_root_mesh_tensor()->is_allocated(); }

bool DeviceStorage::is_uniform_storage() const { return coords_.size() == get_mesh_tensor().device().num_devices(); }

std::span<const tt::tt_metal::distributed::MeshCoordinate> DeviceStorage::get_coords() const {
    TT_FATAL(is_allocated(), "DeviceStorage is not allocated");
    return coords_;
}

DeviceStorage DeviceStorage::combine_device_storages(
    const std::vector<std::reference_wrapper<const DeviceStorage>>& storages, int shard_dim) {
    TT_FATAL(!storages.empty(), "Cannot aggregate empty vector of DeviceStorages");

    const auto& model_storage = storages.front().get();
    TT_FATAL(
        std::all_of(
            storages.begin(), storages.end(), [&](const auto& storage) { return storage.get().is_allocated(); }),
        "All DeviceStorages must be allocated");
    TT_FATAL(
        std::all_of(
            storages.begin(),
            storages.end(),
            [&](const auto& storage) {
                return std::addressof(storage.get().get_mesh_tensor()) ==
                       std::addressof(model_storage.get_mesh_tensor());
            }),
        "tensor shards must be allocated on the same mesh buffer.");

    std::set<tt::tt_metal::distributed::MeshCoordinate> seen_coords;
    for (const auto& storage : storages) {
        for (const auto& coord : storage.get().get_coords()) {
            auto [_, coord_is_new] = seen_coords.insert(coord);
            TT_FATAL(coord_is_new, "Found a tensor shard at duplicate coordinate {}", coord);
        }
    }
    std::vector<tt::tt_metal::distributed::MeshCoordinate> vec_coords(seen_coords.begin(), seen_coords.end());

    const int tensor_rank = static_cast<int>(model_storage.get_tensor_spec().logical_shape().rank());
    TT_FATAL(
        shard_dim >= 0 && shard_dim < tensor_rank,
        "shard_dim ({}) is out of range for tensor logical rank {} (expected range [0, {}))",
        shard_dim,
        tensor_rank,
        tensor_rank);

    // Label the devices the shards are on: create_sharded_tensor_topology lists a single row of devices, which on a 2D
    // mesh names devices the shards aren't on, or that don't exist. The coordinates are in row-major mesh order
    // (seen_coords is a std::set), not the order of `storages`: shard i of the label is the i-th of them.
    TensorTopology topology(
        tt::tt_metal::distributed::MeshShape(vec_coords.size()),
        {tt::tt_metal::distributed::MeshMapperConfig::Shard{shard_dim}},
        vec_coords);

    DeviceStorage res(model_storage, std::move(vec_coords));
    res.update_tensor_topology(std::move(topology));
    return res;
}

const TensorSpec& DeviceStorage::get_tensor_spec() const {
    return std::visit(
        ttsl::overloaded{
            [](const MeshTensorHolder::Allocated& allocated) -> const TensorSpec& {
                return allocated.mesh_tensor_.tensor_spec();
            },
            [](const MeshTensorHolder::DeallocatedTombStone& tombstone) -> const TensorSpec& {
                return tombstone.tensor_spec_;
            },
            [](const auto&) -> const TensorSpec& { TT_THROW("Tensor is not allocated"); }},
        mesh_tensor_holder_->state_);
}

const TensorTopology& DeviceStorage::get_tensor_topology() const {
    if (tensor_topology_.has_value()) {
        return *tensor_topology_;
    }
    return std::visit(
        ttsl::overloaded{
            [](const MeshTensorHolder::Allocated& allocated) -> const TensorTopology& {
                return tt::tt_metal::get_tensor_topology(allocated.mesh_tensor_);
            },
            [](const MeshTensorHolder::DeallocatedTombStone& tombstone) -> const TensorTopology& {
                return tombstone.tensor_topology_;
            },
            [](const auto&) -> const TensorTopology& { TT_THROW("Tensor is not allocated"); }},
        mesh_tensor_holder_->state_);
}

void DeviceStorage::update_tensor_topology(TensorTopology tensor_topology) {
    if (tensor_topology_.has_value()) {
        tensor_topology_ = std::move(tensor_topology);
        return;
    }
    tt::tt_metal::update_tensor_topology(get_mesh_tensor(), std::move(tensor_topology));
}

}  // namespace ttnn
