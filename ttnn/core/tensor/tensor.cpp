// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_impl.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/tensor/types.hpp"

#include "ttnn/operations/core/core.hpp"
#include "ttnn/core.hpp"
#include "ttnn/tensor/layout/tensor_layout.hpp"
#include "ttnn/distributed/api.hpp"

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/float8.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/experimental/tensor_apis_with_pad_values.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/observability/capture_hooks.hpp>
#include <tt-metalium/experimental/inspector.hpp>
#include <tt-metalium/data_formats/bfloat4.hpp>
#include <tt-metalium/data_formats/bfloat8.hpp>

#include <tt_stl/assert.hpp>
#include <tt_stl/overloaded.hpp>
#include <tt_stl/small_vector.hpp>
#include <tt_stl/span.hpp>

#include <tracy/Tracy.hpp>

#include <cstdint>
#include <memory>
#include <utility>
#include <atomic>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

namespace ttnn {

using tt::tt_metal::Buffer;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::DataType;
using tt::tt_metal::HostBuffer;
using tt::tt_metal::HostTensor;
using tt::tt_metal::Layout;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::MeshTensor;
using tt::tt_metal::NdShardSpec;
using tt::tt_metal::ShardSpec;
using tt::tt_metal::TensorSpec;
using tt::tt_metal::TensorTopology;
using tt::tt_metal::Tile;

namespace {
std::atomic<std::uint64_t> tensor_id_counter{0};
}  // namespace

Tensor::Tensor(
    HostBuffer buffer,
    const tt::tt_metal::Shape& shape,
    DataType dtype,
    Layout layout,
    const std::optional<Tile>& tile) :
    Tensor(std::move(buffer), /* logical_shape */ shape, /* padded_shape */ shape, dtype, layout, tile) {}

Tensor::Tensor(
    HostBuffer buffer,
    const tt::tt_metal::Shape& logical_shape,
    const tt::tt_metal::Shape& padded_shape,
    DataType dtype,
    Layout layout,
    const std::optional<Tile>& tile) :
    Tensor(
        std::move(buffer),
        TensorSpec(
            logical_shape,
            tt::tt_metal::experimental::tensor_layout_from_padded_shape(
                dtype,
                tt::tt_metal::PageConfig(layout, tile),
                tt::tt_metal::MemoryConfig{},
                logical_shape,
                padded_shape))) {
    using namespace tt::constants;
    if (tile.has_value() and  //
        (tile->get_tile_shape()[0] != TILE_WIDTH or tile->get_tile_shape()[1] != TILE_HEIGHT)) {
        log_warning(
            tt::LogTTNN,
            "only matmul op and ccl all-gather currently supports the customized tile shape: {}",
            tile->get_tile_shape());
    }
}

Tensor::Tensor(HostBuffer buffer, TensorSpec tensor_spec) :
    Tensor(HostTensor::from_buffer(std::move(buffer), std::move(tensor_spec))) {}

Tensor::Tensor(HostTensor tensor) :
    tensor_id(Tensor::next_tensor_id()),
    tensor_attributes(std::make_shared<TensorAttributes>(HostStorage(std::move(tensor)))) {}

Tensor::Tensor(MeshTensor tensor) : Tensor::Tensor(DeviceStorage(std::move(tensor))) {}

namespace {

// For the Inspector: what a recorded tensor holds now.
std::optional<tt::tt_metal::experimental::inspector::HeldTensor> held_tensor(const void* key) {
    const auto* storage = std::get_if<DeviceStorage>(&static_cast<const TensorAttributes*>(key)->get_storage());
    if (storage == nullptr || !storage->is_allocated() || !storage->is_root_allocated()) {
        return std::nullopt;
    }
    return tt::tt_metal::experimental::inspector::HeldTensor{&storage->get_mesh_tensor(), storage->get_coords()};
}

}  // namespace

Tensor::Tensor(DeviceStorage storage) :
    tensor_id(Tensor::next_tensor_id()), tensor_attributes(std::make_shared<TensorAttributes>(std::move(storage))) {
    // So that tt-triage can read any device tensor after a hang. deallocate_impl and ~TensorAttributes drop it.
    namespace inspector = tt::tt_metal::experimental::inspector;
    const auto& device_storage = std::get<DeviceStorage>(tensor_attributes->get_storage());
    if (device_storage.is_allocated()) {
        inspector::SetTensorLookup(&held_tensor);
        // The MeshBuffer that owns its memory: for a view, the one of the tensor it views.
        const auto* memory = device_storage.is_root_allocated() ? &device_storage.get_root_mesh_buffer() : nullptr;
        inspector::TensorCreated(
            tensor_attributes.get(), tensor_id, device_storage.get_mesh_tensor().device().id(), memory);
    }
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    this->tensor_id = other.tensor_id;
    other.tensor_id = INVALID_TENSOR_ID;
    if (this->tensor_attributes != other.tensor_attributes) {
        this->tensor_attributes = std::move(other.tensor_attributes);
    }
    return *this;
}

Tensor::~Tensor() { this->deallocate_impl(/*force=*/false); }

void Tensor::deallocate(bool force) { deallocate_impl(force); }

void Tensor::deallocate_impl(bool force) {
    auto can_deallocate = []<typename T>(const std::shared_ptr<T>& shared_resource, bool force) {
        // It is safe to deallocate a shared resource, if either it is not shared or `force` is set.
        return shared_resource.use_count() == 1 ||  //
               (shared_resource.use_count() > 1 && force);
    };

    bool tracking = tt::tt_metal::GraphTracker::instance().is_enabled();
    if (can_deallocate(tensor_attributes, force)) {
        std::visit(
            ttsl::overloaded{
                [](HostStorage&) {},
                [force, tracking, key = this->tensor_attributes.get()](DeviceStorage& storage) {
                    // The underlying device memory could be shared by multiple other owners.
                    if (!storage.is_sole_owner_of_device_memory() && !force) {
                        return;
                    }

                    if (tracking) {
                        tt::tt_metal::GraphTracker::instance().track_function_start(
                            std::string_view("Tensor::deallocate"));
                    }

                    // Waits if tt-triage is reading this tensor, so its memory is not freed under the read.
                    tt::tt_metal::experimental::inspector::TensorDestroyed(key);
                    storage.deallocate();

                    if (tracking) {
                        tt::tt_metal::GraphTracker::instance().track_function_end();
                    }
                }},
            this->tensor_attributes->get_storage());
    }
}

std::uint64_t Tensor::get_tensor_id_counter() { return tensor_id_counter.load(std::memory_order_relaxed); }

void Tensor::set_tensor_id_counter(std::uint64_t id) { tensor_id_counter.store(id, std::memory_order_relaxed); }

std::uint64_t Tensor::next_tensor_id() { return tensor_id_counter.fetch_add(1, std::memory_order_relaxed); }

template <typename T>
Tensor Tensor::from_span(
    ttsl::Span<const T> buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    T pad_value) {
    auto host_tensor = tt::tt_metal::host_tensor_from_span_with_pad_value(buffer, spec, pad_value);
    auto res = Tensor(std::move(host_tensor));
    if (device) {
        res = res.to_device(device, spec.memory_config(), cq_id);
    }
    return res;
}

template <typename T>
Tensor Tensor::from_borrowed_data(
    ttsl::Span<T> buffer,
    const tt::tt_metal::Shape& shape,
    tt::tt_metal::MemoryPin buffer_pin,
    const std::optional<Tile>& tile) {
    // TODO(#38947): tile parameter should be removed.
    TT_FATAL(
        !tile.has_value() || *tile == Tile{},
        "Configuring borrowed data with a custom tile configuration is not supported.");
    auto host_tensor = HostTensor::from_borrowed_data(buffer, shape, std::move(buffer_pin));
    return Tensor(std::move(host_tensor));
}

template <typename T>
Tensor Tensor::from_vector(
    std::vector<T>&& buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    T pad_value) {
    auto host_tensor = tt::tt_metal::host_tensor_from_vector_with_pad_value(std::move(buffer), spec, pad_value);
    auto res = Tensor(std::move(host_tensor));
    res = ttnn::to_dtype(res, spec.data_type());
    if (device) {
        res = res.to_device(device, spec.memory_config(), cq_id);
    }
    return res;
}

template <typename T>
std::vector<T> Tensor::to_vector(std::optional<QueueId> cq_id) const {
    // Type support is checked by HostTensor::to_vector
    auto cpu_tensor = this->cpu(/*blocking=*/true, cq_id);
    return cpu_tensor.host_tensor().to_vector<T>();
}

// Instantiate explicitly for the supported types.
template Tensor Tensor::from_span<bfloat16>(
    ttsl::Span<const bfloat16> buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    bfloat16 pad_value);
template Tensor Tensor::from_span<float>(
    ttsl::Span<const float> buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    float pad_value);
template Tensor Tensor::from_span<int32_t>(
    ttsl::Span<const int32_t> buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    int32_t pad_value);
template Tensor Tensor::from_span<int8_t>(
    ttsl::Span<const int8_t> buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    int8_t pad_value);
template Tensor Tensor::from_span<uint8_t>(
    ttsl::Span<const uint8_t> buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    uint8_t pad_value);
template Tensor Tensor::from_span<uint16_t>(
    ttsl::Span<const uint16_t> buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    uint16_t pad_value);
template Tensor Tensor::from_span<uint32_t>(
    ttsl::Span<const uint32_t> buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    uint32_t pad_value);
template Tensor Tensor::from_borrowed_data<float>(
    ttsl::Span<float> buffer,
    const tt::tt_metal::Shape& shape,
    tt::tt_metal::MemoryPin buffer_pin,
    const std::optional<Tile>& tile);
template Tensor Tensor::from_borrowed_data<bfloat16>(
    ttsl::Span<bfloat16> buffer,
    const tt::tt_metal::Shape& shape,
    tt::tt_metal::MemoryPin buffer_pin,
    const std::optional<Tile>& tile);
template Tensor Tensor::from_borrowed_data<int32_t>(
    ttsl::Span<int32_t> buffer,
    const tt::tt_metal::Shape& shape,
    tt::tt_metal::MemoryPin buffer_pin,
    const std::optional<Tile>& tile);
template Tensor Tensor::from_borrowed_data<int8_t>(
    ttsl::Span<int8_t> buffer,
    const tt::tt_metal::Shape& shape,
    tt::tt_metal::MemoryPin buffer_pin,
    const std::optional<Tile>& tile);
template Tensor Tensor::from_borrowed_data<uint8_t>(
    ttsl::Span<uint8_t> buffer,
    const tt::tt_metal::Shape& shape,
    tt::tt_metal::MemoryPin buffer_pin,
    const std::optional<Tile>& tile);
template Tensor Tensor::from_borrowed_data<uint16_t>(
    ttsl::Span<uint16_t> buffer,
    const tt::tt_metal::Shape& shape,
    tt::tt_metal::MemoryPin buffer_pin,
    const std::optional<Tile>& tile);
template Tensor Tensor::from_borrowed_data<uint32_t>(
    ttsl::Span<uint32_t> buffer,
    const tt::tt_metal::Shape& shape,
    tt::tt_metal::MemoryPin buffer_pin,
    const std::optional<Tile>& tile);
template Tensor Tensor::from_vector<bfloat16>(
    std::vector<bfloat16>&& buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    bfloat16 pad_value);
template Tensor Tensor::from_vector<float>(
    std::vector<float>&& buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    float pad_value);
template Tensor Tensor::from_vector<int32_t>(
    std::vector<int32_t>&& buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    int32_t pad_value);
template Tensor Tensor::from_vector<int8_t>(
    std::vector<int8_t>&& buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    int8_t pad_value);
template Tensor Tensor::from_vector<uint8_t>(
    std::vector<uint8_t>&& buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    uint8_t pad_value);
template Tensor Tensor::from_vector<uint16_t>(
    std::vector<uint16_t>&& buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    uint16_t pad_value);
template Tensor Tensor::from_vector<uint32_t>(
    std::vector<uint32_t>&& buffer,
    const TensorSpec& spec,
    tt::tt_metal::distributed::MeshDevice* device,
    std::optional<QueueId> cq_id,
    uint32_t pad_value);

template std::vector<float> Tensor::to_vector<float>(std::optional<QueueId> cq_id) const;
template std::vector<bfloat16> Tensor::to_vector<bfloat16>(std::optional<QueueId> cq_id) const;
template std::vector<int32_t> Tensor::to_vector<int32_t>(std::optional<QueueId> cq_id) const;
template std::vector<uint8_t> Tensor::to_vector<uint8_t>(std::optional<QueueId> cq_id) const;
template std::vector<uint16_t> Tensor::to_vector<uint16_t>(std::optional<QueueId> cq_id) const;
template std::vector<uint32_t> Tensor::to_vector<uint32_t>(std::optional<QueueId> cq_id) const;
template std::vector<int8_t> Tensor::to_vector<int8_t>(std::optional<QueueId> cq_id) const;

Tensor Tensor::to_device(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    ttsl::optional_reference<const tt::tt_metal::MemoryConfig> mem_config,
    std::optional<QueueId> cq_id) const {
    return tt::tt_metal::to_device(*this, mesh_device, mem_config, cq_id);
}

Tensor Tensor::cpu(bool blocking, std::optional<QueueId> cq_id) const { return ttnn::cpu(*this, blocking, cq_id); }

std::vector<Tensor> Tensor::cpu_shards(
    const std::vector<tt::tt_metal::distributed::MeshCoordinate>& coords,
    bool blocking,
    std::optional<QueueId> cq_id) const {
    return ttnn::cpu_shards(*this, coords, blocking, cq_id);
}

Tensor Tensor::extract_shard(const CoreCoord& core) const {
    ZoneScoped;
    const auto& buffer_page_mapping = *this->buffer()->get_buffer_page_mapping();
    auto core_id = buffer_page_mapping.core_to_core_id.at(core);
    return this->extract_shard(core_id);
}

Tensor Tensor::extract_shard(const uint32_t& core_id) const { return tensor_impl::extract_shard(*this, core_id); }

Tensor Tensor::to_layout(Layout target_layout) const { return tt::tt_metal::to_layout(*this, target_layout); }

std::string Tensor::write_to_string() const { return tensor_impl::to_string(*this); }

Tensor Tensor::pad(
    const tt::tt_metal::Shape& output_padded_shape,
    const tt::tt_metal::Shape& input_tensor_start,
    float pad_value) const {
    return ttnn::pad(*this, output_padded_shape, input_tensor_start, pad_value);
}

Tensor Tensor::unpad(
    const tt::tt_metal::Shape& output_tensor_start, const tt::tt_metal::Shape& output_tensor_end) const {
    return ttnn::unpad(*this, output_tensor_start, output_tensor_end);
}

Tensor Tensor::pad_to_tile(float pad_value) const { return ttnn::pad_to_tile(*this, pad_value); }

Tensor Tensor::unpad_from_tile(const tt::tt_metal::Shape& output_tensor_shape) const {
    return ttnn::unpad_from_tile(*this, output_tensor_shape);
}

bool Tensor::is_sharded() const { return ttnn::is_device_tensor(*this) ? this->memory_config().is_sharded() : false; }

uint32_t Tensor::element_size() const {
    switch (this->dtype()) {
        case DataType::BFLOAT16: return sizeof(bfloat16);
        case DataType::FLOAT32: return sizeof(float);
        case DataType::INT32: return sizeof(int32_t);
        case DataType::UINT32: return sizeof(uint32_t);
        case DataType::UINT16: return sizeof(uint16_t);
        case DataType::FP8_E4M3: return sizeof(float8_e4m3);
        case DataType::UINT8: return sizeof(uint8_t);
        case DataType::INT8: return sizeof(int8_t);
        case DataType::BFLOAT8_B:
        case DataType::BFLOAT4_B:
        case DataType::MXFP8_E4M3:
        case DataType::MXFP8_E5M2:
        case DataType::MXFP6_E2M3:
        case DataType::MXFP6_E3M2:
        case DataType::MXFP4:
        case DataType::MXINT8:
        case DataType::MXINT4:
        case DataType::MXINT2: return sizeof(std::byte);
        default: TT_THROW("Unsupported data type");
    }
}

Tensor Tensor::reshape(const tt::tt_metal::Shape& new_shape) const { return tt::tt_metal::view(*this, new_shape); }

Tensor Tensor::reshape(
    const tt::tt_metal::Shape& new_logical_shape, const tt::tt_metal::Shape& new_padded_shape) const {
    return tt::tt_metal::view(*this, new_logical_shape, new_padded_shape);
}

void Tensor::update_tensor_topology(const TensorTopology& tensor_topology) {
    tensor_attributes->update_tensor_topology(tensor_topology);
}

bool Tensor::is_allocated() const {
    auto output = std::visit(
        ttsl::overloaded{
            [](const DeviceStorage& storage) { return storage.is_allocated(); },
            [](const HostStorage&) { return true; },
        },
        tensor_attributes->get_storage());
    return output;
}

StorageType Tensor::storage_type() const {
    return std::visit(
        ttsl::overloaded{
            [](const HostStorage&) { return StorageType::HOST; },
            [](const DeviceStorage&) { return StorageType::DEVICE; },
        },
        tensor_attributes->get_storage());
}

tt::tt_metal::Shape Tensor::strides() const {
    auto s = tt::tt_metal::compute_strides(this->padded_shape());
    return tt::tt_metal::Shape(ttsl::SmallVector<uint32_t>(s.begin(), s.end()));
}

uint64_t Tensor::logical_volume() const { return logical_shape().volume(); }
uint64_t Tensor::physical_volume() const { return padded_shape().volume(); }

bool Tensor::is_scalar() const {
    const tt::tt_metal::Shape logical_shape = this->logical_shape();
    return logical_shape.rank() == 0 || logical_shape.volume() == 1;
}

// TODO #32045: Remove this function since IDs are assigned in the constructor.
Tensor set_tensor_id(const Tensor& tensor) {
    if (not tt::tt_metal::GraphTracker::instance().is_enabled()) {
        return tensor;
    }
    auto output = tensor;
    output.tensor_id = Tensor::next_tensor_id();
    return output;
};

const tt::tt_metal::Shape& Tensor::logical_shape() const {
    return this->tensor_attributes->get_tensor_spec().logical_shape();
}

const tt::tt_metal::Shape& Tensor::padded_shape() const {
    return this->tensor_attributes->get_tensor_spec().padded_shape();
}

DataType Tensor::dtype() const { return this->tensor_attributes->get_tensor_spec().tensor_layout().get_data_type(); }

Layout Tensor::layout() const { return this->tensor_attributes->get_tensor_spec().tensor_layout().get_layout(); }

const TensorSpec& Tensor::tensor_spec() const { return this->tensor_attributes->get_tensor_spec(); }

Buffer* Tensor::buffer() const { return device_storage().get_buffer(); }

const DeviceStorage& Tensor::device_storage() const& {
    const auto* device_storage = std::get_if<DeviceStorage>(&tensor_attributes->get_storage());
    TT_FATAL(device_storage != nullptr, "Expected Tensor with DeviceStorage, got {}", this->storage_type());
    return *device_storage;
}

DeviceStorage& Tensor::device_storage() & {
    auto* device_storage = std::get_if<DeviceStorage>(&tensor_attributes->get_storage());
    TT_FATAL(device_storage != nullptr, "Expected Tensor with DeviceStorage, got {}", this->storage_type());
    return *device_storage;
}

const HostStorage& Tensor::host_storage() const& {
    const auto* host_storage = std::get_if<HostStorage>(&tensor_attributes->get_storage());
    TT_FATAL(host_storage != nullptr, "Expected Tensor with HostStorage, got {}", this->storage_type());
    return *host_storage;
}

HostStorage& Tensor::host_storage() & {
    auto* host_storage = std::get_if<HostStorage>(&tensor_attributes->get_storage());
    TT_FATAL(host_storage != nullptr, "Expected Tensor with HostStorage, got {}", this->storage_type());
    return *host_storage;
}

const HostTensor& Tensor::host_tensor() const& {
    const auto* host_storage = std::get_if<HostStorage>(&tensor_attributes->get_storage());
    TT_FATAL(host_storage != nullptr, "Expected Tensor with HostStorage, got {}", this->storage_type());
    return host_storage->host_tensor();
}

const MeshTensor& Tensor::mesh_tensor() const& {
    const auto* mesh_storage = std::get_if<DeviceStorage>(&tensor_attributes->get_storage());
    TT_FATAL(mesh_storage != nullptr, "Expected Tensor with DeviceStorage, got {}", this->storage_type());
    return mesh_storage->get_mesh_tensor();
}

tt::tt_metal::distributed::MeshDevice* Tensor::device() const {
    if (storage_type() != StorageType::DEVICE || !is_allocated()) {
        return nullptr;
    }
    return device_storage().get_mesh_buffer().device();
}

const tt::tt_metal::distributed::MeshBuffer& Tensor::mesh_buffer() const { return device_storage().get_mesh_buffer(); }

const tt::tt_metal::MemoryConfig& Tensor::memory_config() const {
    return tensor_spec().tensor_layout().get_memory_config();
}

const std::optional<ShardSpec>& Tensor::shard_spec() const { return this->memory_config().shard_spec(); }

const std::optional<NdShardSpec>& Tensor::nd_shard_spec() const { return this->memory_config().nd_shard_spec(); }

const TensorTopology& Tensor::tensor_topology() const { return this->tensor_attributes->get_tensor_topology(); }

std::ostream& operator<<(std::ostream& os, const Tensor& tensor) {
    ttsl::reflection::operator<<(os, tensor);
    return os;
}

}  // namespace ttnn
