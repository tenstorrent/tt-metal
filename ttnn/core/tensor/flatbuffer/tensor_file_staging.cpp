// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tensor/flatbuffer/tensor_file_staging.hpp"

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <flatbuffers/verifier.h>

#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/memory/buffer/distributed_host_buffer.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include <tt-metalium/memory/utils/memory_pin.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

#include "tensor/flatbuffer/tensor_flatbuffer.hpp"
#include "tensor/flatbuffer/tensor_spec_flatbuffer.hpp"

namespace ttnn {
namespace {

// Below this the upload copies rather than pins (tt_metal's k_pin_write_threshold_bytes), and reading into a staging
// buffer would add a second copy, so smaller tensors keep the mapped path.
constexpr uint64_t k_min_staged_bytes = 32ull << 20;

// Staging buffers stay allocated and pinned for as long as the device is open, so bound what one device may hold.
constexpr uint64_t k_max_staged_bytes = 512ull << 20;

constexpr size_t k_staging_alignment = 4096;

// One pread covers at most this much, so a single large shard is still read by several threads.
constexpr uint64_t k_max_read_chunk_bytes = 8ull << 20;

constexpr size_t k_reader_threads = 32;

// Threads that each run their share of a batch of reads, then wait for the next batch.
class ReaderPool {
public:
    explicit ReaderPool(size_t num_threads) {
        for (size_t i = 0; i < num_threads; i++) {
            threads_.emplace_back([this, i] { run(i); });
        }
    }

    size_t size() const { return threads_.size(); }

    // Runs `job(thread_index)` on every thread and returns when all of them have finished. Rethrows the first
    // exception a thread's share threw, once every thread is done.
    void run_all(const std::function<void(size_t)>& job) {
        // Loads onto different devices share these threads, so their batches take turns.
        std::lock_guard batch_lock(batch_mutex_);
        std::unique_lock lock(mutex_);
        job_ = &job;
        remaining_ = threads_.size();
        error_ = nullptr;
        generation_++;
        work_cv_.notify_all();
        done_cv_.wait(lock, [this] { return remaining_ == 0; });
        job_ = nullptr;
        if (error_) {
            std::rethrow_exception(std::exchange(error_, nullptr));
        }
    }

private:
    void run(size_t index) {
        uint64_t seen = 0;
        while (true) {
            const std::function<void(size_t)>* job = nullptr;
            {
                std::unique_lock lock(mutex_);
                work_cv_.wait(lock, [&] { return generation_ != seen; });
                seen = generation_;
                job = job_;
            }
            std::exception_ptr error;
            try {
                (*job)(index);
            } catch (...) {
                error = std::current_exception();
            }
            std::lock_guard lock(mutex_);
            if (error && !error_) {
                error_ = error;
            }
            if (--remaining_ == 0) {
                done_cv_.notify_one();
            }
        }
    }

    std::vector<std::thread> threads_;
    std::mutex batch_mutex_;
    std::mutex mutex_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    const std::function<void(size_t)>* job_ = nullptr;
    size_t remaining_ = 0;
    uint64_t generation_ = 0;
    std::exception_ptr error_;
};

// Host memory for one shard. `typed_buffer` keeps the memory's pin alive, so the pin cache keeps its pin of this
// memory, and is rebuilt only when the shard's size or data type changes.
struct StagingSlot {
    std::shared_ptr<std::byte> memory;
    uint64_t capacity = 0;
    std::optional<tt::tt_metal::HostBuffer> typed_buffer;
    tt::tt_metal::DataType data_type = tt::tt_metal::DataType::INVALID;
    uint64_t size = 0;
};

// Staging memory for one device. Loads onto the device take `mutex` for their whole duration, because a load reuses
// the slots of the previous one.
struct DeviceStaging {
    std::mutex mutex;
    std::vector<StagingSlot> slots;
};

// The pools and the readers live for the whole process and are never destroyed: freeing pinned memory releases its
// entry in the pin cache, which may already be gone during static destruction. Their memory is freed only on request,
// by release_tensor_file_staging.
struct StagingPools {
    std::mutex mutex;
    std::unordered_map<int, std::unique_ptr<DeviceStaging>> by_device;
};

StagingPools& staging_pools() {
    static auto* pools = new StagingPools();
    return *pools;
}

DeviceStaging& staging_for(const tt::tt_metal::distributed::MeshDevice& device) {
    auto& pools = staging_pools();
    std::lock_guard lock(pools.mutex);
    auto& pool = pools.by_device[device.id()];
    if (pool == nullptr) {
        pool = std::make_unique<DeviceStaging>();
    }
    return *pool;
}

ReaderPool& reader_pool() {
    static auto* pool = new ReaderPool(k_reader_threads);
    return *pool;
}

void pread_fully(int fd, std::byte* dst, uint64_t size, uint64_t offset, std::string_view file_name) {
    while (size > 0) {
        const ssize_t n = pread(fd, dst, size, static_cast<off_t>(offset));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        TT_FATAL(n > 0, "Reading \"{}\" at offset {} failed: {}", file_name, offset, n < 0 ? strerror(errno) : "EOF");
        dst += n;
        size -= n;
        offset += n;
    }
}

uint64_t staging_capacity(uint64_t size) {
    return (size + k_staging_alignment - 1) / k_staging_alignment * k_staging_alignment;
}

void ensure_capacity(StagingSlot& slot, uint64_t size) {
    if (slot.capacity >= size) {
        return;
    }
    const uint64_t capacity = staging_capacity(size);
    void* raw = std::aligned_alloc(k_staging_alignment, capacity);
    TT_FATAL(raw != nullptr, "Failed to allocate {} bytes of tensor staging memory", capacity);
    slot.memory = std::shared_ptr<std::byte>(static_cast<std::byte*>(raw), std::free);
    slot.capacity = capacity;
    slot.typed_buffer.reset();
}

struct ReadChunk {
    std::byte* dst;
    uint64_t size;
    uint64_t file_offset;
};

}  // namespace

std::optional<Tensor> load_tensor_file_staged(
    int fd, size_t file_size, std::string_view file_name, tt::tt_metal::distributed::MeshDevice* device) {
    TT_FATAL(device != nullptr, "Staged tensor loads need a device");
    const auto params = tt::tt_metal::experimental::GetMemoryPinningParameters(*device);
    if (params.max_pins == 0 || !params.can_map_to_noc) {
        return std::nullopt;
    }

    uint64_t header_size = 0;
    pread_fully(fd, reinterpret_cast<std::byte*>(&header_size), sizeof(header_size), 0, file_name);
    TT_FATAL(
        sizeof(header_size) + header_size <= file_size,
        "Tensor file \"{}\" is truncated or corrupt (header_size={}, file_size={})",
        file_name,
        header_size,
        file_size);
    TT_FATAL(
        header_size < flatbuffers::Verifier::Options().max_size,
        "Tensor header size is too large; this most likely indicates data corruption.");
    std::vector<uint8_t> header(header_size);
    pread_fully(fd, reinterpret_cast<std::byte*>(header.data()), header_size, sizeof(header_size), file_name);
    flatbuffers::Verifier verifier(header.data(), header.size());
    TT_FATAL(
        ttnn::flatbuffer::VerifyTensorBuffer(verifier),
        "Cannot validate tensor data; this most likely indicates data corruption.");
    const auto* fb_tensor = ttnn::flatbuffer::GetTensor(header.data());

    const uint64_t data_offset = sizeof(header_size) + header_size;
    const uint64_t data_size = file_size - data_offset;
    const auto extents = shard_extents(fb_tensor, data_size);
    // A file that holds other hosts' shards keeps the mapped path, which reads only the shards this host uploads.
    // A single shard is replicated to every device, so it is always needed.
    // Locality comes from the per-device view because the local coordinate range throws on a host with no devices
    // in the mesh and covers remote devices when the local ones do not form a rectangle.
    if (extents.size() > 1) {
        const auto& view = device->get_view();
        const auto locality = tt::tt_metal::DistributedHostBuffer::create(view);
        for (const auto* shard : *fb_tensor->shards()) {
            const auto* fb_coord = shard->mesh_coordinate();
            if (fb_coord == nullptr) {
                return std::nullopt;
            }
            const tt::tt_metal::distributed::MeshCoordinate coord(
                std::vector<uint32_t>(fb_coord->values()->begin(), fb_coord->values()->end()));
            if (coord.dims() != view.shape().dims() || !view.contains(coord) || !locality.is_local(coord)) {
                return std::nullopt;
            }
        }
    }
    uint64_t staged_bytes = 0;
    uint64_t needed_capacity = 0;
    for (const auto& extent : extents) {
        staged_bytes += extent.size;
        needed_capacity += staging_capacity(extent.size);
    }
    if (staged_bytes <= k_min_staged_bytes || needed_capacity > k_max_staged_bytes) {
        return std::nullopt;
    }

    log_debug(tt::LogMetal, "Staging {} bytes in {} shards from \"{}\"", staged_bytes, extents.size(), file_name);
    auto& staging = staging_for(*device);
    std::lock_guard lock(staging.mutex);
    // Slots beyond this load's shards, and buffers larger than its shards need, would otherwise stay allocated and
    // could add up past k_max_staged_bytes. Larger buffers are kept while they fit, so same-sized loads keep their pins.
    staging.slots.resize(extents.size());
    uint64_t retained_capacity = 0;
    for (size_t i = 0; i < extents.size(); i++) {
        retained_capacity += std::max(staging.slots[i].capacity, staging_capacity(extents[i].size));
    }
    if (retained_capacity > k_max_staged_bytes) {
        for (size_t i = 0; i < extents.size(); i++) {
            if (staging.slots[i].capacity > staging_capacity(extents[i].size)) {
                staging.slots[i] = StagingSlot{};
            }
        }
    }

    auto& readers = reader_pool();
    const uint64_t chunk_bytes = std::clamp<uint64_t>(
        (staged_bytes / readers.size() + k_staging_alignment - 1) / k_staging_alignment * k_staging_alignment,
        k_staging_alignment,
        k_max_read_chunk_bytes);
    std::vector<ReadChunk> chunks;
    for (size_t i = 0; i < extents.size(); i++) {
        auto& slot = staging.slots[i];
        ensure_capacity(slot, extents[i].size);
        for (uint64_t done = 0; done < extents[i].size; done += chunk_bytes) {
            chunks.push_back(ReadChunk{
                .dst = slot.memory.get() + done,
                .size = std::min(chunk_bytes, extents[i].size - done),
                .file_offset = data_offset + extents[i].offset + done});
        }
    }
    const std::function<void(size_t)> read_share = [&](size_t thread_index) {
        for (size_t c = thread_index; c < chunks.size(); c += readers.size()) {
            pread_fully(fd, chunks[c].dst, chunks[c].size, chunks[c].file_offset, file_name);
        }
    };
    readers.run_all(read_share);

    const auto spec = ttnn::from_flatbuffer(fb_tensor->tensor_spec());
    Tensor tensor = from_flatbuffer(fb_tensor, data_size, [&](size_t index, const FlatbufferShardExtent& extent) {
        auto& slot = staging.slots[index];
        if (!slot.typed_buffer.has_value() || slot.data_type != spec.data_type() || slot.size != extent.size) {
            slot.typed_buffer = create_host_buffer_from_bytes(
                extent.size,
                spec,
                ttsl::Span<std::byte>(slot.memory.get(), extent.size),
                tt::tt_metal::MemoryPin(std::shared_ptr<void>(slot.memory)));
            slot.data_type = spec.data_type();
            slot.size = extent.size;
        }
        return *slot.typed_buffer;
    });

    // The upload either pins the staging memory and blocks until the devices have read it, or copies it before
    // returning, so the slots are free for the next load once this returns.
    return tensor.to_device(device, tensor.tensor_spec().memory_config());
}

void release_tensor_file_staging(const tt::tt_metal::distributed::MeshDevice& device) {
    DeviceStaging* staging = nullptr;
    {
        auto& pools = staging_pools();
        std::lock_guard lock(pools.mutex);
        const auto it = pools.by_device.find(device.id());
        if (it == pools.by_device.end()) {
            return;
        }
        staging = it->second.get();
    }
    // A load holds this lock until its upload is done with the slots, so none is in use once it is taken. Dropping
    // the last reference to a slot's memory also drops its pin cache entries before the memory is freed.
    std::lock_guard lock(staging->mutex);
    std::vector<StagingSlot>().swap(staging->slots);
}

}  // namespace ttnn
