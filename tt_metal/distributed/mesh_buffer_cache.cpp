// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/distributed/mesh_buffer_cache.hpp"

#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/experimental/mesh_buffer_cache.hpp>

#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "impl/allocator/allocator.hpp"
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>

namespace tt::tt_metal::distributed {

namespace {
// Each slot keeps the buffer's original shared_ptr (its only owner) and hands out an aliasing one whose last
// release gives the buffer back to the cache, or frees it when the cache is gone or full.
struct Slot {
    std::weak_ptr<MeshBufferCache> cache;
    std::shared_ptr<MeshBuffer> buffer;
    MeshBufferCache::Key key;
};
}  // namespace

bool MeshBufferCache::usable() const {
    if (closed_.load(std::memory_order_acquire) || GraphTracker::instance().is_enabled() ||
        GraphTracker::instance().get_hook() != nullptr || trace_allocation_tracking_enabled() ||
        owner_.allocator_impl()->allocations_unsafe()) {
        return false;
    }
    // No trace being captured on any command queue (queues by id: the calling thread's current queue costs a lookup
    // through the context on every tensor).
    for (uint8_t cq_id = 0; cq_id < owner_.num_hw_cqs(); ++cq_id) {
        if (owner_.mesh_command_queue(cq_id).trace_id().has_value()) {
            return false;
        }
    }
    return true;
}

std::shared_ptr<MeshBuffer> MeshBufferCache::wrap(std::shared_ptr<MeshBuffer> buffer, const Key& key) {
    auto* slot = new Slot{weak_from_this(), std::move(buffer), key};
    MeshBuffer* raw = slot->buffer.get();
    return std::shared_ptr<MeshBuffer>(raw, [slot](MeshBuffer*) {
        if (auto cache = slot->cache.lock()) {
            cache->give(slot->buffer, slot->key);
        }
        delete slot;  // frees the buffer unless give() took it
    });
}

std::shared_ptr<MeshBuffer> MeshBufferCache::take(const Key& key) {
    std::shared_ptr<MeshBuffer> buffer;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = free_.find(key);
        if (it == free_.end() || it->second.empty()) {
            return nullptr;
        }
        buffer = std::move(it->second.back());
        it->second.pop_back();
        bytes_ -= key.size;
    }
    return wrap(std::move(buffer), key);
}

bool MeshBufferCache::give(std::shared_ptr<MeshBuffer>& buffer, const Key& key) {
    if (buffer == nullptr || buffer.use_count() != 1 || !buffer->is_allocated() || !usable()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (bytes_ + key.size > max_bytes_) {
        return false;
    }
    bytes_ += key.size;
    free_[key].push_back(std::move(buffer));
    return true;
}

void MeshBufferCache::shutdown() {
    closed_.store(true, std::memory_order_release);
    clear();
}

void MeshBufferCache::clear() {
    std::unordered_map<Key, std::vector<std::shared_ptr<MeshBuffer>>, KeyHash> drop;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        drop.swap(free_);
        bytes_ = 0;
    }
    // the buffers are freed here, outside the lock
}

}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal::experimental {

void ClearMeshBufferCache(distributed::MeshDevice& mesh_device) {
    if (auto* cache = mesh_device.impl().buffer_cache()) {
        cache->clear();
    }
}

}  // namespace tt::tt_metal::experimental
