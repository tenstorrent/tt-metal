// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// A per-MeshDevice cache of freed tensor buffers (DRAM interleaved), for eager code that allocates and frees an output
// buffer per operation. A tensor buffer handed out by allocate_device_buffer comes back here when its last reference
// goes, still allocated, and the next allocation of the same size and page size takes it instead of building a
// MeshBuffer and its Buffers and going through the allocator (and the free through it again).
//
// Off unless TT_METAL_MESH_BUFFER_CACHE_MB > 0 (the most bytes it holds). Bypassed while a trace exists or is captured,
// while graph tracking or allocation tracking is on, and for anything but DRAM interleaved buffers; an allocation that
// runs out of memory empties it and retries. The buffers it holds stay allocated (they count as used memory) until
// taken, the cache is cleared, or its MeshDevice closes. Thread-safe.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <tt-metalium/buffer_types.hpp>

namespace tt::tt_metal::distributed {

class MeshBuffer;
class MeshDeviceImpl;

class MeshBufferCache : public std::enable_shared_from_this<MeshBufferCache> {
public:
    struct Key {
        uint64_t size = 0;
        uint64_t page_size = 0;
        BufferType buffer_type = BufferType::DRAM;
        bool operator==(const Key&) const = default;
    };

    MeshBufferCache(MeshDeviceImpl& owner, size_t max_bytes) : owner_(owner), max_bytes_(max_bytes) {}

    bool enabled() const { return max_bytes_ > 0; }
    // Whether buffers may go in or out now: not while a trace exists or is captured, nor while graph tracking
    // (capture, hooks) or allocation tracking is on, which must see every allocation and free.
    bool usable() const;

    // A freed buffer of this key, wrapped so it comes back here when its last reference goes; nullptr if none.
    std::shared_ptr<MeshBuffer> take(const Key& key);
    // `buffer` (just allocated, its only owner) wrapped so it comes back here when its last reference goes.
    std::shared_ptr<MeshBuffer> wrap(std::shared_ptr<MeshBuffer> buffer, const Key& key);
    // Frees every buffer it holds.
    void clear();
    // The device is closing: frees every buffer and takes none from now on (buffers freed later go to the allocator).
    void shutdown();

private:
    // Takes back an allocated buffer; false (the caller frees it) when full or it is no longer allocated.
    bool give(std::shared_ptr<MeshBuffer>& buffer, const Key& key);

    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            return std::hash<uint64_t>{}(k.size * 1000003ULL ^ k.page_size * 31ULL ^ static_cast<uint64_t>(k.buffer_type));
        }
    };

    MeshDeviceImpl& owner_;
    const size_t max_bytes_;
    std::atomic<bool> closed_{false};
    std::mutex mutex_;
    size_t bytes_ = 0;
    std::unordered_map<Key, std::vector<std::shared_ptr<MeshBuffer>>, KeyHash> free_;
};

}  // namespace tt::tt_metal::distributed
