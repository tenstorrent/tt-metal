// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal::experimental {
class PinnedMemory;
class ShardDataTransferHelper;
}  // namespace tt::tt_metal::experimental

namespace tt::tt_metal::distributed {

// Specifies host data to be written to or read from a MeshBuffer shard.
class ShardDataTransfer {
private:
    MeshCoordinate shard_coord_;
    // TODO: consider making host data const when it's only read from.
    void* host_data_ = nullptr;
    std::optional<BufferRegion> region_;
    uint64_t host_page_stride_ = 0;
    std::shared_ptr<experimental::PinnedMemory> pinned_memory_ = nullptr;
    friend class experimental::ShardDataTransferHelper;

public:
    explicit ShardDataTransfer(const MeshCoordinate& shard_coord) : shard_coord_(shard_coord) {}

    MeshCoordinate shard_coord() const { return shard_coord_; }
    void* host_data() const { return host_data_; }
    std::optional<BufferRegion> region() const { return region_; }
    uint64_t host_page_stride() const { return host_page_stride_; }

    ShardDataTransfer& shard_coord(const MeshCoordinate& shard_coord) {
        shard_coord_ = shard_coord;
        return *this;
    }
    ShardDataTransfer& host_data(void* host_data) {
        host_data_ = host_data;
        return *this;
    }
    ShardDataTransfer& region(std::optional<BufferRegion> region) {
        region_ = region;
        return *this;
    }
    // Bytes from the start of one page to the next in host_data; 0 means the pages are contiguous. Only for unpinned
    // writes to interleaved buffers through fast dispatch, which then copy each page through the command queue.
    ShardDataTransfer& host_page_stride(uint64_t host_page_stride) {
        host_page_stride_ = host_page_stride;
        return *this;
    }
};

}  // namespace tt::tt_metal::distributed
