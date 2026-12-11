// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/shard_data_transfer.hpp>

#include <memory>
#include <utility>

#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/memory/buffer/shard_data_transfer.hpp>

namespace tt::tt_metal::experimental {

class ShardDataTransferHelper {
public:
    static void SetPinnedMemory(
        distributed::ShardDataTransfer& shard_data_transfer, std::shared_ptr<PinnedMemory> pinned_memory) {
        shard_data_transfer.pinned_memory_ = std::move(pinned_memory);
    }
    static const std::shared_ptr<PinnedMemory>& GetPinnedMemory(
        const distributed::ShardDataTransfer& shard_data_transfer) {
        return shard_data_transfer.pinned_memory_;
    }
    static void SetHostPageStride(distributed::ShardDataTransfer& shard_data_transfer, uint64_t host_page_stride) {
        shard_data_transfer.host_page_stride_ = host_page_stride;
    }
    static uint64_t GetHostPageStride(const distributed::ShardDataTransfer& shard_data_transfer) {
        return shard_data_transfer.host_page_stride_;
    }
};

void ShardDataTransferSetPinnedMemory(
    distributed::ShardDataTransfer& shard_data_transfer, std::shared_ptr<PinnedMemory> pinned_memory) {
    ShardDataTransferHelper::SetPinnedMemory(shard_data_transfer, std::move(pinned_memory));
}

const std::shared_ptr<PinnedMemory>& ShardDataTransferGetPinnedMemory(
    const distributed::ShardDataTransfer& shard_data_transfer) {
    return ShardDataTransferHelper::GetPinnedMemory(shard_data_transfer);
}

void ShardDataTransferSetHostPageStride(
    distributed::ShardDataTransfer& shard_data_transfer, uint64_t host_page_stride) {
    ShardDataTransferHelper::SetHostPageStride(shard_data_transfer, host_page_stride);
}

uint64_t ShardDataTransferGetHostPageStride(const distributed::ShardDataTransfer& shard_data_transfer) {
    return ShardDataTransferHelper::GetHostPageStride(shard_data_transfer);
}

}  // namespace tt::tt_metal::experimental
