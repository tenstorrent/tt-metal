// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tt::tt_metal::distributed {
class ShardDataTransfer;
}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal::experimental {

// Bytes from the start of one page to the next in the transfer's host data; 0 (the default) means the pages are
// contiguous. Only for unpinned writes to interleaved buffers through fast dispatch, which then copy each page through
// the command queue. The stride must be at least the page size, and each page must fit one prefetch command.
void ShardDataTransferSetHostPageStride(distributed::ShardDataTransfer& shard_data_transfer, uint64_t host_page_stride);
uint64_t ShardDataTransferGetHostPageStride(const distributed::ShardDataTransfer& shard_data_transfer);

}  // namespace tt::tt_metal::experimental
