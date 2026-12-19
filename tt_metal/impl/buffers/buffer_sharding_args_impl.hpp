// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/memory/buffer/buffer.hpp>

#include <optional>
#include <unordered_map>

namespace tt::tt_metal {

class BufferShardingArgsImpl {
public:
    BufferShardingArgsImpl() = default;
    BufferShardingArgsImpl(
        std::optional<BufferDistributionSpec> buffer_distribution_spec,
        std::optional<ShardSpecBuffer> shard_spec,
        TensorMemoryLayout buffer_layout,
        bool per_core_allocation = false,
        bool range_lockstep_allocation = false) :
        buffer_distribution_spec_(std::move(buffer_distribution_spec)),
        shard_spec_(std::move(shard_spec)),
        buffer_layout_(buffer_layout),
        per_core_allocation_(per_core_allocation),
        range_lockstep_allocation_(range_lockstep_allocation) {}

    std::optional<BufferDistributionSpec> buffer_distribution_spec_;
    std::optional<ShardSpecBuffer> shard_spec_;
    TensorMemoryLayout buffer_layout_ = TensorMemoryLayout::INTERLEAVED;
    bool per_core_allocation_ = false;
    bool range_lockstep_allocation_ = false;
    // Where to allocate instead of first fit (experimental/addressed_allocation/buffer.hpp).
    std::optional<DeviceAddr> allocation_address_;
    std::unordered_map<CoreCoord, DeviceAddr> per_core_allocation_addresses_;
};

}  // namespace tt::tt_metal
