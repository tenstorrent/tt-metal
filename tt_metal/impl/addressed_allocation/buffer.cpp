// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/addressed_allocation/buffer.hpp>

#include <utility>

#include <tt_stl/assert.hpp>

#include "impl/buffers/buffer_sharding_args_impl.hpp"

namespace tt::tt_metal::experimental::addressed_allocation {

BufferShardingArgs& set_allocation_address(BufferShardingArgs& args, DeviceAddr address) {
    TT_FATAL(
        args.impl().per_core_allocation_addresses_.empty(),
        "A buffer takes one address on every bank or one per core, not both");
    args.impl().allocation_address_ = address;
    return args;
}

std::optional<DeviceAddr> get_allocation_address(const BufferShardingArgs& args) {
    return args.impl().allocation_address_;
}

BufferShardingArgs& set_per_core_allocation_addresses(
    BufferShardingArgs& args, std::unordered_map<CoreCoord, DeviceAddr> addresses) {
    TT_FATAL(
        !args.impl().allocation_address_.has_value(),
        "A buffer takes one address on every bank or one per core, not both");
    args.impl().per_core_allocation_addresses_ = std::move(addresses);
    return args;
}

const std::unordered_map<CoreCoord, DeviceAddr>& get_per_core_allocation_addresses(const BufferShardingArgs& args) {
    return args.impl().per_core_allocation_addresses_;
}

}  // namespace tt::tt_metal::experimental::addressed_allocation
