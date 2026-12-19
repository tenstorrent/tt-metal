// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <unordered_map>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>

// Experimental and subject to change: this header carries no API-stability guarantee.

// L1 allocation at caller-given addresses, for a caller that lays out L1 itself. A buffer whose sharding args carry
// addresses is allocated there by Buffer::create and MeshBuffer::create instead of where first fit would put it. The
// range is the buffer's size per bank, rounded up as the allocator rounds it, and must be free: clear of every
// allocation first fit would avoid, including, in HYBRID mode, per-core allocations it would overlap and, for a
// MeshBuffer, allocations on any of its devices. Otherwise the allocation throws, naming what holds the range, and
// allocates nothing.
//
// The addresses must be multiples of the allocator's alignment and of the DRAM alignment. L1 only. A buffer that is
// not allocated cannot take an address and throws: one of size 0, one whose allocation a graph capture hook skips, and
// one created at an address over memory it does not own, unless that is the address its sharding args carry.
namespace tt::tt_metal::experimental::addressed_allocation {

// A lockstep buffer: one address on every bank the buffer spans, and on every device of a MeshBuffer.
BufferShardingArgs& set_allocation_address(BufferShardingArgs& args, DeviceAddr address);
std::optional<DeviceAddr> get_allocation_address(const BufferShardingArgs& args);

// A per-core buffer (per_core_allocation::set_per_core_allocation): each core of its shard grid to the address of its
// shard there, one for every core. A per-core MeshBuffer takes the same addresses on each of its devices; for addresses
// that differ per device, allocate each device's buffer on its own (per_core_allocation::create_on_single_device).
BufferShardingArgs& set_per_core_allocation_addresses(
    BufferShardingArgs& args, std::unordered_map<CoreCoord, DeviceAddr> addresses);
const std::unordered_map<CoreCoord, DeviceAddr>& get_per_core_allocation_addresses(const BufferShardingArgs& args);

}  // namespace tt::tt_metal::experimental::addressed_allocation
