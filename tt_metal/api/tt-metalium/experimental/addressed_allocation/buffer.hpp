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

// L1 and DRAM allocation at caller-given addresses, for a caller that lays out memory itself. A buffer whose sharding
// args carry addresses is allocated there, by MeshBuffer::create or by BufferImpl::create for a device's Buffer,
// instead of where first fit would put it. The range is the buffer's size per bank, rounded up as the allocator rounds
// it, and must be free: clear of every allocation first fit would avoid, and of those of every other allocator over the
// same chips (the chips' own and every MeshDevice spanning them), which first fit does not look at. Otherwise the
// allocation throws, naming what holds the range, and allocates nothing.
//
// Each range is checked and taken in one step, so threads that place at the same time through different MeshDevices
// over the same chips never get overlapping ones. A buffer without an address and a PrefetcherPipeSpace are not
// covered: either can still be put, then or later, over a range taken here through another allocator. So can the L1 of
// a sub-device manager loaded later on another MeshDevice or, for a per-core buffer, on any.
//
// A MeshDevice stops counting once its last reference is dropped, before its queues have drained. Don't drop one with
// work in flight while another thread allocates at given addresses over its chips.
//
// DRAM: interleaved or sharded, one address on every bank. The DRAM allocator keeps one range for all of a chip's
// banks, so the range is taken on every bank.
//
// The addresses must be multiples of the allocator's alignment and of the DRAM alignment. A buffer that is not
// allocated cannot take an address and throws: one of size 0, one whose allocation a graph capture hook skips, and
// one created at an address over memory it does not own.
//
// On a mesh several ranks co-own, each driving some of its devices, every co-owner makes the same MeshBuffer
// allocations in the same order, each with the same addresses or each with none. No co-owner may create MeshBuffers on
// that mesh from several threads at once. A MeshBuffer at given addresses is kept only if every co-owner asked for the
// same ones and placed it there; otherwise each of them throws. What one rank allocates on a single device (a device's
// Buffer, per_core_allocation::create_on_single_device, each shard of a KernelConfigBuffer) involves no other rank:
// only the rank that drives the device throws.
namespace tt::tt_metal::experimental::addressed_allocation {

// A lockstep L1 buffer or a DRAM buffer: one address on every bank the buffer spans, and on every device of a
// MeshBuffer.
BufferShardingArgs& set_allocation_address(BufferShardingArgs& args, DeviceAddr address);
std::optional<DeviceAddr> get_allocation_address(const BufferShardingArgs& args);

// A per-core buffer (per_core_allocation::set_per_core_allocation): each core of its shard grid to the address of its
// shard there, one for every core. A per-core MeshBuffer takes the same addresses on each of its devices; for addresses
// that differ per device, allocate each device's buffer on its own (per_core_allocation::create_on_single_device).
BufferShardingArgs& set_per_core_allocation_addresses(
    BufferShardingArgs& args, std::unordered_map<CoreCoord, DeviceAddr> addresses);
const std::unordered_map<CoreCoord, DeviceAddr>& get_per_core_allocation_addresses(const BufferShardingArgs& args);

}  // namespace tt::tt_metal::experimental::addressed_allocation
