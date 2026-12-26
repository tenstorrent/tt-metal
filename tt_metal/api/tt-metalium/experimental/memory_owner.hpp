// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <tt-metalium/memory/buffer/buffer_types.hpp>

namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal::experimental {

// Experimental memory attribution for several independent workloads (for example models) sharing one device in one
// process. Device buffers allocated on this thread while an owner is set are attributed to that owner; the innermost
// owner wins and an empty name means "no owner". Attribution is recorded when a buffer is allocated and dropped when
// it is freed. With no owner set, the cost is one thread-local read per allocation.
//
// The owner belongs to the thread. Scopes on a thread must close in the reverse order they opened, so a scope must not
// span anything that lets other code on the same thread open its own scope in between (an asyncio await, a coroutine
// suspension): buffers allocated meanwhile would go to the wrong owner.

// Opens a scope that attributes this thread's allocations to `owner`. Returns the scope's id, unique in the process,
// for pop_memory_owner.
std::uint64_t push_memory_owner(std::string_view owner);
// Closes the scope, restoring the owner that was set when it opened. Throws if the scopes on this thread interleaved:
// when another scope opened after this one is still open (it is closed too), or when this one is not open on this
// thread (it already closed, or another thread opened it).
void pop_memory_owner(std::uint64_t scope_id);
std::string current_memory_owner();

struct MemoryUsageByOwner {
    std::string owner;  // empty: allocated while no owner was set
    BufferType buffer_type{};
    std::size_t num_buffers = 0;
    // Sum of the buffers' sizes over all banks. A mesh buffer counts with its size on one chip.
    std::uint64_t total_bytes = 0;
    // An upper bound on the owner's largest footprint in any one bank: per core for L1, per channel for DRAM. It
    // counts what the allocator reserves, each buffer's per-bank size rounded up to the DRAM alignment, so a small L1
    // buffer counts more than its size. A lockstep buffer reserves its address range in every bank, so this is what
    // the owner takes from every other user of the bank.
    // Each allocator's busiest bank is found separately. Sub-device allocators cover disjoint cores and chips are
    // separate, so the busiest sub-device allocator and the busiest chip allocator count, and are added to the global
    // allocator's busiest bank. When those are different banks, the sum is more than any one bank holds.
    // Only buffers count, not persistent L1 (which experimental_get_l1_occupied_ranges includes) or circular buffers.
    std::uint64_t bytes_per_bank = 0;
};

// Live buffers of the mesh device's allocators (the global allocator, those of the active sub-device manager, and each
// local chip's own allocator, which holds per-core L1 buffers), one entry per owner and buffer type, sorted by owner
// then buffer type. A per-core mesh buffer has one buffer per chip; it counts once, like a lockstep mesh buffer.
//
// A mesh and its submeshes share the chips' allocators, but each has its own global and sub-device allocators. So on
// a submesh, or on a mesh with submeshes, this includes the per-core buffers that the other meshes allocated on the
// same chips, but not their lockstep buffers.
std::vector<MemoryUsageByOwner> get_memory_usage_by_owner(const distributed::MeshDevice& mesh_device);

}  // namespace tt::tt_metal::experimental
