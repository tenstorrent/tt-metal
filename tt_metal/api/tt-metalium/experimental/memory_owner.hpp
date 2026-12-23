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

class MemoryOwnerGuard {
public:
    explicit MemoryOwnerGuard(std::string_view owner);
    // Restores the owner set when the guard was made; never throws.
    ~MemoryOwnerGuard();
    MemoryOwnerGuard(const MemoryOwnerGuard&) = delete;
    MemoryOwnerGuard& operator=(const MemoryOwnerGuard&) = delete;
    MemoryOwnerGuard(MemoryOwnerGuard&&) = delete;
    MemoryOwnerGuard& operator=(MemoryOwnerGuard&&) = delete;

private:
    std::uint64_t scope_id_;
};

struct MemoryUsageByOwner {
    std::string owner;  // empty: allocated while no owner was set
    BufferType buffer_type{};
    std::size_t num_buffers = 0;
    // Sum of the buffers' sizes over all banks.
    std::uint64_t total_bytes = 0;
    // The owner's largest footprint in any one bank: per core for L1, per channel for DRAM. A lockstep buffer
    // reserves its address range in every bank, so this is what the owner takes from every other user of the bank.
    std::uint64_t bytes_per_bank = 0;
};

// Live buffers of the mesh device's allocators (the global allocator, those of the active sub-device manager, and each
// local chip's own allocator, which holds per-core L1 buffers), one entry per owner and buffer type, sorted by owner
// then buffer type. A per-core mesh buffer has one buffer per chip; it counts once, like a lockstep mesh buffer.
std::vector<MemoryUsageByOwner> get_memory_usage_by_owner(const distributed::MeshDevice& mesh_device);

}  // namespace tt::tt_metal::experimental
