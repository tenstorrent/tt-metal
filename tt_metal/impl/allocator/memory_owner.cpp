// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/experimental/memory_owner.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/indestructible.hpp>

#include "impl/allocator/allocator.hpp"
#include "impl/buffers/buffer_impl.hpp"

namespace tt::tt_metal {

namespace {

// Owner names are interned once per process; id 0 is "no owner".
struct MemoryOwnerRegistry {
    std::mutex mutex;
    std::vector<std::string> names{std::string{}};
    std::unordered_map<std::string, uint32_t> ids{{std::string{}, 0}};
};

MemoryOwnerRegistry& memory_owner_registry() {
    static ttsl::Indestructible<MemoryOwnerRegistry> registry;
    return registry.get();
}

struct MemoryOwnerScope {
    uint32_t owner_id;
    uint64_t scope_id;
};
thread_local std::vector<MemoryOwnerScope> memory_owner_stack;
// Process-wide: a scope id popped on another thread must not match a scope that thread opened itself.
std::atomic<uint64_t> next_memory_owner_scope_id{1};

enum class CloseResult { Closed, Interleaved, NotOpen };

// Closes `scope_id` and every scope opened after it on this thread, restoring the owner set before it.
CloseResult close_memory_owner_scope(uint64_t scope_id, std::string* interleaved_owner) {
    auto& stack = memory_owner_stack;
    if (!stack.empty() && stack.back().scope_id == scope_id) {
        stack.pop_back();
        return CloseResult::Closed;
    }
    const auto it = std::find_if(
        stack.begin(), stack.end(), [scope_id](const MemoryOwnerScope& scope) { return scope.scope_id == scope_id; });
    if (it == stack.end()) {
        return CloseResult::NotOpen;
    }
    if (interleaved_owner != nullptr) {
        *interleaved_owner = memory_owner_name(stack.back().owner_id);
    }
    stack.erase(it, stack.end());
    return CloseResult::Interleaved;
}

}  // namespace

uint32_t current_memory_owner_id() { return memory_owner_stack.empty() ? 0 : memory_owner_stack.back().owner_id; }

std::string memory_owner_name(uint32_t owner_id) {
    auto& registry = memory_owner_registry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    TT_ASSERT(owner_id < registry.names.size(), "Unknown memory owner id {}", owner_id);
    return registry.names.at(owner_id);
}

void AllocatorImpl::accumulate_memory_usage_by_owner(MemoryUsageAccumulator& usage) const {
    std::lock_guard<std::mutex> lock(mutex_);
    // Per-core bytes are summed per allocator (one chip) and then the largest core is kept.
    std::map<std::pair<uint32_t, BufferType>, std::unordered_map<CoreCoord, DeviceAddr>> per_core_bytes;
    for (const Buffer* buffer : allocated_buffers_) {
        const auto owner_it = buffer_owners_.find(buffer);
        const uint32_t owner_id = owner_it == buffer_owners_.end() ? 0 : owner_it->second;
        const std::pair<uint32_t, BufferType> key{owner_id, buffer->buffer_type()};
        auto& entry = usage.entries[key];
        const DeviceAddr size_per_bank = buffer->aligned_size_per_bank();
        const bool per_core = buffer->impl().per_core_allocation_;
        if (per_core) {
            // Per-core buffers occupy only their own cores, each at its own address.
            auto& cores = per_core_bytes[key];
            for (const auto& [core, address] : buffer->impl().per_core_addresses_) {
                cores[core] += size_per_bank;
            }
        }
        // The chips' buffers of a per-core mesh buffer share its unique id: count it once.
        if (!usage.counted_buffer_ids.insert(buffer->unique_id()).second) {
            continue;
        }
        entry.num_buffers++;
        entry.total_bytes += buffer->aligned_size();
        if (!per_core) {
            // A lockstep buffer reserves its address range in every bank.
            entry.lockstep_bytes_per_bank += size_per_bank;
        }
    }
    for (const auto& [key, cores] : per_core_bytes) {
        auto& entry = usage.entries[key];
        for (const auto& [core, bytes] : cores) {
            entry.largest_per_core_bytes = std::max(entry.largest_per_core_bytes, bytes);
        }
    }
}

namespace experimental {

uint64_t push_memory_owner(std::string_view owner) {
    auto& registry = memory_owner_registry();
    uint32_t owner_id = 0;
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto [it, inserted] =
            registry.ids.try_emplace(std::string(owner), static_cast<uint32_t>(registry.names.size()));
        if (inserted) {
            registry.names.emplace_back(owner);
        }
        owner_id = it->second;
    }
    const uint64_t scope_id = next_memory_owner_scope_id.fetch_add(1, std::memory_order_relaxed);
    memory_owner_stack.push_back({owner_id, scope_id});
    return scope_id;
}

void pop_memory_owner(uint64_t scope_id) {
    std::string interleaved_owner;
    switch (close_memory_owner_scope(scope_id, &interleaved_owner)) {
        case CloseResult::Closed: return;
        case CloseResult::Interleaved:
            TT_THROW(
                "A memory owner scope closed while a scope opened after it on this thread (owner '{}') was still open; "
                "both are now closed. The owner belongs to the thread, so a scope must not span an await or anything "
                "else that lets other code on this thread open its own scope: buffers allocated in between went to the "
                "wrong owner.",
                interleaved_owner);
        case CloseResult::NotOpen:
            TT_THROW(
                "Memory owner scope {} is not open on this thread: an enclosing scope closed before it and closed it "
                "too, or it was opened on another thread.",
                scope_id);
    }
}

MemoryOwnerGuard::MemoryOwnerGuard(std::string_view owner) : scope_id_(push_memory_owner(owner)) {}

MemoryOwnerGuard::~MemoryOwnerGuard() {
    // A C++ scope closes after every scope opened inside it, unless code inside called pop_memory_owner out of order.
    // Restore the owner either way; a destructor must not throw.
    close_memory_owner_scope(scope_id_, nullptr);
}

std::string current_memory_owner() { return memory_owner_name(current_memory_owner_id()); }

std::vector<MemoryUsageByOwner> memory_usage_by_owner(const std::vector<AllocatorImpl*>& allocators) {
    AllocatorImpl::MemoryUsageAccumulator usage;
    for (const auto* allocator : allocators) {
        allocator->accumulate_memory_usage_by_owner(usage);
    }
    std::vector<MemoryUsageByOwner> result;
    result.reserve(usage.entries.size());
    for (const auto& [key, entry] : usage.entries) {
        result.push_back(MemoryUsageByOwner{
            .owner = memory_owner_name(key.first),
            .buffer_type = key.second,
            .num_buffers = entry.num_buffers,
            .total_bytes = entry.total_bytes,
            .bytes_per_bank = entry.lockstep_bytes_per_bank + entry.largest_per_core_bytes,
        });
    }
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
        return std::tie(a.owner, a.buffer_type) < std::tie(b.owner, b.buffer_type);
    });
    return result;
}

}  // namespace experimental

}  // namespace tt::tt_metal
