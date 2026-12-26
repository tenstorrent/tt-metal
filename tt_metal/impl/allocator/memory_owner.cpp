// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/experimental/memory_owner.hpp>
#include <tt_stl/assert.hpp>

#include "impl/allocator/allocator.hpp"
#include "impl/buffers/buffer_impl.hpp"

namespace tt::tt_metal {

namespace {

struct MemoryOwnerScope {
    // Null for an empty name, which means no owner.
    std::shared_ptr<const std::string> owner;
    uint64_t scope_id;
};
thread_local std::vector<MemoryOwnerScope> memory_owner_stack;
// Process-wide: a scope id popped on another thread must not match a scope that thread opened itself.
std::atomic<uint64_t> next_memory_owner_scope_id{1};

std::string owner_name(const std::shared_ptr<const std::string>& owner) { return owner ? *owner : std::string{}; }

}  // namespace

std::shared_ptr<const std::string> current_memory_owner_handle() {
    return memory_owner_stack.empty() ? nullptr : memory_owner_stack.back().owner;
}

std::map<AllocatorImpl::MemoryUsageKey, DeviceAddr> AllocatorImpl::accumulate_memory_usage_by_owner(
    MemoryUsageAccumulator& usage) const {
    std::lock_guard<std::mutex> lock(mutex_);
    // A lockstep buffer reserves its address range in every bank of this allocator, so it adds to every bank. A
    // per-core buffer reserves only its own cores, each at its own address, so only the busiest core counts.
    std::map<MemoryUsageKey, DeviceAddr> busiest_bank_bytes;
    std::map<MemoryUsageKey, std::unordered_map<CoreCoord, DeviceAddr>> per_core_bytes;
    for (const Buffer* buffer : allocated_buffers_) {
        const MemoryUsageKey key{owner_name(buffer->impl().memory_owner_), buffer->buffer_type()};
        // What the allocator reserves in each bank, which can exceed the buffer's own per-bank size: small L1 buffers
        // are rounded up to the DRAM alignment.
        const DeviceAddr size_per_bank =
            region(buffer->buffer_type()).manager->reserved_size_per_bank(buffer->aligned_size_per_bank());
        if (buffer->impl().per_core_allocation_) {
            auto& cores = per_core_bytes[key];
            for (const auto& [core, address] : buffer->impl().per_core_addresses_) {
                cores[core] += size_per_bank;
            }
        } else {
            busiest_bank_bytes[key] += size_per_bank;
        }
        // The chips' buffers of a per-core mesh buffer share its unique id: count it once.
        if (usage.counted_buffer_ids.insert(buffer->unique_id()).second) {
            auto& entry = usage.entries[key];
            entry.num_buffers++;
            entry.total_bytes += buffer->aligned_size();
        }
    }
    for (const auto& [key, cores] : per_core_bytes) {
        DeviceAddr busiest_core_bytes = 0;
        for (const auto& [core, bytes] : cores) {
            busiest_core_bytes = std::max(busiest_core_bytes, bytes);
        }
        busiest_bank_bytes[key] += busiest_core_bytes;
    }
    return busiest_bank_bytes;
}

namespace experimental {

uint64_t push_memory_owner(std::string_view owner) {
    const uint64_t scope_id = next_memory_owner_scope_id.fetch_add(1, std::memory_order_relaxed);
    memory_owner_stack.push_back(
        {.owner = owner.empty() ? nullptr : std::make_shared<const std::string>(owner), .scope_id = scope_id});
    return scope_id;
}

void pop_memory_owner(uint64_t scope_id) {
    auto& stack = memory_owner_stack;
    if (!stack.empty() && stack.back().scope_id == scope_id) {
        stack.pop_back();
        return;
    }
    const auto it = std::find_if(
        stack.begin(), stack.end(), [scope_id](const MemoryOwnerScope& scope) { return scope.scope_id == scope_id; });
    if (it == stack.end()) {
        TT_THROW(
            "Memory owner scope {} is not open on this thread: an enclosing scope closed before it and closed it too, "
            "or it was opened on another thread.",
            scope_id);
    }
    // A scope opened after this one is still open. Close it too, so the owner set before this scope is restored.
    const std::string interleaved_owner = owner_name(stack.back().owner);
    stack.erase(it, stack.end());
    TT_THROW(
        "A memory owner scope closed while a scope opened after it on this thread (owner '{}') was still open; both "
        "are now closed. The owner belongs to the thread, so a scope must not span an await or anything else that "
        "lets other code on this thread open its own scope: buffers allocated in between went to the wrong owner.",
        interleaved_owner);
}

std::string current_memory_owner() { return owner_name(current_memory_owner_handle()); }

std::vector<MemoryUsageByOwner> memory_usage_by_owner(const MemoryUsageAllocators& allocators) {
    AllocatorImpl::MemoryUsageAccumulator usage;
    // The allocators of one group cover disjoint banks (sub-devices have disjoint cores, chips are separate), so an
    // owner's use of a bank is at most its use in the group's busiest bank. The groups' buffers can share a bank, at
    // different addresses, so their busiest banks add up. That is an upper bound: they may be different banks.
    const auto add_group = [&usage](const std::vector<AllocatorImpl*>& group) {
        std::map<AllocatorImpl::MemoryUsageKey, DeviceAddr> busiest_bank_bytes;
        for (const AllocatorImpl* allocator : group) {
            for (const auto& [key, bytes] : allocator->accumulate_memory_usage_by_owner(usage)) {
                DeviceAddr& busiest = busiest_bank_bytes[key];
                busiest = std::max(busiest, bytes);
            }
        }
        for (const auto& [key, bytes] : busiest_bank_bytes) {
            usage.entries[key].bytes_per_bank += bytes;
        }
    };
    add_group({allocators.global});
    add_group(allocators.sub_devices);
    add_group(allocators.chips);
    // The map orders the entries by owner, then buffer type.
    std::vector<MemoryUsageByOwner> result;
    result.reserve(usage.entries.size());
    for (const auto& [key, entry] : usage.entries) {
        result.push_back(MemoryUsageByOwner{
            .owner = key.first,
            .buffer_type = key.second,
            .num_buffers = entry.num_buffers,
            .total_bytes = entry.total_bytes,
            .bytes_per_bank = entry.bytes_per_bank,
        });
    }
    return result;
}

}  // namespace experimental

}  // namespace tt::tt_metal
