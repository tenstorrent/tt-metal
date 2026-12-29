// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::fusion {

using OptionalAddr = std::optional<tt::tt_metal::DeviceAddr>;

// ── Low-level address-matching helpers (shared with discover_address_slots) ──

/// Collect buffer addresses from IO tensors (nullopt for tensors without a device buffer).
inline std::vector<OptionalAddr> collect_io_tensor_addresses(const std::vector<Tensor>& io_tensors) {
    std::vector<OptionalAddr> addrs;
    addrs.reserve(io_tensors.size());
    for (const auto& t : io_tensors) {
        auto* buf = t.buffer();
        addrs.push_back(buf ? std::optional{buf->address<tt::tt_metal::DeviceAddr>()} : std::nullopt);
    }
    return addrs;
}

/// Resolve either form of CB backing used by ProgramDescriptor factories.
inline tt::tt_metal::Buffer* get_cb_backing_buffer(const tt::tt_metal::CBDescriptor& descriptor) {
    if (descriptor.buffer != nullptr) {
        return descriptor.buffer;
    }
    if (descriptor.tensor != nullptr) {
        return descriptor.tensor->mesh_buffer().get_reference_buffer();
    }
    return nullptr;
}

/// Find the first IO tensor whose address matches *value*, or nullopt.
inline std::optional<std::uint32_t> find_io_tensor_index(std::uint32_t value, const std::vector<OptionalAddr>& addrs) {
    for (size_t i = 0; i < addrs.size(); ++i) {
        if (addrs[i].has_value() && addrs[i].value() == value) {
            return static_cast<std::uint32_t>(i);
        }
    }
    return std::nullopt;
}

/// For each backed CBDescriptor, match its address against *tensor_addrs*.
inline std::vector<std::pair<uint32_t, uint32_t>> compute_cb_io_tensor_map(
    const tt::tt_metal::ProgramDescriptor& desc, const std::vector<OptionalAddr>& tensor_addrs) {
    std::vector<std::pair<uint32_t, uint32_t>> result;
    result.reserve(desc.cbs.size());
    for (size_t ci = 0; ci < desc.cbs.size(); ++ci) {
        const auto* buf = get_cb_backing_buffer(desc.cbs[ci]);
        if (buf != nullptr) {
            if (auto ti = find_io_tensor_index(buf->address(), tensor_addrs)) {
                result.emplace_back(static_cast<uint32_t>(ci), *ti);
            }
        }
    }
    return result;
}

// ── AddressSlots: opaque mapping for refreshing stale ProgramDescriptors ────

/// Slot: a per-core runtime arg that holds an IO tensor address.
struct PerCoreRTArgSlot {
    std::uint32_t kernel_idx;
    tt::tt_metal::CoreCoord core;
    std::uint32_t arg_idx;
    std::uint32_t io_tensor_index;
};

/// Slot: a common runtime arg that holds an IO tensor address.
struct CommonRTArgSlot {
    std::uint32_t kernel_idx;
    std::uint32_t arg_idx;
    std::uint32_t io_tensor_index;
};

/// Slot: a CB whose buffer comes from an IO tensor.
struct CBSlot {
    std::uint32_t cb_idx;
    std::uint32_t io_tensor_index;
};

/// Slot: a per-core runtime arg that holds a barrier semaphore L1 address.
/// ``sem_index`` is an index into the flat semaphore address vector passed
/// at dispatch time (order matches the build-time allocation order).
struct SemaphoreRTArgSlot {
    std::uint32_t kernel_idx;
    tt::tt_metal::CoreCoord core;
    std::uint32_t arg_idx;
    std::uint32_t sem_index;
};

/// Complete mapping of every position in a ProgramDescriptor that references
/// an IO tensor address or a barrier semaphore address.  Computed once at
/// build time via ``compute_address_slots`` (when addresses are valid), held
/// opaquely by Python, and passed back to ``fusion_dispatch_op`` on each
/// launch to refresh stale values.
struct AddressSlots {
    std::vector<PerCoreRTArgSlot> per_core_rt_arg_slots;
    std::vector<CommonRTArgSlot> common_rt_arg_slots;
    std::vector<CBSlot> cb_slots;
    std::vector<SemaphoreRTArgSlot> sem_rt_arg_slots;
};

/// Find the semaphore whose address matches *value*, or nullopt.
inline std::optional<std::uint32_t> find_semaphore_index(
    std::uint32_t value, const std::vector<std::uint32_t>& sem_addrs) {
    for (size_t i = 0; i < sem_addrs.size(); ++i) {
        if (sem_addrs[i] == value) {
            return static_cast<std::uint32_t>(i);
        }
    }
    return std::nullopt;
}

/// Compute the full address-slot mapping for both IO tensors and barrier
/// semaphores.  Must be called while buffer pointers and semaphore addresses
/// are valid (at build time, before tensors/semaphores are freed).
inline AddressSlots compute_address_slots(
    const tt::tt_metal::ProgramDescriptor& desc,
    const std::vector<Tensor>& io_tensors,
    const std::vector<std::uint32_t>& sem_addrs = {}) {
    AddressSlots slots;
    auto tensor_addrs = collect_io_tensor_addresses(io_tensors);

    for (size_t ki = 0; ki < desc.kernels.size(); ++ki) {
        const auto& kd = desc.kernels[ki];
        for (const auto& [coord, args] : kd.runtime_args) {
            for (size_t ai = 0; ai < args.size(); ++ai) {
                if (auto ti = find_io_tensor_index(args[ai], tensor_addrs)) {
                    slots.per_core_rt_arg_slots.push_back(
                        {static_cast<uint32_t>(ki), coord, static_cast<uint32_t>(ai), *ti});
                } else if (auto si = find_semaphore_index(args[ai], sem_addrs)) {
                    slots.sem_rt_arg_slots.push_back(
                        {static_cast<uint32_t>(ki), coord, static_cast<uint32_t>(ai), *si});
                }
            }
        }
        for (size_t ai = 0; ai < kd.common_runtime_args.size(); ++ai) {
            if (auto ti = find_io_tensor_index(kd.common_runtime_args[ai], tensor_addrs)) {
                slots.common_rt_arg_slots.push_back({static_cast<uint32_t>(ki), static_cast<uint32_t>(ai), *ti});
            }
        }
    }

    for (const auto& [cb_idx, io_idx] : compute_cb_io_tensor_map(desc, tensor_addrs)) {
        slots.cb_slots.push_back({cb_idx, io_idx});
    }

    return slots;
}

// ── Descriptor patching ─────────────────────────────────────────────────────

/// Patch a ProgramDescriptor in place so all IO-tensor-derived addresses and
/// buffer pointers reflect the current ``io_tensors``.
inline void patch_stale_descriptor(
    tt::tt_metal::ProgramDescriptor& desc, const std::vector<Tensor>& io_tensors, const AddressSlots& slots) {
    // Always patch — even when addresses match, the Buffer* pointers may be
    // stale (the L1 allocator can reuse the same address for a new Buffer object).
    for (const auto& slot : slots.per_core_rt_arg_slots) {
        const auto* buf = &io_tensors[slot.io_tensor_index].mesh_buffer();
        if (buf) {
            auto& rt_args = desc.kernels[slot.kernel_idx].runtime_args;
            for (auto& [core, args] : rt_args) {
                if (core == slot.core) {
                    args[slot.arg_idx] = buf->address();
                    break;
                }
            }
        }
    }
    for (const auto& slot : slots.common_rt_arg_slots) {
        const auto* buf = &io_tensors[slot.io_tensor_index].mesh_buffer();
        if (buf) {
            desc.kernels[slot.kernel_idx].common_runtime_args[slot.arg_idx] = buf->address();
        }
    }
    for (const auto& slot : slots.cb_slots) {
        desc.cbs[slot.cb_idx].buffer = nullptr;
        desc.cbs[slot.cb_idx].tensor = &io_tensors[slot.io_tensor_index].mesh_tensor();
    }
}

/// Patch barrier semaphore L1 addresses in a ProgramDescriptor's runtime args.
/// Called before each dispatch with addresses from a fresh command-lifetime
/// semaphore bank.
inline void patch_semaphore_addresses(
    tt::tt_metal::ProgramDescriptor& desc,
    const std::vector<SemaphoreRTArgSlot>& slots,
    const std::vector<std::uint32_t>& sem_addresses) {
    for (const auto& slot : slots) {
        TT_FATAL(
            slot.sem_index < sem_addresses.size(),
            "Fusion semaphore slot index {} exceeds address count {}",
            slot.sem_index,
            sem_addresses.size());
        auto& rt_args = desc.kernels[slot.kernel_idx].runtime_args;
        for (auto& [core, args] : rt_args) {
            if (core == slot.core) {
                args[slot.arg_idx] = sem_addresses[slot.sem_index];
                break;
            }
        }
    }
}

}  // namespace ttnn::operations::experimental::fusion
