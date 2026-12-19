// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Emule-only implementation of the host-side sanitizer facade (host_sanitizers.hpp).
// Compiled into libtt_metal ONLY when TT_METAL_USE_EMULE is set, so it is the single
// place that references __emule_asan_panic / MetalContext — a non-emule build never
// carries an unresolved panic reference. See tt-emule docs/SANITIZER_CHECKS.md.

#include "host_sanitizers.hpp"

#include <cstddef>

#include <tt_stl/assert.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/program/program_impl.hpp"
#include "emule_live_ranges.hpp"

// Single definition lives in emule_asan_panic.cpp, linked into the same libtt_metal.
extern "C" [[noreturn]] void __emule_asan_panic(const char* fmt, ...);

namespace tt::tt_metal::emule {

void check_buffer_allocated(const Buffer& buffer, const char* op) {
    if (!emule_asan_enabled()) {
        return;
    }
    if (!buffer.is_allocated()) {
        __emule_asan_panic(
            "[ASAN ERROR] Use-After-Free: %s called on Buffer (unique_id=%zu, size=%lu, type=%d) "
            "that is not currently allocated (either deallocated or never allocated). "
            "This would access reclaimed device memory and corrupt unrelated allocations on silicon.\n",
            op,
            buffer.unique_id(),
            static_cast<unsigned long>(buffer.size()),
            static_cast<int>(buffer.buffer_type()));
    }
}

void check_program_metadata_size(Program& program, const experimental::KernelConfigBufferImpl* kernel_config_buffer) {
    // The CB/L1 validators only fire when an L1 tensor pins
    // lowest_occupied_compute_l1_address; on a freshly-initialized device a
    // program can still statically exceed the reserved KERNEL_CONFIG window.
    const auto& hal = MetalContext::instance().hal();
    const auto& metadata_sizes = program.impl().get_program_config_sizes();
    for (uint32_t pct_index = 0; pct_index < hal.get_programmable_core_type_count(); pct_index++) {
        HalProgrammableCoreType pct = hal.get_programmable_core_type(pct_index);
        // As check_kernel_config_fits: a Tensix core's kernel text in a kernel config buffer is outside the window.
        const uint32_t metadata_size = kernel_config_buffer != nullptr && pct == HalProgrammableCoreType::TENSIX
                                           ? program.impl().get_program_config(pct_index).kernel_text_offset
                                           : metadata_sizes[pct_index];
        // TENSIX disallows hal.get_dev_size(KERNEL_CONFIG); its window is dynamic
        // = DEFAULT_UNRESERVED_base - KERNEL_CONFIG_base. Other core types report a
        // static KERNEL_CONFIG size. Mirrors program_dispatch::initialize_worker_config_buf_mgr.
        uint32_t window_size;
        if (pct == HalProgrammableCoreType::TENSIX) {
            uint32_t kc_base = static_cast<uint32_t>(hal.get_dev_addr(pct, HalL1MemAddrType::KERNEL_CONFIG));
            uint32_t unreserved_base =
                static_cast<uint32_t>(hal.get_dev_addr(pct, HalL1MemAddrType::DEFAULT_UNRESERVED));
            window_size = unreserved_base - kc_base;
        } else {
            window_size = hal.get_dev_size(pct, HalL1MemAddrType::KERNEL_CONFIG);
        }
        if (metadata_size > window_size) {
            TT_THROW(
                "Program metadata size {} exceeds reserved KERNEL_CONFIG window {} for programmable core type {}",
                metadata_size,
                window_size,
                pct_index);
        }
    }
}

void report_metadata_overflow(bool is_emulated, const char* what) {
    if (is_emulated && emule_asan_enabled()) {
        __emule_asan_panic("[ASAN ERROR] Metadata Overflow: Program metadata exceeds reserved L1 region — %s\n", what);
    }
}

void register_logical_size(const Buffer& buffer, DeviceAddr logical_size) {
    if (!emule_asan_enabled()) {
        return;
    }
    TT_FATAL(
        logical_size <= buffer.size(),
        "logical_size ({}) must not exceed buffer size ({})",
        logical_size,
        buffer.size());
    if (!buffer.is_allocated()) {
        return;
    }
    if (buffer.buffer_type() != BufferType::L1 && buffer.buffer_type() != BufferType::L1_SMALL) {
        return;
    }
    uint32_t start = static_cast<uint32_t>(buffer.address());
    uint32_t physical_end = static_cast<uint32_t>(buffer.address() + buffer.size());
    if (logical_size == buffer.size()) {
        LiveL1PaddingRanges::clear(buffer.device()->id(), start);
    } else {
        uint32_t logical_end = static_cast<uint32_t>(buffer.address() + logical_size);
        LiveL1PaddingRanges::set(buffer.device()->id(), start, logical_end, physical_end);
    }
}

}  // namespace tt::tt_metal::emule
