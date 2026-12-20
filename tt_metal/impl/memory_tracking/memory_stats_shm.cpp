// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/memory_tracking/memory_stats_shm.hpp"
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <chrono>
#include <fstream>
#include <vector>

namespace tt::tt_metal {

// Forward declarations to avoid circular dependencies
class Device;
class Allocator;

namespace {

void safe_sub(std::atomic<uint64_t>& counter, uint64_t size) {
    uint64_t current = counter.load(std::memory_order_relaxed);
    uint64_t new_value;
    do {
        new_value = current >= size ? current - size : 0;
    } while (!counter.compare_exchange_weak(current, new_value, std::memory_order_relaxed));
}

}  // namespace

// Implementation of SharedMemoryStatsProvider

SharedMemoryStatsProvider::SharedMemoryStatsProvider(
    uint64_t asic_id, int device_id, bool tracking_disabled, bool verbose) :
    asic_id_(asic_id),
    device_id_(device_id),
    // Per-PID tracking is off unless TT_METAL_SHM_TRACKING_DISABLED=0.
    // The flag is captured once at construction (passed in by Device::initialize from its
    // MetalContext's rtoptions) -- it's a process-wide debug toggle, no need to look it up
    // again per allocation.
    per_pid_tracking_enabled_(!tracking_disabled),
    verbose_enabled_(verbose),
    owner_pid_(getpid()) {
    // Format: /tt_device_<chip_unique_id>_memory
    // chip_unique_id from UMD is globally unique and never changes
    std::string shm_name = "/tt_device_" + std::to_string(asic_id) + "_memory";

    // Try exclusive create first to see if we're the first
    shm_fd_ = shm_open(shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (shm_fd_ != -1) {
        is_creator_ = true;
    } else if (errno == EEXIST) {
        // Already exists, just open it
        shm_fd_ = shm_open(shm_name.c_str(), O_RDWR, 0600);
        is_creator_ = false;
    }

    if (shm_fd_ == -1) {
        log_warning(tt::LogMetal, "Failed to create shared memory {}: {}", shm_name, strerror(errno));
        return;
    }

    // Set size (this is idempotent - won't shrink if already larger)
    if (ftruncate(shm_fd_, sizeof(DeviceMemoryRegion)) == -1) {
        log_warning(tt::LogMetal, "Failed to set shared memory size: {}", strerror(errno));
        close(shm_fd_);
        shm_fd_ = -1;
        return;
    }

    // Map into address space
    region_ = static_cast<DeviceMemoryRegion*>(
        mmap(nullptr, sizeof(DeviceMemoryRegion), PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd_, 0));

    if (region_ == MAP_FAILED) {
        log_warning(tt::LogMetal, "Failed to mmap shared memory: {}", strerror(errno));
        close(shm_fd_);
        shm_fd_ = -1;
        region_ = nullptr;
        return;
    }

    // Initialize if we're the creator
    if (is_creator_) {
        initialize_region();
    } else if (region_->version != DEVICE_MEMORY_REGION_VERSION) {
        const uint32_t existing_refcount = region_->reference_count.load(std::memory_order_acquire);
        if (existing_refcount == 0) {
            log_info(
                tt::LogMetal,
                "SHM version mismatch for asic_id=0x{:x} (found v{}, expected v{}), reinitializing stale region",
                asic_id_,
                region_->version,
                DEVICE_MEMORY_REGION_VERSION);
            initialize_region();
        } else {
            log_warning(
                tt::LogMetal,
                "SHM version mismatch for asic_id=0x{:x} (found v{}, expected v{}) with {} attached process(es); "
                "disabling SHM tracking for this provider",
                asic_id_,
                region_->version,
                DEVICE_MEMORY_REGION_VERSION,
                existing_refcount);
            munmap(region_, sizeof(DeviceMemoryRegion));
            region_ = nullptr;
            close(shm_fd_);
            shm_fd_ = -1;
            return;
        }
    }

    // Increment reference count (this process is now attached)
    region_->reference_count.fetch_add(1, std::memory_order_relaxed);

    // ALWAYS update identifiers, even when reattaching to existing SHM
    region_->board_serial = 0;    // Reserved, use UMD APIs for board correlation
    region_->asic_id = asic_id_;  // Full UMD chip_unique_id
    TT_ASSERT(device_id_ >= 0, "Negative device_id {} passed to SHM provider", device_id_);
    region_->device_id = static_cast<uint32_t>(device_id_);

    if (verbose_enabled_) {
        log_info(
            tt::LogMetal,
            "SHM Provider initialized: device_id={}, asic_id=0x{:x}, shm_name={}, is_creator={}, region_={}, "
            "per_pid_tracking={}",
            device_id_,
            asic_id_,
            shm_name,
            is_creator_,
            (region_ != nullptr && region_ != MAP_FAILED) ? "valid" : "nullptr",
            per_pid_tracking_enabled_);
    }
}

SharedMemoryStatsProvider::~SharedMemoryStatsProvider() {
    if (region_ != nullptr && region_ != MAP_FAILED) {
        pid_t my_pid = getpid();

        if (per_pid_tracking_enabled_ && my_pid == owner_pid_) {
            // Each chip can hold a different share of this provider's allocations.
            for (size_t i = 0; i < MAX_CHIPS_PER_DEVICE; ++i) {
                auto& chip = region_->chip_stats[i];
                const auto& allocations = process_chip_allocations_[i];
                auto remove = [&](std::atomic<uint64_t>& counter, ShmBufferType type) {
                    const auto size = allocations[static_cast<size_t>(type)].load(std::memory_order_relaxed);
                    if (size != 0) {
                        safe_sub(counter, size);
                    }
                };
                remove(chip.dram_allocated, ShmBufferType::DRAM);
                remove(chip.l1_allocated, ShmBufferType::L1);
                remove(chip.l1_small_allocated, ShmBufferType::L1_SMALL);
                remove(chip.trace_allocated, ShmBufferType::TRACE);
                remove(chip.cb_allocated, ShmBufferType::CB);
            }
        }

        // Remove our PID entry if per-PID tracking was enabled
        if (per_pid_tracking_enabled_) {
            for (auto & processe : region_->processes) {
                if (processe.pid.load(std::memory_order_relaxed) == my_pid) {
                    // Subtract this process's allocations from aggregated totals
                    // before clearing the entry (to properly track memory when process exits)
                    uint64_t dram = processe.dram_allocated.load(std::memory_order_relaxed);
                    uint64_t l1 = processe.l1_allocated.load(std::memory_order_relaxed);
                    uint64_t l1_small = processe.l1_small_allocated.load(std::memory_order_relaxed);
                    uint64_t trace = processe.trace_allocated.load(std::memory_order_relaxed);
                    uint64_t cb = processe.cb_allocated.load(std::memory_order_relaxed);

                    // Subtract from aggregated totals with underflow protection
                    if (region_->total_dram_allocated >= dram) {
                        region_->total_dram_allocated.fetch_sub(dram, std::memory_order_relaxed);
                    } else {
                        region_->total_dram_allocated.store(0, std::memory_order_relaxed);
                    }

                    if (region_->total_l1_allocated >= l1) {
                        region_->total_l1_allocated.fetch_sub(l1, std::memory_order_relaxed);
                    } else {
                        region_->total_l1_allocated.store(0, std::memory_order_relaxed);
                    }

                    if (region_->total_l1_small_allocated >= l1_small) {
                        region_->total_l1_small_allocated.fetch_sub(l1_small, std::memory_order_relaxed);
                    } else {
                        region_->total_l1_small_allocated.store(0, std::memory_order_relaxed);
                    }

                    if (region_->total_trace_allocated >= trace) {
                        region_->total_trace_allocated.fetch_sub(trace, std::memory_order_relaxed);
                    } else {
                        region_->total_trace_allocated.store(0, std::memory_order_relaxed);
                    }

                    if (region_->total_cb_allocated >= cb) {
                        region_->total_cb_allocated.fetch_sub(cb, std::memory_order_relaxed);
                    } else {
                        region_->total_cb_allocated.store(0, std::memory_order_relaxed);
                    }

                    // Now clear this PID's entry
                    processe.pid.store(0, std::memory_order_relaxed);
                    processe.dram_allocated.store(0, std::memory_order_relaxed);
                    processe.l1_allocated.store(0, std::memory_order_relaxed);
                    processe.l1_small_allocated.store(0, std::memory_order_relaxed);
                    processe.trace_allocated.store(0, std::memory_order_relaxed);
                    processe.cb_allocated.store(0, std::memory_order_relaxed);
                    region_->num_active_processes--;
                    break;
                }
            }
        }

        // Decrement reference count
        uint32_t prev_refcount = region_->reference_count.fetch_sub(1, std::memory_order_acq_rel);

        // If this was the last process, reset all stats to ensure cleanup
        // This handles cases where explicit deallocation wasn't called
        if (prev_refcount == 1) {  // We just decremented to 0
            log_debug(
                tt::LogMetal,
                "Device {}: Last process exiting, cleaning up all stats (refcount {} → 0)",
                device_id_,
                prev_refcount);

            // Reset aggregated totals
            region_->total_dram_allocated.store(0, std::memory_order_relaxed);
            region_->total_l1_allocated.store(0, std::memory_order_relaxed);
            region_->total_l1_small_allocated.store(0, std::memory_order_relaxed);
            region_->total_trace_allocated.store(0, std::memory_order_relaxed);
            region_->total_cb_allocated.store(0, std::memory_order_relaxed);

            // Reset per-chip stats
            for (auto & chip_stat : region_->chip_stats) {
                if (chip_stat.chip_id.load(std::memory_order_relaxed) != CHIP_STATS_UNUSED) {
                    chip_stat.dram_allocated.store(0, std::memory_order_relaxed);
                    chip_stat.l1_allocated.store(0, std::memory_order_relaxed);
                    chip_stat.l1_small_allocated.store(0, std::memory_order_relaxed);
                    chip_stat.trace_allocated.store(0, std::memory_order_relaxed);
                    chip_stat.cb_allocated.store(0, std::memory_order_relaxed);
                }
            }
        } else {
            log_debug(
                tt::LogMetal,
                "Device {}: Process exiting, refcount {} → {}",
                device_id_,
                prev_refcount,
                prev_refcount - 1);
        }

        munmap(region_, sizeof(DeviceMemoryRegion));
        region_ = nullptr;
    }

    if (shm_fd_ != -1) {
        close(shm_fd_);
        shm_fd_ = -1;
    }
}

void SharedMemoryStatsProvider::initialize_region() {
    if (!region_) {
        return;
    }

    // Set version (use constexpr from header)
    region_->version = DEVICE_MEMORY_REGION_VERSION;
    region_->num_active_processes = 0;
    region_->last_update_timestamp.store(current_timestamp_ns(), std::memory_order_relaxed);
    region_->reference_count.store(0, std::memory_order_relaxed);

    // Set physical chip identification (for proper device correlation)
    region_->board_serial = 0;    // Reserved, use UMD APIs for board correlation
    region_->asic_id = asic_id_;  // Full UMD chip_unique_id
    TT_ASSERT(device_id_ >= 0, "Negative device_id {} in SHM initialize_region", device_id_);
    region_->device_id = static_cast<uint32_t>(device_id_);

    // Initialize atomic counters to zero
    region_->total_dram_allocated.store(0, std::memory_order_relaxed);
    region_->total_l1_allocated.store(0, std::memory_order_relaxed);
    region_->total_l1_small_allocated.store(0, std::memory_order_relaxed);
    region_->total_trace_allocated.store(0, std::memory_order_relaxed);
    region_->total_cb_allocated.store(0, std::memory_order_relaxed);

    // Initialize per-chip entries (for remote device tracking)
    for (auto & chip_stat : region_->chip_stats) {
        chip_stat.chip_id.store(CHIP_STATS_UNUSED, std::memory_order_relaxed);
        chip_stat.is_remote.store(0, std::memory_order_relaxed);
        chip_stat.dram_allocated.store(0, std::memory_order_relaxed);
        chip_stat.l1_allocated.store(0, std::memory_order_relaxed);
        chip_stat.l1_small_allocated.store(0, std::memory_order_relaxed);
        chip_stat.trace_allocated.store(0, std::memory_order_relaxed);
        chip_stat.cb_allocated.store(0, std::memory_order_relaxed);
    }

    // Register the gateway chip itself (chip_id = device_id, is_remote = false)
    region_->chip_stats[0].chip_id.store(static_cast<uint32_t>(device_id_), std::memory_order_relaxed);
    region_->chip_stats[0].is_remote.store(0, std::memory_order_relaxed);

    // Clear per-process entries
    for (auto & processe : region_->processes) {
        processe.pid = 0;  // 0 = unused
        processe.dram_allocated = 0;
        processe.l1_allocated = 0;
        processe.l1_small_allocated = 0;
        processe.trace_allocated = 0;
        processe.cb_allocated = 0;
        processe.last_update_timestamp = 0;
        std::memset(processe.process_name, 0, 64);
    }
}

void SharedMemoryStatsProvider::record_allocation(pid_t pid, uint64_t size, ShmBufferType type, uint32_t chip_id) {
    if (!region_) {
        if (verbose_enabled_) {
            log_warning(
                tt::LogMetal,
                "SHM record_allocation SKIPPED: region_ is nullptr (pid={}, size={} B, type={}, chip_id={})",
                pid,
                size,
                static_cast<unsigned>(type),
                chip_id);
        }
        return;
    }

    if (verbose_enabled_) {
        static const char* type_names[] = {"DRAM", "L1", "L1_SMALL", "TRACE", "CB"};
        auto type_idx = static_cast<size_t>(type);
        const char* type_name = (type_idx < 5) ? type_names[type_idx] : "UNKNOWN";
        log_info(
            tt::LogMetal,
            "SHM record_allocation: pid={}, type={}, size={} B ({} KB), chip_id={}, device_id={}, asic_id=0x{:x}",
            pid,
            type_name,
            size,
            size / 1024,
            chip_id,
            device_id_,
            asic_id_);
    }

    // Update aggregated counters (always - this is the fast path)
    switch (type) {
        case ShmBufferType::DRAM: region_->total_dram_allocated.fetch_add(size, std::memory_order_relaxed); break;
        case ShmBufferType::L1: region_->total_l1_allocated.fetch_add(size, std::memory_order_relaxed); break;
        case ShmBufferType::L1_SMALL:
            region_->total_l1_small_allocated.fetch_add(size, std::memory_order_relaxed);
            break;
        case ShmBufferType::TRACE: region_->total_trace_allocated.fetch_add(size, std::memory_order_relaxed); break;
        case ShmBufferType::CB: region_->total_cb_allocated.fetch_add(size, std::memory_order_relaxed); break;
        default: break;
    }

    // Update per-chip counters (for remote device tracking)
    auto* chip_entry = find_or_create_chip_entry(chip_id);
    if (chip_entry) {
        switch (type) {
            case ShmBufferType::DRAM: chip_entry->dram_allocated.fetch_add(size, std::memory_order_relaxed); break;
            case ShmBufferType::L1: chip_entry->l1_allocated.fetch_add(size, std::memory_order_relaxed); break;
            case ShmBufferType::L1_SMALL:
                chip_entry->l1_small_allocated.fetch_add(size, std::memory_order_relaxed);
                break;
            case ShmBufferType::TRACE: chip_entry->trace_allocated.fetch_add(size, std::memory_order_relaxed); break;
            case ShmBufferType::CB: chip_entry->cb_allocated.fetch_add(size, std::memory_order_relaxed); break;
            default: break;
        }
    }

    // Update timestamp
    region_->last_update_timestamp.store(current_timestamp_ns(), std::memory_order_relaxed);

    // Update per-PID stats if enabled
    if (per_pid_tracking_enabled_) {
        auto* pid_entry = find_or_create_pid_entry(pid);
        if (pid_entry) {
            switch (type) {
                case ShmBufferType::DRAM: pid_entry->dram_allocated.fetch_add(size, std::memory_order_relaxed); break;
                case ShmBufferType::L1: pid_entry->l1_allocated.fetch_add(size, std::memory_order_relaxed); break;
                case ShmBufferType::L1_SMALL:
                    pid_entry->l1_small_allocated.fetch_add(size, std::memory_order_relaxed);
                    break;
                case ShmBufferType::TRACE: pid_entry->trace_allocated.fetch_add(size, std::memory_order_relaxed); break;
                case ShmBufferType::CB: pid_entry->cb_allocated.fetch_add(size, std::memory_order_relaxed); break;
                default: break;
            }
            auto type_idx = static_cast<size_t>(type);
            if (pid == owner_pid_ && chip_entry && type_idx < buffer_type_count) {
                auto& counter = process_chip_allocations_[chip_entry - region_->chip_stats][type_idx];
                counter.fetch_add(size, std::memory_order_relaxed);
            }
            pid_entry->last_update_timestamp.store(current_timestamp_ns(), std::memory_order_relaxed);
        }
    }
}

void SharedMemoryStatsProvider::record_deallocation(pid_t pid, uint64_t size, ShmBufferType type, uint32_t chip_id) {
    if (!region_) {
        if (verbose_enabled_) {
            log_warning(
                tt::LogMetal,
                "SHM record_deallocation SKIPPED: region_ is nullptr (pid={}, size={} B, type={}, chip_id={})",
                pid,
                size,
                static_cast<unsigned>(type),
                chip_id);
        }
        return;
    }

    if (verbose_enabled_) {
        static const char* type_names[] = {"DRAM", "L1", "L1_SMALL", "TRACE", "CB"};
        auto type_idx = static_cast<size_t>(type);
        const char* type_name = (type_idx < 5) ? type_names[type_idx] : "UNKNOWN";
        log_info(
            tt::LogMetal,
            "SHM record_deallocation: pid={}, type={}, size={} B ({} KB), chip_id={}, device_id={}, asic_id=0x{:x}",
            pid,
            type_name,
            size,
            size / 1024,
            chip_id,
            device_id_,
            asic_id_);
    }

    // Update aggregated counters with underflow protection
    // Note: We use compare-and-swap loop to prevent underflow
    switch (type) {
        case ShmBufferType::DRAM: safe_sub(region_->total_dram_allocated, size); break;
        case ShmBufferType::L1: safe_sub(region_->total_l1_allocated, size); break;
        case ShmBufferType::L1_SMALL: safe_sub(region_->total_l1_small_allocated, size); break;
        case ShmBufferType::TRACE: safe_sub(region_->total_trace_allocated, size); break;
        case ShmBufferType::CB: safe_sub(region_->total_cb_allocated, size); break;
        default: break;
    }

    // Update per-chip counters (with underflow protection)
    auto* chip_entry = find_or_create_chip_entry(chip_id);
    if (chip_entry) {
        switch (type) {
            case ShmBufferType::DRAM: safe_sub(chip_entry->dram_allocated, size); break;
            case ShmBufferType::L1: safe_sub(chip_entry->l1_allocated, size); break;
            case ShmBufferType::L1_SMALL: safe_sub(chip_entry->l1_small_allocated, size); break;
            case ShmBufferType::TRACE: safe_sub(chip_entry->trace_allocated, size); break;
            case ShmBufferType::CB: safe_sub(chip_entry->cb_allocated, size); break;
            default: break;
        }
    }

    // Update timestamp
    region_->last_update_timestamp.store(current_timestamp_ns(), std::memory_order_relaxed);

    // Update per-PID stats if enabled (with underflow protection using atomics)
    if (per_pid_tracking_enabled_) {
        auto* pid_entry = find_or_create_pid_entry(pid);
        if (pid_entry) {
            // Helper lambda for atomic subtraction with underflow protection
            auto safe_atomic_sub = [](std::atomic<uint64_t>& counter, uint64_t size) {
                uint64_t current = counter.load(std::memory_order_relaxed);
                uint64_t new_val;
                do {
                    new_val = (current >= size) ? (current - size) : 0;
                } while (!counter.compare_exchange_weak(current, new_val, std::memory_order_relaxed));
            };

            switch (type) {
                case ShmBufferType::DRAM: safe_atomic_sub(pid_entry->dram_allocated, size); break;
                case ShmBufferType::L1: safe_atomic_sub(pid_entry->l1_allocated, size); break;
                case ShmBufferType::L1_SMALL: safe_atomic_sub(pid_entry->l1_small_allocated, size); break;
                case ShmBufferType::TRACE: safe_atomic_sub(pid_entry->trace_allocated, size); break;
                case ShmBufferType::CB: safe_atomic_sub(pid_entry->cb_allocated, size); break;
                default: break;
            }
            auto type_idx = static_cast<size_t>(type);
            if (pid == owner_pid_ && chip_entry && type_idx < buffer_type_count) {
                auto& counter = process_chip_allocations_[chip_entry - region_->chip_stats][type_idx];
                safe_sub(counter, size);
            }
            pid_entry->last_update_timestamp.store(current_timestamp_ns(), std::memory_order_relaxed);
        }
    }
}

SharedMemoryStatsProvider::DeviceStats SharedMemoryStatsProvider::get_device_stats() const {
    if (!region_) {
        return {0, 0, 0, 0, 0, 0};
    }

    return {
        region_->total_dram_allocated.load(std::memory_order_relaxed),
        region_->total_l1_allocated.load(std::memory_order_relaxed),
        region_->total_l1_small_allocated.load(std::memory_order_relaxed),
        region_->total_trace_allocated.load(std::memory_order_relaxed),
        region_->total_cb_allocated.load(std::memory_order_relaxed),
        region_->last_update_timestamp.load(std::memory_order_relaxed)};
}

std::vector<SharedMemoryStatsProvider::ProcessInfo> SharedMemoryStatsProvider::get_process_stats() const {
    std::vector<ProcessInfo> result;

    if (!region_) {
        return result;
    }

    result.reserve(MAX_PROCESSES);
    for (auto & processe : region_->processes) {
        if (processe.pid.load(std::memory_order_relaxed) != 0) {
            ProcessInfo info;
            info.pid = processe.pid.load(std::memory_order_relaxed);
            info.dram_allocated = processe.dram_allocated.load(std::memory_order_relaxed);
            info.l1_allocated = processe.l1_allocated.load(std::memory_order_relaxed);
            info.l1_small_allocated = processe.l1_small_allocated.load(std::memory_order_relaxed);
            info.trace_allocated = processe.trace_allocated.load(std::memory_order_relaxed);
            info.cb_allocated = processe.cb_allocated.load(std::memory_order_relaxed);
            info.timestamp = processe.last_update_timestamp.load(std::memory_order_relaxed);
            info.process_name = std::string(processe.process_name);
            result.push_back(info);
        }
    }

    return result;
}

DeviceMemoryRegion::ProcessStats* SharedMemoryStatsProvider::find_or_create_pid_entry(pid_t pid) {
    if (!region_) {
        return nullptr;
    }

    // First, try to find existing entry
    for (auto & processe : region_->processes) {
        if (processe.pid == pid) {
            return &processe;
        }
    }

    // Not found, create new entry. Use CAS so multiple processes racing to
    // claim a slot cannot both win the same one.
    for (auto & processe : region_->processes) {
        pid_t expected = 0;
        if (processe.pid.compare_exchange_strong(expected, pid, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            processe.dram_allocated.store(0, std::memory_order_relaxed);
            processe.l1_allocated.store(0, std::memory_order_relaxed);
            processe.l1_small_allocated.store(0, std::memory_order_relaxed);
            processe.trace_allocated.store(0, std::memory_order_relaxed);
            processe.cb_allocated.store(0, std::memory_order_relaxed);
            processe.last_update_timestamp.store(current_timestamp_ns(), std::memory_order_relaxed);

            // Get process name
            std::string proc_name = get_process_name(pid);
            strncpy(processe.process_name, proc_name.c_str(), 63);
            processe.process_name[63] = '\0';

            region_->num_active_processes++;
            return &processe;
        }
    }

    // No free slots
    return nullptr;
}

uint64_t SharedMemoryStatsProvider::current_timestamp_ns() {
    auto now = std::chrono::system_clock::now();
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
    return static_cast<uint64_t>(ns);
}

std::string SharedMemoryStatsProvider::get_process_name(pid_t pid) {
    std::string path = "/proc/" + std::to_string(pid) + "/comm";
    std::ifstream file(path);
    if (!file) {
        return "unknown";
    }

    std::string name;
    std::getline(file, name);
    return name;
}

DeviceMemoryRegion::ChipStats* SharedMemoryStatsProvider::find_or_create_chip_entry(uint32_t chip_id) {
    if (!region_) {
        return nullptr;
    }

    // First, try to find existing entry
    for (auto & chip_stat : region_->chip_stats) {
        if (chip_stat.chip_id.load(std::memory_order_relaxed) == chip_id) {
            return &chip_stat;
        }
    }

    // Not found — claim a slot with CAS to avoid TOCTOU race between threads
    for (auto & chip_stat : region_->chip_stats) {
        uint32_t expected = CHIP_STATS_UNUSED;
        if (chip_stat.chip_id.compare_exchange_strong(
                expected, chip_id, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            // We claimed this slot; initialize it
            chip_stat.is_remote.store(0, std::memory_order_relaxed);
            chip_stat.dram_allocated.store(0, std::memory_order_relaxed);
            chip_stat.l1_allocated.store(0, std::memory_order_relaxed);
            chip_stat.l1_small_allocated.store(0, std::memory_order_relaxed);
            chip_stat.trace_allocated.store(0, std::memory_order_relaxed);
            chip_stat.cb_allocated.store(0, std::memory_order_relaxed);
            return &chip_stat;
        }
        if (expected == chip_id) {
            // Another thread claimed this slot for the same chip_id concurrently
            return &chip_stat;
        }
    }

    // No free slots
    return nullptr;
}

void SharedMemoryStatsProvider::register_chip(uint32_t chip_id, bool is_remote) {
    if (!region_) {
        return;
    }

    auto* chip_entry = find_or_create_chip_entry(chip_id);
    if (chip_entry) {
        chip_entry->is_remote.store(is_remote ? 1u : 0u, std::memory_order_relaxed);
    }
}

std::vector<SharedMemoryStatsProvider::ChipInfo> SharedMemoryStatsProvider::get_chip_stats() const {
    std::vector<ChipInfo> result;
    if (!region_) {
        return result;
    }

    result.reserve(MAX_CHIPS_PER_DEVICE);
    for (auto & chip_stat : region_->chip_stats) {
        if (chip_stat.chip_id.load(std::memory_order_relaxed) != CHIP_STATS_UNUSED) {
            ChipInfo info{};
            info.chip_id = chip_stat.chip_id.load(std::memory_order_relaxed);
            info.is_remote = (chip_stat.is_remote.load(std::memory_order_relaxed) != 0);
            info.dram_allocated = chip_stat.dram_allocated.load(std::memory_order_relaxed);
            info.l1_allocated = chip_stat.l1_allocated.load(std::memory_order_relaxed);
            info.l1_small_allocated = chip_stat.l1_small_allocated.load(std::memory_order_relaxed);
            info.trace_allocated = chip_stat.trace_allocated.load(std::memory_order_relaxed);
            info.cb_allocated = chip_stat.cb_allocated.load(std::memory_order_relaxed);
            result.push_back(info);
        }
    }

    return result;
}

}  // namespace tt::tt_metal
