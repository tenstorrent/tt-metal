// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/observability/capture_hooks.hpp>
#include <mutex>

namespace tt::tt_metal {

// Forward declarations
class Device;

// Processor that tracks buffer allocations/deallocations to shared memory (SHM)
// for real-time monitoring by external tools (e.g. tt-smi-ui)
class ShmTrackingProcessor : public IGraphProcessor {
public:
    // verbose: process-wide TT_METAL_SHM_VERBOSE flag, captured at construction time from
    // the owning Device's MetalContext rtoptions so the processor does not need to walk
    // MetalContext slots later. The flag is process-wide, so capturing once is correct.
    explicit ShmTrackingProcessor(bool verbose);
    ~ShmTrackingProcessor() override = default;

    // ShmTrackingProcessor is a permanent background processor; it must not
    // cause is_graph_capture_active() to return true when no capture is in progress.
    bool is_capture_processor() const override { return false; }

    void track_allocate(const Buffer* buffer) override;
    void track_deallocate(Buffer* buffer) override;

    // Note: CB tracking is handled separately via update_from_allocator() in device code
    // These are no-ops for SHM tracking
    void track_allocate_cb(
        const CoreRangeSet& /*core_range_set*/,
        uint64_t /*addr*/,
        uint64_t /*size*/,
        bool /*is_globally_allocated*/,
        const distributed::MeshDevice& /*mesh_device*/) override {}

    void track_deallocate_cb(const distributed::MeshDevice& /*mesh_device*/) override {}

private:
    // Global mutex to serialize all buffer tracking calls
    // Prevents race conditions where concurrent allocations/deallocations
    // at the same address send out-of-order updates to the SHM tracking
    std::mutex tracking_mutex_;

    // Verbose logging flag (set from TT_METAL_SHM_VERBOSE env var)
    bool verbose_enabled_;
};

}  // namespace tt::tt_metal
