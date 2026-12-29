// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string_view>
#include <vector>

#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

#include "tt_metal/impl/dataflow_buffer/prefetcher_pipe.hpp"
#include "tt_metal/impl/program/program_impl.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace tt::tt_metal::detail {

// One static CB, DFB, or scratchpad L1 region recorded at build/capture time.
struct EphemeralL1Region {
    SubDeviceId sub_device_id;
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(distributed::MeshShape(0, 0));
    CoreRange core_range;
    DeviceAddr begin = 0;
    DeviceAddr end = 0;
};

// Aggregated ephemeral L1 regions across all recorded programs in a command list or trace.
struct EphemeralL1Footprints {
    std::vector<EphemeralL1Region> regions;
    DeviceAddr max_end = 0;

    bool empty() const { return regions.empty(); }
    void clear();
    void append(
        const ProgramImpl& program, SubDeviceId sub_device_id, const distributed::MeshCoordinateRange& device_range);
    void deduplicate();
};

// Logical cores a recorded program targets on a mesh coordinate range, used to re-check service-core claims at replay.
struct RecordedCoreUsage {
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(distributed::MeshShape(0, 0));
    std::vector<CoreCoord> logical_cores;
};

RecordedCoreUsage make_recorded_core_usage(
    const distributed::MeshCoordinateRange& device_range, const ProgramImpl& program);

// Fails if any recorded ephemeral L1 region (static CB, DFB, or scratchpad) overlaps a live L1 allocation (global,
// sub-device local, or per-core HYBRID), L1_SMALL allocation, or PersistentL1Arena allocation.
// When ignore_corruptible is true (trace replay), live buffers explicitly acknowledged as corruptible are skipped.
void verify_ephemeral_l1_footprints(
    const distributed::MeshDevice& mesh_device,
    const EphemeralL1Footprints& footprints,
    std::string_view caller,
    bool ignore_corruptible = false);

// Fails if any recorded (device, core) has been claimed as a service core since build/capture.
void verify_no_service_cores_claimed(
    const distributed::MeshDevice& mesh_device,
    const std::vector<RecordedCoreUsage>& recorded_cores,
    std::string_view caller);

// Fails if a live allocation overlaps a recorded buffer range without exactly matching its address and size.
// Covers DRAM, L1, L1_SMALL (lockstep, sub-device local, and per-core HYBRID), and PersistentL1Arena collisions for L1.
void verify_bound_tensor_footprints(
    const distributed::MeshDevice& mesh_device,
    const std::vector<BoundTensorFootprint>& footprints,
    std::string_view label);

// Fails if a recorded PrefetcherPipe or any of its backing allocations (PersistentL1Arena, Allocator L1 buffers, or
// DriscL1Arena sender state) is no longer live at its recorded address.
void verify_prefetcher_pipe_liveness(
    const distributed::MeshDevice& mesh_device,
    const std::vector<experimental::PrefetcherPipeLivenessRecord>& records,
    std::string_view caller);

}  // namespace tt::tt_metal::detail
