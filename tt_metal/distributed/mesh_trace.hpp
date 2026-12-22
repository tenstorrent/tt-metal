// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/vocabulary/mesh_trace_id.hpp>
#include "trace/trace_buffer.hpp"

namespace tt::tt_metal::distributed {

// MeshTrace capture consists of 3 steps:
// 1. Staging: Workload dispatch commands are recorded into MeshTraceNodes.
// 2. Assembly: On trace end, dispatch commands are generated for all MeshTraceNodes and stored in a
// MeshTraceDescriptor.
// 3. Commit to Mesh: Write assembled trace to DRAM buffer.

// Finalized/Consolidated dispatch commands on a device_range, corresponding
// to a trace
struct MeshTraceData {
    MeshCoordinateRange device_range = MeshCoordinateRange(MeshShape(0, 0));
    std::vector<uint32_t> data;
    // Per-device runtime args: words of `data` that differ on one device of the range (byte offset in `data`).
    struct DevicePatch {
        MeshCoordinate device;
        uint32_t byte_offset;
        std::vector<uint32_t> words;
    };
    std::vector<DevicePatch> device_patches;
};

// Wrapper around the MeshTraceData. Captures the complete state of a MeshTrace
// (including the dispatch commands across devices, the SubDevices the trace runs on
// the size of the trace and the number of workers in the trace) on host
class MeshTraceDescriptor {
public:
    // Mapping of sub_device_id to descriptor
    std::unordered_map<SubDeviceId, TraceWorkerDescriptor> descriptors;
    // Store the keys of the map in a vector after descriptor has finished being populated
    // This is an optimization since we sometimes need to only pass the keys in a container
    std::vector<SubDeviceId> sub_device_ids;
    // Trace data per logical Device in a Mesh.
    std::vector<MeshTraceData> ordered_trace_data;
    uint32_t total_trace_size = 0;
    // Per sub-device: replay refuses to run while an L1 buffer sits below this address, other than one listed in
    // static_l1_trace_buffer_ids. Capture sets it to the end of the captured programs' static
    // circular-buffer/dataflow-buffer region, which replay rewrites.
    std::unordered_map<SubDeviceId, DeviceAddr> static_l1_replay_limit;
    // Per sub-device, sorted: Buffer::unique_id() of the L1 buffers alive below static_l1_replay_limit when the
    // capture ended. The capture allocated them, so replay rewrites them anyway. Matched by id, not address, so a
    // buffer allocated later in the place of one of them is still refused.
    std::unordered_map<SubDeviceId, std::vector<size_t>> static_l1_trace_buffer_ids;
};

// Ties a MeshTraceDescriptor (host side state) to a MeshBuffer (device side state)
struct MeshTraceBuffer {
    // The trace descriptor associated with a MeshTrace
    std::shared_ptr<MeshTraceDescriptor> desc = nullptr;
    // The MeshBuffer this trace will be serialized to, before being run on a
    // MeshDevice
    std::shared_ptr<MeshBuffer> mesh_buffer = nullptr;
    // Highest DRAM address that may be accessed when this trace is replayed.
    DeviceAddr dram_high_water_mark = 0;

    ~MeshTraceBuffer();
};

// Top level class - Manages MeshTrace
class MeshTrace {
public:
    // Get global (unique) ID for trace
    static MeshTraceId next_id();
    // Create an empty MeshTraceBuffer, which needs to be populated
    // with a MeshTraceDescriptor and a MeshBuffer, to get tied to a MeshDevice.
    static std::shared_ptr<MeshTraceBuffer> create_empty_mesh_trace_buffer();
    // Once the Trace Data per logical device has been captured in the
    // MeshTraceDescriptor corresponding to this MeshTraceBuffer,
    // it can be binarized to a MeshDevice through a Command Queue.
    // High water marks are used when trace_region_size is 0 to validate no overlap
    static void populate_mesh_buffer(
        MeshCommandQueue& mesh_cq,
        std::shared_ptr<MeshTraceBuffer>& trace_buffer,
        DeviceAddr dram_allocation_high_water_mark = 0,
        DeviceAddr dram_deletion_high_water_mark = 0,
        DeviceAddr max_live_trace_high_water_mark = 0);
};

}  // namespace tt::tt_metal::distributed
