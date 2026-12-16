// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include "program/program_impl.hpp"
#include "impl/context/context_types.hpp"

namespace tt {
namespace tt_metal {
class Program;
struct KernelGroup;
}  // namespace tt_metal

enum data_collector_t {
    DISPATCH_DATA_CB_CONFIG,
    DISPATCH_DATA_SEMAPHORE,
    DISPATCH_DATA_RTARGS,
    DISPATCH_DATA_BINARY,
};

// One program execution as reported by the real-time profiler.
struct ProgramRealtimeRecord {
    uint32_t runtime_id;                               // Runtime ID. Currently truncated to 16 bits;
                                                       // widening tracked in #46103.
    uint32_t chip_id;                                  // Device chip ID
    uint64_t start_timestamp;                          // Device start timestamp (raw ticks)
    uint64_t end_timestamp;                            // Device end timestamp (raw ticks)
    double frequency;                                  // Device clock frequency (cycles per ns)
    std::span<const std::string_view> kernel_sources;  // Kernel source paths; valid until
                                                       // MetalContext teardown or reinitialization.
};

struct ProgramRealtimeRecordBatch {
    std::span<const ProgramRealtimeRecord> records;  // Non-empty, oldest first; valid
                                                     // until the callback returns.
    uint64_t dropped;                                // Records lost since this callback last ran; nonzero if the
                                                     // callback could not keep up with incoming profiler data.
};

// Invoked with a batch so a callback can amortize fixed costs across many records.
using ProgramRealtimeProfilerCallback = std::function<void(const ProgramRealtimeRecordBatch& batch)>;

// Opaque handle returned by RegisterProgramRealtimeProfilerCallback, used to unregister.
using ProgramRealtimeProfilerCallbackHandle = uint64_t;

/* Record a single dispatch write, to be dumped with stats on program exit. Should only be called once per transaction
 * per program (if a program is enqueued multiple times, don't call this multiple times).
 *
 * Arguments:
 *      program - program this transaction is part of.
 *      type - what type of transaction this counts as, one of data_collector_t.
 *      transaction_size - size in bytes of this transaction.
 *      processor - processor that this transaction is used for, only relevant for DISPATCH_DATA_BINARY transactions.
 */
void RecordDispatchData(
    tt::tt_metal::ContextId context_id,
    uint64_t program_id,
    data_collector_t type,
    uint32_t transaction_size,
    std::optional<tt_metal::HalProcessorIdentifier> processor = std::nullopt);

// Record the KernelGroups present in this program (per core type). Should only be called per program created, not
// program enqueued.
void RecordKernelGroup(
    tt::tt_metal::ContextId context_id,
    tt_metal::detail::ProgramImpl& program,
    tt_metal::HalProgrammableCoreType core_type,
    const tt_metal::KernelGroup& kernel_group);

// Update stats with an enqueue of given program.
void RecordProgramRun(tt::tt_metal::ContextId context_id, uint64_t program_id);

// True while a profiler can still consume what RecordProgramMetadata and RecordProgramSubDevice
// record. Both are no-ops otherwise, so a dispatch path that would call them once per program per
// device can check this once instead.
bool IsProgramMetadataRecordingEnabled(tt::tt_metal::ContextId context_id);

// Record metadata used by profiler lookups for this program dispatch.
void RecordProgramMetadata(tt::tt_metal::ContextId context_id, tt_metal::detail::ProgramImpl& program);

struct ProgramSubDeviceInfo {
    uint8_t sub_device_id = 0;
    uint64_t sub_device_manager_id = 0;
    // Tensix worker cores in this sub-device when recorded at dispatch; 0 means unset (use full device grid).
    uint32_t num_available_worker_cores = 0;
};

// Record which sub-device a program executes on. Should be called at dispatch time when runtime_id is set.
void RecordProgramSubDevice(
    tt::tt_metal::ContextId context_id,
    tt::ChipId device_id,
    uint64_t sub_device_manager_id,
    uint64_t runtime_id,
    tt::tt_metal::SubDeviceId sub_device_id,
    uint32_t num_available_worker_cores = 0);

// Look up the sub-device a program was dispatched on, keyed by physical device and runtime_id.
std::optional<ProgramSubDeviceInfo> GetProgramSubDevice(
    tt::tt_metal::ContextId context_id, tt::ChipId device_id, uint64_t runtime_id);

// Look up kernel source paths by runtime_id; empty span if the runtime_id is unknown.
// The returned span is valid until MetalContext teardown or reinitialization.
std::span<const std::string_view> GetKernelSourcesForRuntimeId(tt::tt_metal::ContextId context_id, uint16_t runtime_id);

// Register a callback to be invoked when real-time profiler data arrives.
// Multiple callbacks can be registered; each callback is called from its own thread.
// Returns a handle that can be used to unregister the callback.
ProgramRealtimeProfilerCallbackHandle RegisterProgramRealtimeProfilerCallback(ProgramRealtimeProfilerCallback callback);

// Unregister a previously registered callback by its handle.
void UnregisterProgramRealtimeProfilerCallback(ProgramRealtimeProfilerCallbackHandle handle);

class RealtimeProfilerCallbackListener {
public:
    virtual ~RealtimeProfilerCallbackListener() = default;
    virtual void on_callback_registered(
        ProgramRealtimeProfilerCallbackHandle handle, const ProgramRealtimeProfilerCallback& callback) = 0;
    virtual void on_callback_unregistered(ProgramRealtimeProfilerCallbackHandle handle) = 0;
};

// Returns true if the real-time profiler is currently active on at least one chip of the collector
// owning `context_id`, i.e. at least one MeshDevice finished the init+sync handshake and has a
// receiver thread delivering records. Distinguishes "RT profiler is disabled on this configuration"
// (e.g. ETH dispatch) from "RT profiler is on but has not produced records yet".
bool IsProgramRealtimeProfilerActive(tt::tt_metal::ContextId context_id);

// Internal lifecycle hooks wired by MeshDevice (not for end-user calls). `context_id` is the owning
// MeshDevice's context: activation marks the collector whose per-program metadata the profiler goes
// on to consume, so it has to be the same one the dispatch path records into.
void NotifyProgramRealtimeProfilerActivated(tt::tt_metal::ContextId context_id, uint32_t chip_id);
void NotifyProgramRealtimeProfilerDeactivated(tt::tt_metal::ContextId context_id, uint32_t chip_id);

}  // end namespace tt
