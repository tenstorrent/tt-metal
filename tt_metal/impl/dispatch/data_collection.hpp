// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>
#include <tt-metalium/experimental/realtime_profiler.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include "program/program_impl.hpp"
#include "impl/context/context_types.hpp"

namespace tt {
namespace tt_metal {
class Device;
class Program;
struct KernelGroup;
}  // namespace tt_metal

enum data_collector_t {
    DISPATCH_DATA_CB_CONFIG,
    DISPATCH_DATA_SEMAPHORE,
    DISPATCH_DATA_RTARGS,
    DISPATCH_DATA_BINARY,
};

// Aliases to the public experimental types for internal use.
using ProgramRealtimeRecord = tt::tt_metal::experimental::ProgramRealtimeRecord;
using ProgramRealtimeRecordBatch = tt::tt_metal::experimental::ProgramRealtimeRecordBatch;
using ProgramRealtimeProfilerCallback = tt::tt_metal::experimental::ProgramRealtimeProfilerCallback;
using ProgramRealtimeProfilerCallbackHandle = tt::tt_metal::experimental::ProgramRealtimeProfilerCallbackHandle;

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

// Record the program's core count for each of `devices`. Per chip, because the programs of a MeshWorkload share one
// runtime_id.
void RecordProgramCoreCount(
    tt::tt_metal::ContextId context_id,
    const tt_metal::detail::ProgramImpl& program,
    const std::vector<tt_metal::Device*>& devices);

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

// Returns true if the real-time profiler is currently active on at least one chip,
// i.e. at least one MeshDevice finished the init+sync handshake and has a receiver
// thread delivering records. Callers can use this to distinguish "RT profiler is
// disabled on this configuration" (e.g. ETH dispatch) from "RT profiler is on but
// has not produced records yet".
bool IsProgramRealtimeProfilerActive();

// As above, for the collector owning `context_id`. Activation state lives per MetalContext, so a
// caller that knows which context its devices belong to reads it from there; the no-argument form
// answers for the default context.
bool IsProgramRealtimeProfilerActive(tt::tt_metal::ContextId context_id);

// Internal lifecycle hooks wired by MeshDevice (not for end-user calls). `context_id` is the owning
// MeshDevice's context: activation marks the collector whose per-program metadata the profiler goes
// on to consume, so it has to be the same one the dispatch path records into.
void NotifyProgramRealtimeProfilerActivated(tt::tt_metal::ContextId context_id, uint32_t chip_id);
void NotifyProgramRealtimeProfilerDeactivated(tt::tt_metal::ContextId context_id, uint32_t chip_id);

}  // end namespace tt
