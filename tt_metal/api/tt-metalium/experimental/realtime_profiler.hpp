// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <string>
#include <vector>

namespace tt::tt_metal::distributed { class MeshDevice; }

namespace tt::tt_metal::experimental {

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

// Callback type for real-time profiler data. Invoked with a batch so a callback can
// amortize fixed costs (a lock, a file flush, a network/DB round-trip, etc.) across many records.
using ProgramRealtimeProfilerCallback = std::function<void(const ProgramRealtimeRecordBatch& batch)>;

// Opaque handle returned by RegisterProgramRealtimeProfilerCallback, used to unregister.
using ProgramRealtimeProfilerCallbackHandle = uint64_t;

// clang-format off
/**
 * Register a callback to be invoked when real-time profiler data arrives from a device.
 * Multiple callbacks can be registered; they are invoked concurrently. If a callback shares a resource
 * with other callbacks or across multiple MeshDevices, access it in a thread-safe way (e.g. with a lock).
 * Callbacks that are too slow to keep up with incoming profiler data may miss records; this
 * is reported by ProgramRealtimeRecordBatch::dropped.
 *
 * Return value: ProgramRealtimeProfilerCallbackHandle - handle that can be passed to
 *               UnregisterProgramRealtimeProfilerCallback to remove the callback.
 */
// clang-format on
ProgramRealtimeProfilerCallbackHandle RegisterProgramRealtimeProfilerCallback(ProgramRealtimeProfilerCallback callback);

/**
 * Unregister a previously registered callback by its handle.
 *
 * This call blocks until any in-flight invocation of that callback has completed.
 */
void UnregisterProgramRealtimeProfilerCallback(ProgramRealtimeProfilerCallbackHandle handle);

/**
 * Returns true if the real-time profiler is currently running on at least one chip.
 *
 * The real-time profiler is gated on host-accessible dispatch resources: it needs a
 * dedicated tensix core reserved from the dispatch pool and an MMIO-connected device
 * for the D2H socket. On configurations where those are not available (e.g. ETH
 * dispatch, remote chips on multi-host meshes), the profiler bows out silently and
 * no records will ever be delivered to registered callbacks.
 *
 * Callers that want to distinguish "profiler is on but has not produced records yet"
 * from "profiler is disabled by the current dispatch config" should query this before
 * asserting on collected record counts — the canonical use case is for tests that
 * want to gracefully skip when RT profiler is not supported.
 *
 * This is safe to call at any time after device construction. It becomes true after
 * the init-sync handshake for the first device completes, and returns to false when
 * every RT-profiler-enabled device has been closed.
 */
bool IsProgramRealtimeProfilerActive();

// Opt-in GLM profiling audit. Fixed before device open with GLM_PROFILE_AUDIT=1.
// Host-only bounded records; drain outside measured replay. Overflow invalidates mapping.
bool IsGlmProfileAuditEnabled();
uint64_t GlmProfileMonotonicNs();
// After device synchronization, outside timed replay. Bypasses the normal 60 s
// throttle; requires GLM_PROFILE_AUDIT=1 and RT eligibility on every mesh chip.
void SampleGlmProfileClock(distributed::MeshDevice& mesh_device);
void SetGlmProfileContext(int64_t layer, std::string_view phase);
void RecordGlmProfileOperation(uint64_t runtime_id, std::string_view operation);
void RecordGlmProfileReplay(uint32_t trace_id, uint32_t cq_id, uint64_t mesh_id);
void RecordGlmProfileClock(uint32_t chip, uint64_t cycles, uint64_t before_ns, uint64_t after_ns,
                           std::string_view source);
std::vector<std::string> DrainGlmProfileAudit();

}  // namespace tt::tt_metal::experimental
