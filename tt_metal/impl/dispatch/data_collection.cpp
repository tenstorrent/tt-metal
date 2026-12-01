// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/fmt.hpp>
#include "data_collection.hpp"

#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <mutex>
#include <nlohmann/json.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "tt-metalium/workload/program.hpp"
#include "data_collector.hpp"

using namespace tt;
using namespace tt::tt_metal;

using tt::tt_metal::detail::ProgramImpl;

namespace tt {

void RecordDispatchData(
    ContextId context_id,
    uint64_t program_id,
    data_collector_t type,
    uint32_t transaction_size,
    std::optional<HalProcessorIdentifier> processor) {
    MetalContext& metal_ctx = MetalContext::instance(context_id);
    // Do nothing if we're not enabling data collection.
    if (!metal_ctx.rtoptions().get_dispatch_data_collection_enabled()) {
        return;
    }
    metal_ctx.data_collector()->RecordData(program_id, type, transaction_size, processor);
}

void RecordKernelGroup(
    ContextId context_id, ProgramImpl& program, HalProgrammableCoreType core_type, const KernelGroup& kernel_group) {
    MetalContext& metal_ctx = MetalContext::instance(context_id);
    // Do nothing if we're not enabling data collection.
    if (!metal_ctx.rtoptions().get_dispatch_data_collection_enabled()) {
        return;
    }

    metal_ctx.data_collector()->RecordKernelGroup(program, core_type, kernel_group);
}

void RecordProgramRun(ContextId context_id, uint64_t program_id) {
    MetalContext& metal_ctx = MetalContext::instance(context_id);
    // Do nothing if we're not enabling data collection.
    if (!metal_ctx.rtoptions().get_dispatch_data_collection_enabled()) {
        return;
    }

    metal_ctx.data_collector()->RecordProgramRun(program_id);
}

void RecordProgramSubDevice(
    ContextId context_id,
    tt::ChipId device_id,
    uint64_t sub_device_manager_id,
    uint64_t runtime_id,
    SubDeviceId sub_device_id,
    uint32_t num_available_worker_cores) {
    auto& data_collector = *MetalContext::instance(context_id).data_collector();
    // Only the profiler reads this back, and it is recorded once per program per device on the
    // dispatch path, so skip the mutex and the keyed insert when no profiler is listening.
    if (!data_collector.IsProgramMetadataRecordingEnabled()) {
        return;
    }
    data_collector.RecordProgramSubDevice(
        device_id, sub_device_manager_id, runtime_id, sub_device_id, num_available_worker_cores);
}

std::optional<ProgramSubDeviceInfo> GetProgramSubDevice(
    ContextId context_id, tt::ChipId device_id, uint64_t runtime_id) {
    return MetalContext::instance(context_id).data_collector()->GetProgramSubDevice(device_id, runtime_id);
}

void RecordProgramMetadata(ContextId context_id, ProgramImpl& program) {
    auto& data_collector = *MetalContext::instance(context_id).data_collector();
    if (!data_collector.IsProgramMetadataRecordingEnabled()) {
        return;
    }
    data_collector.RecordProgramMetadata(program);
}

bool IsProgramMetadataRecordingEnabled(ContextId context_id) {
    return MetalContext::instance(context_id).data_collector()->IsProgramMetadataRecordingEnabled();
}

std::span<const std::string_view> GetKernelSourcesForRuntimeId(ContextId context_id, uint16_t runtime_id) {
    return MetalContext::instance(context_id).data_collector()->GetKernelSourcesForRuntimeId(runtime_id);
}

ProgramRealtimeProfilerCallbackHandle RegisterProgramRealtimeProfilerCallback(
    ProgramRealtimeProfilerCallback callback) {
    return tt::tt_metal::MetalContext::instance().data_collector()->RegisterProgramRealtimeProfilerCallback(
        std::move(callback));
}

void UnregisterProgramRealtimeProfilerCallback(ProgramRealtimeProfilerCallbackHandle handle) {
    tt::tt_metal::MetalContext::instance().data_collector()->UnregisterProgramRealtimeProfilerCallback(handle);
}

bool IsProgramRealtimeProfilerActive() {
    return tt::tt_metal::MetalContext::instance().data_collector()->IsRealtimeProfilerActive();
}

bool IsProgramRealtimeProfilerActive(ContextId context_id) {
    return tt::tt_metal::MetalContext::instance(context_id).data_collector()->IsRealtimeProfilerActive();
}

void NotifyProgramRealtimeProfilerActivated(ContextId context_id, uint32_t chip_id) {
    tt::tt_metal::MetalContext::instance(context_id).data_collector()->NotifyRealtimeProfilerActivated(chip_id);
}

void NotifyProgramRealtimeProfilerDeactivated(ContextId context_id, uint32_t chip_id) {
    tt::tt_metal::MetalContext::instance(context_id).data_collector()->NotifyRealtimeProfilerDeactivated(chip_id);
}

}  // namespace tt

// Public experimental API — delegates to the internal tt:: functions.
namespace tt::tt_metal::experimental {

ProgramRealtimeProfilerCallbackHandle RegisterProgramRealtimeProfilerCallback(
    ProgramRealtimeProfilerCallback callback) {
    return tt::RegisterProgramRealtimeProfilerCallback(std::move(callback));
}

void UnregisterProgramRealtimeProfilerCallback(ProgramRealtimeProfilerCallbackHandle handle) {
    tt::UnregisterProgramRealtimeProfilerCallback(handle);
}

bool IsProgramRealtimeProfilerActive() { return tt::IsProgramRealtimeProfilerActive(); }

}  // namespace tt::tt_metal::experimental

namespace {
using AuditJson = nlohmann::json;
struct GlmAudit {
    std::mutex mutex;
    std::vector<std::string> records;
    uint64_t dropped = 0;
    uint64_t sequence = 0;
    size_t bytes = 0;
};
GlmAudit& glm_audit() { static GlmAudit audit; return audit; }
thread_local int64_t glm_layer = -1;
thread_local std::string glm_phase = "outside_layer";
void append_glm_audit(AuditJson value) {
    using namespace tt::tt_metal::experimental;
    if (!IsGlmProfileAuditEnabled()) { return; }
    auto& audit = glm_audit();
    std::lock_guard lock(audit.mutex);
    value["sequence"] = audit.sequence++;
    value["host_monotonic_ns"] = GlmProfileMonotonicNs();
    value["layer"] = glm_layer;
    value["phase"] = glm_phase;
    auto text = value.dump();
    // Bound both record count and bytes. Never silently discard identity evidence.
    if (audit.records.size() >= 262144 || audit.bytes + text.size() > 256 * 1024 * 1024) {
        ++audit.dropped;
        return;
    }
    audit.bytes += text.size();
    audit.records.push_back(std::move(text));
}
}  // namespace

namespace tt::tt_metal::experimental {
bool IsGlmProfileAuditEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("GLM_PROFILE_AUDIT");
        return value != nullptr && std::string_view(value) == "1";
    }();
    return enabled;
}
uint64_t GlmProfileMonotonicNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
void SetGlmProfileContext(int64_t layer, std::string_view phase) {
    if (!IsGlmProfileAuditEnabled()) { return; }
    glm_layer = layer;
    glm_phase = phase;
}
void RecordGlmProfileOperation(uint64_t runtime_id, std::string_view operation) {
    append_glm_audit({{"kind", "operation"}, {"runtime_id_full", runtime_id}, {"operation", operation}});
}
void RecordGlmProfileReplay(uint32_t trace_id, uint32_t cq_id, uint64_t mesh_id) {
    append_glm_audit({{"kind", "replay"}, {"trace_id", trace_id}, {"cq", cq_id}, {"mesh_id", mesh_id}});
}
void RecordGlmProfileClock(uint32_t chip, uint64_t cycles, uint64_t before_ns, uint64_t after_ns,
                           std::string_view source) {
    append_glm_audit({{"kind", "clock"}, {"chip_id", chip}, {"device_cycles", cycles},
                      {"host_before_ns", before_ns}, {"host_after_ns", after_ns}, {"source", source}});
}
std::vector<std::string> DrainGlmProfileAudit() {
    auto& audit = glm_audit();
    std::lock_guard lock(audit.mutex);
    auto result = std::move(audit.records);
    audit.records.clear();
    audit.bytes = 0;
    // Cumulative drops remain visible across every drain; they are never reset.
    result.push_back(AuditJson({{"kind", "audit_quality"}, {"dropped", audit.dropped},
                               {"next_sequence", audit.sequence}, {"enabled", IsGlmProfileAuditEnabled()}}).dump());
    return result;
}
}  // namespace tt::tt_metal::experimental

void tt::RecordGlmProfileDispatch(
    tt_metal::ContextId context_id, tt_metal::detail::ProgramImpl& program,
    uint32_t chip_id, std::optional<uint32_t> trace_id, uint32_t cq_id,
    uint64_t manager_id, uint8_t sub_device_id, uint32_t worker_cores, uint64_t mesh_id) {
    if (!tt_metal::experimental::IsGlmProfileAuditEnabled()) { return; }
    std::vector<std::string> kernels;
    const auto& hal = tt_metal::MetalContext::instance(context_id).hal();
    for (uint32_t i = 0; i < hal.get_programmable_core_type_count(); ++i) {
        for (const auto& [handle, kernel] : program.get_kernels(i)) {
            kernels.push_back(kernel->kernel_source().source_);
        }
    }
    AuditJson value = {{"kind", "dispatch"}, {"runtime_id_full", program.get_runtime_id()},
        {"chip_id", chip_id}, {"cq", cq_id}, {"manager", manager_id},
        {"sub_device", sub_device_id}, {"worker_cores", worker_cores}, {"kernel_sources", kernels}, {"mesh_id", mesh_id}};
    value["trace_id"] = trace_id ? AuditJson(*trace_id) : AuditJson(nullptr);
    append_glm_audit(std::move(value));
}
