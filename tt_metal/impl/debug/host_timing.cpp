// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/host_timing.hpp>

#include <array>
#include <chrono>
#include <unordered_map>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace tt::tt_metal::experimental::host_timing {

namespace {
bool read_enabled() {
    const char* v = std::getenv("TT_METAL_HOST_TIMING");
    return v != nullptr && std::strcmp(v, "0") != 0 && v[0] != '\0';
}
std::array<Accumulator, static_cast<size_t>(Phase::Count)> g_acc{};
std::unordered_map<std::string_view, std::array<Accumulator, static_cast<size_t>(Phase::Count)>>& op_acc() {
    static auto* m = new std::unordered_map<std::string_view, std::array<Accumulator, static_cast<size_t>(Phase::Count)>>();
    return *m;
}
}  // namespace

bool g_enabled = read_enabled();

Accumulator* accumulators() { return g_acc.data(); }

Accumulator* op_accumulators(std::string_view op_name) { return op_acc()[op_name].data(); }

void for_each_op(void (*fn)(std::string_view op_name, const Accumulator* acc, void* ctx), void* ctx) {
    for (const auto& [name, acc] : op_acc()) {
        fn(name, acc.data(), ctx);
    }
}

void reset() {
    g_acc.fill(Accumulator{});
    op_acc().clear();
}

std::string_view phase_name(Phase p) {
    switch (p) {
        case Phase::Launch: return "launch";
        case Phase::ValidateInputs: return "validate_inputs";
        case Phase::CreateOutputs: return "create_outputs";
        case Phase::PlaceOutputs: return "place_outputs";
        case Phase::CacheLookup: return "cache_lookup";
        case Phase::CacheHash: return "cache_hash";
        case Phase::CacheCanonical: return "cache_canonical";
        case Phase::CacheHit: return "cache_hit";
        case Phase::OverrideArgs: return "override_args";
        case Phase::CacheMiss: return "cache_miss";
        case Phase::EnqueueOp: return "enqueue_op";
        case Phase::EnqueueInspector: return "enqueue_inspector";
        case Phase::InspectorTraceId: return "inspector_trace_id";
        case Phase::InspectorEmit: return "inspector_emit";
        case Phase::EnqueueMeshWorkload: return "enqueue_mesh_workload";
        case Phase::EnqCompile: return "enq_compile";
        case Phase::EnqLoadBinaries: return "enq_load_binaries";
        case Phase::EnqGenCommands: return "enq_gen_commands";
        case Phase::EnqCq: return "enq_cq";
        case Phase::EnqReserve: return "enq_reserve";
        case Phase::EnqUpdateCommands: return "enq_update_commands";
        case Phase::EnqWriteCommands: return "enq_write_commands";
        case Phase::CreateDeviceTensor: return "create_device_tensor";
        case Phase::AllocateBuffer: return "allocate_buffer";
        case Phase::TensorDeallocate: return "tensor_deallocate";
        case Phase::InspectorPrep: return "inspector_prep";
        case Phase::CdtTopology: return "cdt_topology";
        case Phase::CdtWrap: return "cdt_wrap";
        case Phase::TensorView: return "tensor_view";
        case Phase::ViewMeshBuffer: return "view_mesh_buffer";
        case Phase::ViewSpec: return "view_spec";
        case Phase::ViewTensor: return "view_tensor";
        case Phase::Count: break;
    }
    return "?";
}

double tsc_ghz() {
    static const double ghz = [] {
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t c0 = now_cycles();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const uint64_t c1 = now_cycles();
        const auto t1 = std::chrono::steady_clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        return ns > 0 ? static_cast<double>(c1 - c0) / ns : 1.0;
    }();
    return ghz;
}

}  // namespace tt::tt_metal::experimental::host_timing
