// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/host_timing.hpp>

#include <array>
#include <chrono>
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
}  // namespace

bool g_enabled = read_enabled();

Accumulator* accumulators() { return g_acc.data(); }

void reset() { g_acc.fill(Accumulator{}); }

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
        case Phase::EnqueueMeshWorkload: return "enqueue_mesh_workload";
        case Phase::EnqCompile: return "enq_compile";
        case Phase::EnqLoadBinaries: return "enq_load_binaries";
        case Phase::EnqGenCommands: return "enq_gen_commands";
        case Phase::EnqCq: return "enq_cq";
        case Phase::EnqUpdateCommands: return "enq_update_commands";
        case Phase::EnqWriteCommands: return "enq_write_commands";
        case Phase::CreateDeviceTensor: return "create_device_tensor";
        case Phase::AllocateBuffer: return "allocate_buffer";
        case Phase::TensorDeallocate: return "tensor_deallocate";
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
