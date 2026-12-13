// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Host-time accounting of the eager op dispatch path, per phase (validation, output allocation, program cache lookup,
// runtime-argument update, enqueue, buffer free, ...). Off unless TT_METAL_HOST_TIMING=1 at process start; when off,
// each scope costs one predictable branch on a global flag. Inclusive cycle counts (TSC) and call counts per phase;
// read them with snapshot() (reset() zeroes them). Single-threaded use is assumed for exact numbers (the counters are
// plain integers): the dispatch path runs on the calling thread.

#include <cstddef>
#include <cstdint>
#include <string_view>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

// Feature test for users that build against several tt-metal trees: per-operation accounting (op_accumulators).
#define TT_HOST_TIMING_HAS_OPS 1

namespace tt::tt_metal::experimental::host_timing {

enum class Phase : uint32_t {
    Launch,             // ttnn device_operation::launch, whole call
    ValidateInputs,     // launch: validate_input_tensors
    CreateOutputs,      // launch: device_operation_t::create_output_tensors
    PlaceOutputs,       // launch: get_mesh_device + place_output_tensors
    CacheLookup,        // launch: program cache lookup (hash, canonical key, find)
    CacheHash,          //   lookup: compute_mesh_workload_hash
    CacheCanonical,     //   lookup: compute_mesh_workload_canonical_key
    CacheHit,           // launch: cache hit handling, enqueue excluded (validate_on_hit, get, factory, override)
    OverrideArgs,       //   hit: override_runtime_arguments / apply_descriptor
    CacheMiss,          // launch: create and cache a mesh workload, enqueue excluded
    EnqueueOp,          // launch: ttnn enqueue_mesh_workload (runtime id, inspector entry, EnqueueMeshWorkload)
    EnqueueInspector,   //   ttnn enqueue: inspector debug entry
    InspectorTraceId,   //     inspector: GetCurrentMeshTraceId
    InspectorEmit,      //     inspector: EmitMeshWorkloadDebugEntry
    EnqueueMeshWorkload,  // tt-metal EnqueueMeshWorkload
    EnqCompile,         //   compile (flag checks once compiled)
    EnqLoadBinaries,    //   load_binaries
    EnqGenCommands,     //   generate_dispatch_commands
    EnqCq,              //   FDMeshCommandQueue::enqueue_mesh_workload
    EnqReserve,         //     reserve_space_in_kernel_config_buffer
    EnqUpdateCommands,  //     update_program_dispatch_commands
    EnqWriteCommands,   //     write_program_commands_to_devices
    CreateDeviceTensor,  // ttnn::create_device_tensor
    AllocateBuffer,     //   tensor_impl::allocate_device_buffer (MeshBuffer::create)
    TensorDeallocate,   // ttnn::Tensor deallocate of device storage (the last owner)
    InspectorPrep,      //     inspector: operation name, flags, the tensors' specs collected
    CdtTopology,        //   create_device_tensor: the output's topology
    CdtWrap,            //   create_device_tensor: Tensor construction and its id
    TensorView,         // tt::tt_metal::view / unchecked_reinterpret_layout of a device tensor (no program)
    ViewMeshBuffer,     //   view: the view's MeshBuffer
    ViewSpec,           //   view: the view's TensorSpec
    ViewTensor,         //   view: MeshTensor, DeviceStorage and Tensor of the view
    Count
};

struct Accumulator {
    uint64_t cycles = 0;
    uint64_t calls = 0;
};

extern bool g_enabled;  // TT_METAL_HOST_TIMING=1 at process start

Accumulator* accumulators();  // Phase::Count entries
// Per operation type (its type name: static storage): Phase::Count entries, created on first use.
Accumulator* op_accumulators(std::string_view op_name);
// (op name, its Phase::Count accumulators) for every operation type seen since the last reset
void for_each_op(void (*fn)(std::string_view op_name, const Accumulator* acc, void* ctx), void* ctx);
std::string_view phase_name(Phase p);
void reset();
double tsc_ghz();  // TSC ticks per nanosecond, measured once

inline uint64_t now_cycles() {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return 0;
#endif
}

class Scope {
public:
    explicit Scope(Phase p) : phase_(p), t0_(g_enabled ? now_cycles() : 0) {}
    ~Scope() {
        if (t0_ != 0) {
            Accumulator& a = accumulators()[static_cast<size_t>(phase_)];
            a.cycles += now_cycles() - t0_;
            a.calls += 1;
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    Phase phase_;
    uint64_t t0_;
};

// A Scope that also accounts the time to its operation type.
class OpScope {
public:
    OpScope(Phase p, std::string_view op_name) : phase_(p), op_name_(op_name), t0_(g_enabled ? now_cycles() : 0) {}
    ~OpScope() {
        if (t0_ != 0) {
            const uint64_t dt = now_cycles() - t0_;
            Accumulator& a = accumulators()[static_cast<size_t>(phase_)];
            a.cycles += dt;
            a.calls += 1;
            Accumulator& o = op_accumulators(op_name_)[static_cast<size_t>(phase_)];
            o.cycles += dt;
            o.calls += 1;
        }
    }
    OpScope(const OpScope&) = delete;
    OpScope& operator=(const OpScope&) = delete;

private:
    Phase phase_;
    std::string_view op_name_;
    uint64_t t0_;
};

}  // namespace tt::tt_metal::experimental::host_timing

#define TT_HOST_TIMING_CAT2(a, b) a##b
#define TT_HOST_TIMING_CAT(a, b) TT_HOST_TIMING_CAT2(a, b)
#define TT_HOST_TIMING_SCOPE(phase)                                                         \
    ::tt::tt_metal::experimental::host_timing::Scope TT_HOST_TIMING_CAT(_tt_host_timing_, __LINE__)( \
        ::tt::tt_metal::experimental::host_timing::Phase::phase)
