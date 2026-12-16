// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host cost of Metal 2.0 per-device run args on the whole mesh:
// - Metal2/...: a Metal 2.0 program on the mesh with 30 named common run args; every iteration calls
//   Program::update_program_run_args first. mode=0: no per-device values, update "address". mode=1: the 30 args have
//   per-device values, update "address" (no drop). mode=2: update the 30 args (dropping their per-device values), then
//   set the same per-device values again on every device. mode=3: only set the same per-device values again (no
//   update).
//   Each iteration enqueues the workload once (non-blocking); the queue is drained outside the timed region.
// - Setter/...: MeshWorkload::update_program_run_args_for_device alone (no enqueue), one call per device.
//   kind=0: 30 scalar common args; kind=1: one scalar runtime arg on each of `cores` cores (0: the whole worker grid).
//   changed=1 alternates between two value sets (changed=0 sets the same values every iteration). The
//   `per_arg_device` counter is the time per (arg x device).

#include <benchmark/benchmark.h>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "tests/tt_metal/tt_metal/api/metal2_host_api/test_helpers.hpp"

#include <cstdint>
#include <utility>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "benchmark_mesh_device.hpp"

namespace {

using namespace tt::tt_metal;
using namespace tt::tt_metal::distributed;

MeshDevice& mesh_device() { return distributed::test::benchmark_mesh_device(); }

constexpr int kDrainEvery = 32;

template <typename BeforeEnqueue = void (*)()>
void run(benchmark::State& state, MeshWorkload& workload, BeforeEnqueue before_enqueue = [] {}) {
    auto& cq = mesh_device().mesh_command_queue(0);
    before_enqueue();
    EnqueueMeshWorkload(cq, workload, false);  // compile, load, assemble
    Finish(cq);
    int since_drain = 0;
    for ([[maybe_unused]] auto _ : state) {
        before_enqueue();
        EnqueueMeshWorkload(cq, workload, false);
        if (++since_drain == kDrainEvery) {
            state.PauseTiming();
            Finish(cq);
            since_drain = 0;
            state.ResumeTiming();
        }
    }
    Finish(cq);
}

namespace m2 = tt::tt_metal;
constexpr uint32_t kMetal2Args = 30;
constexpr char kMetal2Kernel[] = "writer";

m2::ProgramRunArgs metal2_args(bool address, bool values, uint32_t base) {
    const uint32_t results = mesh_device().allocator()->get_base_allocator_addr(HalMemType::L1);
    m2::ProgramRunArgs::KernelRunArgs kernel_args{.kernel = m2::KernelSpecName{kMetal2Kernel}};
    if (address) {
        kernel_args.runtime_arg_values = m2::MakeRuntimeArgsForSingleNode(m2::NodeCoord{0, 0}, {{"address", results}});
    }
    if (values) {
        for (uint32_t i = 0; i < kMetal2Args; i++) {
            kernel_args.common_runtime_arg_values["v" + std::to_string(i)] = base + i;
        }
    }
    m2::ProgramRunArgs args;
    args.kernel_run_args = {std::move(kernel_args)};
    return args;
}

void BM_Metal2(benchmark::State& state) {
    const int64_t mode = state.range(0);
    auto kernel = m2::test_helpers::MakeMinimalGen1DMKernel(kMetal2Kernel, DataMovementProcessor::RISCV_0);
    kernel.runtime_arg_schema.runtime_arg_names = {"address"};
    for (uint32_t i = 0; i < kMetal2Args; i++) {
        kernel.runtime_arg_schema.common_runtime_arg_names.push_back("v" + std::to_string(i));
    }
    kernel.source = m2::KernelSpec::SourceCode{R"(
#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
void kernel_main() {
    volatile tt_l1_ptr uint32_t* destination = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::address));
    destination[0] = get_arg(args::v0);
}
)"};
    const m2::ProgramSpec spec{
        .name = "bench_per_device_metal2",
        .kernels = {kernel},
        .work_units = {m2::test_helpers::MakeMinimalWorkUnit("main", m2::NodeCoord{0, 0}, {kMetal2Kernel})},
    };
    MeshWorkload workload(mesh_device(), spec);
    const MeshCoordinateRange range(mesh_device().shape());
    auto& program = workload.get_programs().at(range);
    program.set_program_run_args(metal2_args(true, true, 0));
    std::vector<m2::ProgramRunArgs> per_device_args;
    for (uint32_t index = 1; index <= range.shape().mesh_size(); index++) {
        per_device_args.push_back(metal2_args(false, true, 1000 * index));
    }
    auto set_per_device = [&] {
        uint32_t index = 0;
        for (const auto& coord : range) {
            workload.update_program_run_args_for_device(range, coord, per_device_args[index++]);
        }
    };
    if (mode != 0) {
        set_per_device();
    }
    const auto update_address = metal2_args(true, false, 0);
    const auto update_values = metal2_args(false, true, 0);
    if (mode == 3) {
        run(state, workload, set_per_device);
    } else if (mode == 2) {
        run(state, workload, [&] {
            program.update_program_run_args(update_values, m2::ValidationMode::SKIP);
            set_per_device();
        });
    } else {
        run(state, workload, [&] { program.update_program_run_args(update_address, m2::ValidationMode::SKIP); });
    }
}

constexpr uint32_t kSetterCommonArgs = 30;
constexpr char kSetterKernelSource[] = R"(
#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
void kernel_main() {}
)";

std::vector<CoreCoord> setter_cores(int64_t count) {
    const auto grid = mesh_device().compute_with_storage_grid_size();
    std::vector<CoreCoord> cores;
    for (uint32_t y = 0; y < grid.y; y++) {
        for (uint32_t x = 0; x < grid.x; x++) {
            if (count == 0 || std::cmp_less(cores.size(), count)) {
                cores.push_back({x, y});
            }
        }
    }
    return cores;
}

void BM_Setter(benchmark::State& state) {
    const bool common = state.range(0) == 0;
    const auto cores = setter_cores(state.range(1));
    const bool changed = state.range(2) != 0;
    const MeshCoordinateRange range(mesh_device().shape());
    const auto num_devices = static_cast<uint32_t>(range.shape().mesh_size());
    const auto num_args = static_cast<uint32_t>(common ? kSetterCommonArgs : cores.size());
    const CoreRangeSet core_set(std::set<CoreRange>(cores.begin(), cores.end()));
    // Two value sets; changed=1 alternates between them.
    auto value = [&](uint32_t set, uint32_t device, uint32_t arg) { return 1 + set + 2 * (device * num_args + arg); };
    uint32_t set = 0;
    auto kernel = m2::test_helpers::MakeMinimalGen1DMKernel(kMetal2Kernel, DataMovementProcessor::RISCV_0);
    kernel.source = m2::KernelSpec::SourceCode{kSetterKernelSource};
    if (common) {
        for (uint32_t i = 0; i < kSetterCommonArgs; i++) {
            kernel.runtime_arg_schema.common_runtime_arg_names.push_back("v" + std::to_string(i));
        }
    } else {
        kernel.runtime_arg_schema.runtime_arg_names = {"seed"};
    }
    const m2::ProgramSpec spec{
        .name = "bench_setter_metal2",
        .kernels = {kernel},
        .work_units = {m2::test_helpers::MakeMinimalWorkUnit("main", core_set, {kMetal2Kernel})},
    };
    MeshWorkload workload(mesh_device(), spec);
    auto& program = workload.get_programs().at(range);
    auto make_args = [&](uint32_t value_set, std::optional<uint32_t> device) {
        m2::ProgramRunArgs::KernelRunArgs kernel_args{.kernel = m2::KernelSpecName{kMetal2Kernel}};
        const uint32_t d = device.value_or(0);
        for (uint32_t i = 0; i < num_args; i++) {
            const uint32_t v = device.has_value() ? value(value_set, d, i) : 0;
            if (common) {
                kernel_args.common_runtime_arg_values["v" + std::to_string(i)] = v;
            } else {
                m2::AddRuntimeArgsForNode(kernel_args.runtime_arg_values, cores[i], {{"seed", v}});
            }
        }
        m2::ProgramRunArgs args;
        args.kernel_run_args = {std::move(kernel_args)};
        return args;
    };
    program.set_program_run_args(make_args(0, std::nullopt));
    std::vector<std::vector<m2::ProgramRunArgs>> per_device(2);
    for (uint32_t s = 0; s < 2; s++) {
        for (uint32_t d = 0; d < num_devices; d++) {
            per_device[s].push_back(make_args(s, d));
        }
    }
    for ([[maybe_unused]] auto _ : state) {
        uint32_t d = 0;
        for (const auto& coord : range) {
            workload.update_program_run_args_for_device(range, coord, per_device[set][d++]);
        }
        set = changed ? set ^ 1 : set;
    }
    state.counters["per_arg_device"] = benchmark::Counter(
        static_cast<double>(num_args) * num_devices,
        benchmark::Counter::kIsIterationInvariantRate | benchmark::Counter::kInvert);
}

BENCHMARK(BM_Metal2)
    ->Name("BM_PerDeviceRuntimeArgs/Metal2")
    ->ArgName("mode")
    ->Arg(0)
    ->Arg(1)
    ->Arg(2)
    ->Arg(3)
    ->Iterations(4000)
    ->Repetitions(3)
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);
BENCHMARK(BM_Setter)
    ->Name("BM_PerDeviceRuntimeArgs/Setter")
    ->ArgNames({"kind", "cores", "changed"})
    ->ArgsProduct({{0}, {0}, {0, 1}})
    ->ArgsProduct({{1}, {15, 0}, {0, 1}})
    ->MinTime(0.5)
    ->Repetitions(3)
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);

}  // namespace
