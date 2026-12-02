// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-only benchmark (PROTOTYPE) of the code flat run args change: building a unary-shaped ProgramRunArgs
// and applying it with Program::update_program_run_args, name-keyed vs flat rows. Runs on a mock device.
// Skipped unless TT_RUN_ARGS_BENCH=1.
//
//   TT_RUN_ARGS_BENCH=1 unit_tests_api --gtest_filter='*RunArgsBench*'

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/arg_schema.hpp>
#include <tt-metalium/workload/run_args/kernel_args.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "impl/program/program_impl.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal::experimental {
namespace flat_run_args_bench {

using test_helpers::MakeMinimalGen1ComputeKernel;
using test_helpers::MakeMinimalReaderDMKernel;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::MakeMinimalWriterDMKernel;
using test_helpers::MockMeshDeviceFixture;

// Unary's kernels and args: reader/writer take {num_pages, start_id} per node, compute {num_tiles}.
constexpr ArgSchema<Rta<"num_pages", uint32_t>, Rta<"start_id", uint32_t>> kDmRtas{};
constexpr ArgSchema<Rta<"num_tiles", uint32_t>> kComputeRtas{};
const Group<std::string> kDmCrtas = {"chunks_per_row", "chunk_size", "last_chunk_size", "rows_per_tile", "total_rows"};
const Group<std::string> kComputeCrtas = {"packed_scalar1", "packed_scalar2"};

ProgramSpec MakeUnaryShapedSpec(const NodeRange& nodes) {
    auto reader = MakeMinimalReaderDMKernel("reader");
    auto writer = MakeMinimalWriterDMKernel("writer");
    auto compute = MakeMinimalGen1ComputeKernel("compute");
    reader.runtime_arg_schema = {.runtime_arg_names = kDmRtas.rta_names(), .common_runtime_arg_names = kDmCrtas};
    writer.runtime_arg_schema = {.runtime_arg_names = kDmRtas.rta_names(), .common_runtime_arg_names = kDmCrtas};
    compute.runtime_arg_schema = {
        .runtime_arg_names = kComputeRtas.rta_names(), .common_runtime_arg_names = kComputeCrtas};
    ProgramSpec spec;
    spec.name = "unary_shaped";
    spec.kernels = {reader, writer, compute};
    spec.work_units =
        std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("main", NodeRangeSet{nodes}, {"reader", "writer", "compute"})};
    return spec;
}

void AddCommonArgsByName(KernelRunArgs& kra, const Group<std::string>& names, uint32_t seed) {
    for (const auto& name : names) {
        kra.common_runtime_arg_values[name] = seed;
    }
}

// Modes:
//   named      - today: per-node args by name, rebuilt every dispatch.
//   args       - a fresh KernelArgs every dispatch, written through IDs (what the ported unary factory does).
//   persistent - one KernelArgs kept across dispatches; each dispatch only rewrites the values.
enum class Mode { Named, Args, Persistent };
const char* ModeName(Mode mode) {
    switch (mode) {
        case Mode::Named: return "named";
        case Mode::Args: return "args";
        case Mode::Persistent: return "persistent";
    }
    return "?";
}

// Writes the per-node args of one dispatch: what unary's make_run_args does, minus the work split.
void WritePerNodeArgs(ProgramRunArgs& params, const std::vector<NodeCoord>& nodes, Mode mode, uint32_t seed) {
    KernelRunArgs& reader = params.kernel_run_args[0];
    KernelRunArgs& writer = params.kernel_run_args[1];
    KernelRunArgs& compute = params.kernel_run_args[2];
    uint32_t start = 0;
    for (const auto& node : nodes) {
        const uint32_t pages = seed + 8;
        if (mode == Mode::Named) {
            AddRuntimeArgsForNode(reader.runtime_arg_values, node, {{"num_pages", pages}, {"start_id", start}});
            AddRuntimeArgsForNode(writer.runtime_arg_values, node, {{"num_pages", pages}, {"start_id", start}});
            AddRuntimeArgsForNode(compute.runtime_arg_values, node, {{"num_tiles", pages}});
        } else {
            const NodeIndex index = reader.args->index_of(node);
            reader.args->set(index, kDmRtas.rta<"num_pages">(), pages);
            reader.args->set(index, kDmRtas.rta<"start_id">(), start);
            writer.args->set(index, kDmRtas.rta<"num_pages">(), pages);
            writer.args->set(index, kDmRtas.rta<"start_id">(), start);
            compute.args->set(index, kComputeRtas.rta<"num_tiles">(), pages);
        }
        start += pages;
    }
}

// A whole dispatch's run args, built from scratch (named and args modes).
ProgramRunArgs BuildRunArgs(const NodeRangeSet& range, const std::vector<NodeCoord>& nodes, Mode mode, uint32_t seed) {
    ProgramRunArgs params;
    params.kernel_run_args = {
        KernelRunArgs{.kernel = KernelSpecName{"reader"}},
        KernelRunArgs{.kernel = KernelSpecName{"writer"}},
        KernelRunArgs{.kernel = KernelSpecName{"compute"}}};
    if (mode != Mode::Named) {
        params.kernel_run_args[0].args.emplace(kDmRtas.layout(), range);
        params.kernel_run_args[1].args.emplace(kDmRtas.layout(), range);
        params.kernel_run_args[2].args.emplace(kComputeRtas.layout(), range);
    }
    WritePerNodeArgs(params, nodes, mode, seed);
    AddCommonArgsByName(params.kernel_run_args[0], kDmCrtas, seed);
    AddCommonArgsByName(params.kernel_run_args[1], kDmCrtas, seed);
    AddCommonArgsByName(params.kernel_run_args[2], kComputeCrtas, seed);
    return params;
}

struct Timing {
    double build_us;
    double apply_us;
};

double Median(std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

Timing Measure(
    Program& program, const NodeRangeSet& range, const std::vector<NodeCoord>& nodes, Mode mode, int iterations) {
    using Clock = std::chrono::steady_clock;
    std::vector<double> build_us, apply_us;
    build_us.reserve(iterations);
    apply_us.reserve(iterations);
    // Persistent mode keeps one ProgramRunArgs; its common args (name-keyed) are written once.
    ProgramRunArgs kept = BuildRunArgs(range, nodes, Mode::Args, 0);
    for (int i = 0; i < iterations; ++i) {
        const auto seed = static_cast<uint32_t>(i);
        const auto t0 = Clock::now();
        ProgramRunArgs fresh;
        const ProgramRunArgs* params = &kept;
        if (mode == Mode::Persistent) {
            for (auto& kra : kept.kernel_run_args) {
                kra.args->clear_dirty();
            }
            WritePerNodeArgs(kept, nodes, mode, seed);
        } else {
            fresh = BuildRunArgs(range, nodes, mode, seed);
            params = &fresh;
        }
        const auto t1 = Clock::now();
        program.update_program_run_args(*params, ValidationMode::SKIP);
        const auto t2 = Clock::now();
        build_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        apply_us.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
    }
    return {Median(build_us), Median(apply_us)};
}

void RunBench(distributed::MeshDevice& device, const std::string& arch, const std::vector<NodeRange>& ranges) {
    if (std::getenv("TT_RUN_ARGS_BENCH") == nullptr) {
        GTEST_SKIP() << "set TT_RUN_ARGS_BENCH=1 to run";
    }
    constexpr int kWarmup = 200;
    constexpr int kIterations = 3000;
    for (const auto& r : ranges) {
        const NodeRangeSet range{r};
        Program program(device, MakeUnaryShapedSpec(r));
        const std::vector<NodeCoord> nodes = node_range_to_nodes(range, std::nullopt, true);
        program.set_program_run_args(BuildRunArgs(range, nodes, Mode::Named, 0));  // allocates the buffers

        // Alternate the modes twice, after a warmup of each, to show run-to-run spread.
        for (const Mode mode : {Mode::Named, Mode::Args, Mode::Persistent}) {
            Measure(program, range, nodes, mode, kWarmup);
        }
        for (int round = 0; round < 2; ++round) {
            for (const Mode mode : {Mode::Named, Mode::Args, Mode::Persistent}) {
                const Timing t = Measure(program, range, nodes, mode, kIterations);
                std::cout << "BENCH arch=" << arch << " nodes=" << nodes.size() << " mode=" << ModeName(mode)
                          << " build_us=" << t.build_us << " apply_us=" << t.apply_us
                          << " total_us=" << (t.build_us + t.apply_us) << std::endl;
            }
        }
    }
}

class RunArgsBenchWormhole : public MockMeshDeviceFixture<tt::ARCH::WORMHOLE_B0> {};
class RunArgsBenchBlackhole : public MockMeshDeviceFixture<tt::ARCH::BLACKHOLE> {};

// 32 nodes (an 8x4 rectangle, as unary's small-tensor grid) and the full worker grid.
std::vector<NodeRange> BenchRanges(distributed::MeshDevice& device) {
    const auto grid = device.compute_with_storage_grid_size();
    return {NodeRange{{0, 0}, {7, 3}}, NodeRange{{0, 0}, {grid.x - 1, grid.y - 1}}};
}

TEST_F(RunArgsBenchWormhole, CPU_UnaryShapedRunArgs) {
    RunBench(*mesh_device_, "wormhole_b0", BenchRanges(*mesh_device_));
}

TEST_F(RunArgsBenchBlackhole, CPU_UnaryShapedRunArgs) {
    RunBench(*mesh_device_, "blackhole", BenchRanges(*mesh_device_));
}

}  // namespace flat_run_args_bench
}  // namespace tt::tt_metal::experimental
