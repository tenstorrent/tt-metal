// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <benchmark/benchmark.h>
#include <chrono>
#include <fmt/base.h>
#include <cstdint>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <functional>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>
#include <array>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include "hostdevcommon/common_values.hpp"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/buffers/semaphore.hpp"
#include <tt_stl/span.hpp>
#include "test_common.hpp"
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/tt_metal/perf_microbenchmark/common/util.hpp"
#include "perf/perf_contract_benchmark.hpp"
#include <tt-umd/types/xy_pair.hpp>
#include <tt-metalium/utils/math.hpp>
#include "tt_metal/impl/dispatch/device_command.hpp"
#include <tt-metalium/mesh/sub_device.hpp>
#include <impl/dispatch/dispatch_mem_map.hpp>
#include <distributed/mesh_device_impl.hpp>
#include "llrt/hal_types.hpp"

constexpr uint32_t DEFAULT_ITERATIONS = 10000;
constexpr uint32_t DEFAULT_WARMUP_ITERATIONS = 100;
constexpr uint32_t MIN_KERNEL_SIZE_BYTES = 32;  // overhead
constexpr uint32_t DEFAULT_KERNEL_SIZE_K = 1;
constexpr uint32_t MAX_DFBS = 32;
constexpr uint32_t MAX_ARGS = 341;
// Each DFB is one entry of the 16 B L1 alignment. Dispatch sends a fixed-size config entry per DFB, so the size does
// not affect the measured cost.
constexpr uint32_t DFB_ENTRY_SIZE_BYTES = 16;
constexpr const char* PGM_DISPATCH_KERNEL =
    "tests/tt_metal/tt_metal/perf_microbenchmark/dispatch/kernels/pgm_dispatch_perf.cpp";

//////////////////////////////////////////////////////////////////////////////////////////
// Test dispatch program performance
//
// Times dispatching a Metal 2.0 (ProgramSpec) program to M cores, N processors, of various sizes, DFBs, runtime args
//////////////////////////////////////////////////////////////////////////////////////////
using std::vector;
using namespace tt;
using namespace tt::tt_metal::distributed;

static bool dump_test_info = false;

static bool slow_dispatch_enabled() { return std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr; }

// The nodes of the kernels in a test that binds PrefetcherPipes (see PrefetcherPipes).
enum class PrefetcherPipeKernelNodes {
    None,       // The test binds no PrefetcherPipe.
    Receivers,  // Exactly the pipes' receivers.
    // The whole worker rectangle. The nodes that are not receivers are the binding's extra_nodes.
    ReceiversAndExtraNodes,
};

struct TestInfo {
    uint32_t iterations = DEFAULT_ITERATIONS;
    uint32_t warmup_iterations = DEFAULT_WARMUP_ITERATIONS;
    CoreRange workers = {{0, 0}, {0, 0}};
    uint32_t kernel_size{DEFAULT_KERNEL_SIZE_K * 1024};
    uint32_t fast_kernel_cycles{0};
    uint32_t slow_kernel_cycles{0};
    uint32_t nfast_kernels{0};
    uint32_t n_dfbs{0};
    uint32_t n_args{0};
    uint32_t n_common_args{0};
    uint32_t n_sems{0};
    uint32_t n_kgs{1};
    uint32_t n_subdevice_ranges{1};
    bool brisc_enabled{true};
    bool ncrisc_enabled{true};
    bool trisc_enabled{true};
    bool time_just_finish{false};
    bool use_global{false};
    bool use_trace{false};
    bool dispatch_from_eth{false};
    bool use_all_cores{false};
    bool load_prefetcher{false};
    // Use the entire leftmost column of cores.
    bool use_left_cores{false};
    PrefetcherPipeKernelNodes prefetcher_pipe_kernel_nodes{PrefetcherPipeKernelNodes::None};
};

// Returns the address of the last core in the last column of the mesh. Picks a configuration that works with worst-case
// harvesting, for consistency.
std::tuple<uint32_t, uint32_t> get_core_count() {
    uint32_t core_x = 0;
    uint32_t core_y = 0;

    std::string arch_name = tt::tt_metal::hal::get_arch_name();
    if (arch_name == "wormhole_b0") {
        // Three rows harvested.
        core_x = 7;
        core_y = 6;
    } else if (arch_name == "blackhole") {
        // Two columns harvested, plus a row and column used for dispatch cores.
        core_x = 10;
        core_y = 8;
    } else if (arch_name == "quasar") {
        // Emulator grids are small, so default to one core and let -x/-y widen it.
        core_x = 0;
        core_y = 0;
    } else {
        log_fatal(tt::LogTest, "Unexpected ARCH_NAME {}", arch_name);
        exit(0);
    }
    return std::make_tuple(core_x, core_y);
}

void init(const std::vector<std::string>& input_args, TestInfo& info) {
    auto core_count = get_core_count();

    if (test_args::has_command_option(input_args, "-h") || test_args::has_command_option(input_args, "--help")) {
        log_info(LogTest, "Usage:");
        log_info(LogTest, "  -w: warm-up iterations before starting timer (default {}), ", DEFAULT_WARMUP_ITERATIONS);
        log_info(LogTest, "  -i: iterations (default {})", DEFAULT_ITERATIONS);
        log_info(
            LogTest,
            "  -s: size of kernels in powers of 2 bytes (default {}, min {})",
            DEFAULT_KERNEL_SIZE_K * 1024,
            MIN_KERNEL_SIZE_BYTES);
        log_info(LogTest, "  -x: X end of inclusive core range (default {})", 0);
        log_info(LogTest, "  -y: Y end of inclusive core range (default {})", 0);
        log_info(LogTest, "  -c: number of DFBs (default {}, max {})", 0, MAX_DFBS);
        log_info(LogTest, "  -a: number of runtime args (default {}, max {})", 0, MAX_ARGS);
        log_info(
            LogTest, " -ca: number of common runtime args multicast to all cores (default {}, max {})", 0, MAX_ARGS);
        log_info(LogTest, "  -S: number of semaphores (default {}, max {})", 0, NUM_SEMAPHORES);
        log_info(LogTest, " -kg: number of kernel groups (default 1)");
        log_info(LogTest, " -sd: number of subdevices core ranges (default 1)");
        log_info(LogTest, "  -g: use a 4 byte global variable (additional spans");
        log_info(LogTest, " -rs: run \"slow\" kernels for exactly <n> cycles (default 0)");
        log_info(LogTest, " -rf: run \"fast\" kernels for exactly <n> cycles (default 0)");
        log_info(LogTest, " -nf: run <n> fast kernels between slow kernels (default 0)");
        log_info(LogTest, "  -b: disable brisc kernel (default enabled)");
        log_info(LogTest, "  -n: disable ncrisc kernel (default enabled)");
        log_info(LogTest, "  -t: disable trisc kernels (default enabled)");
        log_info(LogTest, "  -f: time just the finish call (default disabled)");
        log_info(LogTest, " -tr: enable trace (default disabled)");
        log_info(LogTest, " -de: dispatch from eth cores (default tensix)");
        log_info(
            LogTest,
            " -ac: use all viable worker cores (default {}x{})",
            std::get<0>(core_count),
            std::get<1>(core_count));
        log_info(LogTest, " -pfl: test prefetcher cache load performance (default disabled)");
        exit(0);
    }

    uint32_t core_x = test_args::get_command_option_uint32(input_args, "-x", 0);
    uint32_t core_y = test_args::get_command_option_uint32(input_args, "-y", 0);

    if (test_args::has_command_option(input_args, "-ac")) {
        core_x = std::get<0>(core_count);
        core_y = std::get<1>(core_count);
    }

    info.warmup_iterations = test_args::get_command_option_uint32(input_args, "-w", DEFAULT_WARMUP_ITERATIONS);
    info.iterations = test_args::get_command_option_uint32(input_args, "-i", DEFAULT_ITERATIONS);
    info.kernel_size = test_args::get_command_option_uint32(input_args, "-s", DEFAULT_KERNEL_SIZE_K * 1024);
    info.n_dfbs = test_args::get_command_option_uint32(input_args, "-c", 0);
    info.n_args = test_args::get_command_option_uint32(input_args, "-a", 0);
    info.n_common_args = test_args::get_command_option_uint32(input_args, "-ca", 0);
    info.n_sems = test_args::get_command_option_uint32(input_args, "-S", 0);
    info.n_kgs = test_args::get_command_option_uint32(input_args, "-kg", 1);
    info.n_subdevice_ranges = test_args::get_command_option_uint32(input_args, "-sd", 1);
    info.use_global = test_args::has_command_option(input_args, "-g");
    info.time_just_finish = test_args::has_command_option(input_args, "-f");
    info.fast_kernel_cycles = test_args::get_command_option_uint32(input_args, "-rf", 0);
    info.slow_kernel_cycles = test_args::get_command_option_uint32(input_args, "-rs", 0);
    info.nfast_kernels = test_args::get_command_option_uint32(input_args, "-nf", 0);
    info.use_trace = test_args::has_command_option(input_args, "-tr");
    info.dispatch_from_eth = test_args::has_command_option(input_args, "-de");
    info.load_prefetcher = test_args::has_command_option(input_args, "-pfl");
    if (info.kernel_size < MIN_KERNEL_SIZE_BYTES) {
        log_fatal(tt::LogTest, "Minimum kernel size is {} bytes", MIN_KERNEL_SIZE_BYTES);
        exit(0);
    }
    if (info.n_dfbs > MAX_DFBS) {
        log_fatal(tt::LogTest, "DFB count must be 0..{}", MAX_DFBS);
        exit(0);
    }
    if (info.n_args > MAX_ARGS) {
        log_fatal(tt::LogTest, "Runtime arg count must be 0..{}", MAX_ARGS);
        exit(0);
    }
    if (info.n_common_args > MAX_ARGS) {
        log_fatal(tt::LogTest, "Common Runtime arg count must be 0..{}", MAX_ARGS);
        exit(0);
    }
    if (info.n_sems > NUM_SEMAPHORES) {
        log_fatal(tt::LogTest, "Sem count must be 0..{}", NUM_SEMAPHORES);
        exit(0);
    }
    if (info.n_kgs > core_x + 1) {
        log_fatal(
            tt::LogTest, "This test uses columns for kernel groups so number of kernel groups must be <= x core range");
        exit(0);
    }
    info.brisc_enabled = !test_args::has_command_option(input_args, "-b");
    info.ncrisc_enabled = !test_args::has_command_option(input_args, "-n");
    info.trisc_enabled = !test_args::has_command_option(input_args, "-t");

    info.workers = CoreRange({0, 0}, {core_x, core_y});

    if (info.nfast_kernels != 0 && info.slow_kernel_cycles <= info.fast_kernel_cycles) {
        log_error(
            tt::LogTest,
            "The number of fast kernels is non-zero, but slow_kernel_ cycles ({}) is <= fast_kernel_cycles ({})",
            info.slow_kernel_cycles,
            info.fast_kernel_cycles);
        log_error(tt::LogTest, "For meaningful results, run multiple fast kernels between single slow kernels");
        exit(0);
    }
}

tt_metal::CoreRangeSet get_subdevice_core_range_set(const TestInfo& info, CoreRange all_core_range) {
    std::set<CoreRange> core_range_set;
    uint32_t total_core_x = all_core_range.end_coord.x - all_core_range.start_coord.x + 1;
    if (info.n_subdevice_ranges > all_core_range.end_coord.x + 1) {
        log_fatal(tt::LogTest, "Too many subdevice ranges for Worker core width");
    }
    if (info.n_subdevice_ranges > all_core_range.end_coord.y + 1) {
        log_fatal(tt::LogTest, "Too many subdevice ranges for Worker core height");
    }
    // Construct/filter each column individually.
    for (size_t i = 0; i < total_core_x; i++) {
        uint32_t subdevice_subtract_amount = 0;
        if (i >= total_core_x - info.n_subdevice_ranges) {
            // First subdevice range is wide, remaining columns shrink by 1 each time.
            uint32_t offset = i - (total_core_x - info.n_subdevice_ranges);
            subdevice_subtract_amount = offset;
        }

        CoreRange column_core_range{
            CoreCoord(all_core_range.start_coord.x + i, all_core_range.start_coord.y),
            CoreCoord(all_core_range.start_coord.x + i, all_core_range.end_coord.y - subdevice_subtract_amount)};

        core_range_set.insert(column_core_range);
    }

    return tt_metal::CoreRangeSet{core_range_set};
}

uint32_t get_num_kernels(const TestInfo& info) {
    uint32_t num_kernels = 0;
    if (info.brisc_enabled) {
        num_kernels++;
    }
    if (info.ncrisc_enabled) {
        num_kernels++;
    }
    if (info.trisc_enabled) {
        num_kernels += 3;  // 3 compute kernels when enabled
    }
    return num_kernels;
}

// The PrefetcherPipes a test binds: one pipe per even row of the workers, sent from the column left of the workers to
// the whole row. The odd rows receive nothing, like the rows a prefetcher's receiver mapping leaves inside a consumer's
// rectangle. The pipes are carved from one space, so they share a config address and every node of a kernel binding
// them gets the same pipe slot entry.
struct PrefetcherPipes {
    // Declared before `pipes`, so it is destroyed after them: a space must outlive the pipes carved from it.
    std::optional<tt_metal::experimental::PrefetcherPipeSpace> space;
    std::vector<tt_metal::experimental::PrefetcherPipe> pipes;
    CoreRangeSet receivers;
};

PrefetcherPipes make_prefetcher_pipes(const TestInfo& info, MeshDevice& mesh_device) {
    const CoreCoord& start = info.workers.start_coord;
    const CoreCoord& end = info.workers.end_coord;
    TT_FATAL(
        start.x > 0,
        "The PrefetcherPipe senders need the column left of the workers, but the workers start at column {}",
        start.x);
    PrefetcherPipes prefetcher_pipes;
    CoreRangeSet senders;
    std::vector<std::pair<CoreCoord, CoreRangeSet>> pipe_cores;
    for (std::size_t y = start.y; y <= end.y; y += 2) {
        const CoreCoord sender{start.x - 1, y};
        const CoreRangeSet row(CoreRange({start.x, y}, {end.x, y}));
        senders = senders.merge(CoreRangeSet(CoreRange(sender)));
        prefetcher_pipes.receivers = prefetcher_pipes.receivers.merge(row);
        pipe_cores.emplace_back(sender, row);
    }
    // Kernels are nullified, so nothing moves through a ring: the smallest legal ring, one L1-aligned entry, is enough.
    prefetcher_pipes.space = tt_metal::experimental::CreatePrefetcherPipeSpace(
        mesh_device.mesh_command_queue(0),
        {.sender_cores = senders,
         .receiver_domain = prefetcher_pipes.receivers,
         .ring_size = tt_metal::hal::get_l1_alignment(),
         .max_receivers_per_pipe = static_cast<uint32_t>(end.x - start.x + 1)});
    prefetcher_pipes.pipes = prefetcher_pipes.space->create_pipes(pipe_cores);
    return prefetcher_pipes;
}

// Builds the test's program. With `prefetcher_pipes` (null when the test binds none), the BRISC kernel binds every
// pipe under one accessor, and the kernels run on the nodes info.prefetcher_pipe_kernel_nodes names.
bool initialize_program(
    const TestInfo& info,
    const std::shared_ptr<MeshDevice>& mesh_device,
    tt_metal::Program& program,
    uint32_t run_cycles,
    PrefetcherPipes* prefetcher_pipes) {
    namespace m2 = tt::tt_metal;
    TT_FATAL(get_num_kernels(info) != 0, "The program needs a kernel; enable BRISC, NCRISC, or TRISC");
    TT_FATAL(
        prefetcher_pipes == nullptr || (info.brisc_enabled && info.n_kgs == 1 && info.n_subdevice_ranges == 1),
        "PrefetcherPipe tests bind the pipes from BRISC on one kernel group, so they need BRISC enabled and support "
        "no kernel groups (n_kgs = {}) or sub-devices (n_subdevice_ranges = {})",
        info.n_kgs,
        info.n_subdevice_ranges);

    m2::KernelSpec::CompilerOptions::Defines defines;
    defines["KERNEL_BYTES"] = std::to_string(info.kernel_size);
    if (run_cycles != 0) {
        defines["KERNEL_RUN_TIME"] = std::to_string(run_cycles);
    }
    if (info.use_global) {
        defines["KERNEL_GLOBAL"] = "1";
    }

    m2::ProgramSpec spec{.name = "pgm_dispatch"};
    for (uint32_t i = 0; i < info.n_sems; i++) {
        spec.semaphores.push_back(
            {.unique_id = m2::SemaphoreSpecName{"sem" + std::to_string(i)}, .target_nodes = info.workers});
    }
    for (uint32_t i = 0; i < info.n_dfbs; i++) {
        spec.dataflow_buffers.push_back(
            {.unique_id = m2::DFBSpecName{"dfb" + std::to_string(i)},
             .entry_size = DFB_ENTRY_SIZE_BYTES,
             .num_entries = 1,
             .data_format_metadata = tt::DataFormat::Float16_b});
    }
    m2::KernelSpec::RuntimeArgSchema arg_schema;
    for (uint32_t i = 0; i < info.n_args; i++) {
        arg_schema.runtime_arg_names.push_back("arg" + std::to_string(i));
    }
    for (uint32_t i = 0; i < info.n_common_args; i++) {
        arg_schema.common_runtime_arg_names.push_back("common_arg" + std::to_string(i));
    }

    m2::ProgramRunArgs run_args;
    m2::experimental::PrefetcherPipeBinding pipe_binding{.accessor_name = "pipe"};
    if (prefetcher_pipes != nullptr) {
        for (std::size_t i = 0; i < prefetcher_pipes->pipes.size(); i++) {
            m2::experimental::PrefetcherPipe& pipe = prefetcher_pipes->pipes[i];
            const m2::experimental::PrefetcherPipeParamName name{"pipe_" + std::to_string(i)};
            pipe_binding.pipe_parameter_names.push_back(name);
            spec.advanced_options.prefetcher_pipe_parameters.push_back(m2::experimental::PrefetcherPipeParameter{
                .unique_id = name,
                .receivers = pipe.receiver_cores(),
                .ring_size = pipe.ring_size(),
                .entry_size = pipe.ring_size()});
            run_args.advanced_options.prefetcher_pipe_args.emplace(
                name, m2::experimental::PrefetcherPipeArgument{pipe});
        }
    }

    // first kernel group is possibly wide, remaining kernel groups are 1 column each
    CoreRange total_kg = {
        info.workers.start_coord, {info.workers.end_coord.x - info.n_kgs + 1, info.workers.end_coord.y}};
    auto grid_size = mesh_device->compute_with_storage_grid_size();
    CoreRange all_core_range{{0, 0}, {grid_size.x - 1, grid_size.y - 1}};
    CoreRangeSet subdevice_core_ranges_set = get_subdevice_core_range_set(info, all_core_range);
    for (uint32_t i = 0; i < info.n_kgs; i++) {
        // Each group adds a define, so every group compiles to distinct binaries.
        defines["KG_" + std::to_string(i)] = "";
        CoreRangeSet kg = CoreRangeSet{total_kg}.intersection(subdevice_core_ranges_set);
        if (prefetcher_pipes != nullptr) {
            kg = info.prefetcher_pipe_kernel_nodes == PrefetcherPipeKernelNodes::ReceiversAndExtraNodes
                     ? CoreRangeSet(info.workers)
                     : prefetcher_pipes->receivers;
            pipe_binding.extra_nodes = kg.subtract(prefetcher_pipes->receivers);
        }

        std::vector<m2::KernelSpec> kernels;
        auto add_kernel = [&](const std::string& name, decltype(m2::KernelSpec::hw_config) hw_config) {
            kernels.push_back(m2::KernelSpec{
                .unique_id = m2::KernelSpecName{name + "_kg" + std::to_string(i)},
                .source = std::filesystem::path{PGM_DISPATCH_KERNEL},
                .compiler_options = {.defines = defines},
                .runtime_arg_schema = arg_schema,
                .hw_config = std::move(hw_config)});
        };
        if (info.brisc_enabled) {
            add_kernel(
                "brisc",
                m2::DataMovementHardwareConfig{
                    .config_1xx = m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::NOC_0}});
        }
        if (info.ncrisc_enabled) {
            add_kernel(
                "ncrisc",
                m2::DataMovementHardwareConfig{
                    .config_1xx = m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = tt_metal::DataMovementProcessor::RISCV_1, .noc = tt_metal::NOC::NOC_1}});
        }
        if (info.trisc_enabled) {
            add_kernel("trisc", m2::ComputeHardwareConfig{});
        }
        if (prefetcher_pipes != nullptr) {
            // BRISC is enabled, so it is the first kernel.
            kernels.front().advanced_options.prefetcher_pipe_bindings.push_back(pipe_binding);
        }

        // Every DFB instance needs exactly one producer and one consumer. The first kernel produces and the last
        // consumes; a lone kernel binds both ends of each DFB.
        for (const auto& dfb : spec.dataflow_buffers) {
            kernels.front().dfb_bindings.push_back(m2::ProducerOf(dfb.unique_id, dfb.unique_id.get()));
            kernels.back().dfb_bindings.push_back(m2::ConsumerOf(dfb.unique_id, dfb.unique_id.get()));
        }

        // Arg values don't affect dispatch cost, so every arg is zero on every node.
        m2::Table<m2::NodeCoord, m2::ArgValue> zero_per_node;
        for (const auto& node : m2::node_range_to_nodes(kg)) {
            zero_per_node.emplace(node, 0);
        }
        m2::WorkUnitSpec work_unit{.name = "kg" + std::to_string(i), .target_nodes = kg};
        for (auto& kernel : kernels) {
            work_unit.kernels.push_back(kernel.unique_id);
            if (info.n_args != 0 || info.n_common_args != 0) {
                m2::KernelRunArgs kernel_args{.kernel = kernel.unique_id};
                for (const auto& name : arg_schema.runtime_arg_names) {
                    kernel_args.runtime_arg_values[name] = zero_per_node;
                }
                for (const auto& name : arg_schema.common_runtime_arg_names) {
                    kernel_args.common_runtime_arg_values[name] = 0;
                }
                run_args.kernel_run_args.push_back(std::move(kernel_args));
            }
            spec.kernels.push_back(std::move(kernel));
        }
        spec.work_units.push_back(std::move(work_unit));

        total_kg.end_coord.x++;
        total_kg.start_coord.x = total_kg.end_coord.x;
    }

    program = m2::Program(*mesh_device, spec);
    program.set_program_run_args(run_args);
    return true;
}

struct FakeBenchmarkState {
    std::vector<int>::iterator begin() { return range.begin(); }
    std::vector<int>::iterator end() { return range.end(); }

    std::vector<int> range{1};
};

// Helper structure to encapsulate program execution logic
struct ProgramExecutor {
    std::function<void()> execute_programs;
    std::function<void()> warmup_programs;
    uint32_t total_program_iterations;

    ProgramExecutor(std::function<void()> exec, std::function<void()> warm, uint32_t total_iters) :
        execute_programs(std::move(exec)), warmup_programs(std::move(warm)), total_program_iterations(total_iters) {}
};

// Helper function to create program executor for standard test
ProgramExecutor create_standard_executor(
    const TestInfo& info,
    std::vector<MeshWorkload>& mesh_workloads,
    std::array<tt_metal::Program, 2>& programs,
    MeshCommandQueue& mesh_cq) {
    // Create mesh workloads
    mesh_workloads.resize(programs.size());
    for (auto i = 0; i < programs.size(); i++) {
        mesh_workloads[i].add_program(
            MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(0, 0)), std::move(programs[i]));
    }
    std::function warmup_func{[&info, &mesh_cq, &mesh_workloads]() {
        for (int i = 0; i < info.warmup_iterations; i++) {
            EnqueueMeshWorkload(mesh_cq, mesh_workloads[0], false);
            for (int j = 0; j < info.nfast_kernels; j++) {
                EnqueueMeshWorkload(mesh_cq, mesh_workloads[1], false);
            }
        }
    }};

    std::function execute_func{[&info, &mesh_cq, &mesh_workloads]() {
        for (int i = 0; i < info.iterations; i++) {
            EnqueueMeshWorkload(mesh_cq, mesh_workloads[0], false);
            for (int j = 0; j < info.nfast_kernels; j++) {
                EnqueueMeshWorkload(mesh_cq, mesh_workloads[1], false);
            }
        }
    }};

    return ProgramExecutor(execute_func, warmup_func, info.iterations);
}

// Helper function to create program executor for prefetcher cache load test
ProgramExecutor create_load_prefetcher_executor(
    const TestInfo& info,
    std::vector<MeshWorkload>& mesh_workloads,
    std::vector<tt_metal::Program>& programs,
    MeshCommandQueue& mesh_cq) {
    // Create mesh workload
    mesh_workloads.resize(programs.size());
    for (auto i = 0; i < programs.size(); i++) {
        mesh_workloads[i].add_program(
            MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(0, 0)), std::move(programs[i]));
    }

    std::function warmup_func{[&info, &mesh_cq, &mesh_workloads]() {
        for (int i = 0; i < info.warmup_iterations; i++) {
            for (auto& mesh_workload : mesh_workloads) {
                EnqueueMeshWorkload(mesh_cq, mesh_workload, false);
            }
        }
    }};

    std::function execute_func{[&info, &mesh_cq, &mesh_workloads]() {
        for (int i = 0; i < info.iterations; i++) {
            for (auto& mesh_workload : mesh_workloads) {
                EnqueueMeshWorkload(mesh_cq, mesh_workload, false);
            }
        }
    }};

    return ProgramExecutor(execute_func, warmup_func, info.iterations * programs.size());
}

// Helper function to setup trace if enabled
template <typename T>
MeshTraceId setup_trace_if_enabled(
    const TestInfo& info, const std::shared_ptr<MeshDevice>& mesh_device, ProgramExecutor& executor) {
    MeshTraceId tid;
    if (info.use_trace) {
        const std::size_t cq_id = 0;
        tid = mesh_device->begin_mesh_trace(mesh_device->mesh_command_queue(cq_id));
        executor.execute_programs();
        mesh_device->end_mesh_trace(mesh_device->mesh_command_queue(cq_id), tid);
        Finish(mesh_device->mesh_command_queue(cq_id));
    }
    return tid;
}

// Helper function to run the benchmark timing loop
template <typename T>
void run_benchmark_timing_loop(
    T& state,
    const TestInfo& info,
    MeshCommandQueue& mesh_cq,
    ProgramExecutor& executor,
    MeshTraceId tid,
    const std::shared_ptr<MeshDevice>& mesh_device) {
    auto execute_func = executor.execute_programs;
    for ([[maybe_unused]] auto _ : state) {
        auto start = std::chrono::system_clock::now();
        if (info.use_trace) {
            mesh_device->replay_mesh_trace(mesh_cq, tid, false);
        } else {
            execute_func();
        }
        if (info.time_just_finish) {
            start = std::chrono::system_clock::now();
        }
        Finish(mesh_cq);
        auto end = std::chrono::system_clock::now();

        if constexpr (std::is_same_v<T, benchmark::State>) {
            auto elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
            state.SetIterationTime(elapsed_seconds.count());
        } else {
            std::chrono::duration<double> elapsed_seconds = (end - start);
            log_info(LogTest, "Ran in {}us", elapsed_seconds.count() * 1000 * 1000);
            log_info(
                LogTest,
                "Ran in {}us per iteration",
                elapsed_seconds.count() * 1000 * 1000 / executor.total_program_iterations);
        }
    }
}

// Helper function to set benchmark counters
template <typename T>
void set_benchmark_counters(
    T& state,
    const TestInfo& info,
    tt_metal::IDevice* device,
    uint32_t total_iterations,
    const std::unordered_map<std::string, uint32_t>& extra_counters = {}) {
    if constexpr (std::is_same_v<T, benchmark::State>) {
        if (dump_test_info) {
            state.counters["cores"] = benchmark::Counter(info.workers.size(), benchmark::Counter::kDefaults);
            state.counters["kernel_size"] = benchmark::Counter(info.kernel_size, benchmark::Counter::kDefaults);
            state.counters["fast_kernel_cycles"] =
                benchmark::Counter(info.fast_kernel_cycles, benchmark::Counter::kDefaults);
            state.counters["slow_kernel_cycles"] =
                benchmark::Counter(info.slow_kernel_cycles, benchmark::Counter::kDefaults);
            state.counters["kgs"] = benchmark::Counter(info.n_kgs, benchmark::Counter::kDefaults);
            state.counters["dfbs"] = benchmark::Counter(info.n_dfbs, benchmark::Counter::kDefaults);
            state.counters["rtas"] = benchmark::Counter(info.n_args, benchmark::Counter::kDefaults);
            state.counters["crtas"] = benchmark::Counter(info.n_common_args, benchmark::Counter::kDefaults);
            state.counters["sems"] = benchmark::Counter(info.n_sems, benchmark::Counter::kDefaults);
            state.counters["brisc_enabled"] = benchmark::Counter(info.brisc_enabled, benchmark::Counter::kDefaults);
            state.counters["ncrisc_enabled"] = benchmark::Counter(info.ncrisc_enabled, benchmark::Counter::kDefaults);
            state.counters["trisc_enabled"] = benchmark::Counter(info.trisc_enabled, benchmark::Counter::kDefaults);

            // Add extra counters
            for (const auto& [key, value] : extra_counters) {
                state.counters[key] = benchmark::Counter(value, benchmark::Counter::kDefaults);
            }
        }

        state.counters["IterationTime"] = benchmark::Counter(
            total_iterations, benchmark::Counter::kIsIterationInvariantRate | benchmark::Counter::kInvert);
        const int aiclk_mhz = get_tt_npu_clock(device);
        state.counters["Clock"] = benchmark::Counter(aiclk_mhz, benchmark::Counter::kDefaults);
        tt::perf::add_case_context(state, "aiclk_mhz", aiclk_mhz);
    }
}

// Helper function to convert from DispatchCoreType to CoreType
CoreType dispatch_core_type_to_core_type(DispatchCoreType dispatch_core_type) {
    switch (dispatch_core_type) {
        case DispatchCoreType::WORKER: return CoreType::WORKER;
        case DispatchCoreType::ETH: return CoreType::ETH;
        default: TT_THROW("invalid dispatch core type");
    }
}

// Helper function to create standard programs
std::array<tt_metal::Program, 2> create_standard_programs(
    const TestInfo& info,
    const std::shared_ptr<MeshDevice>& mesh_device,
    DispatchCoreType /*dispatch_core_type*/,
    PrefetcherPipes* prefetcher_pipes) {
    std::array<tt_metal::Program, 2> programs = {
        tt_metal::CreateProgram(*mesh_device), tt_metal::CreateProgram(*mesh_device)};
    if (!initialize_program(info, mesh_device, programs[0], info.slow_kernel_cycles, prefetcher_pipes) ||
        !initialize_program(info, mesh_device, programs[1], info.fast_kernel_cycles, prefetcher_pipes)) {
        throw std::runtime_error("Standard program creation failed");
    }
    return programs;
}
// Helper function to create prefetcher cache load programs
std::pair<std::vector<tt_metal::Program>, std::unordered_map<std::string, uint32_t>> create_load_prefetcher_programs(
    const TestInfo& info, const std::shared_ptr<MeshDevice>& mesh_device) {
    uint32_t prefetcher_cache_size = tt::tt_metal::MetalContext::instance().dispatch_mem_map().ringbuffer_size();
    uint32_t target_total_size = (3 * prefetcher_cache_size) / 2;
    uint32_t num_kernels = get_num_kernels(info);
    uint32_t estimated_program_size =
        tt::align(info.kernel_size * num_kernels, tt::tt_metal::HostMemDeviceCommand::PROGRAM_PAGE_SIZE);
    uint32_t num_programs = tt::div_up(target_total_size, estimated_program_size);

    log_info(LogTest, "Prefetcher cache load test: prefetcher cache size = {} bytes", prefetcher_cache_size);
    log_info(
        LogTest,
        "Estimated program size = {} bytes, target total program size = {} bytes (1.5x cache)",
        estimated_program_size,
        target_total_size);
    log_info(LogTest, "Creating {} programs for cache overflow test", num_programs);

    std::vector<tt_metal::Program> programs;
    programs.reserve(num_programs);
    for (uint32_t i = 0; i < num_programs; ++i) {
        programs.push_back(tt_metal::CreateProgram(*mesh_device));
    }
    uint32_t kernel_runtime = 2000;  // cycles - short enough to focus on dispatch time

    for (auto& program : programs) {
        if (!initialize_program(info, mesh_device, program, kernel_runtime, /*prefetcher_pipes=*/nullptr)) {
            throw std::runtime_error("Program creation failed for prefetcher cache load test");
        }
    }

    std::unordered_map<std::string, uint32_t> extra_counters = {
        {"num_programs", num_programs},
        {"prefetcher_cache_size", prefetcher_cache_size},
        {"target_program_size", target_total_size}};

    return {std::move(programs), extra_counters};
}

// Helper function to log test configuration
void log_test_configuration(const TestInfo& info) {
    if (info.use_trace) {
        log_info(LogTest, "Running with trace enabled");
    }
    log_info(LogTest, "Warmup iterations: {}", info.warmup_iterations);
    log_info(LogTest, "Iterations: {}", info.iterations);
    log_info(
        LogTest,
        "Grid: ({}-{}) ({} cores)",
        info.workers.start_coord.str(),
        info.workers.end_coord.str(),
        info.workers.size());
    log_info(LogTest, "Kernel size: {}", info.kernel_size);

    if (info.nfast_kernels != 0) {
        log_info(LogTest, "Fast kernel cycles: {}", info.fast_kernel_cycles);
        log_info(LogTest, "Slow kernel cycles: {}", info.slow_kernel_cycles);
        log_info(LogTest, "{} fast kernels between slow kernels", info.nfast_kernels);
    } else {
        log_info(LogTest, "Kernel cycles: {}", info.slow_kernel_cycles);
    }

    log_info(LogTest, "KGs: {}", info.n_kgs);
    log_info(LogTest, "Subdevice core ranges: {}", info.n_subdevice_ranges);
    log_info(LogTest, "DFBs: {}", info.n_dfbs);
    log_info(LogTest, "UniqueRTArgs: {}", info.n_args);
    log_info(LogTest, "CommonRTArgs: {}", info.n_common_args);
    log_info(LogTest, "Sems: {}", info.n_sems);

    if (info.load_prefetcher) {
        log_info(LogTest, "Prefetcher cache load test: ENABLED");
    }
}

template <typename T>
static int pgm_dispatch(T& state, TestInfo info) {
    if constexpr (std::is_same_v<T, benchmark::State>) {
        log_info(LogTest, "Running {}", state.name());
    }

    if (info.use_trace && slow_dispatch_enabled()) {
        if constexpr (std::is_same_v<T, benchmark::State>) {
            state.SkipWithMessage("Trace capture is not supported for slow dispatch");
        } else {
            log_info(tt::LogTest, "Trace capture is not supported for slow dispatch; skipping test");
        }
        return 0;
    }

    // Apply configuration adjustments
    if (info.use_all_cores) {
        auto core_count = get_core_count();
        info.workers = CoreRange({0, 0}, {std::get<0>(core_count), std::get<1>(core_count)});
    }
    if (info.use_left_cores) {
        auto core_count = get_core_count();
        info.workers = CoreRange({0, 0}, {0, std::get<1>(core_count)});
    }
    if (info.prefetcher_pipe_kernel_nodes != PrefetcherPipeKernelNodes::None) {
        // Column 0 holds the pipes' senders, which no kernel of the program runs on.
        info.workers.start_coord.x = 1;
    }

    log_test_configuration(info);

    tt::tt_metal::MetalContext::instance().rtoptions().set_kernels_nullified(true);

    bool pass = true;
    std::shared_ptr<MeshDevice> mesh_device;
    try {
        const ChipId device_id = 0;
        const std::size_t cq_id = 0;
        DispatchCoreType dispatch_core_type = info.dispatch_from_eth ? DispatchCoreType::ETH : DispatchCoreType::WORKER;
        // load_prefetcher_test captures hundreds of programs in a single trace to overflow the
        // prefetcher cache; the captured trace is ~1.03 GB on wormhole_b0 (refs #46983), so the
        // region must comfortably exceed 1 GB.
        size_t trace_region_size = 1'500'000'000;
        std::string arch_name = tt::tt_metal::hal::get_arch_name();
        if (arch_name == std::string("blackhole")) {
            // Blackhole has more cores, so we need more room to store RTAs.
            trace_region_size = 2'500'000'000;
        }
        mesh_device = MeshDevice::create_unit_mesh(
            device_id, DEFAULT_L1_SMALL_SIZE, trace_region_size, 1, DispatchCoreConfig{dispatch_core_type});
        auto& mesh_cq = mesh_device->mesh_command_queue(cq_id);

        auto grid_size = mesh_device->compute_with_storage_grid_size();
        if (info.workers.end_coord.x >= grid_size.x || info.workers.end_coord.y >= grid_size.y) {
            log_fatal(
                LogTest,
                "Requested worker range ({},{}) exceeds device grid ({}x{})",
                info.workers.end_coord.x,
                info.workers.end_coord.y,
                grid_size.x,
                grid_size.y);
            return 1;
        }

        std::vector<tt_metal::SubDevice> sub_devices;
        if (info.n_subdevice_ranges > 1) {
            std::array<CoreRangeSet, NumHalProgrammableCoreTypes> core_ranges;
            auto grid_size = mesh_device->compute_with_storage_grid_size();
            CoreRange all_core_range{{0, 0}, {grid_size.x - 1, grid_size.y - 1}};
            core_ranges[static_cast<size_t>(HalProgrammableCoreType::TENSIX)] =
                get_subdevice_core_range_set(info, all_core_range);
            sub_devices.push_back(tt_metal::SubDevice(core_ranges));
            auto manager = mesh_device->create_sub_device_manager(sub_devices, 1024);
            mesh_device->load_sub_device_manager(manager);
        }

        // Carved before any program places L1 on their cores, and declared before the workloads so the programs that
        // bind them are destroyed first.
        std::optional<PrefetcherPipes> prefetcher_pipes;
        if (info.prefetcher_pipe_kernel_nodes != PrefetcherPipeKernelNodes::None) {
            prefetcher_pipes = make_prefetcher_pipes(info, *mesh_device);
        }

        // Declare program storage at function scope to ensure proper lifetime
        ProgramExecutor executor([]() {}, []() {}, 0);  // Initialize with placeholder
        std::vector<MeshWorkload> mesh_workloads;
        if (info.load_prefetcher) {
            auto [programs, extra_counters] = create_load_prefetcher_programs(info, mesh_device);
            executor = create_load_prefetcher_executor(info, mesh_workloads, programs, mesh_cq);
            // Store extra counters for later use
            if constexpr (std::is_same_v<T, benchmark::State>) {
                if (dump_test_info) {
                    for (const auto& [key, value] : extra_counters) {
                        state.counters[key] = benchmark::Counter(value, benchmark::Counter::kDefaults);
                    }
                }
            }
        } else {
            auto programs = create_standard_programs(
                info, mesh_device, dispatch_core_type, prefetcher_pipes ? &*prefetcher_pipes : nullptr);
            executor = create_standard_executor(info, mesh_workloads, programs, mesh_cq);
        }

        // Set benchmark counters before timing (all values are known at this point)
        set_benchmark_counters(state, info, mesh_device->impl().get_device(0, 0), executor.total_program_iterations);

        // Run warmup
        executor.warmup_programs();

        // Setup trace if enabled
        MeshTraceId tid = setup_trace_if_enabled<T>(info, mesh_device, executor);

        // Run benchmark timing loop
        run_benchmark_timing_loop(state, info, mesh_cq, executor, tid, mesh_device);

        pass &= mesh_device->close();
    } catch (const std::exception& e) {
        pass = false;
        mesh_device->close();
        log_fatal(tt::LogTest, "{}", e.what());
    }

    tt::tt_metal::MetalContext::instance().rtoptions().set_kernels_nullified(false);

    if (pass) {
        log_info(LogTest, "Test Passed");
        return 0;
    }
    if constexpr (std::is_same_v<T, benchmark::State>) {
        state.SkipWithError("Test failed");
    } else {
        log_info(LogTest, "Test failed");
    }
    return 1;
}

static void BM_pgm_dispatch(benchmark::State& state, TestInfo info) {
    info.kernel_size = state.range(0);
    pgm_dispatch(state, info);
}

static void BM_pgm_dispatch_vary_slow_cycles(benchmark::State& state, TestInfo info) {
    info.slow_kernel_cycles = state.range(0);
    pgm_dispatch(state, info);
}

static void BM_pgm_dispatch_random(benchmark::State& state, TestInfo info) { pgm_dispatch(state, info); }

static void Max12288Args(benchmark::internal::Benchmark* b) {
    b->ArgName("kernel_size")->Arg(256)->Arg(512)->Arg(1024)->Arg(2048)->Arg(4096)->Arg(8192)->Arg(12288);
}

static void Max8192Args(benchmark::internal::Benchmark* b) {
    b->ArgName("kernel_size")->Arg(256)->Arg(512)->Arg(1024)->Arg(2048)->Arg(4096)->Arg(8192);
}
static void Range512To12KArgs(benchmark::internal::Benchmark* b) {
    b->ArgName("kernel_size")->Arg(512)->Arg(1024)->Arg(2048)->Arg(4096)->Arg(8192)->Arg(12288);
}

static void KernelCycleArgs(benchmark::internal::Benchmark* b) {
    // Dispatch time for most normal kernels is around 3000-4000 cycles.
    b->ArgName("slow_kernel_cycles")->Arg(0)->Arg(1000)->Arg(2000)->Arg(3000)->Arg(4000)->Arg(5000)->Arg(10000);
}

// Which processors are enabled (BRISC/NCRISC/TRISC); single core unless *_all_cores.
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    brisc_only_trace,
    TestInfo{.warmup_iterations = 5000, .ncrisc_enabled = false, .trisc_enabled = false, .use_trace = true})
    ->Apply(Max12288Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    ncrisc_only_trace,
    TestInfo{.warmup_iterations = 5000, .brisc_enabled = false, .trisc_enabled = false, .use_trace = true})
    ->Apply(Max12288Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    trisc_only_trace,
    TestInfo{.warmup_iterations = 5000, .brisc_enabled = false, .ncrisc_enabled = false, .use_trace = true})
    ->Apply(Max12288Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    brisc_trisc_only_trace,
    TestInfo{.warmup_iterations = 5000, .ncrisc_enabled = false, .use_trace = true})
    ->Apply(Max12288Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(BM_pgm_dispatch, all_processors_trace, TestInfo{.warmup_iterations = 5000, .use_trace = true})
    ->Apply(Max12288Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_all_cores_trace,
    TestInfo{.warmup_iterations = 5000, .use_trace = true, .use_all_cores = true})
    ->Apply(Max12288Args)
    ->UseManualTime();

// Dataflow buffers (n_dfbs). The names say "cb" to keep the history these benchmarks recorded with circular buffers.
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_all_cores_1cb,
    TestInfo{.warmup_iterations = 5000, .n_dfbs = 1, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_all_cores_32cb,
    TestInfo{.warmup_iterations = 5000, .n_dfbs = 32, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_all_cores_1cb_1sem,
    TestInfo{.warmup_iterations = 5000, .n_dfbs = 1, .n_sems = 1, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();

// Unique runtime args (RTAs): per-core values, so cost should scale with core count.
BENCHMARK_CAPTURE(
    BM_pgm_dispatch, all_processors_1_core_1_rta, TestInfo{.warmup_iterations = 5000, .n_args = 1, .use_trace = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    one_processor_all_cores_128_rta,
    TestInfo{
        .warmup_iterations = 5000,
        .n_args = 128,
        .ncrisc_enabled = false,
        .trisc_enabled = false,
        .use_trace = true,
        .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    one_processors_all_cores_1_rta,
    TestInfo{
        .warmup_iterations = 5000,
        .n_args = 1,
        .ncrisc_enabled = false,
        .trisc_enabled = false,
        .use_trace = true,
        .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_all_cores_1_rta,
    TestInfo{.warmup_iterations = 5000, .n_args = 1, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_all_cores_32_rta,
    TestInfo{.warmup_iterations = 5000, .n_args = 32, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_all_cores_128_rta,
    TestInfo{.warmup_iterations = 5000, .n_args = 128, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();

// Common runtime args (CRTAs): shared across all cores, so cost should stay flat as core count grows.
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_1_core_1_crta,
    TestInfo{.warmup_iterations = 5000, .n_common_args = 1, .use_trace = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_1_core_128_crta,
    TestInfo{.warmup_iterations = 5000, .n_common_args = 128, .use_trace = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_all_cores_1_crta,
    TestInfo{.warmup_iterations = 5000, .n_common_args = 1, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_all_cores_32_crta,
    TestInfo{.warmup_iterations = 5000, .n_common_args = 32, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_all_cores_128_crta,
    TestInfo{.warmup_iterations = 5000, .n_common_args = 128, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();

// Semaphores.
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    sems_1_core_1_processor_trace,
    TestInfo{
        .warmup_iterations = 5000, .n_sems = 4, .ncrisc_enabled = false, .trisc_enabled = false, .use_trace = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    sems_all_cores_1_processor_trace,
    TestInfo{
        .warmup_iterations = 5000,
        .n_sems = 4,
        .ncrisc_enabled = false,
        .trisc_enabled = false,
        .use_trace = true,
        .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();

// Combined high-cost configuration: 32 CBs, 128 per-core RTAs, 4 semaphores, all processors, and all cores.
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    maxed_config_params_trace,
    TestInfo{
        .warmup_iterations = 5000, .n_dfbs = 32, .n_args = 128, .n_sems = 4, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();

// Kernel groups (n_kgs): splits cores into independently-configured groups of kernels.
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    kernel_groups_trace,
    TestInfo{.warmup_iterations = 5000, .n_kgs = 8, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    kernel_groups_1_rta_trace,
    TestInfo{.warmup_iterations = 5000, .n_args = 1, .n_kgs = 8, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    kernel_groups_128_rta_trace,
    TestInfo{.warmup_iterations = 5000, .n_args = 128, .n_kgs = 8, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    kernel_groups_1_cb_trace,
    TestInfo{.warmup_iterations = 5000, .n_dfbs = 1, .n_kgs = 8, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    kernel_groups_32_cb_trace,
    TestInfo{.warmup_iterations = 5000, .n_dfbs = 32, .n_kgs = 8, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();

// Slow (compute-bound) kernels: dispatch cost under a long-running kernel, 32 CBs, all cores.
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    10000_kernel_all_cores_all_processors_32_cbs_trace,
    TestInfo{
        .warmup_iterations = 5000, .slow_kernel_cycles = 10000, .n_dfbs = 32, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    5000_kernel_all_cores_all_processors_32_cbs_trace,
    TestInfo{
        .warmup_iterations = 5000, .slow_kernel_cycles = 5000, .n_dfbs = 32, .use_trace = true, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();

// Sweep kernel cycles at a fixed, small (256B) kernel size; intended to be GO-latency-bound.
BENCHMARK_CAPTURE(
    BM_pgm_dispatch_vary_slow_cycles,
    256_bytes_brisc_only_all_processors_trace,
    TestInfo{
        .warmup_iterations = 5000,
        .kernel_size = 256,
        .ncrisc_enabled = false,
        .trisc_enabled = false,
        .use_trace = true,
        .use_all_cores = true})
    ->Apply(KernelCycleArgs)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch_vary_slow_cycles,
    256_bytes_brisc_only_left_processors_subdevices_trace,
    TestInfo{
        .warmup_iterations = 5000,
        .kernel_size = 256,
        .n_subdevice_ranges = 6,
        .ncrisc_enabled = false,
        .trisc_enabled = false,
        .use_trace = true,
        // Use only the left column to allow for a single CoreRange in the kernel group.
        .use_left_cores = true})
    ->Apply(KernelCycleArgs)
    ->UseManualTime();

// PrefetcherPipes: one pipe per even row of the grid, sent from column 0 (see PrefetcherPipes). The kernels run on
// exactly the receivers, one rectangle per receiver row, or on the whole rectangle with the odd rows as the binding's
// extra nodes. The extra nodes get the same pipe slot entry as the receivers, so dispatch writes the rectangle once.
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    prefetcher_pipe_receivers_trace,
    TestInfo{
        .warmup_iterations = 5000,
        .use_trace = true,
        .use_all_cores = true,
        .prefetcher_pipe_kernel_nodes = PrefetcherPipeKernelNodes::Receivers})
    ->Apply(Max8192Args)
    ->UseManualTime();
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    prefetcher_pipe_extra_nodes_trace,
    TestInfo{
        .warmup_iterations = 5000,
        .use_trace = true,
        .use_all_cores = true,
        .prefetcher_pipe_kernel_nodes = PrefetcherPipeKernelNodes::ReceiversAndExtraNodes})
    ->Apply(Max8192Args)
    ->UseManualTime();

// Prefetcher cache load performance test - measures dispatch time with programs 2x cache size
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    load_prefetcher_test,
    TestInfo{.iterations = 5000, .warmup_iterations = 1000, .use_trace = true, .load_prefetcher = true})
    ->Apply(Range512To12KArgs)
    ->UseManualTime();

// Single core, no trace
BENCHMARK_CAPTURE(BM_pgm_dispatch, all_processors_no_trace, TestInfo{.iterations = 1000, .warmup_iterations = 5000})
    ->Apply(Max8192Args)
    ->UseManualTime();
// All cores, no trace
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_all_cores_no_trace,
    TestInfo{.iterations = 1000, .warmup_iterations = 5000, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
// Run time args, no trace
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_all_cores_128_rta_no_trace,
    TestInfo{.iterations = 1000, .warmup_iterations = 5000, .n_args = 128, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
// Circular Buffers, no trace
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    all_processors_all_cores_32cb_no_trace,
    TestInfo{.iterations = 1000, .warmup_iterations = 5000, .n_dfbs = 32, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
// Combined worst case, no trace
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    maxed_config_params_no_trace,
    TestInfo{
        .iterations = 1000, .warmup_iterations = 5000, .n_dfbs = 32, .n_args = 128, .n_sems = 4, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
// 8 kernel groups, no trace
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    kernel_groups_no_trace,
    TestInfo{.iterations = 1000, .warmup_iterations = 5000, .n_kgs = 8, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
// Kernel groups plus 128 runtime args per core, no trace.
BENCHMARK_CAPTURE(
    BM_pgm_dispatch,
    kernel_groups_128_rta_no_trace,
    TestInfo{.iterations = 1000, .warmup_iterations = 5000, .n_args = 128, .n_kgs = 8, .use_all_cores = true})
    ->Apply(Max8192Args)
    ->UseManualTime();
// Dispatch restricted to a subdevice's core range, no trace.
BENCHMARK_CAPTURE(
    BM_pgm_dispatch_vary_slow_cycles,
    256_bytes_brisc_only_left_processors_subdevices_no_trace,
    TestInfo{
        .iterations = 1000,
        .warmup_iterations = 5000,
        .kernel_size = 256,
        .n_subdevice_ranges = 6,
        .ncrisc_enabled = false,
        .trisc_enabled = false,
        // Use only the left column to allow for a single CoreRange in the kernel group.
        .use_left_cores = true})
    ->Apply(KernelCycleArgs)
    ->UseManualTime();

int main(int argc, char** argv) {
    std::vector<std::string> input_args(argv, argv + argc);
    if (test_args::has_command_option(input_args, "--custom")) {
        TestInfo info;
        init(input_args, info);
        FakeBenchmarkState state;
        return pgm_dispatch(state, info);
    }

    if (test_args::has_command_option(input_args, "--dump-test-info")) {
        dump_test_info = true;
    }

    auto core_count = get_core_count();

    benchmark::RegisterBenchmark(
        "BM_pgm_dispatch/kernel_groups_4_shadow",
        BM_pgm_dispatch,
        TestInfo{
            .warmup_iterations = 5000,
            .slow_kernel_cycles = 40000,
            .nfast_kernels = 4,
            .n_kgs = std::get<0>(core_count),
            .use_trace = true,
            .use_all_cores = true})
        ->Apply(Max8192Args)
        ->UseManualTime();
    benchmark::RegisterBenchmark(
        "BM_pgm_dispatch/kernel_groups_5_shadow",
        BM_pgm_dispatch,
        TestInfo{
            .warmup_iterations = 5000,
            .slow_kernel_cycles = 40000,
            .nfast_kernels = 5,
            .n_kgs = std::get<0>(core_count),
            .use_trace = true,
            .use_all_cores = true})
        ->Apply(Max8192Args)
        ->UseManualTime();
    // 4 fast kernels queued behind 1 slow one, testing worker RB queuing, no trace.
    benchmark::RegisterBenchmark(
        "BM_pgm_dispatch/kernel_groups_4_shadow_no_trace",
        BM_pgm_dispatch,
        TestInfo{
            .iterations = 1000,
            .warmup_iterations = 5000,
            .slow_kernel_cycles = 40000,
            .nfast_kernels = 4,
            .n_kgs = std::get<0>(core_count),
            .use_all_cores = true})
        ->Apply(Max8192Args)
        ->UseManualTime();
    // Same as above with 5 queued fast kernels instead of 4, no trace.
    benchmark::RegisterBenchmark(
        "BM_pgm_dispatch/kernel_groups_5_shadow_no_trace",
        BM_pgm_dispatch,
        TestInfo{
            .iterations = 1000,
            .warmup_iterations = 5000,
            .slow_kernel_cycles = 40000,
            .nfast_kernels = 5,
            .n_kgs = std::get<0>(core_count),
            .use_all_cores = true})
        ->Apply(Max8192Args)
        ->UseManualTime();

    if (test_args::has_command_option(input_args, "--random-tests")) {
        // Generate random tests to use when generating a model of dispatch time.
        std::mt19937 gen;

        for (size_t i = 0; i < 400; i++) {
            uint32_t core_count_x = std::uniform_int_distribution{1u, std::get<0>(core_count)}(gen);
            uint32_t core_count_y = std::uniform_int_distribution{1u, std::get<1>(core_count)}(gen);
            TestInfo test_info{};
            test_info.kernel_size = std::uniform_int_distribution(0, 12288)(gen);
            test_info.workers = CoreRange({0, 0}, {core_count_x - 1, core_count_y - 1});
            bool has_dfbs = std::uniform_int_distribution(0, 1)(gen);
            if (has_dfbs) {
                test_info.n_dfbs = std::uniform_int_distribution(0, 32)(gen);
            }
            bool has_args = std::uniform_int_distribution(0, 1)(gen);
            if (has_args) {
                test_info.n_args = std::uniform_int_distribution(0, 128)(gen);
            }
            bool has_sems = std::uniform_int_distribution(0, 1)(gen);
            if (has_sems) {
                test_info.n_sems = std::uniform_int_distribution(0, 4)(gen);
            }
            test_info.n_kgs = std::uniform_int_distribution(1u, core_count_x)(gen);
            // Ensure 1 core is enabled.
            uint32_t cores_enabled = std::uniform_int_distribution(1, 7)(gen);
            test_info.brisc_enabled = cores_enabled & 1;
            test_info.ncrisc_enabled = cores_enabled & 2;
            test_info.trisc_enabled = cores_enabled & 4;
            test_info.use_trace = true;
            benchmark::RegisterBenchmark(
                "BM_pgm_dispatch_random/" + std::to_string(i), BM_pgm_dispatch_random, test_info)
                ->UseManualTime();
        }
    }
    std::string arch_name = tt::tt_metal::hal::get_arch_name();
    if (arch_name == std::string("wormhole_b0")) {
        benchmark::RegisterBenchmark(
            "BM_pgm_dispatch/eth_dispatch",
            BM_pgm_dispatch,
            TestInfo{
                .warmup_iterations = 5000,
                .brisc_enabled = true,
                .ncrisc_enabled = false,
                .trisc_enabled = false,
                .use_trace = true,
                .dispatch_from_eth = true})
            ->Apply(Max8192Args)
            ->UseManualTime();
    }

    tt::perf::declare_metric("IterationTime", {"s", tt::perf::Better::Lower, tt::perf::Aggregate::Min});
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
