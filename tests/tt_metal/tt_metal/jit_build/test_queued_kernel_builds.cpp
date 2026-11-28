// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Kernel builds listed by a dry run (jit_build/kernel_build_job.hpp, ProgramImpl::queue_builds) on a mock Blackhole
// device: what a job holds, that the stage builds what the constructor path builds, how failures end, and what happens
// to a list that is never built. CPU only.

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <internal/dry_run.hpp>
#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/experimental/dry_run.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/offline_kernel_compile.hpp>
#include <tt-metalium/memory/cross_program/global_circular_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "api/metal2_host_api/test_helpers/test_helpers.hpp"
#include "common/executor.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/jit_server/jit_compile_rpc_client.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "impl/program/queued_builds.hpp"
#include "jit_build/build.hpp"
#include "jit_build/build_cache_telemetry.hpp"
#include "jit_build/build_env_manager.hpp"
#include "jit_build/kernel_build_job.hpp"
#include "jit_build/jit_build_settings.hpp"

namespace tt::tt_metal {

namespace fs = std::filesystem;

namespace {
// Sets an environment variable while it lives and puts back what was there, also when an assertion returns early.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const std::string& value) : name_(name) {
        if (const char* was = std::getenv(name)) {
            saved_ = was;
        }
        ::setenv(name, value.c_str(), 1);
    }
    ~ScopedEnv() { saved_ ? ::setenv(name_, saved_->c_str(), 1) : ::unsetenv(name_); }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    const char* name_;
    std::optional<std::string> saved_;
};

constexpr const char* kJitServerEnable = "TT_METAL_JIT_SERVER_ENABLE";
constexpr const char* kJitServerEndpoints = "TT_METAL_JIT_SERVER_ENDPOINTS";
constexpr const char* kJitPreprocess = "TT_METAL_JIT_PREPROCESS";

}  // namespace

// One mock Blackhole device of the test's own, on a Metal environment of its own, so that a test can close the device
// and destroy the environment while builds are listed.
class QueuedKernelBuilds : public ::testing::Test {
protected:
    void SetUp() override {
        // Every test builds locally, whatever the environment says: with a compile server on, compile() would build
        // on the server while the test runs the local stage. The tests of the remote stage (below) turn it on again.
        server_configured_ = jit_server::JitCompileRpcClient::enabled();
        local_builds_.emplace(kJitServerEnable, "0");
        // What an earlier test of the process listed or built is not this test's.
        detail::finish_queued_kernel_builds(/*drop_listed=*/true);
        jit_build_cache_clear();
        open_device();
        auto& telemetry = BuildCacheTelemetry::inst();
        if (!telemetry.is_enabled()) {
            telemetry.enable();
        }
    }
    void TearDown() override {
        close_device();
        detail::finish_queued_kernel_builds(/*drop_listed=*/true);
        for (const auto& dir : scratch_) {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
        local_builds_.reset();
    }

    void open_device() {
        env_ = std::make_unique<MetalEnv>(MetalEnvDescriptor{
            .mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
        mesh_device_ = distributed::MeshDevice::open_mesh_device(
            *env_, distributed::MeshDeviceConfig(distributed::MeshShape{1, 1}));
    }
    void close_device() {
        mesh_device_.reset();
        env_.reset();
    }

    IDevice* device() { return mesh_device_.get(); }
    const DeviceBuildEnv& build_env() {
        return mesh_device_->impl().metal_context().build_env_manager().get_device_build_env(mesh_device_->build_id());
    }
    std::string kernel_root() { return build_env().build_env.get_out_kernel_root_path(); }

    // A marker no other test and no other run of this test uses in a kernel, so the kernel hashes are this test's
    // also in a kernel cache that is shared.
    std::string marker(const std::string& what) {
        return what + "_" + std::to_string(::getpid()) + "_" + std::to_string(++marker_count_);
    }

    // The directories of a compiled program's kernels, relative to the kernel root: "<name>/<hash>/".
    static std::vector<std::string> kernel_names(Program& program) {
        std::vector<std::string> names;
        for (size_t handle = 0; handle < program.impl().num_kernels(); handle++) {
            names.push_back(program.impl().get_kernel(handle)->get_full_kernel_name());
        }
        return names;
    }

    using Files = std::map<std::string, std::string>;
    // The binaries and the cache bookkeeping a build of the kernels writes: every .elf, .build_state and .dephash
    // file.
    Files kernel_files(const std::vector<std::string>& names) {
        Files files;
        for (const auto& name : names) {
            const fs::path dir = fs::path(kernel_root()) / name;
            if (!fs::exists(dir)) {
                continue;
            }
            for (const auto& entry : fs::recursive_directory_iterator(dir)) {
                const std::string file = entry.path().filename().string();
                const bool wanted = entry.path().extension() == ".elf" || file == ".build_state" ||
                                    entry.path().extension() == ".dephash";
                // <target>.elf.xip.elf is made from the ELF when a program loads it, not by a build.
                if (!entry.is_regular_file() || !wanted || file.find(".xip.") != std::string::npos) {
                    continue;
                }
                std::ifstream in(entry.path(), std::ios::binary);
                files[fs::relative(entry.path(), kernel_root()).string()] =
                    std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
            }
        }
        return files;
    }
    static size_t count_elfs(const Files& files) {
        return std::ranges::count_if(files, [](const auto& file) { return file.first.ends_with(".elf"); });
    }
    void remove_kernels(const std::vector<std::string>& names) {
        for (const auto& name : names) {
            fs::remove_all(fs::path(kernel_root()) / name);
        }
        // What this process knows it has built is forgotten with the files.
        jit_build_cache_clear();
    }

    // A legacy program with one inline data-movement kernel.
    Program inline_dm_program(const std::string& source) {
        Program program = CreateProgram(*mesh_device_);
        CreateKernelFromString(program, source, CoreCoord{0, 0}, DataMovementConfig{});
        return program;
    }
    static std::string trivial_source(const std::string& unique) {
        return "void kernel_main() {\n    volatile const char* queued = \"" + unique + "\";\n    (void)queued;\n}\n";
    }

    // For a CorpusEntry (below): the stage builds the files the normal path builds, and the next process finds them.
    template <typename Entry>
    void expect_stage_builds_what_the_normal_path_builds(const Entry& entry);

    std::unique_ptr<MetalEnv> env_;
    std::shared_ptr<distributed::MeshDevice> mesh_device_;
    std::vector<fs::path> scratch_;
    int marker_count_ = 0;
    bool server_configured_ = false;
    std::optional<ScopedEnv> local_builds_;
};

namespace {

constexpr const char* kChildMode = "TT_QUEUED_BUILDS_TEST_CHILD";
constexpr const char* kChildMarker = "TT_QUEUED_BUILDS_TEST_MARKER";

// Runs one test of this binary in a new process and returns its exit status.
int run_child(const std::string& test, const std::string& mode, const std::string& marker, const std::string& cache) {
    const std::string log = (fs::temp_directory_path() / ("queued_builds_child_" + marker + ".log")).string();
    const std::string command = fmt::format(
        "{}={} {}={} {} '{}' --gtest_filter='QueuedKernelBuilds.{}' > '{}' 2>&1",
        kChildMode,
        mode,
        kChildMarker,
        marker,
        cache.empty() ? std::string() : "TT_METAL_CACHE='" + cache + "'",
        fs::read_symlink("/proc/self/exe").string(),
        test,
        log);
    const int status = std::system(command.c_str());
    const int exit_status = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    if (exit_status == 0) {
        std::error_code ec;
        fs::remove(log, ec);
    } else {
        ADD_FAILURE() << "the child process ended with status " << exit_status << "; its output is in " << log;
    }
    return exit_status;
}

bool is_child(const std::string& mode) {
    const char* value = std::getenv(kChildMode);
    return value != nullptr && mode == value;
}

}  // namespace

// ---- what a job holds ----

TEST_F(QueuedKernelBuilds, CPU_ListingBuildsNothingAndLeavesNothingOnTheExecutor) {
    const uint32_t compiled_before = BuildCacheTelemetry::inst().get_compile_count();
    Program program = inline_dm_program(trivial_source(marker("listing")));

    program.impl().queue_builds(device());

    EXPECT_EQ(queued_builds_listed(), 1u);
    EXPECT_EQ(detail::GetExecutor().num_topologies(), 0u) << "a listed build is a task on the executor";
    EXPECT_EQ(BuildCacheTelemetry::inst().get_compile_count(), compiled_before);
    EXPECT_FALSE(program.impl().is_compiled());

    const auto stage = build_queued_kernels();
    EXPECT_EQ(stage.built, 1u);
    EXPECT_EQ(stage.failed, 0u);
    EXPECT_EQ(queued_builds_listed(), 0u);
    EXPECT_GT(BuildCacheTelemetry::inst().get_compile_count(), compiled_before);
}

TEST_F(QueuedKernelBuilds, CPU_JobsAreBuiltAfterTheProgramTheDeviceAndTheEnvironmentAreGone) {
    std::vector<std::string> names;
    std::string root;
    const std::string dm_source = trivial_source(marker("gone_dm"));
    const std::string compute_define = marker("gone_compute");
    const auto make_program = [&] {
        Program program = CreateProgram(*mesh_device_);
        CreateKernelFromString(program, dm_source, CoreCoord{0, 0}, DataMovementConfig{});
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp",
            CoreCoord{0, 0},
            ComputeConfig{.defines = {{"QUEUED_BUILDS_TEST", compute_define}}});
        return program;
    };
    {
        Program program = make_program();
        program.impl().queue_builds(device());
        EXPECT_EQ(queued_builds_listed(), 2u);
    }
    // The program and its kernels are destroyed, the device is closed, and its Metal environment, context and build
    // environment manager are destroyed. The jobs read none of them.
    close_device();

    const auto stage = build_queued_kernels();
    EXPECT_EQ(stage.built, 2u);
    EXPECT_EQ(stage.failed, 0u) << (stage.failures.empty() ? "" : stage.failures.front());
    EXPECT_EQ(stage.dropped, 0u);

    // A device opened afterwards finds both kernels built: nothing is compiled for the same program.
    open_device();
    const uint32_t compiled_before = BuildCacheTelemetry::inst().get_compile_count();
    Program program = make_program();
    program.impl().compile(device());
    EXPECT_EQ(BuildCacheTelemetry::inst().get_compile_count(), compiled_before);
    EXPECT_EQ(count_elfs(kernel_files(kernel_names(program))), 4u) << "one data-movement and three compute binaries";
}

TEST_F(QueuedKernelBuilds, CPU_SameKernelIsListedOnce) {
    const std::string source = trivial_source(marker("once"));
    Program first = inline_dm_program(source);
    Program second = inline_dm_program(source);

    first.impl().queue_builds(device());
    second.impl().queue_builds(device());
    first.impl().queue_builds(device());

    EXPECT_EQ(queued_builds_listed(), 1u);
    const auto stage = build_queued_kernels();
    EXPECT_EQ(stage.built, 1u);
    // Built: not listed again until the kernel cache is cleared.
    second.impl().queue_builds(device());
    EXPECT_EQ(queued_builds_listed(), 0u);
    jit_build_cache_clear();
    second.impl().queue_builds(device());
    EXPECT_EQ(queued_builds_listed(), 1u);
}

TEST_F(QueuedKernelBuilds, CPU_KernelFoundOnDiskIsCountedAsPresentNotAsBuilt) {
    // Another process built the kernel: the files are in the kernel cache, this process remembers nothing.
    const std::string source = trivial_source(marker("present"));
    Program first = inline_dm_program(source);
    first.impl().compile(device());
    jit_build_cache_clear();
    const uint32_t compiled_before = BuildCacheTelemetry::inst().get_compile_count();
    const size_t built_before = internal::dry_run::queued_builds().built;

    inline_dm_program(source).impl().queue_builds(device());
    ASSERT_EQ(queued_builds_listed(), 1u);
    const auto stage = build_queued_kernels();

    EXPECT_EQ(stage.built, 0u) << "a kernel that was not compiled is counted as built by the queue";
    EXPECT_EQ(stage.present, 1u);
    EXPECT_EQ(stage.failed + stage.dropped, 0u);
    EXPECT_EQ(internal::dry_run::queued_builds().built, built_before);
    EXPECT_EQ(BuildCacheTelemetry::inst().get_compile_count(), compiled_before);
    remove_kernels(kernel_names(first));
}

// A kernel with precompiled binaries on disk is loaded, not built: nothing is listed for it. The lookup goes by the
// kernel's full name, so it has to be asked of the prepared copy; asked of the program's own kernel, which has no name
// before its compile, it finds nothing, and with the policy "missing binaries are an error" the listing throws.
TEST_F(QueuedKernelBuilds, CPU_KernelWithPrecompiledBinariesOnDiskIsNotListed) {
    const fs::path dir = fs::temp_directory_path() / marker("queued_builds_precompiled");
    scratch_.push_back(dir);
    fs::create_directories(dir);
    const fs::path kernel_file = dir / "precompiled_kernel.cpp";
    std::ofstream(kernel_file) << trivial_source(marker("precompiled"));
    using Policy = experimental::PrecompiledKernelConfig::FallbackPolicy;
    const auto make_program = [&](const std::string& precompiled_dir, Policy policy) {
        Program program = CreateProgram(*mesh_device_);
        experimental::CreateKernelFromPrecompiled(
            program,
            kernel_file.string(),
            CoreCoord{0, 0},
            DataMovementConfig{},
            experimental::PrecompiledKernelConfig{.precompiled_dir = precompiled_dir, .fallback_policy = policy});
        return program;
    };

    // The binaries, built once into this device's kernel cache: it has the layout of a precompiled directory,
    // "<name>/<hash>/", so it stands in for one below.
    Program built = make_program((dir / "none_here").string(), Policy::JitCompile);
    built.impl().compile(device());
    jit_build_cache_clear();

    Program program = make_program(kernel_root(), Policy::Error);
    EXPECT_NO_THROW(program.impl().queue_builds(device()));
    EXPECT_EQ(queued_builds_listed(), 0u);
    // And its compile loads them, as before.
    EXPECT_NO_THROW(program.impl().compile(device()));
    remove_kernels(kernel_names(built));
}

// ---- the stage builds what the constructor path builds ----

namespace {
struct CorpusEntry {
    std::string name;
    // A fresh program of the same content each time.
    std::function<Program()> make;
    // Builds the program's kernels the normal way: compile() for a legacy program, the constructor for a spec.
    std::function<void(Program&)> build_normally;
    // Lists the builds of a program of the same content, and lets go of it.
    std::function<void()> queue;
    size_t binaries = 0;
};
}  // namespace

template <typename Entry>
void QueuedKernelBuilds::expect_stage_builds_what_the_normal_path_builds(const Entry& entry) {
    SCOPED_TRACE(entry.name);
    auto& telemetry = BuildCacheTelemetry::inst();

    // The constructor path, twice, each time into an empty cache directory: is a build reproducible at all?
    Program first = entry.make();
    entry.build_normally(first);
    const auto names = kernel_names(first);
    const Files normal = kernel_files(names);
    ASSERT_EQ(count_elfs(normal), entry.binaries);
    remove_kernels(names);
    Program second = entry.make();
    entry.build_normally(second);
    ASSERT_EQ(kernel_names(second), names);
    const Files normal_again = kernel_files(names);
    ASSERT_EQ(normal_again, normal) << "the same routine twice does not give the same files; nothing to compare";

    // The queue: listed (nothing on disk), then built by the stage, into an empty cache directory again.
    remove_kernels(names);
    entry.queue();
    EXPECT_TRUE(kernel_files(names).empty()) << "listing a build wrote a binary or a bookkeeping file";
    const auto stage = build_queued_kernels();
    EXPECT_EQ(stage.failed, 0u) << (stage.failures.empty() ? "" : stage.failures.front());
    EXPECT_EQ(stage.dropped, 0u);
    EXPECT_EQ(stage.built, names.size());
    const Files queued = kernel_files(names);
    EXPECT_EQ(count_elfs(queued), entry.binaries);
    for (const auto& [file, content] : normal) {
        ASSERT_TRUE(queued.contains(file)) << file << " is not written by the stage";
        EXPECT_TRUE(queued.at(file) == content) << file << " differs from the constructor path's";
    }
    EXPECT_EQ(queued.size(), normal.size());

    // What the next process finds: nothing remembered in memory, the files of the stage on disk. Nothing is
    // compiled for the same program.
    jit_build_cache_clear();
    const uint32_t compiled_before = telemetry.get_compile_count();
    const uint32_t hits_before = telemetry.get_cache_hit_count();
    Program after = entry.make();
    entry.build_normally(after);
    EXPECT_EQ(telemetry.get_compile_count(), compiled_before) << "the stage's files are not a cache hit";
    EXPECT_GT(telemetry.get_cache_hit_count(), hits_before);
    remove_kernels(names);
}

TEST_F(QueuedKernelBuilds, CPU_StageBuildsTheBinariesAndBookkeepingTheConstructorPathBuilds) {
    const distributed::MeshCoordinateRange all_devices(mesh_device_->shape());
    std::vector<CorpusEntry> corpus;
    const auto add_legacy = [&](const std::string& name, size_t binaries, std::function<Program()> make) {
        corpus.push_back(
            {.name = name,
             .make = make,
             .build_normally = [this](Program& program) { program.impl().compile(device()); },
             .queue = [this, make] { make().impl().queue_builds(device()); },
             .binaries = binaries});
    };

    add_legacy("data movement kernel from a file", 1, [this, unique = marker("dm_file")] {
        Program program = CreateProgram(*mesh_device_);
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
            CoreCoord{0, 0},
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_1,
                .noc = NOC::RISCV_1_default,
                .compile_args = {3, 5},
                .defines = {{"QUEUED_BUILDS_TEST", unique}}});
        return program;
    });
    add_legacy("compute kernel from a file, with circular buffers", 3, [this, unique = marker("compute_file")] {
        Program program = CreateProgram(*mesh_device_);
        CreateCircularBuffer(
            program,
            CoreCoord{0, 0},
            CircularBufferConfig(2048, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}})
                .set_page_size(tt::CBIndex::c_0, 2048));
        CreateCircularBuffer(
            program,
            CoreCoord{0, 0},
            CircularBufferConfig(1088, {{tt::CBIndex::c_16, tt::DataFormat::Bfp8_b}})
                .set_page_size(tt::CBIndex::c_16, 1088));
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp",
            CoreCoord{0, 0},
            ComputeConfig{
                .math_fidelity = MathFidelity::HiFi4,
                .compile_args = {7},
                .defines = {{"QUEUED_BUILDS_TEST", unique}}});
        return program;
    });
    add_legacy("kernel with named compile-time arguments", 1, [this, unique = marker("named_args")] {
        Program program = CreateProgram(*mesh_device_);
        CreateKernelFromString(
            program,
            "#include <cstdint>\nvoid kernel_main() {\n    constexpr uint32_t size = "
            "get_named_compile_time_arg_val(\"buffer_size\");\n    volatile uint32_t use = size + "
            "get_named_compile_time_arg_val(\"count\");\n    (void)use;\n    volatile const char* queued = \"" +
                unique + "\";\n    (void)queued;\n}\n",
            CoreCoord{0, 0},
            DataMovementConfig{.named_compile_args = {{"buffer_size", 4096}, {"count", 3}}});
        return program;
    });
    add_legacy("inline data-movement kernel", 1, [this, source = trivial_source(marker("inline"))] {
        return inline_dm_program(source);
    });
    {
        // Metal 2.0: a data-movement producer and a compute consumer bound to one dataflow buffer.
        auto spec = std::make_shared<ProgramSpec>(test_helpers::MakeMinimalGen1ValidProgramSpec());
        for (auto& kernel : spec->kernels) {
            kernel.source = KernelSpec::SourceCode{
                "void kernel_main() {\n    volatile const char* queued = \"" + marker("spec") +
                "\";\n    (void)queued;\n}\n"};
        }
        corpus.push_back(
            {.name = "Metal 2.0 ProgramSpec, two kernels with a dataflow buffer binding",
             .make = [this, spec, all_devices] { return Program(*mesh_device_, *spec); },
             .build_normally = [](Program&) {},
             .queue = [this,
                       spec,
                       all_devices] { internal::dry_run::queue_kernel_builds(*mesh_device_, all_devices, *spec); },
             .binaries = 4});
    }

    for (const auto& entry : corpus) {
        expect_stage_builds_what_the_normal_path_builds(entry);
    }
}

// The same for the kernel types the corpus above does not reach on a worker core.
TEST_F(QueuedKernelBuilds, CPU_StageBuildsAnEthernetKernelAsCompileDoes) {
    const auto idle_cores = mesh_device_->impl().get_devices().front()->get_inactive_ethernet_cores();
    if (idle_cores.empty()) {
        GTEST_SKIP() << "The mock device has no idle ethernet core.";
    }
    // The same core in every run of the test.
    const CoreCoord core = *std::set<CoreCoord>(idle_cores.begin(), idle_cores.end()).begin();
    const std::function<Program()> make = [this, core, unique = marker("eth")] {
        Program program = CreateProgram(*mesh_device_);
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
            core,
            EthernetConfig{.eth_mode = Eth::IDLE, .noc = NOC::NOC_0, .defines = {{"QUEUED_BUILDS_TEST", unique}}});
        return program;
    };
    expect_stage_builds_what_the_normal_path_builds(CorpusEntry{
        .name = "ethernet kernel on an idle ethernet core",
        .make = make,
        .build_normally = [this](Program& program) { program.impl().compile(device()); },
        .queue = [this, make] { make().impl().queue_builds(device()); },
        .binaries = 1});
}

TEST_F(QueuedKernelBuilds, CPU_StageBuildsADramKernelAsCompileDoes) {
    // Programmable DRAM cores are found from the firmware of a board; on a mock device they have to be asked for.
    close_device();
    {
        const ScopedEnv dram_cores("TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES", "1");
        open_device();
    }
    if (!mesh_device_->impl().metal_context().hal().has_programmable_core_type(HalProgrammableCoreType::DRAM)) {
        GTEST_SKIP() << "The device has no programmable DRAM cores.";
    }
    const std::function<Program()> make = [this, unique = marker("dram")] {
        Program program = CreateProgram(*mesh_device_);
        // Subchannel 0 of a DRAM view runs no DRISC firmware (see test_noc.cpp), so subchannel 1.
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/streams/stream_reg_read_write.cpp",
            CoreCoord{0, 1},
            DramConfig{.noc = NOC::NOC_0, .defines = {{"QUEUED_BUILDS_TEST", unique}}});
        return program;
    };
    expect_stage_builds_what_the_normal_path_builds(CorpusEntry{
        .name = "DRAM kernel",
        .make = make,
        .build_normally = [this](Program& program) { program.impl().compile(device()); },
        .queue = [this, make] { make().impl().queue_builds(device()); },
        .binaries = 1});
}

TEST_F(QueuedKernelBuilds, CPU_ASecondProcessFindsWhatTheStageBuilt) {
    const char* child_marker = std::getenv(kChildMarker);
    const std::string unique = child_marker != nullptr ? child_marker : marker("second_process");
    Program program = inline_dm_program(trivial_source(unique));
    if (is_child("second_process")) {
        const uint32_t compiled_before = BuildCacheTelemetry::inst().get_compile_count();
        const uint32_t hits_before = BuildCacheTelemetry::inst().get_cache_hit_count();
        program.impl().compile(device());
        EXPECT_EQ(BuildCacheTelemetry::inst().get_compile_count(), compiled_before);
        EXPECT_GT(BuildCacheTelemetry::inst().get_cache_hit_count(), hits_before);
        return;
    }
    program.impl().queue_builds(device());
    ASSERT_EQ(build_queued_kernels().built, 1u);
    EXPECT_EQ(run_child("CPU_ASecondProcessFindsWhatTheStageBuilt", "second_process", unique, ""), 0)
        << "a second process compiled the kernel the stage built";
}

// ---- a dry launch, then a real compile of the same program ----

TEST_F(QueuedKernelBuilds, CPU_QueueLeavesTheProgramAsItWasAndItsCompileBuildsTheSameKernels) {
    // A program with a global circular buffer and a local buffer aligned to it: preparing its kernels adds the
    // reserved define ALIGN_LOCAL_CBS_TO_REMOTE_CBS, which is fatal to add twice.
    const CoreCoord sender_core(0, 0);
    const CoreRangeSet receiver_cores(CoreRange({1, 1}, {2, 2}));
    const std::vector<std::pair<CoreCoord, CoreRangeSet>> mapping = {{sender_core, receiver_cores}};
    auto global_cb = experimental::GlobalCircularBuffer(*mesh_device_, mapping, 3200, BufferType::L1);

    Program program = CreateProgram(*mesh_device_);
    CircularBufferConfig cb_config(32);
    cb_config.remote_index(31).set_page_size(32).set_data_format(tt::DataFormat::Float16_b);
    cb_config.index(0).set_page_size(32).set_data_format(tt::DataFormat::Float16_b);
    experimental::CreateCircularBuffer(program, receiver_cores, cb_config, global_cb);
    const std::string unique = marker("aligned");
    const KernelHandle dm = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        receiver_cores,
        DataMovementConfig{.defines = {{"QUEUED_BUILDS_TEST", unique}}});
    const KernelHandle compute = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp",
        receiver_cores,
        ComputeConfig{.defines = {{"QUEUED_BUILDS_TEST", unique}}});
    const auto defines_before = program.impl().get_kernel(dm)->defines();

    // A dry launch, twice (a workload kept in the program cache is launched again).
    program.impl().queue_builds(device());
    program.impl().queue_builds(device());

    for (const KernelHandle handle : {dm, compute}) {
        const auto kernel = program.impl().get_kernel(handle);
        EXPECT_FALSE(kernel->defines().contains("ALIGN_LOCAL_CBS_TO_REMOTE_CBS")) << "the queue wrote the kernel";
        EXPECT_TRUE(kernel->get_full_kernel_name().empty()) << "the queue named the kernel";
    }
    EXPECT_EQ(program.impl().get_kernel(dm)->defines(), defines_before);
    EXPECT_FALSE(program.impl().is_compiled());
    EXPECT_EQ(queued_builds_listed(), 2u);
    const auto stage = build_queued_kernels();
    EXPECT_EQ(stage.built, 2u);
    EXPECT_EQ(stage.failed, 0u) << (stage.failures.empty() ? "" : stage.failures.front());

    // The real launch of the same program: no reserved-define fatal, and the kernels it needs are the ones built.
    const uint32_t compiled_before = BuildCacheTelemetry::inst().get_compile_count();
    EXPECT_NO_THROW(program.impl().compile(device()));
    EXPECT_TRUE(program.impl().is_compiled());
    EXPECT_EQ(BuildCacheTelemetry::inst().get_compile_count(), compiled_before)
        << "the real compile built a kernel the queue had not built: the hashes differ";
    EXPECT_TRUE(program.impl().get_kernel(dm)->defines().contains("ALIGN_LOCAL_CBS_TO_REMOTE_CBS"));
    EXPECT_EQ(count_elfs(kernel_files(kernel_names(program))), 4u);
    remove_kernels(kernel_names(program));
}

TEST_F(QueuedKernelBuilds, CPU_StageAndCompileOfTheSameProgramAtTheSameTimeShareNothing) {
    // The data race the review named: a dry launch lists a program's builds, and the same program (kept in the ttnn
    // program cache) is compiled for real while the builds run. compile() writes the program's kernels (name,
    // defines); a job reads its own snapshot. Run under the thread sanitizer, this test is the proof; without it, it
    // checks that both ends are right.
    for (int round = 0; round < 8; round++) {
        Program program = CreateProgram(*mesh_device_);
        const std::string unique = marker("at_once");
        CreateKernelFromString(program, trivial_source(unique), CoreCoord{0, 0}, DataMovementConfig{});
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp",
            CoreCoord{0, 0},
            ComputeConfig{.defines = {{"QUEUED_BUILDS_TEST", unique}}});
        program.impl().queue_builds(device());
        ASSERT_EQ(queued_builds_listed(), 2u);

        QueuedBuildsResult stage;
        std::thread builder([&] { stage = build_queued_kernels(); });
        program.impl().compile(device());
        builder.join();

        EXPECT_TRUE(program.impl().is_compiled());
        EXPECT_EQ(stage.failed, 0u) << (stage.failures.empty() ? "" : stage.failures.front());
        // Each kernel was built once, by the stage or by the compile: what the stage did not build it found built or
        // being built.
        EXPECT_LE(stage.built + stage.dropped, 2u);
        EXPECT_EQ(count_elfs(kernel_files(kernel_names(program))), 4u);
        remove_kernels(kernel_names(program));
    }
}

// ---- failures ----

TEST_F(QueuedKernelBuilds, CPU_KernelThatDoesNotCompileIsReportedCanBeListedAgainAndFailsTheRealCompile) {
    const std::string source =
        "void kernel_main() {\n    this_is_not_declared_" + marker("syntax") + "();\n}\n" + trivial_source("x");
    Program program = inline_dm_program(source);
    program.impl().queue_builds(device());
    ASSERT_EQ(queued_builds_listed(), 1u);

    const auto stage = build_queued_kernels();
    EXPECT_EQ(stage.built, 0u);
    ASSERT_EQ(stage.failed, 1u);
    ASSERT_EQ(stage.failures.size(), 1u);
    EXPECT_THAT(stage.failures.front(), ::testing::StartsWith("Kernel_Source_Code/"));
    EXPECT_THAT(stage.failures.front(), ::testing::HasSubstr("this_is_not_declared_"));
    EXPECT_EQ(queued_builds_result().failures.back(), stage.failures.front());

    // Failed is not final: the same kernel is listed again, by the same program and by another one.
    program.impl().queue_builds(device());
    EXPECT_EQ(queued_builds_listed(), 1u);
    EXPECT_EQ(build_queued_kernels().failed, 1u);
    Program again = inline_dm_program(source);
    again.impl().queue_builds(device());
    EXPECT_EQ(queued_builds_listed(), 1u);
    build_queued_kernels(/*drop_listed=*/true);

    // The program that needs the kernel builds it itself and reports the compiler's error.
    EXPECT_THAT(
        [&] { program.impl().compile(device()); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("this_is_not_declared_")));
}

TEST_F(QueuedKernelBuilds, CPU_JobWhoseSourceFileIsGoneIsDroppedNotFailed) {
    const fs::path dir = fs::temp_directory_path() / marker("queued_builds_source");
    scratch_.push_back(dir);
    fs::create_directories(dir);
    const fs::path kernel_file = dir / "vanishing_kernel.cpp";
    std::ofstream(kernel_file) << trivial_source(marker("vanishing"));

    Program program = CreateProgram(*mesh_device_);
    CreateKernel(program, kernel_file.string(), CoreCoord{0, 0}, DataMovementConfig{});
    program.impl().queue_builds(device());
    ASSERT_EQ(queued_builds_listed(), 1u);
    fs::remove(kernel_file);

    const auto stage = build_queued_kernels();
    EXPECT_EQ(stage.dropped, 1u);
    EXPECT_EQ(stage.failed, 0u);
    EXPECT_EQ(stage.built, 0u);
    EXPECT_TRUE(stage.failures.empty());

    // Dropped is not final either.
    std::ofstream(kernel_file) << trivial_source(marker("vanishing_again"));
    Program again = CreateProgram(*mesh_device_);
    CreateKernel(again, kernel_file.string(), CoreCoord{0, 0}, DataMovementConfig{});
    again.impl().queue_builds(device());
    EXPECT_EQ(build_queued_kernels().built, 1u);
    again.impl().compile(device());
    remove_kernels(kernel_names(again));
}

namespace {
// Settings that throw something that is not a std::exception when a build asks for the kernel's defines.
class ThrowingSettings : public JitBuildSettings {
public:
    explicit ThrowingSettings(std::string name) : name_(std::move(name)) {}
    const std::string& get_full_kernel_name() const override { return name_; }
    std::string_view get_compiler_opt_level() const override { return "O2"; }
    std::string_view get_linker_opt_level() const override { return "O2"; }
    void process_defines(std::function<void(const std::string&, const std::string&)>) const override { throw 42; }
    void process_compile_time_args(std::function<void(const std::vector<uint32_t>&)>) const override { throw 42; }
    void process_named_compile_time_args(
        std::function<void(const std::unordered_map<std::string, uint32_t>&)>) const override {
        throw 42;
    }

private:
    std::string name_;
};
}  // namespace

TEST_F(QueuedKernelBuilds, CPU_JobThatThrowsSomethingElseThanAnExceptionEndsAsFailedAndNothingHangs) {
    // A hand-made job beside real ones: the real ones are built, the stage returns, and so does the next one.
    const std::string good_source = trivial_source(marker("beside"));
    Program good = inline_dm_program(good_source);
    good.impl().queue_builds(device());

    const auto env =
        mesh_device_->impl().metal_context().build_env_manager().frozen_build_env(mesh_device_->build_id());
    const auto plan = good.impl().get_kernel(0)->build_plan(device(), *env);
    ASSERT_TRUE(plan.has_value());
    const std::string name = "queued_builds_throwing/" + marker("job") + "/";
    const size_t hash = std::hash<std::string>{}(name);
    JitBuildOptions options(env->build_env);
    options.set_name(name);
    ASSERT_TRUE(claim_kernel_build(hash));
    EXPECT_FALSE(claim_kernel_build(hash)) << "a listed hash was claimed again";
    list_kernel_build(KernelBuildJob{
        .kernel_hash = hash,
        .kernel_name = name,
        .env = env,
        .settings = std::make_shared<ThrowingSettings>(name),
        .source = KernelSource::from_source(trivial_source("throwing")),
        .plan = *plan,
        .options = options});
    EXPECT_EQ(queued_build_state(hash), QueuedBuildState::Listed);

    const auto stage = build_queued_kernels();
    EXPECT_EQ(stage.built, 1u);
    ASSERT_EQ(stage.failed, 1u);
    EXPECT_THAT(stage.failures.front(), ::testing::StartsWith(name));
    EXPECT_THAT(stage.failures.front(), ::testing::HasSubstr("not a std::exception"));
    EXPECT_EQ(queued_build_state(hash), QueuedBuildState::Failed);
    EXPECT_TRUE(claim_kernel_build(hash)) << "a failed hash cannot be listed again";
    unclaim_kernel_build(hash);

    // Nothing is left raised: a second stage and a normal build both return.
    EXPECT_EQ(build_queued_kernels().built, 0u);
    EXPECT_NO_THROW(good.impl().compile(device()));
    fs::remove_all(fs::path(kernel_root()) / "queued_builds_throwing");
    remove_kernels(kernel_names(good));
}

TEST_F(QueuedKernelBuilds, CPU_MoreJobsThanWorkersAreAllBuiltAndTheExecutorStaysOpenToOthers) {
    const size_t count = std::min<size_t>(2 * detail::GetExecutor().num_workers() + 3, 40);
    std::vector<Program> programs;
    for (size_t i = 0; i < count; i++) {
        programs.push_back(inline_dm_program(trivial_source(marker("many"))));
        programs.back().impl().queue_builds(device());
    }
    ASSERT_EQ(queued_builds_listed(), count);
    const auto stage = build_queued_kernels();
    EXPECT_EQ(stage.built, count);
    EXPECT_EQ(stage.failed, 0u);
    EXPECT_EQ(detail::GetExecutor().num_topologies(), 0u) << "the stage returned with a task on the executor";
    for (auto& program : programs) {
        program.impl().compile(device());
        remove_kernels(kernel_names(program));
    }
}

// ---- the remote compile server ----

// Runs only with a compile server: TT_METAL_JIT_SERVER_ENABLE=1 and TT_METAL_JIT_SERVER_ENDPOINT(S) set, which the
// fixture turns off and these tests turn on again. One endpoint: the first one listed.
TEST_F(QueuedKernelBuilds, CPU_RemoteStageBuildsOnTheServerAfterTheDeviceIsGone) {
    if (!server_configured_) {
        GTEST_SKIP() << "no remote compile server (TT_METAL_JIT_SERVER_ENABLE)";
    }
    const ScopedEnv remote_builds(kJitServerEnable, "1");
    const std::vector<std::string> endpoints = jit_server::JitCompileRpcClient::endpoints_from_env();
    ASSERT_FALSE(endpoints.empty());
    const ScopedEnv one_endpoint(kJitServerEndpoints, endpoints.front());
    const std::string dm_source = trivial_source(marker("remote_dm"));
    const std::string compute_define = marker("remote_compute");
    const std::string bad_source = "void kernel_main() {\n    remote_not_declared_" + marker("remote_bad") + "();\n}\n";
    const auto make_program = [&] {
        Program program = CreateProgram(*mesh_device_);
        CreateKernelFromString(program, dm_source, CoreCoord{0, 0}, DataMovementConfig{});
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp",
            CoreCoord{0, 0},
            ComputeConfig{.defines = {{"QUEUED_BUILDS_TEST", compute_define}}});
        return program;
    };
    make_program().impl().queue_builds(device());
    ASSERT_EQ(queued_builds_listed(), 2u);
    // The device, its context and its build environment are gone when the stage runs: the coordinator is given the
    // firmware artifacts by the jobs and looks no context up.
    close_device();
    auto stage = detail::finish_queued_kernel_builds(/*drop_listed=*/false);
    EXPECT_EQ(stage.built, 2u);
    EXPECT_EQ(stage.failed, 0u) << (stage.failures.empty() ? "" : stage.failures.front());

    open_device();
    Program program = make_program();
    EXPECT_NO_THROW(program.impl().compile(device()));
    EXPECT_EQ(count_elfs(kernel_files(kernel_names(program))), 4u);

    // A kernel the server cannot compile fails, by name; the stage returns.
    inline_dm_program(bad_source).impl().queue_builds(device());
    stage = detail::finish_queued_kernel_builds(/*drop_listed=*/false);
    EXPECT_EQ(stage.built, 0u);
    ASSERT_EQ(stage.failed, 1u);
    EXPECT_THAT(stage.failures.front(), ::testing::StartsWith("Kernel_Source_Code/"));
    Program bad = inline_dm_program(bad_source);
    EXPECT_ANY_THROW(bad.impl().compile(device()));

    // It fails alone: the kernels submitted in the same batch are built, the one listed before it and the one listed
    // after it, whose binaries the coordinator dropped when it met the failure. The failure carries its own error.
    const std::string good_before = trivial_source(marker("remote_before"));
    const std::string good_after = trivial_source(marker("remote_after"));
    const std::string bad_name = "remote_not_declared_" + marker("remote_bad_mixed");
    inline_dm_program(good_before).impl().queue_builds(device());
    inline_dm_program("void kernel_main() {\n    " + bad_name + "();\n}\n").impl().queue_builds(device());
    inline_dm_program(good_after).impl().queue_builds(device());
    ASSERT_EQ(queued_builds_listed(), 3u);
    stage = detail::finish_queued_kernel_builds(/*drop_listed=*/false);
    EXPECT_EQ(stage.built, 2u);
    ASSERT_EQ(stage.failed, 1u);
    EXPECT_THAT(stage.failures.front(), ::testing::HasSubstr(bad_name));
    for (const std::string& source : {good_before, good_after}) {
        Program good = inline_dm_program(source);
        EXPECT_NO_THROW(good.impl().compile(device()));
        remove_kernels(kernel_names(good));
    }
    remove_kernels(kernel_names(program));
}

// The same with two endpoints (the first two of TT_METAL_JIT_SERVER_ENDPOINTS, or the one server named twice, which
// gives two sessions). A kernel goes to endpoint kernel_hash % 2: the failing kernel is on the first, a good kernel
// on each. The kernel on the second endpoint is built, and compile() of each good kernel does not throw.
TEST_F(QueuedKernelBuilds, CPU_RemoteStageWithTwoEndpointsFailsTheFailingKernelAlone) {
    if (!server_configured_) {
        GTEST_SKIP() << "no remote compile server (TT_METAL_JIT_SERVER_ENABLE)";
    }
    const ScopedEnv remote_builds(kJitServerEnable, "1");
    const std::vector<std::string> endpoints = jit_server::JitCompileRpcClient::endpoints_from_env();
    ASSERT_FALSE(endpoints.empty());
    const ScopedEnv two_endpoints(
        kJitServerEndpoints, endpoints.front() + "," + (endpoints.size() > 1 ? endpoints[1] : endpoints.front()));

    // The first source of the series whose kernel goes to `endpoint`: its hash is read from its listed job, which is
    // then dropped, so the kernel can be listed again.
    const auto source_on = [&](size_t endpoint, const std::function<std::string(const std::string&)>& make) {
        for (;;) {
            const std::string source = make(marker("two_endpoints"));
            inline_dm_program(source).impl().queue_builds(device());
            const std::vector<KernelBuildJob> jobs = take_listed_kernel_builds();
            for (const KernelBuildJob& job : jobs) {
                end_kernel_build(job, QueuedBuildState::Dropped);
            }
            if (jobs.size() == 1 && jobs.front().kernel_hash % 2 == endpoint) {
                return source;
            }
        }
    };
    const std::string good_first = source_on(0, trivial_source);
    const std::string bad = source_on(0, [](const std::string& unique) {
        return "void kernel_main() {\n    remote_not_declared_" + unique + "();\n}\n";
    });
    const std::string good_second = source_on(1, trivial_source);
    for (const std::string& source : {good_first, bad, good_second}) {
        inline_dm_program(source).impl().queue_builds(device());
    }
    EXPECT_EQ(queued_builds_listed(), 3u);
    const auto stage = detail::finish_queued_kernel_builds(/*drop_listed=*/false);
    EXPECT_EQ(stage.built, 2u);
    EXPECT_EQ(stage.failed, 1u);
    for (const std::string& failure : stage.failures) {
        EXPECT_THAT(failure, ::testing::HasSubstr("remote_not_declared_"));
    }
    for (const std::string& source : {good_first, good_second}) {
        Program good = inline_dm_program(source);
        EXPECT_NO_THROW(good.impl().compile(device()));
        remove_kernels(kernel_names(good));
    }
}

// What the remote stage built, a second process compiles without asking the server, when the reuse cache is on
// (TT_METAL_JIT_PREPROCESS): the server writes the ELFs only, so without it every process asks the server again, as
// main's compile() through a server does. The stage runs in a child too, since the switch is read once per process.
TEST_F(QueuedKernelBuilds, CPU_RemoteStageASecondProcessFindsWhatItBuiltWithTheReuseCache) {
    if (!server_configured_) {
        GTEST_SKIP() << "no remote compile server (TT_METAL_JIT_SERVER_ENABLE)";
    }
    const ScopedEnv remote_builds(kJitServerEnable, "1");
    const char* child_marker = std::getenv(kChildMarker);
    const std::string unique = child_marker != nullptr ? child_marker : marker("remote_second_process");
    if (is_child("remote_stage")) {
        inline_dm_program(trivial_source(unique)).impl().queue_builds(device());
        const auto stage = detail::finish_queued_kernel_builds(/*drop_listed=*/false);
        EXPECT_EQ(stage.built, 1u) << (stage.failures.empty() ? "" : stage.failures.front());
        return;
    }
    if (is_child("remote_second_process")) {
        // No server listens on the endpoint: the compile reads the stage's files, or throws.
        Program program = inline_dm_program(trivial_source(unique));
        EXPECT_NO_THROW(program.impl().compile(device()));
        return;
    }
    const std::vector<std::string> endpoints = jit_server::JitCompileRpcClient::endpoints_from_env();
    ASSERT_FALSE(endpoints.empty());
    const ScopedEnv one_endpoint(kJitServerEndpoints, endpoints.front());
    const ScopedEnv reuse_cache(kJitPreprocess, "1");
    const std::string test = "CPU_RemoteStageASecondProcessFindsWhatItBuiltWithTheReuseCache";
    ASSERT_EQ(run_child(test, "remote_stage", unique, ""), 0);
    const ScopedEnv no_server(kJitServerEndpoints, "localhost:1");
    EXPECT_EQ(run_child(test, "remote_second_process", unique, ""), 0)
        << "a second process asked the server for the kernel the remote stage built";
}

// ---- a list that is never built ----

TEST_F(QueuedKernelBuilds, CPU_ProcessWithAnUnbuiltListExitsAtOnceAndBuildsNothing) {
    constexpr size_t kBuilds = 200;
    if (is_child("exit")) {
        // The child: lists the builds and returns; main() returns after the fixture has closed the device. The
        // fixture's TearDown is skipped so that the list is still there when the process ends.
        static std::vector<Program> programs;
        for (size_t i = 0; i < kBuilds; i++) {
            programs.push_back(inline_dm_program(trivial_source(marker("exit"))));
            programs.back().impl().queue_builds(device());
        }
        ASSERT_EQ(queued_builds_listed(), kBuilds);
        programs.clear();
        close_device();
        ASSERT_EQ(queued_builds_listed(), kBuilds);
        std::exit(::testing::Test::HasFailure() ? 1 : 0);
    }
    const fs::path cache = fs::temp_directory_path() / marker("queued_builds_exit_cache");
    scratch_.push_back(cache);
    fs::create_directories(cache);
    const auto start = std::chrono::steady_clock::now();
    const int status =
        run_child("CPU_ProcessWithAnUnbuiltListExitsAtOnceAndBuildsNothing", "exit", marker("exit"), cache.string());
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    EXPECT_EQ(status, 0);
    // 200 kernel builds take minutes of CPU time; opening a mock device and listing them takes a few seconds.
    EXPECT_LT(seconds, 60.0);
    size_t kernel_files_built = 0;
    for (const auto& entry : fs::recursive_directory_iterator(cache)) {
        const std::string path = entry.path().string();
        if (path.find("/kernels/") != std::string::npos && entry.is_regular_file()) {
            kernel_files_built++;
        }
    }
    EXPECT_EQ(kernel_files_built, 0u) << "the process built, or began to build, a listed kernel";
}

}  // namespace tt::tt_metal
