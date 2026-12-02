// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Kernel builds listed by a dry run (jit_build/kernel_build_job.hpp, ProgramImpl::queue_builds) on a mock Blackhole
// device: that the stage builds what the constructor path builds, that a kernel is listed once, that a job outlives
// its program, device and environment, and how a kernel that does not compile ends. CPU only.

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <internal/dry_run.hpp>
#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "api/metal2_host_api/test_helpers/test_helpers.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "impl/program/queued_builds.hpp"
#include "jit_build/build.hpp"
#include "jit_build/build_cache_telemetry.hpp"
#include "jit_build/build_env_manager.hpp"
#include "jit_build/kernel_build_job.hpp"

namespace tt::tt_metal {

namespace fs = std::filesystem;

// One mock Blackhole device of the test's own, on a Metal environment of its own, so that a test can close the device
// and destroy the environment while builds are listed.
class QueuedKernelBuilds : public ::testing::Test {
protected:
    void SetUp() override {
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
    int marker_count_ = 0;
};

// ---- what a job holds ----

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

}  // namespace tt::tt_metal
