// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <future>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "common/executor.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/kernel_compile_utils.hpp"
#include "impl/program/program_impl.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "jit_build/build_env_manager.hpp"
#include "jit_build/jit_build_cache.hpp"
#include "jit_build/jit_build_options.hpp"
#include "jit_build/jit_build_utils.hpp"
#include "jit_build_device_fixture.hpp"
#include "llrt/rtoptions.hpp"

namespace tt::tt_metal {

// Fixture lives in the named namespace (see jit_build_device_fixture.hpp).
template <typename MockArch>
class NamedCtArgChannelsFixture : public JitBuildDeviceFixture<MockArch> {
protected:
    std::optional<CoreCoord> second_worker_core() const {
        const CoreCoord grid = this->devices_.at(0)->compute_with_storage_grid_size();
        if (grid.x > 1) {
            return CoreCoord{1, 0};
        }
        if (grid.y > 1) {
            return CoreCoord{0, 1};
        }
        return std::nullopt;
    }

    // Distinct unique_ids are required by ProgramSpec, yet both kernels still share one build:
    // unique_ids feed neither Kernel::compute_hash nor the generated headers, and the DM processor
    // solver assigns each lone single-threaded kernel the same processor.
    static ProgramSpec duplicate_dm_kernels_spec(
        const std::string& source, const KernelSpec::CompileTimeArgs& compile_time_args, const CoreCoord& second_core) {
        ProgramSpec spec{.name = "named_ct_arg_channels_duplicates"};
        const CoreCoord cores[] = {CoreCoord{0, 0}, second_core};
        for (std::size_t i = 0; i < 2; ++i) {
            const KernelSpecName name{"dm_" + std::to_string(i)};
            spec.kernels.push_back(KernelSpec{
                .unique_id = name,
                .source = KernelSpec::SourceCode{source},
                .compile_time_args = compile_time_args,
                // Gen1 needs a processor/NOC; the kernels sit on different cores, so both can take the same one.
                .hw_config = CreateReaderDataMovementConfig(),
            });
            spec.work_units.push_back(WorkUnitSpec{.name = name.get(), .kernels = {name}, .target_nodes = cores[i]});
        }
        return spec;
    }
};

TYPED_TEST_SUITE(NamedCtArgChannelsFixture, JitBuildMockArchs, JitBuildMockArchName);

TYPED_TEST(NamedCtArgChannelsFixture, Metal2ComputeArgsWithoutApiIncludes) {
    const std::string source = R"(
static_assert(get_compile_time_arg_val(0) == 17);
static_assert(get_compile_time_arg_val(1) == 23);
static_assert(get_named_compile_time_arg_val("value") == 42);
void kernel_main() {}
)";
    KernelSpec kernel{
        .unique_id = KernelSpecName{"compute"},
        .source = KernelSpec::SourceCode{source},
        .compile_time_args = {{"value", 42u}},
        .hw_config = ComputeHardwareConfig{},
    };
    kernel.advanced_options.compile_time_varargs = {17, 23};
    this->compile_single_kernel_spec(std::move(kernel));
}

TYPED_TEST(NamedCtArgChannelsFixture, GeneratedSpecsCompileWithDuplicateBuilds) {
    const std::optional<CoreCoord> second_core = this->second_worker_core();
    if (!second_core) {
        GTEST_SKIP() << "needs two worker cores";
    }
    // Named CT arg names must be C++ identifiers, hence no '.'.
    const ProgramSpec spec =
        this->duplicate_dm_kernels_spec("void kernel_main() {}", {{"typed_value", 7u}}, *second_core);
    const auto make_program = [&] { return this->build_program_from_spec(spec); };
    auto* device = this->devices_.at(0).get();

    // Build once to put the binary on disk. Same source and args on different cores share one build.
    Program warm = make_program();
    warm.impl().compile(&device->impl(), false);
    EXPECT_EQ(warm.impl().get_kernel(0)->get_full_kernel_name(), warm.impl().get_kernel(1)->get_full_kernel_name());

    // The kernel uses no CBs or DFBs, so its build options need nothing beyond the kernel's own.
    Program program = make_program();
    const auto& build_env = device->impl().metal_context().build_env_manager().get_device_build_env(device->build_id());
    JitBuildOptions build_options(build_env.build_env);
    program.impl().get_kernel(0)->set_build_options(build_options);
    const size_t kernel_hash =
        detail::KernelCompileHash(program.impl().get_kernel(0), build_options, build_env.build_key());

    // Hold that hash in progress so both kernels of the fresh Program defer and join it after the sync.
    auto& cache = JitBuildCache::inst();
    cache.clear();
    std::promise<void> started;
    std::promise<void> release;
    auto release_future = release.get_future();
    std::thread owner([&] {
        cache.build_once(kernel_hash, [&] {
            started.set_value();
            release_future.wait();
        });
    });
    started.get_future().wait();
    auto compiled = std::async(std::launch::async, [&] { program.impl().compile(&device->impl(), false); });
    EXPECT_EQ(compiled.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
    // The duplicates wait on the compiling thread, not in compile workers.
    for (int i = 0; i < 1000 && detail::GetExecutor().num_topologies() != 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_EQ(detail::GetExecutor().num_topologies(), 0u);
    release.set_value();
    owner.join();
    EXPECT_NO_THROW(compiled.get());
    EXPECT_NO_THROW(program.impl().get_kernel(0)->binaries(build_env.build_key()));
    EXPECT_NO_THROW(program.impl().get_kernel(1)->binaries(build_env.build_key()));
}

TYPED_TEST(NamedCtArgChannelsFixture, SameProgramDuplicateDoesNotRetryFailedBuild) {
    const std::optional<CoreCoord> second_core = this->second_worker_core();
    if (!second_core) {
        GTEST_SKIP() << "needs two worker cores";
    }
    // Each compile of this source blocks reading the FIFO until the test opens it for writing, then fails.
    const auto fifo = std::filesystem::temp_directory_path() / ("jit_failed_build_" + std::to_string(::getpid()));
    std::filesystem::remove(fifo);
    ASSERT_EQ(::mkfifo(fifo.c_str(), 0600), 0);
    const std::string source = "#include \"" + fifo.string() + "\"\n#error expected build failure\n";
    Program program = this->build_program_from_spec(this->duplicate_dm_kernels_spec(source, {}, *second_core));
    JitBuildCache::inst().clear();
    auto compiled = std::async(std::launch::async, [&] { program.impl().compile(&this->devices_.at(0)->impl(), false); });

    // A nonblocking open succeeds only while a compiler has the FIFO open, so each success is one build.
    const auto open_build = [&] { return ::open(fifo.c_str(), O_WRONLY | O_NONBLOCK); };
    int fd = -1;
    while ((fd = open_build()) < 0) {
        ASSERT_EQ(compiled.wait_for(std::chrono::milliseconds(1)), std::future_status::timeout);
    }
    // Once the duplicate defers, only the owner's task and its compile step remain.
    for (int i = 0; i < 1000 && detail::GetExecutor().num_topologies() != 2; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_EQ(detail::GetExecutor().num_topologies(), 2u);
    ::close(fd);
    int retries = 0;
    while (compiled.wait_for(std::chrono::milliseconds(10)) == std::future_status::timeout) {
        fd = open_build();
        if (fd >= 0) {
            ++retries;
            ::close(fd);
        }
    }
    try {
        compiled.get();
        ADD_FAILURE() << "compile succeeded";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("Failed to generate binaries"), std::string::npos) << e.what();
    }
    EXPECT_EQ(retries, 0);
    std::filesystem::remove(fifo);
}

}  // namespace tt::tt_metal
