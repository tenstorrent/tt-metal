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
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "common/executor.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/dispatch/dispatch_query_manager.hpp"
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
    struct NamedCtArtifacts {
        bool legacy_header;
        bool blaze_header;
        bool legacy_force_include;
    };

    NamedCtArtifacts compile_and_inspect(
        KernelDescriptor::NamedCompileTimeArgs legacy_args,
        experimental::blaze::NamedCompileTimeArgs blaze_args,
        const std::string& source) {
        auto* device = this->devices_.at(0).get();
        KernelDescriptor kernel_descriptor = {
            .kernel_source = source,
            .source_type = KernelDescriptor::SourceType::SOURCE_CODE,
            .core_ranges = CoreRange(CoreCoord{0, 0}),
            .named_compile_time_args = std::move(legacy_args),
            .blaze_named_args = {.named_compile_time_args = std::move(blaze_args)},
            .config = DataMovementConfigDescriptor{},
        };
        Program program(*this->devices_.at(0), ProgramDescriptor{.kernels = {kernel_descriptor}});
        const auto kernel = program.impl().get_kernel(0);
        program.impl().compile(device);

        auto& build_env_manager = MetalContext::instance(kernel->get_context_id()).build_env_manager();
        const auto recipe =
            this->kernel_build_state(*kernel, kernel->get_kernel_processor_type(0)).export_target_recipe(kernel.get());

        bool legacy_force_include = false;
        for (std::size_t i = 1; i < recipe.defines.size(); ++i) {
            legacy_force_include |=
                recipe.defines[i - 1] == "-include" && recipe.defines[i] == jit_build::utils::NAMED_CT_ARG_MAP_HEADER;
        }

        const std::filesystem::path kernel_dir =
            std::filesystem::path(
                build_env_manager.get_device_build_env(device->build_id()).build_env.get_out_kernel_root_path()) /
            kernel->get_full_kernel_name();
        return {
            .legacy_header = std::filesystem::exists(kernel_dir / jit_build::utils::NAMED_CT_ARG_MAP_HEADER),
            .blaze_header = std::filesystem::exists(kernel_dir / "named_args_generated.h"),
            .legacy_force_include = legacy_force_include,
        };
    }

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
                .hw_config = DataMovementHardwareConfig{},
            });
            spec.work_units.push_back(WorkUnitSpec{.name = name.get(), .kernels = {name}, .target_nodes = cores[i]});
        }
        return spec;
    }
};

namespace {

constexpr const char* kLegacyDescriptorSkip =
    "legacy named-CT map / Blaze ProgramDescriptor path: ProgramDescriptor lowers to legacy kernels, which "
    "Quasar rejects, and Metal 2.0 has no Blaze channel";
constexpr const char* kLegacyThrowSkip =
    "ProgramDescriptor lowers to legacy kernels, which Quasar rejects, so the expected throw would come from "
    "the legacy-kernel fatal, not the named-arg check";

}  // namespace

TYPED_TEST_SUITE(NamedCtArgChannelsFixture, JitBuildMockArchs, JitBuildMockArchName);

TYPED_TEST(NamedCtArgChannelsFixture, BlazeOnlyOmitsLegacyMap) {
    JIT_BUILD_SKIP_ON_QUASAR(kLegacyDescriptorSkip);
    const auto artifacts = this->compile_and_inspect({}, {{"typed.value", 1}}, R"(
#include "api/dataflow/dataflow_api.h"
#ifdef KERNEL_COMPILE_TIME_ARG_MAP
#error "Blaze-only kernels must not receive the legacy named CT map"
#endif
static_assert(blaze_ct_args::typed::value == 1);
void kernel_main() {}
)");

    EXPECT_FALSE(artifacts.legacy_header);
    EXPECT_TRUE(artifacts.blaze_header);
    EXPECT_FALSE(artifacts.legacy_force_include);
}

TYPED_TEST(NamedCtArgChannelsFixture, LegacyFieldPreservesBothApis) {
    JIT_BUILD_SKIP_ON_QUASAR(kLegacyDescriptorSkip);
    const auto artifacts =
        this->compile_and_inspect({{"legacy_value", 2}, {"legacy_value", 2}, {"legacy.scoped", 3}}, {}, R"(
#include "api/dataflow/dataflow_api.h"
static_assert(get_named_compile_time_arg_val("legacy_value") == 2);
static_assert(get_named_compile_time_arg_val("legacy.scoped") == 3);
static_assert(blaze_ct_args::legacy_value == 2);
static_assert(blaze_ct_args::legacy::scoped == 3);
void kernel_main() {}
)");

    EXPECT_TRUE(artifacts.legacy_header);
    EXPECT_TRUE(artifacts.blaze_header);
    EXPECT_TRUE(artifacts.legacy_force_include);
}

TYPED_TEST(NamedCtArgChannelsFixture, MixedEmitsBothRepresentations) {
    JIT_BUILD_SKIP_ON_QUASAR(kLegacyDescriptorSkip);
    const auto artifacts = this->compile_and_inspect(
        {{"legacy.value", 3}, {"legacy.value", 3}, {"legacy.only", 6}},
        {{"typed.only", 5}},
        R"(
#include "api/dataflow/dataflow_api.h"
static_assert(get_named_compile_time_arg_val("legacy.value") == 3);
static_assert(get_named_compile_time_arg_val("legacy.only") == 6);
static_assert(blaze_ct_args::typed::only == 5);
static_assert(blaze_ct_args::legacy::value == 3);
static_assert(blaze_ct_args::legacy::only == 6);
static_assert(sizeof(named_args_map) / sizeof(named_args_map[0]) == 2);
void kernel_main() {}
)");

    EXPECT_TRUE(artifacts.legacy_header);
    EXPECT_TRUE(artifacts.blaze_header);
    EXPECT_TRUE(artifacts.legacy_force_include);
}

TYPED_TEST(NamedCtArgChannelsFixture, MixedDataMovementKernelCompiles) {
    JIT_BUILD_SKIP_ON_QUASAR(kLegacyDescriptorSkip);
    const CoreCoord core{0, 0};
    KernelDescriptor kernel = {
        .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
        .core_ranges = CoreRange(core),
        .named_compile_time_args = {{"legacy_param", 0xCAFE}},
        .defines = {{"WRITE_ADDRESS", "0"}, {"TEST_LEGACY_NAMED_CT_ARGS", "1"}},
        .blaze_named_args =
            {
                .named_compile_time_args = {{"my_kernel.param_a", 42}, {"my_kernel.param_b", 0xBEEF}},
                .named_common_runtime_args = {{"my_kernel.marker", 0}},
                .named_per_core_runtime_args = {{"my_kernel.core_idx", {{core, 0}}}},
            },
        .config = DataMovementConfigDescriptor{},
    };
    Program program(*this->devices_.at(0), ProgramDescriptor{.kernels = {kernel}});
    program.impl().compile(this->devices_.at(0).get());
}

TYPED_TEST(NamedCtArgChannelsFixture, LegacyBlazeKernelsCompile) {
    JIT_BUILD_SKIP_ON_QUASAR(kLegacyDescriptorSkip);
    const CoreCoord core{0, 0};
    KernelDescriptor data_movement = {
        .kernel_source = "tests/tt_metal/tt_metal/test_kernels/misc/blaze_named_runtime_args_kernel.cpp",
        .core_ranges = CoreRange(core),
        .named_compile_time_args = {{"my_kernel.param_a", 42}, {"my_kernel.param_b", 0xBEEF}},
        .defines = {{"WRITE_ADDRESS", "0"}},
        .blaze_named_args =
            {
                .named_common_runtime_args = {{"my_kernel.marker", 0}},
                .named_per_core_runtime_args = {{"my_kernel.core_idx", {{core, 0}}}},
            },
        .config = DataMovementConfigDescriptor{},
    };
    KernelDescriptor compute = {
        .kernel_source =
            "tests/tt_metal/tt_metal/test_kernels/compute/blaze_named_compile_time_args_compute_kernel.cpp",
        .core_ranges = CoreRange(core),
        .named_compile_time_args = {{"my_kernel.param_a", 42}, {"my_kernel.param_b", 0xBEEF}, {"legacy_param", 0xCAFE}},
        .defines = {{"WRITE_ADDRESS", "0"}},
        .config = ComputeConfigDescriptor{},
    };
    Program program(*this->devices_.at(0), ProgramDescriptor{.kernels = {data_movement, compute}});
    program.impl().compile(this->devices_.at(0).get());
}

// No API includes: the kernel wrapper must supply the accessors to all three TRISCs.
TYPED_TEST(NamedCtArgChannelsFixture, LegacyComputeArgsWithoutApiIncludes) {
    JIT_BUILD_SKIP_ON_QUASAR("legacy CreateKernelFromString/ComputeConfig: legacy kernels are rejected on Quasar");
    Program program = CreateProgram(*this->devices_.at(0));
    CreateKernelFromString(
        program,
        R"(
static_assert(get_compile_time_arg_val(0) == 17);
static_assert(get_compile_time_arg_val(1) == 23);
static_assert(get_named_compile_time_arg_val("value") == 42);
void kernel_main() {}
)",
        CoreCoord{0, 0},
        ComputeConfig{.compile_args = {17, 23}, .named_compile_args = {{"value", 42}}});
    program.impl().compile(this->devices_.at(0).get());
}

TYPED_TEST(NamedCtArgChannelsFixture, Metal2ComputeArgsWithoutApiIncludes) {
    const std::string source = R"(
static_assert(get_compile_time_arg_val(0) == 17);
static_assert(get_compile_time_arg_val(1) == 23);
static_assert(get_named_compile_time_arg_val("value") == 42);
void kernel_main() {}
)";
    if (this->is_quasar()) {
        KernelSpec kernel{
            .unique_id = KernelSpecName{"compute"},
            .source = KernelSpec::SourceCode{source},
            .compile_time_args = {{"value", 42u}},
            .hw_config = ComputeHardwareConfig{},
        };
        kernel.advanced_options.compile_time_varargs = {17, 23};
        this->compile_single_kernel_spec(std::move(kernel));
        return;
    }
    KernelDescriptor kernel = {
        .kernel_source = source,
        .source_type = KernelDescriptor::SourceType::SOURCE_CODE,
        .core_ranges = CoreRange(CoreCoord{0, 0}),
        .compile_time_args = {17, 23},
        .named_compile_time_args = {{"value", 42}},
        .config = ComputeConfigDescriptor{},
    };
    Program program(*this->devices_.at(0), ProgramDescriptor{.kernels = {kernel}});
    program.impl().compile(this->devices_.at(0).get());
}

TYPED_TEST(NamedCtArgChannelsFixture, LegacyConflictingValuesFail) {
    JIT_BUILD_SKIP_ON_QUASAR(kLegacyThrowSkip);
    KernelDescriptor kernel = {
        .kernel_source = "void kernel_main() {}",
        .source_type = KernelDescriptor::SourceType::SOURCE_CODE,
        .core_ranges = CoreRange(CoreCoord{0, 0}),
        .named_compile_time_args = {{"legacy_value", 1}, {"legacy_value", 2}},
        .config = DataMovementConfigDescriptor{},
    };
    EXPECT_THROW(Program program(*this->devices_.at(0), ProgramDescriptor{.kernels = {kernel}}), std::runtime_error);
}

TYPED_TEST(NamedCtArgChannelsFixture, BlazeDuplicateNamesFail) {
    JIT_BUILD_SKIP_ON_QUASAR(kLegacyThrowSkip);
    KernelDescriptor kernel = {
        .kernel_source = "void kernel_main() {}",
        .source_type = KernelDescriptor::SourceType::SOURCE_CODE,
        .core_ranges = CoreRange(CoreCoord{0, 0}),
        .blaze_named_args = {.named_compile_time_args = {{"typed.value", 1}, {"typed.value", 1}}},
        .config = DataMovementConfigDescriptor{},
    };
    EXPECT_THROW(Program program(*this->devices_.at(0), ProgramDescriptor{.kernels = {kernel}}), std::runtime_error);
    kernel.blaze_named_args.named_compile_time_args = {{"typed.value", 1}, {"typed.value", 2}};
    EXPECT_THROW(Program program(*this->devices_.at(0), ProgramDescriptor{.kernels = {kernel}}), std::runtime_error);
}

TYPED_TEST(NamedCtArgChannelsFixture, CrossFieldDuplicateFails) {
    JIT_BUILD_SKIP_ON_QUASAR(kLegacyThrowSkip);
    KernelDescriptor kernel = {
        .kernel_source = "void kernel_main() {}",
        .source_type = KernelDescriptor::SourceType::SOURCE_CODE,
        .core_ranges = CoreRange(CoreCoord{0, 0}),
        .named_compile_time_args = {{"typed.value", 1}},
        .blaze_named_args = {.named_compile_time_args = {{"typed.value", 1}}},
        .config = DataMovementConfigDescriptor{},
    };
    EXPECT_THROW(Program program(*this->devices_.at(0), ProgramDescriptor{.kernels = {kernel}}), std::runtime_error);
}

TYPED_TEST(NamedCtArgChannelsFixture, GeneratedDescriptorsCompileWithDuplicateBuilds) {
    const std::optional<CoreCoord> second_core = this->second_worker_core();
    if (!second_core) {
        GTEST_SKIP() << "needs two worker cores";
    }
    KernelDescriptor kernel = {
        .kernel_source = "void kernel_main() {}",
        .source_type = KernelDescriptor::SourceType::SOURCE_CODE,
        .core_ranges = CoreRange(CoreCoord{0, 0}),
        .blaze_named_args = {.named_compile_time_args = {{"typed.value", 7}}},
        .config = DataMovementConfigDescriptor{},
    };
    ProgramDescriptor descriptor{.kernels = {kernel}};
    kernel.core_ranges = CoreRange(*second_core);
    descriptor.kernels.push_back(kernel);
    // Metal 2.0 has no Blaze channel, so Quasar uses a named CT arg; names must be C++ identifiers, hence no '.'.
    const ProgramSpec spec =
        this->duplicate_dm_kernels_spec("void kernel_main() {}", {{"typed_value", 7u}}, *second_core);
    const auto make_program = [&] {
        return this->is_quasar() ? this->build_program_from_spec(spec) : Program(*this->devices_.at(0), descriptor);
    };
    auto* device = this->devices_.at(0).get();

    // Build once to put the binary on disk. Same source and args on different cores share one build.
    Program warm = make_program();
    warm.impl().compile(device, false);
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
    auto compiled = std::async(std::launch::async, [&] { program.impl().compile(device, false); });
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
    KernelDescriptor kernel = {
        .kernel_source = source,
        .source_type = KernelDescriptor::SourceType::SOURCE_CODE,
        .core_ranges = CoreRange(CoreCoord{0, 0}),
        .config = DataMovementConfigDescriptor{},
    };
    ProgramDescriptor descriptor{.kernels = {kernel}};
    kernel.core_ranges = CoreRange(*second_core);
    descriptor.kernels.push_back(kernel);
    Program program = this->is_quasar()
                          ? this->build_program_from_spec(this->duplicate_dm_kernels_spec(source, {}, *second_core))
                          : Program(*this->devices_.at(0), descriptor);
    JitBuildCache::inst().clear();
    auto compiled = std::async(std::launch::async, [&] { program.impl().compile(this->devices_.at(0).get(), false); });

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

// Quasar: a compute kernel that uses both the 2.0 and the legacy compute API must fail to build
// (llk_compute_api_claim.h). The same kernel without the legacy call builds, so the failure is the mix guard's.
TYPED_TEST(NamedCtArgChannelsFixture, QuasarMixedComputeApisFailToBuild) {
    if (!this->is_quasar()) {
        GTEST_SKIP() << "the 2.0 / legacy compute API mix guard is Quasar-only";
    }
    const auto kernel = [](bool legacy_call) {
        KernelSpec spec{
            .unique_id = KernelSpecName{"mixed_compute_apis"},
            .source = KernelSpec::SourceCode{R"(
#include "api/compute/compute_kernel_api.h"
#include "api/compute/experimental/2_0/hw_startup.h"
void kernel_main() {
    using Op = ckernel::experimental::LLKOperand<DataFormat::Float16_b, ckernel::DEFAULT_TENSOR_SHAPE>;
    ckernel::compute_kernel_hw_startup(Op(0), Op(0));  // 2.0
#ifdef LEGACY_CALL
    ckernel::reconfig_data_format_srca(0);  // legacy
#endif
}
)"},
            .hw_config = ComputeHardwareConfig{},
        };
        if (legacy_call) {
            spec.compiler_options.defines["LEGACY_CALL"] = "1";
        }
        return spec;
    };
    EXPECT_NO_THROW(this->compile_single_kernel_spec(kernel(false)));
    EXPECT_THROW(this->compile_single_kernel_spec(kernel(true)), std::runtime_error);
}

TYPED_TEST(NamedCtArgChannelsFixture, PlacementFailureDoesNotStartBuilds) {
    JIT_BUILD_SKIP_ON_QUASAR(
        "builds through ProgramDescriptor, whose legacy kernels Quasar rejects; a Metal 2.0 port would fail at "
        "spec validation, not compile");
    auto* device = this->devices_.at(0).get();
    auto& env = device->impl().metal_env();
    auto& context = device->impl().metal_context();
    if (!env.get_rtoptions().get_fast_dispatch() ||
        context.get_dispatch_core_manager().get_dispatch_core_type() != CoreType::WORKER) {
        GTEST_SKIP() << "Requires a fast-dispatch mock with worker dispatch cores";
    }
    const auto& dispatch_cores = context.get_dispatch_query_manager().get_logical_dispatch_cores_on_user_chips();
    ASSERT_FALSE(dispatch_cores.empty());
    const auto invalid_core = dispatch_cores.front();
    const CoreCoord valid_core = invalid_core == CoreCoord{0, 0} ? CoreCoord{1, 0} : CoreCoord{0, 0};
    for (const bool invalid_first : {false, true}) {
        KernelDescriptor kernel{
            .kernel_source = "void kernel_main() {}",
            .source_type = KernelDescriptor::SourceType::SOURCE_CODE,
            .core_ranges = CoreRange(invalid_first ? invalid_core : valid_core),
            .blaze_named_args = {.named_compile_time_args = {{"typed.value", 8}}},
            .config = DataMovementConfigDescriptor{},
        };
        ProgramDescriptor descriptor{.kernels = {kernel}};
        kernel.core_ranges = CoreRange(invalid_first ? valid_core : invalid_core);
        descriptor.kernels.push_back(kernel);
        Program program(*this->devices_.at(0), descriptor);
        EXPECT_THROW(program.impl().compile(device, false), std::runtime_error);
        EXPECT_TRUE(program.impl().get_kernel(0)->get_full_kernel_name().empty());
        EXPECT_TRUE(program.impl().get_kernel(1)->get_full_kernel_name().empty());
        EXPECT_NO_THROW(program.impl().compile(device, true));
    }
}

}  // namespace tt::tt_metal
