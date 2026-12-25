// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compile-only coverage for internal::SHARED_OPS_DEFINE: kernels built from ops that are compiled once for all of them.
// Runs on a mock Blackhole.

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <internal/kernel_build_options.hpp>
#include <tt-metalium/experimental/kernel_cache.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/shared_ops.hpp"
#include "jit_build_device_fixture.hpp"

namespace tt::tt_metal {

namespace fs = std::filesystem;

class SharedOpsFixture : public JitBuildDeviceFixture<MockBlackhole> {
protected:
    void SetUp() override {
        JitBuildDeviceFixture<MockBlackhole>::SetUp();
        const auto* test = ::testing::UnitTest::GetInstance()->current_test_info();
        dir_ = fs::temp_directory_path() / fmt::format("tt_shared_ops_{}_{}", ::getpid(), test->name());
        fs::create_directories(dir_);
        write_op("total += Args::value;");
    }

    void TearDown() override {
        fs::remove_all(dir_);
        JitBuildDeviceFixture<MockBlackhole>::TearDown();
    }

    static std::vector<KernelDescriptor::ConfigDescriptor> configs() {
        return {
            DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0},
            DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1},
            ComputeConfigDescriptor{}};
    }

    // Op types that keep a total and write it to L1. `step` is what a call does to it.
    void write_op(const std::string& step) {
        std::ofstream(dir_ / "count.hpp") << fmt::format(
            R"(
#pragma once
#include <cstdint>
#if !defined(COMPILE_FOR_TRISC)
#include "api/dataflow/dataflow_api.h"
#endif
#include "api/debug/kernel_profiler.hpp"
template <typename Args>
struct Count {{
    uint32_t total = Args::start;
    void operator()() {{
        {}
        *reinterpret_cast<volatile uint32_t*>(Args::address) = total;
    }}
}};
)",
            step);
    }

    // A kernel that calls one Count op `calls` times, and optionally a function that is not an op.
    fs::path write_kernel(const std::string& name, uint32_t calls, bool calls_function = false) {
        std::string body = calls_function ? "    invalidate_l1_cache();\n" : "";
        for (uint32_t i = 0; i < calls; ++i) {
            body += "    count();\n";
        }
        const fs::path path = dir_ / (name + ".cpp");
        std::ofstream(path) << fmt::format(
            R"(// tt-metal shared ops: {{"prologue":"#include \"internal/tt-1xx/cache.h\"\n","ops":[{{"name":"First","args":"first","type":"Count<$ARGS>","header":"{0}","methods":["call"]}}],"functions":[{2}],"args":[["loop","iterations"]]}}
#if !defined(TT_METAL_SHARED_OPS_MAIN)
#include "internal/tt-1xx/cache.h"
#include "{0}"
namespace shared_ops {{
using First = Count<blaze_ct_args::first>;
namespace args::loop {{
inline uint32_t iterations() {{ return blaze_ct_args::loop::iterations; }}
}}
}}
#endif
void kernel_main() {{
    shared_ops::First count;
    for (uint32_t i = 0; i < shared_ops::args::loop::iterations(); ++i) {{
{1}    }}
}}
)",
            (dir_ / "count.hpp").string(),
            body,
            calls_function ? R"({"name":"invalidate_l1_cache"})" : "");
        return path;
    }

    std::shared_ptr<Kernel> compile(
        const fs::path& source, bool share, KernelDescriptor::ConfigDescriptor config, uint32_t value = 5) {
        KernelDescriptor descriptor = {
            .kernel_source = source.string(),
            .source_type = KernelDescriptor::SourceType::FILE_PATH,
            .core_ranges = CoreRange(CoreCoord{0, 0}),
            .blaze_named_args =
                {.named_compile_time_args =
                     {{"first.start", 3}, {"first.value", value}, {"first.address", 0x80000}, {"loop.iterations", 2}}},
            .config = std::move(config),
        };
        if (share) {
            descriptor.defines.emplace_back(internal::SHARED_OPS_DEFINE, "1");
        }
        Program program(*devices_.at(0), ProgramDescriptor{.kernels = {descriptor}});
        program.impl().compile(devices_.at(0).get());
        return program.impl().get_kernel(0);
    }

    fs::path out_dir(const Kernel& kernel, int binary) {
        return fs::path(kernel_build_state(kernel, kernel.get_kernel_processor_type(binary))
                            .get_target_out_path(kernel.get_full_kernel_name()))
            .parent_path();
    }

    // The objects of the store that the kernel was linked with, empty if it was compiled whole.
    std::vector<std::string> shared_objects(const Kernel& kernel, int binary) {
        std::vector<std::string> objects;
        for (const auto& entry : fs::directory_iterator(out_dir(kernel, binary))) {
            if (entry.path().string().ends_with(jit_build::shared_ops::OBJECTS_SUFFIX)) {
                std::ifstream file(entry.path());
                for (std::string line; std::getline(file, line);) {
                    EXPECT_TRUE(fs::exists(line)) << line;
                    objects.push_back(line);
                }
            }
        }
        std::ranges::sort(objects);
        return objects;
    }

    // The profiler zones that the compiler reported for the kernel.
    std::set<std::string> reported_zones(const Kernel& kernel, int binary) {
        std::set<std::string> zones;
        for (const auto& entry : fs::directory_iterator(out_dir(kernel, binary))) {
            if (entry.path().string().ends_with(".o.log")) {
                std::ifstream file(entry.path());
                for (std::string line; std::getline(file, line);) {
                    if (const auto at = line.find("#pragma message"); at != std::string::npos) {
                        zones.insert(line.substr(at));
                    }
                }
            }
        }
        return zones;
    }

    bool is_linked(const Kernel& kernel, int binary) {
        const auto& state = kernel_build_state(kernel, kernel.get_kernel_processor_type(binary));
        return fs::exists(state.get_target_out_path(kernel.get_full_kernel_name()));
    }

    fs::path dir_;
};

// The option reaches the JIT build through the environment when the shared mock device opens.
class SharedOpsProfilerFixture : public SharedOpsFixture {
protected:
    static void SetUpTestSuite() {
        setenv("TT_METAL_DEVICE_PROFILER", "1", 1);
        SharedOpsFixture::SetUpTestSuite();
    }
    static void TearDownTestSuite() {
        SharedOpsFixture::TearDownTestSuite();
        unsetenv("TT_METAL_DEVICE_PROFILER");
    }
};

TEST_F(SharedOpsFixture, KernelsWithTheSameOpLinkTheSameObject) {
    for (const auto& config : configs()) {
        const auto one = compile(write_kernel("one", 1), /*share=*/true, config);
        const auto two = compile(write_kernel("two", 2), /*share=*/true, config);
        ASSERT_NE(one->get_full_kernel_name(), two->get_full_kernel_name());
        for (int binary = 0; binary < one->expected_num_binaries(); ++binary) {
            EXPECT_TRUE(is_linked(*one, binary));
            EXPECT_TRUE(is_linked(*two, binary));
            // The firmware entry and the unit with the op.
            EXPECT_EQ(shared_objects(*one, binary).size(), 2);
            EXPECT_EQ(shared_objects(*one, binary), shared_objects(*two, binary));
        }
    }
}

TEST_F(SharedOpsFixture, KernelIsCompiledWholeUnlessItAsks) {
    const auto kernel = compile(write_kernel("one", 1), /*share=*/false, DataMovementConfigDescriptor{});
    EXPECT_TRUE(is_linked(*kernel, 0));
    EXPECT_TRUE(shared_objects(*kernel, 0).empty());
}

TEST_F(SharedOpsFixture, ChangedHeaderCompilesTheOpAgain) {
    const auto source = write_kernel("one", 1);
    const auto before = shared_objects(*compile(source, /*share=*/true, DataMovementConfigDescriptor{}), 0);
    write_op("total -= Args::value;");
    experimental::ClearKernelCache();
    const auto after = shared_objects(*compile(source, /*share=*/true, DataMovementConfigDescriptor{}), 0);

    ASSERT_EQ(before.size(), 2);
    ASSERT_EQ(after.size(), 2);
    std::vector<std::string> kept;
    std::ranges::set_intersection(before, after, std::back_inserter(kept));
    EXPECT_EQ(kept.size(), 1) << "only the firmware entry is still valid";
}

TEST_F(SharedOpsFixture, StoreOutlivesTheDevice) {
    const auto source = write_kernel("one", 1);
    const auto before = shared_objects(*compile(source, /*share=*/true, DataMovementConfigDescriptor{}), 0);
    devices_.clear();
    TearDownTestSuite();
    SetUpTestSuite();
    JitBuildDeviceFixture<MockBlackhole>::SetUp();
    const auto after = shared_objects(*compile(source, /*share=*/true, DataMovementConfigDescriptor{}, /*value=*/6), 0);

    ASSERT_EQ(before.size(), 2);
    ASSERT_EQ(after.size(), 2);
    std::vector<std::string> kept;
    std::ranges::set_intersection(before, after, std::back_inserter(kept));
    EXPECT_EQ(kept.size(), 1) << "the firmware entry comes from the same store, the op with other args does not";
}

TEST_F(SharedOpsFixture, OpThatNeedsItsKernelIsCompiledWithIt) {
    write_op("total += VALUE_FROM_THE_KERNEL;");
    const auto source = write_kernel("one", 1);
    std::string text;
    {
        std::ifstream file(source);
        text.assign(std::istreambuf_iterator<char>(file), {});
    }
    const std::string guard = "#if !defined(TT_METAL_SHARED_OPS_MAIN)\n";
    text.insert(text.find(guard) + guard.size(), "#define VALUE_FROM_THE_KERNEL 7\n");
    std::ofstream(source) << text;

    const auto kernel = compile(source, /*share=*/true, DataMovementConfigDescriptor{});
    EXPECT_TRUE(is_linked(*kernel, 0));
    EXPECT_TRUE(shared_objects(*kernel, 0).empty());

    write_op("total += Args::value;");
    experimental::ClearKernelCache();
    EXPECT_EQ(shared_objects(*compile(source, /*share=*/true, DataMovementConfigDescriptor{}), 0).size(), 2)
        << "a fixed header is given another try";
}

TEST_F(SharedOpsFixture, OpReadsTheFormatTables) {
    const std::string in_constant_expression =
        "static_assert(sizeof(char[1 + unpack_src_format[0]]) > 0); total += Args::value;";
    for (const std::string& step : {std::string("total += unpack_src_format[total & 1];"), in_constant_expression}) {
        write_op(step);
        experimental::ClearKernelCache();
        for (const auto& config : configs()) {
            const auto kernel = compile(write_kernel("one", 1), /*share=*/true, config);
            for (int binary = 0; binary < kernel->expected_num_binaries(); ++binary) {
                EXPECT_TRUE(is_linked(*kernel, binary));
                EXPECT_EQ(shared_objects(*kernel, binary).size(), 2) << step;
            }
        }
    }
}

// The host reads the zones of a kernel from its compile logs, and matches them by a hash of these lines.
TEST_F(SharedOpsProfilerFixture, KernelReportsTheZonesOfItsOps) {
    write_op("DeviceZoneScopedN(\"COUNT\"); total += Args::value;");
    // The profiler's header defines this function too.
    const auto source = write_kernel("one", 1, /*calls_function=*/true);
    for (const auto& config : configs()) {
        const auto whole = compile(source, /*share=*/false, config);
        const auto shared = compile(source, /*share=*/true, config);
        for (int binary = 0; binary < whole->expected_num_binaries(); ++binary) {
            EXPECT_TRUE(shared_objects(*whole, binary).empty());
            EXPECT_FALSE(shared_objects(*shared, binary).empty());
            const auto zones = reported_zones(*whole, binary);
            EXPECT_TRUE(
                std::ranges::any_of(zones, [](const auto& zone) { return zone.find("COUNT,") != std::string::npos; }));
            EXPECT_EQ(zones, reported_zones(*shared, binary));
        }
    }
}

TEST_F(SharedOpsFixture, RequestIsHiddenFromTheKernel) {
    const auto kernel = compile(write_kernel("one", 1), /*share=*/true, DataMovementConfigDescriptor{});
    const auto recipe =
        kernel_build_state(*kernel, kernel->get_kernel_processor_type(0)).export_target_recipe(kernel.get());
    for (const auto& define : recipe.defines) {
        EXPECT_EQ(define.find(std::string("-D") + internal::SHARED_OPS_DEFINE), std::string::npos) << define;
    }
}

}  // namespace tt::tt_metal
