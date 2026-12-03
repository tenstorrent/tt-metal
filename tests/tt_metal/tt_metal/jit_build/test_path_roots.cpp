// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>

#include "jit_build/build.hpp"
#include "jit_build/jit_device_config.hpp"
#include "jit_build/path_roots.hpp"
#include "llrt/hal.hpp"
#include "llrt/rtoptions.hpp"

namespace tt::jit_build {

TEST(JitPathRootsTest, PathIsWrittenRelativeToItsLongestRoot) {
    PathRoots roots;
    roots.add("APP", "/work");
    roots.add("ROOT", "/work/tt-metal/");

    EXPECT_EQ(roots.relocatable("/work/tt-metal/hw/a.h"), "${ROOT}/hw/a.h");
    EXPECT_EQ(roots.relocatable("/work/ops/k.cpp"), "${APP}/ops/k.cpp");
    EXPECT_EQ(roots.relocatable("/work"), "${APP}");
    EXPECT_EQ(roots.relocatable("/workspace/k.cpp"), "/workspace/k.cpp");

    EXPECT_EQ(roots.resolve("${ROOT}/hw/a.h"), "/work/tt-metal/hw/a.h");
    EXPECT_EQ(roots.resolve("${OTHER}/a.h"), "${OTHER}/a.h");
}

TEST(JitPathRootsTest, FlagStringPathsAreRelocated) {
    PathRoots roots;
    roots.add("ROOT", "/work/tt-metal");

    EXPECT_EQ(
        roots.relocatable_text("-O2 -I. -I/work/tt-metal/hw/inc -Wl,--just-symbols=/work/tt-metal/fw.elf -L/opt/lib "),
        "-O2 -I. -I${ROOT}/hw/inc -Wl,--just-symbols=${ROOT}/fw.elf -L/opt/lib ");
}

namespace fs = std::filesystem;

// Sets an environment variable until the end of the scope.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const std::string& value) : name_(name) {
        if (const char* previous = std::getenv(name)) {
            previous_ = previous;
        }
        setenv(name, value.c_str(), 1);
    }
    ~ScopedEnv() { previous_ ? setenv(name_, previous_->c_str(), 1) : unsetenv(name_); }

private:
    const char* name_;
    std::optional<std::string> previous_;
};

// Gives each test an empty directory to keep caches in.
class JitRelocatableCacheTest : public ::testing::Test {
protected:
    void SetUp() override {
        auto pattern = (fs::temp_directory_path() / "jit_path_roots_XXXXXX").string();
        ASSERT_NE(mkdtemp(pattern.data()), nullptr);
        dir_ = pattern;
    }
    void TearDown() override { fs::remove_all(dir_); }

    fs::path dir_;
};

// The mode belongs to the cache directory: asking for it marks the directory, and a marked
// directory is relocatable whatever a later process asks for.
TEST_F(JitRelocatableCacheTest, CacheDirectoryIsRelocatableOnceMarked) {
    const ScopedEnv cache("TT_METAL_CACHE", dir_.string());
    const ScopedEnv user_roots("TT_METAL_JIT_PATH_ROOTS", "APP=/work::ROOT=/opt:SFPI=/opt:LIB=/lib");
    const auto roots_when = [](const std::string& requested) {
        const ScopedEnv mode("TT_METAL_JIT_RELOCATABLE_CACHE", requested);
        return PathRoots::from_rtoptions(tt::llrt::RunTimeOptions());
    };

    EXPECT_TRUE(roots_when("").empty());
    EXPECT_TRUE(roots_when("10").empty());  // only an exact 1 marks the directory
    EXPECT_FALSE(fs::exists(dir_ / RELOCATABLE_CACHE_MARKER));

    const PathRoots requested = roots_when("1");
    EXPECT_TRUE(fs::exists(dir_ / RELOCATABLE_CACHE_MARKER));
    EXPECT_EQ(requested.relocatable((dir_ / "1234/kernels/k.elf").string()), "${CACHE}/1234/kernels/k.elf");
    EXPECT_EQ(requested.relocatable("/work/ops/k.cpp"), "${APP}/ops/k.cpp");
    EXPECT_EQ(requested.relocatable("/lib/k.h"), "${LIB}/k.h");
    EXPECT_EQ(requested.relocatable("/opt/k.h"), "/opt/k.h");  // built-in names are not redefined

    EXPECT_FALSE(roots_when("0").empty());
}

// Exposes the recipe stamp (".build_state") of a build target.
struct StampProbe : tt::tt_metal::JitBuildState {
    using JitBuildState::JitBuildState;
    uint64_t stamp() const { return build_state_hash_; }
};

// The stamp covers the compiler, the flags and the link inputs, which name the toolchain, tt-metal
// and the cache. In a relocatable cache it does not depend on where those are.
TEST_F(JitRelocatableCacheTest, RecipeStampDoesNotDependOnWhereTheRootsAre) {
    using namespace tt::tt_metal;
    const std::string tt_metal_root = tt::llrt::RunTimeOptions().get_root_dir();
    const fs::path moved_root = dir_ / "tt-metal";
    fs::create_directory_symlink(tt_metal_root, moved_root);
    const auto stamp = [&](const char* cache, const fs::path& root, bool relocatable) {
        const ScopedEnv cache_env("TT_METAL_CACHE", (dir_ / cache).string());
        const ScopedEnv root_env("TT_METAL_RUNTIME_ROOT", root.string());
        tt::llrt::RunTimeOptions rtoptions;
        rtoptions.set_jit_relocatable_cache(relocatable);
        const Hal hal(tt::ARCH::BLACKHOLE, false, false, 0, false);
        const JitDeviceConfig config{.hal = &hal, .arch = tt::ARCH::BLACKHOLE, .max_dfbs = 32};
        JitBuildEnv env;
        env.init(1, config, rtoptions, {}, PathRoots::from_rtoptions(rtoptions));
        const JitBuiltStateConfig kernel{
            .core_type = HalProgrammableCoreType::TENSIX,
            .processor_class = HalProcessorClassType::DM,
            .processor_id = 0};
        return StampProbe(env, kernel, hal).stamp();
    };

    EXPECT_NE(stamp("a", tt_metal_root, false), stamp("b", moved_root, false));
    EXPECT_EQ(stamp("c", tt_metal_root, true), stamp("d", moved_root, true));
}

}  // namespace tt::jit_build
