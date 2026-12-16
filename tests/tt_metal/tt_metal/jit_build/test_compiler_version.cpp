// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

#include "jit_build/jit_build_utils.hpp"
#include "jit_build/pch.hpp"

namespace tt::jit_build {
namespace {

class CompilerVersionTest : public ::testing::Test {
protected:
    void SetUp() override {
        auto pattern = (std::filesystem::temp_directory_path() / "compiler_version_XXXXXX").string();
        const auto* dir = mkdtemp(pattern.data());
        ASSERT_NE(dir, nullptr);
        root_ = dir;
        compiler_ = root_ / "compiler";
    }
    void TearDown() override { std::filesystem::remove_all(root_); }
    static void write(const std::filesystem::path& path, const std::string& text) {
        std::ofstream file(path);
        file << text;
        file.close();
        ASSERT_FALSE(file.fail());
    }
    static std::string read(const std::filesystem::path& path) {
        std::ifstream file(path);
        return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    }
    void script(const std::filesystem::path& path, const std::string& body) {
        write(path, "#!/bin/sh\n" + body);
        std::filesystem::permissions(path, std::filesystem::perms::owner_all);
    }
    std::filesystem::path root_;
    std::filesystem::path compiler_;
};

TEST_F(CompilerVersionTest, CompleteFirstLineCachedAcrossThreads) {
    const std::string version = "SFPI " + std::string(512, 'x') + "\n";
    script(compiler_, "echo probe >> \"$0.count\"\nprintf '" + version + "second line\\n'\n");
    std::vector<std::string> results(8);
    std::vector<std::thread> threads;
    threads.reserve(results.size());
    for (auto& result : results) {
        threads.emplace_back([&result, this] { result = utils::compiler_version(compiler_.string()); });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    for (const auto& result : results) {
        EXPECT_EQ(result, version);
    }
    EXPECT_EQ(read(compiler_.string() + ".count"), "probe\n");
}

TEST_F(CompilerVersionTest, WrapperAndShellMetacharactersAreLiteralArguments) {
    const auto wrapper = root_ / "ccache";
    const auto marker = root_ / "injected";
    // Model ccache's config argument followed by the compiler command.
    script(wrapper, "[ \"$1\" = 'sloppiness=pch_defines,time_macros' ] || exit 9\nshift\nexec \"$@\"\n");
    script(compiler_, "printf '%s\\n' \"$@\"\n");
    const std::string literal = "$(touch${IFS}" + marker.string() + ")";
    EXPECT_EQ(
        utils::compiler_version(
            wrapper.string() + " sloppiness=pch_defines,time_macros " + compiler_.string() + " " + literal),
        literal + "\n");
    EXPECT_FALSE(std::filesystem::exists(marker));
}

TEST_F(CompilerVersionTest, FailedAndEmptyProbesDoNotBecomeCachedIdentities) {
    EXPECT_THROW(utils::compiler_version(""), std::runtime_error);
    EXPECT_THROW(utils::compiler_version(compiler_.string()), std::runtime_error);
    script(compiler_, "echo misleading-version\nexit 1\n");
    EXPECT_THROW(utils::compiler_version(compiler_.string()), std::runtime_error);
    script(compiler_, "echo stderr-is-not-a-version >&2\n");
    EXPECT_THROW(utils::compiler_version(compiler_.string()), std::runtime_error);
    script(compiler_, "printf 'working-version\\n'\n");
    EXPECT_EQ(utils::compiler_version(compiler_.string()), "working-version\n");
}

using CompilerVersionDeathTest = CompilerVersionTest;

TEST_F(CompilerVersionDeathTest, PchIdentityChangesAfterSamePathCompilerUpgrade) {
    const auto umbrella = root_ / "pch.h";
    write(umbrella, "#include <array>\n");
    // A recording compiler isolates cache identity from a particular installed toolchain.
    script(compiler_, R"(if [ "$1" = --version ]; then
    cat "$0.version"
    exit 0
fi
while [ "$#" -gt 0 ]; do
    if [ "$1" = -o ]; then
        shift
        printf artifact > "$1"
        exit 0
    fi
    shift
done
exit 2
)");
    write(compiler_.string() + ".version", "SFPI version one\n");
    // Each death-test child starts before this compiler's identity is memoized. The
    // parent's cache stays empty, modeling independent JIT processes across an upgrade.
    const auto build_in_child = [&](const std::string& result) {
        const auto path = ensure_pch(compiler_.string(), "O2", "", umbrella, root_ / "pch");
        if (path.empty() || !std::filesystem::exists(path + ".gch")) {
            std::_Exit(1);
        }
        write(root_ / result, path);
        std::_Exit(0);
    };
    ASSERT_EXIT(build_in_child("before"), ::testing::ExitedWithCode(0), "");
    ASSERT_EXIT(build_in_child("warm"), ::testing::ExitedWithCode(0), "");
    EXPECT_EQ(read(root_ / "before"), read(root_ / "warm"));
    write(compiler_.string() + ".version", "SFPI version two\n");
    ASSERT_EXIT(build_in_child("after"), ::testing::ExitedWithCode(0), "");
    EXPECT_NE(read(root_ / "before"), read(root_ / "after"));
    EXPECT_TRUE(std::filesystem::exists(read(root_ / "before") + ".gch"));
    EXPECT_TRUE(std::filesystem::exists(read(root_ / "after") + ".gch"));
}

using PchChecksumDeathTest = CompilerVersionTest;

// ccache with pch_external_checksum keys PCH users on <gch>.sum. It must not change when the
// same PCH is rebuilt into different bytes, and must change when a header in the PCH does.
TEST_F(PchChecksumDeathTest, SumIsStableAcrossRebuildsAndTracksHeaders) {
    const auto umbrella = root_ / "pch.h";
    write(umbrella, "#include <array>\n");
    const auto toolchain_header = root_ / "array";
    write(toolchain_header, "// version one\n");
    // Like GCC, this compiler never writes the same artifact twice. Its depfile lists the
    // header it compiles and a toolchain header.
    script(
        compiler_,
        R"(if [ "$1" = --version ]; then
    echo "SFPI version one"
    exit 0
fi
while [ "$#" -gt 0 ]; do
    case "$1" in
        -MF) shift; depfile="$1" ;;
        -o) shift; out="$1" ;;
        *.h) header="$1" ;;
    esac
    shift
done
echo "artifact $$" > "$out"
printf '%s: %s %s\n' "$out" "$header" ")" +
            toolchain_header.string() + R"(" > "$depfile"
)");
    const auto pch_root = root_ / "pch";
    // Each death-test child has a fresh in-process PCH map, like a new JIT process.
    const auto build_in_child = [&](const std::string& result) {
        const auto path = ensure_pch(compiler_.string(), "O2", "", umbrella, pch_root);
        if (path.empty()) {
            std::_Exit(1);
        }
        write(root_ / (result + ".gch"), read(path + ".gch"));
        write(root_ / (result + ".sum"), read(path + ".gch.sum"));
        write(root_ / (result + ".path"), path);
        std::_Exit(0);
    };
    ASSERT_EXIT(build_in_child("first"), ::testing::ExitedWithCode(0), "");
    std::filesystem::remove_all(pch_root);  // a fresh cache rebuilds the PCH
    ASSERT_EXIT(build_in_child("rebuilt"), ::testing::ExitedWithCode(0), "");
    ASSERT_NE(read(root_ / "first.gch"), read(root_ / "rebuilt.gch"));
    EXPECT_FALSE(read(root_ / "first.sum").empty());
    EXPECT_EQ(read(root_ / "first.sum"), read(root_ / "rebuilt.sum"));

    // Another process rebuilding the .gch must not replace a .sum that already holds the
    // same checksum: ccache won't store a compile whose .sum changes while it runs.
    const auto sum_path = read(root_ / "rebuilt.path") + ".gch.sum";
    const auto inode = [](const std::string& path) {
        struct stat st{};
        return stat(path.c_str(), &st) == 0 ? st.st_ino : 0;
    };
    const auto sum_inode = inode(sum_path);
    std::filesystem::remove(read(root_ / "rebuilt.path") + ".gch");
    ASSERT_EXIT(build_in_child("again"), ::testing::ExitedWithCode(0), "");
    EXPECT_NE(sum_inode, 0u);
    EXPECT_EQ(inode(sum_path), sum_inode);

    // A changed toolchain header keeps the PCH key but changes the .sum.
    write(toolchain_header, "// version two\n");
    std::filesystem::remove(read(root_ / "rebuilt.path") + ".gch");
    ASSERT_EXIT(build_in_child("new_header"), ::testing::ExitedWithCode(0), "");
    EXPECT_EQ(read(root_ / "first.path"), read(root_ / "new_header.path"));
    EXPECT_FALSE(read(root_ / "new_header.sum").empty());
    EXPECT_NE(read(root_ / "first.sum"), read(root_ / "new_header.sum"));

    // Only the staged header, the .gch, the .sum and the build log are left.
    const auto pch_dir = std::filesystem::path(read(root_ / "first.path")).parent_path();
    std::vector<std::string> files;
    for (const auto& entry : std::filesystem::directory_iterator(pch_dir)) {
        files.push_back(entry.path().filename().string());
    }
    std::sort(files.begin(), files.end());
    EXPECT_EQ(files, (std::vector<std::string>{"build.log", "pch.h", "pch.h.gch", "pch.h.gch.sum"}));

    // If the checksum can't be computed, no .sum is left: an old one would stand for the new .gch.
    std::filesystem::remove(toolchain_header);
    std::filesystem::remove(read(root_ / "first.path") + ".gch");
    ASSERT_EXIT(build_in_child("unreadable"), ::testing::ExitedWithCode(0), "");
    EXPECT_FALSE(std::filesystem::exists(sum_path));
}

}  // namespace
}  // namespace tt::jit_build
