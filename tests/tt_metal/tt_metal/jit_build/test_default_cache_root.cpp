// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <fcntl.h>
#include <pwd.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "jit_build/build.hpp"

namespace tt::tt_metal {
namespace {

namespace fs = std::filesystem;

// Sets or unsets an environment variable and restores it on destruction.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        if (const char* old = std::getenv(name)) {
            old_ = old;
        }
        if (value != nullptr) {
            setenv(name, value, 1);
        } else {
            unsetenv(name);
        }
    }
    ~ScopedEnv() {
        if (old_) {
            setenv(name_.c_str(), old_->c_str(), 1);
        } else {
            unsetenv(name_.c_str());
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    std::string name_;
    std::optional<std::string> old_;
};

class DefaultCacheRootTest : public ::testing::Test {
protected:
    void SetUp() override {
        tmp_ = fs::temp_directory_path() / ("tt_cache_root_test_" + std::to_string(getpid()));
        fs::remove_all(tmp_);
        fs::create_directories(tmp_);
    }
    void TearDown() override {
        std::error_code ec;
        fs::remove_all(tmp_, ec);
    }
    std::string per_user_root() const { return (tmp_ / ("tt-metal-cache-" + std::to_string(geteuid()))).string(); }

    fs::path tmp_;
};

std::string passwd_home() {
    std::vector<char> buf(16384);
    struct passwd pw{};
    struct passwd* result = nullptr;
    if (getpwuid_r(geteuid(), &pw, buf.data(), buf.size(), &result) != 0 || result == nullptr) {
        return {};
    }
    struct stat st{};
    if (stat(result->pw_dir, &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 022) != 0 ||
        (st.st_mode & (S_IWUSR | S_IXUSR)) != (S_IWUSR | S_IXUSR) ||
        faccessat(AT_FDCWD, result->pw_dir, W_OK | X_OK, AT_EACCESS) != 0) {
        return {};
    }
    return result->pw_dir;
}

// With HOME pointing nowhere, the cache must not land in the fixed, shared /tmp/tt-metal-cache/.
TEST_F(DefaultCacheRootTest, MissingHomeDoesNotUseSharedTmpPath) {
    ScopedEnv home("HOME", "/nonexistent");
    ScopedEnv xdg("XDG_CACHE_HOME", nullptr);
    ScopedEnv tmpdir("TMPDIR", tmp_.c_str());

    const std::string root = get_default_root_path();
    EXPECT_NE(root, "/tmp/tt-metal-cache/");
    const std::string pw_home = passwd_home();
    const std::string expected = pw_home.empty() ? per_user_root() + "/" : pw_home + "/.cache/tt-metal-cache/";
    EXPECT_EQ(root, expected);
}

TEST_F(DefaultCacheRootTest, UnsetHomeDoesNotUseSharedTmpPath) {
    ScopedEnv home("HOME", nullptr);
    ScopedEnv xdg("XDG_CACHE_HOME", nullptr);
    ScopedEnv tmpdir("TMPDIR", tmp_.c_str());

    const std::string pw_home = passwd_home();
    const std::string expected = pw_home.empty() ? per_user_root() + "/" : pw_home + "/.cache/tt-metal-cache/";
    EXPECT_EQ(get_default_root_path(), expected);
}

TEST_F(DefaultCacheRootTest, XdgCacheHomeComesFirst) {
    ScopedEnv home("HOME", tmp_.c_str());
    ScopedEnv xdg("XDG_CACHE_HOME", "/xdg/cache");
    EXPECT_EQ(get_default_root_path(), "/xdg/cache/tt-metal-cache/");
}

TEST_F(DefaultCacheRootTest, RelativeXdgCacheHomeIsIgnored) {
    ScopedEnv home("HOME", tmp_.c_str());
    ScopedEnv xdg("XDG_CACHE_HOME", "relative/cache");
    EXPECT_EQ(get_default_root_path(), tmp_.string() + "/.cache/tt-metal-cache/");
}

TEST_F(DefaultCacheRootTest, PerUserTmpRootIsPrivate) {
    ScopedEnv tmpdir("TMPDIR", tmp_.c_str());
    EXPECT_EQ(get_per_user_tmp_cache_root(), per_user_root() + "/");

    struct stat st{};
    ASSERT_EQ(lstat(per_user_root().c_str(), &st), 0);
    EXPECT_TRUE(S_ISDIR(st.st_mode));
    EXPECT_EQ(st.st_uid, geteuid());
    EXPECT_EQ(st.st_mode & 0777, 0700u);
}

TEST_F(DefaultCacheRootTest, PerUserTmpRootRejectsSymlink) {
    ScopedEnv tmpdir("TMPDIR", tmp_.c_str());
    fs::create_directories(tmp_ / "elsewhere");
    fs::create_directory_symlink(tmp_ / "elsewhere", per_user_root());
    EXPECT_ANY_THROW(get_per_user_tmp_cache_root());
}

TEST_F(DefaultCacheRootTest, PerUserTmpRootRejectsOpenMode) {
    ScopedEnv tmpdir("TMPDIR", tmp_.c_str());
    fs::create_directories(per_user_root());
    fs::permissions(per_user_root(), fs::perms::owner_all | fs::perms::others_all);
    EXPECT_ANY_THROW(get_per_user_tmp_cache_root());
}

TEST_F(DefaultCacheRootTest, PerUserTmpRootRejectsNoOwnerAccess) {
    ScopedEnv tmpdir("TMPDIR", tmp_.c_str());
    fs::create_directories(per_user_root());
    fs::permissions(per_user_root(), fs::perms::owner_read | fs::perms::owner_write);
    EXPECT_ANY_THROW(get_per_user_tmp_cache_root());
    fs::permissions(per_user_root(), fs::perms::owner_all);
}

TEST_F(DefaultCacheRootTest, PrivateHomeDirChecks) {
    const fs::path home = tmp_ / "home";
    fs::create_directories(home);
    fs::permissions(home, fs::perms::owner_all, fs::perm_options::replace);
    EXPECT_TRUE(is_private_home_dir(home.string()));
    fs::permissions(home, fs::perms::owner_all | fs::perms::group_write, fs::perm_options::replace);
    EXPECT_FALSE(is_private_home_dir(home.string()));
    EXPECT_FALSE(is_private_home_dir((tmp_ / "missing").string()));
    EXPECT_FALSE(is_private_home_dir(""));
}

// A 0600 home passes W_OK but can't be traversed to create .cache.
TEST_F(DefaultCacheRootTest, PrivateHomeDirRejectsNoSearch) {
    const fs::path home = tmp_ / "home";
    fs::create_directories(home);
    fs::permissions(home, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace);
    EXPECT_FALSE(is_private_home_dir(home.string()));
    fs::permissions(home, fs::perms::owner_all, fs::perm_options::replace);
}

TEST_F(DefaultCacheRootTest, PerUserTmpRootIgnoresMissingTmpdir) {
    ScopedEnv tmpdir("TMPDIR", (tmp_ / "missing").c_str());
    const fs::path expected = "/tmp/tt-metal-cache-" + std::to_string(geteuid());
    const bool existed = fs::exists(expected);
    EXPECT_EQ(get_per_user_tmp_cache_root(), expected.string() + "/");
    if (!existed) {
        std::error_code ec;
        fs::remove(expected, ec);
    }
}

}  // namespace
}  // namespace tt::tt_metal
