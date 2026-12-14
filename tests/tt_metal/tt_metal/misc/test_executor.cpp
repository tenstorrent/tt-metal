// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <sched.h>
#include <cstdlib>
#include <exception>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

#include "common/executor.hpp"

namespace tt::tt_metal {

TEST(ExecutorTest, AsyncRunsInline) {
    std::atomic<int> value{0};
    auto fut = detail::async([&value] { value.store(42); });
    fut.get();
    EXPECT_EQ(value.load(), 42);
}

TEST(ExecutorTest, ForkSafety) {
    std::atomic<int> pre{0};
    detail::async([&pre] { pre.store(1); }).get();
    ASSERT_EQ(pre.load(), 1);

    pid_t pid = fork();
    ASSERT_NE(pid, -1) << "fork() failed";

    if (pid == 0) {
        // Child: the atfork handler should have replaced the dead executor.
        std::atomic<int> child_val{0};
        auto fut = detail::async([&child_val] { child_val.store(99); });
        fut.get();
        _exit(child_val.load() == 99 ? 0 : 1);
    }

    // Parent: verify the executor still works here too.
    std::atomic<int> parent_val{0};
    detail::async([&parent_val] { parent_val.store(77); }).get();
    EXPECT_EQ(parent_val.load(), 77);

    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0) << "Child failed: detail::async did not work after fork";
}

// TT_METAL_EXECUTOR_THREADS is parsed once per process, so every case runs in a fresh process (threadsafe death
// tests re-run the binary).
TEST(ExecutorTest, ThreadsEnvVar) {
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    const auto exit_with_threads = [](const char* value, size_t want) {
        if (value == nullptr) {
            unsetenv("TT_METAL_EXECUTOR_THREADS");
        } else {
            setenv("TT_METAL_EXECUTOR_THREADS", value, 1);
        }
        std::exit(detail::GetExecutor().num_workers() == want ? 0 : 1);
    };
    cpu_set_t mask;
    ASSERT_EQ(sched_getaffinity(0, sizeof(mask), &mask), 0);
    EXPECT_EXIT(exit_with_threads(nullptr, static_cast<size_t>(CPU_COUNT(&mask))), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(exit_with_threads("8", 8), testing::ExitedWithCode(0), "");
    EXPECT_EXIT(exit_with_threads("1", 1), testing::ExitedWithCode(0), "");

    // With one worker, a task that waits on a nested task runs the nested one inline instead of deadlocking.
    const auto exit_after_nested_on_one_worker = [] {
        setenv("TT_METAL_EXECUTOR_THREADS", "1", 1);
        detail::async([] { detail::async([] {}).get(); }).get();
        std::exit(detail::GetExecutor().num_workers() == 1 ? 0 : 1);
    };
    EXPECT_EXIT(exit_after_nested_on_one_worker(), testing::ExitedWithCode(0), "");

    // TT_ASSERT_ABORT would turn the TT_FATAL into abort().
    const auto exit_on_rejected = [](const char* value) {
        unsetenv("TT_ASSERT_ABORT");
        setenv("TT_METAL_EXECUTOR_THREADS", value, 1);
        try {
            (void)detail::executor_threads();
        } catch (const std::exception& e) {
            std::exit(std::string(e.what()).find("must be a positive integer") != std::string::npos ? 3 : 4);
        }
        std::exit(0);
    };
    for (const char* value : {"0", "8x", "", "-1", "99999999999999999999"}) {
        EXPECT_EXIT(exit_on_rejected(value), testing::ExitedWithCode(3), "") << "value \"" << value << "\"";
    }

    // A rejected value leaves async() usable once the value is fixed (the submission lock is released).
    const auto exit_after_retry = [] {
        unsetenv("TT_ASSERT_ABORT");
        setenv("TT_METAL_EXECUTOR_THREADS", "0", 1);
        try {
            detail::async([] {});
        } catch (const std::exception&) {
            setenv("TT_METAL_EXECUTOR_THREADS", "2", 1);
            detail::async([] {}).get();
            std::exit(detail::GetExecutor().num_workers() == 2 ? 0 : 1);
        }
        std::exit(4);
    };
    EXPECT_EXIT(exit_after_retry(), testing::ExitedWithCode(0), "");
}

}  // namespace tt::tt_metal
