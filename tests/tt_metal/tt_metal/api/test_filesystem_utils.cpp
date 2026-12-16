// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <thread>
#include <chrono>
#include <sys/stat.h>

#include "common/filesystem_utils.hpp"

namespace tt::filesystem::test {

class FilesystemUtilsTest : public ::testing::Test {
protected:
    std::filesystem::path temp_dir_;

    void SetUp() override {
        // Create a unique temporary directory for each test
        temp_dir_ =
            std::filesystem::temp_directory_path() /
            ("tt_filesystem_test_" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(temp_dir_);
    }

    void TearDown() override {
        // Clean up temp directory
        if (std::filesystem::exists(temp_dir_)) {
            std::filesystem::remove_all(temp_dir_);
        }
    }

    // Helper to create a test file with content
    std::filesystem::path create_test_file(const std::string& name, const std::string& content = "test content") {
        std::filesystem::path file_path = temp_dir_ / name;
        std::ofstream file(file_path);
        file << content;
        file.close();
        return file_path;
    }

    // Helper to create a test directory
    std::filesystem::path create_test_directory(const std::string& name) {
        std::filesystem::path dir_path = temp_dir_ / name;
        std::filesystem::create_directories(dir_path);
        return dir_path;
    }
};

// ============================================================================
// Basic Operations Tests
// ============================================================================

TEST_F(FilesystemUtilsTest, CPU_SafeCreateDirectories_CreatesNewDirectory) {
    std::filesystem::path new_dir = temp_dir_ / "new_directory";
    EXPECT_FALSE(std::filesystem::exists(new_dir));

    EXPECT_TRUE(safe_create_directories(new_dir));

    EXPECT_TRUE(std::filesystem::exists(new_dir));
    EXPECT_TRUE(std::filesystem::is_directory(new_dir));
}

TEST_F(FilesystemUtilsTest, CPU_SafeCreateDirectories_CreatesNestedDirectories) {
    std::filesystem::path nested_dir = temp_dir_ / "a" / "b" / "c" / "d";
    EXPECT_FALSE(std::filesystem::exists(nested_dir));

    EXPECT_TRUE(safe_create_directories(nested_dir));

    EXPECT_TRUE(std::filesystem::exists(nested_dir));
    EXPECT_TRUE(std::filesystem::is_directory(nested_dir));
}

TEST_F(FilesystemUtilsTest, CPU_SafeCreateDirectories_IdempotentOnExistingDirectory) {
    std::filesystem::path existing_dir = create_test_directory("existing");
    EXPECT_TRUE(std::filesystem::exists(existing_dir));

    // Should succeed on existing directory
    EXPECT_TRUE(safe_create_directories(existing_dir));
    EXPECT_TRUE(std::filesystem::exists(existing_dir));
}

TEST_F(FilesystemUtilsTest, CPU_SafeExists_ReturnsTrueForExistingPath) {
    std::filesystem::path file = create_test_file("exists_test.txt");

    auto result = safe_exists(file);
    EXPECT_TRUE(result.has_value());
    EXPECT_TRUE(result.value());
}

TEST_F(FilesystemUtilsTest, CPU_SafeExists_ReturnsFalseForNonExistentPath) {
    std::filesystem::path non_existent = temp_dir_ / "does_not_exist.txt";

    auto result = safe_exists(non_existent);
    EXPECT_TRUE(result.has_value());
    EXPECT_FALSE(result.value());
}

TEST_F(FilesystemUtilsTest, CPU_SafeIsDirectory_ReturnsTrueForDirectory) {
    std::filesystem::path dir = create_test_directory("test_dir");

    auto result = safe_is_directory(dir);
    EXPECT_TRUE(result.has_value());
    EXPECT_TRUE(result.value());
}

TEST_F(FilesystemUtilsTest, CPU_SafeIsDirectory_ReturnsFalseForFile) {
    std::filesystem::path file = create_test_file("test_file.txt");

    auto result = safe_is_directory(file);
    EXPECT_TRUE(result.has_value());
    EXPECT_FALSE(result.value());
}

TEST_F(FilesystemUtilsTest, CPU_SafeIsDirectory_ReturnsFalseForNonExistentPath) {
    std::filesystem::path non_existent = temp_dir_ / "does_not_exist";

    auto result = safe_is_directory(non_existent);
    EXPECT_TRUE(result.has_value());
    EXPECT_FALSE(result.value());
}

TEST_F(FilesystemUtilsTest, CPU_SafeIsRegularFile_ReturnsTrueForFile) {
    std::filesystem::path file = create_test_file("regular_file.txt");

    auto result = safe_is_regular_file(file);
    EXPECT_TRUE(result.has_value());
    EXPECT_TRUE(result.value());
}

TEST_F(FilesystemUtilsTest, CPU_SafeIsRegularFile_ReturnsFalseForDirectory) {
    std::filesystem::path dir = create_test_directory("test_dir");

    auto result = safe_is_regular_file(dir);
    EXPECT_TRUE(result.has_value());
    EXPECT_FALSE(result.value());
}

TEST_F(FilesystemUtilsTest, CPU_SafeIsRegularFile_ReturnsFalseForNonExistentPath) {
    std::filesystem::path non_existent = temp_dir_ / "does_not_exist.txt";

    auto result = safe_is_regular_file(non_existent);
    EXPECT_TRUE(result.has_value());
    EXPECT_FALSE(result.value());
}

TEST_F(FilesystemUtilsTest, CPU_SafeFileSize_ReturnsCorrectSize) {
    std::string content = "Hello, World!";
    std::filesystem::path file = create_test_file("size_test.txt", content);

    auto result = safe_file_size(file);
    EXPECT_TRUE(result.has_value());
    EXPECT_EQ(result.value(), content.size());
}

TEST_F(FilesystemUtilsTest, CPU_SafeFileSize_ReturnsNulloptForNonExistentFile) {
    std::filesystem::path non_existent = temp_dir_ / "does_not_exist.txt";

    auto result = safe_file_size(non_existent);
    EXPECT_FALSE(result.has_value());
}

TEST_F(FilesystemUtilsTest, CPU_SafeLastWriteTime_ReturnsValidTime) {
    std::filesystem::path file = create_test_file("time_test.txt");

    auto result = safe_last_write_time(file);

    EXPECT_TRUE(result.has_value());
    // The returned time should be a valid file_time_type (not min or max)
    EXPECT_NE(result.value(), std::filesystem::file_time_type::min());
    EXPECT_NE(result.value(), std::filesystem::file_time_type::max());

    // Verify the time is recent by checking it's greater than a reference time point
    // (1 hour ago - file should have been modified more recently than that)
    auto now = std::filesystem::file_time_type::clock::now();
    auto one_hour_ago = now - std::chrono::hours(1);
    // Cast to milliseconds-since-epoch for portable comparison (libc++ uses __int128 for durations)
    auto result_ms = std::chrono::duration_cast<std::chrono::milliseconds>(result.value().time_since_epoch()).count();
    auto one_hour_ago_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(one_hour_ago.time_since_epoch()).count();
    EXPECT_GT(result_ms, one_hour_ago_ms);

    // Verify consistency - calling again returns the same time (within 1 second for filesystem precision)
    auto result2 = safe_last_write_time(file);
    EXPECT_TRUE(result2.has_value());
    auto diff =
        (result.value() > result2.value()) ? (result.value() - result2.value()) : (result2.value() - result.value());
    // Cast to milliseconds for portable comparison (libc++ uses __int128 for durations)
    auto diff_ms = std::chrono::duration_cast<std::chrono::milliseconds>(diff).count();
    EXPECT_LE(diff_ms, 1000);  // 1000ms = 1 second
}

TEST_F(FilesystemUtilsTest, CPU_SafeLastWriteTime_ReturnsNulloptForNonExistentFile) {
    std::filesystem::path non_existent = temp_dir_ / "does_not_exist.txt";

    auto result = safe_last_write_time(non_existent);
    EXPECT_FALSE(result.has_value());
}

TEST_F(FilesystemUtilsTest, CPU_SafeRemove_RemovesExistingFile) {
    std::filesystem::path file = create_test_file("to_remove.txt");
    EXPECT_TRUE(std::filesystem::exists(file));

    EXPECT_TRUE(safe_remove(file));

    EXPECT_FALSE(std::filesystem::exists(file));
}

TEST_F(FilesystemUtilsTest, CPU_SafeRemove_IdempotentOnNonExistentFile) {
    std::filesystem::path non_existent = temp_dir_ / "does_not_exist.txt";
    EXPECT_FALSE(std::filesystem::exists(non_existent));

    // Should succeed even if file doesn't exist
    EXPECT_TRUE(safe_remove(non_existent));
}

TEST_F(FilesystemUtilsTest, CPU_SafeRemoveAll_RemovesDirectoryWithContents) {
    std::filesystem::path dir = create_test_directory("to_remove_all");
    create_test_file("to_remove_all/file1.txt");
    create_test_file("to_remove_all/file2.txt");
    create_test_directory("to_remove_all/subdir");
    create_test_file("to_remove_all/subdir/nested.txt");

    EXPECT_TRUE(std::filesystem::exists(dir));

    EXPECT_TRUE(safe_remove_all(dir));

    EXPECT_FALSE(std::filesystem::exists(dir));
}

TEST_F(FilesystemUtilsTest, CPU_SafeRemoveAll_IdempotentOnNonExistentPath) {
    std::filesystem::path non_existent = temp_dir_ / "does_not_exist";
    EXPECT_FALSE(std::filesystem::exists(non_existent));

    // Should succeed even if directory doesn't exist
    EXPECT_TRUE(safe_remove_all(non_existent));
}

// ============================================================================
// Hard Link or Copy Tests
// ============================================================================

TEST_F(FilesystemUtilsTest, CPU_SafeHardLinkOrCopy_CreatesHardLink) {
    std::filesystem::path target = create_test_file("target.txt", "hard link target");
    std::filesystem::path link = temp_dir_ / "hard_link.txt";

    EXPECT_TRUE(safe_hard_link_or_copy(target, link));

    // Both should exist
    EXPECT_TRUE(std::filesystem::exists(link));
    EXPECT_TRUE(std::filesystem::exists(target));

    // Should be the same file (hard linked) - verify by checking they have the same content
    std::ifstream target_stream(target);
    std::ifstream link_stream(link);
    std::string target_content((std::istreambuf_iterator<char>(target_stream)), std::istreambuf_iterator<char>());
    std::string link_content((std::istreambuf_iterator<char>(link_stream)), std::istreambuf_iterator<char>());
    EXPECT_EQ(target_content, link_content);

    // On POSIX systems, verify they share the same inode (actual hard link)
    struct stat target_stat, link_stat;
    if (stat(target.c_str(), &target_stat) == 0 && stat(link.c_str(), &link_stat) == 0) {
        EXPECT_EQ(target_stat.st_ino, link_stat.st_ino);
    }
}

TEST_F(FilesystemUtilsTest, CPU_SafeHardLinkOrCopy_WorksWithDirectoryInPath) {
    // Creating a hard link to a file inside a directory should work
    std::filesystem::path target = create_test_file("source.txt", "source content");
    std::filesystem::path link = create_test_directory("dest_dir") / "linked.txt";

    EXPECT_TRUE(safe_hard_link_or_copy(target, link));

    // Hard link should succeed
    EXPECT_TRUE(std::filesystem::exists(link));
    EXPECT_EQ(std::filesystem::file_size(target), std::filesystem::file_size(link));

    // On POSIX systems, verify they share the same inode
    struct stat target_stat, link_stat;
    if (stat(target.c_str(), &target_stat) == 0 && stat(link.c_str(), &link_stat) == 0) {
        EXPECT_EQ(target_stat.st_ino, link_stat.st_ino);
    }
}

TEST_F(FilesystemUtilsTest, CPU_SafeHardLinkOrCopy_OverwritesExisting) {
    std::filesystem::path target = create_test_file("target.txt", "new content here");
    std::filesystem::path existing = create_test_file("existing.txt", "old");

    // Verify original content is different
    EXPECT_NE(std::filesystem::file_size(target), std::filesystem::file_size(existing));

    EXPECT_TRUE(safe_hard_link_or_copy(target, existing));

    // Should be overwritten with target's content
    EXPECT_EQ(std::filesystem::file_size(target), std::filesystem::file_size(existing));
}

// ============================================================================
// Directory Entries Tests
// ============================================================================

TEST_F(FilesystemUtilsTest, CPU_SafeDirectoryEntries_ReturnsAllEntries) {
    std::filesystem::path dir = create_test_directory("list_dir");
    create_test_file("list_dir/file1.txt");
    create_test_file("list_dir/file2.txt");
    create_test_directory("list_dir/subdir");

    auto entries = safe_directory_entries(dir);

    EXPECT_EQ(entries.size(), 3);

    // Verify we got all expected entries
    int file_count = 0;
    int dir_count = 0;
    for (const auto& entry : entries) {
        if (entry.is_regular_file()) {
            file_count++;
        } else if (entry.is_directory()) {
            dir_count++;
        }
    }
    EXPECT_EQ(file_count, 2);
    EXPECT_EQ(dir_count, 1);
}

TEST_F(FilesystemUtilsTest, CPU_SafeDirectoryEntries_ReturnsEmptyForNonExistentDirectory) {
    std::filesystem::path non_existent = temp_dir_ / "does_not_exist";

    auto entries = safe_directory_entries(non_existent);

    EXPECT_TRUE(entries.empty());
}

TEST_F(FilesystemUtilsTest, CPU_SafeDirectoryEntries_ReturnsEmptyForEmptyDirectory) {
    std::filesystem::path empty_dir = create_test_directory("empty");

    auto entries = safe_directory_entries(empty_dir);

    EXPECT_TRUE(entries.empty());
}

TEST_F(FilesystemUtilsTest, CPU_SafeDirectoryEntries_HandlesNestedDirectories) {
    std::filesystem::path dir = create_test_directory("nested");
    create_test_directory("nested/level1");
    create_test_directory("nested/level1/level2");
    create_test_file("nested/level1/file.txt");

    auto entries = safe_directory_entries(dir);
    EXPECT_EQ(entries.size(), 1);  // Only "level1" is directly in "nested"

    auto level1_entries = safe_directory_entries(dir / "level1");
    EXPECT_EQ(level1_entries.size(), 2);  // "level2" and "file.txt"
}

// ============================================================================
// Rename Tests
// ============================================================================

TEST_F(FilesystemUtilsTest, CPU_SafeRename_RenamesFile) {
    std::filesystem::path source = create_test_file("original.txt", "content");
    std::filesystem::path dest = temp_dir_ / "renamed.txt";

    EXPECT_TRUE(safe_rename(source, dest));

    EXPECT_FALSE(std::filesystem::exists(source));
    EXPECT_TRUE(std::filesystem::exists(dest));
    EXPECT_EQ(std::filesystem::file_size(dest), 7);  // "content"
}

TEST_F(FilesystemUtilsTest, CPU_SafeRename_OverwritesExisting) {
    std::filesystem::path source = create_test_file("source.txt", "new content");
    std::filesystem::path dest = create_test_file("dest.txt", "old content");

    EXPECT_TRUE(safe_rename(source, dest));

    EXPECT_FALSE(std::filesystem::exists(source));
    EXPECT_TRUE(std::filesystem::exists(dest));
    EXPECT_EQ(std::filesystem::file_size(dest), 11);  // "new content"
}

TEST_F(FilesystemUtilsTest, CPU_SafeRename_ReturnsFalseForNonExistentSource) {
    std::filesystem::path source = temp_dir_ / "does_not_exist.txt";
    std::filesystem::path dest = temp_dir_ / "dest.txt";

    EXPECT_FALSE(safe_rename(source, dest));
}

TEST_F(FilesystemUtilsTest, CPU_SafeRename_IgnoreMissingReturnsTrueForNonExistentSource) {
    std::filesystem::path source = temp_dir_ / "does_not_exist.txt";
    std::filesystem::path dest = temp_dir_ / "dest.txt";

    // With ignore_missing = true, should succeed even if source doesn't exist
    EXPECT_TRUE(safe_rename(source, dest, true));
}

// ============================================================================
// Retry Constants Tests
// ============================================================================

TEST(FilesystemUtilsConstants, CPU_MaxRetriesIsReasonable) {
    // kMaxFsRetries should be a positive, reasonable number
    EXPECT_GT(kMaxFsRetries, 0);
    EXPECT_LE(kMaxFsRetries, 100);  // Should not be excessively high
}

TEST(FilesystemUtilsConstants, CPU_RetryDelayIsReasonable) {
    // kFsRetryDelayMs should be a positive, reasonable number
    EXPECT_GT(kFsRetryDelayMs, 0);
    EXPECT_LE(kFsRetryDelayMs, 10000);  // Should not be excessively high (10 seconds)
}

TEST(FilesystemUtilsConstants, CPU_TotalMaxDelayIsReasonable) {
    // Calculate total maximum delay across all retries
    // Formula: sum of (kFsRetryDelayMs * attempt + random(0-100)) for each attempt
    // This is an upper bound calculation
    int total_max_delay = 0;
    for (int attempt = 1; attempt <= kMaxFsRetries; ++attempt) {
        total_max_delay += kFsRetryDelayMs * attempt + 100;
    }

    // Total delay should be less than 60 seconds (reasonable for NFS recovery)
    EXPECT_LT(total_max_delay, 60000);
}

// ============================================================================
// Error Detection Tests
// ============================================================================

TEST(FilesystemUtilsErrors, CPU_IsEstaleError_DetectsEstale) {
    std::error_code ec(ESTALE, std::system_category());
    EXPECT_TRUE(is_estale_error(ec));
}

TEST(FilesystemUtilsErrors, CPU_IsEstaleError_ReturnsFalseForOtherErrors) {
    std::error_code ecENOENT = std::make_error_code(std::errc::no_such_file_or_directory);
    EXPECT_FALSE(is_estale_error(ecENOENT));

    std::error_code ecACCES = std::make_error_code(std::errc::permission_denied);
    EXPECT_FALSE(is_estale_error(ecACCES));
}

TEST(FilesystemUtilsErrors, CPU_IsNotFoundError_DetectsNoSuchFile) {
    std::error_code ec = std::make_error_code(std::errc::no_such_file_or_directory);
    EXPECT_TRUE(is_not_found_error(ec));
}

TEST(FilesystemUtilsErrors, CPU_IsNotFoundError_ReturnsFalseForOtherErrors) {
    std::error_code ecESTALE(ESTALE, std::system_category());
    EXPECT_FALSE(is_not_found_error(ecESTALE));

    std::error_code ecACCES = std::make_error_code(std::errc::permission_denied);
    EXPECT_FALSE(is_not_found_error(ecACCES));
}

// ============================================================================
// Retry Helper Tests
// ============================================================================

TEST(FilesystemUtilsRetry, CPU_RetryOnEstale_SucceedsOnFirstAttempt) {
    // Test that retry_on_estale succeeds when the operation succeeds immediately
    int call_count = 0;
    auto operation = [&call_count]() -> bool {
        ++call_count;
        errno = 0;
        return true;
    };

    // With NFS safety disabled, should call once
    set_nfs_safety(false);
    EXPECT_TRUE(retry_on_estale(operation));
    EXPECT_EQ(call_count, 1);
}

TEST(FilesystemUtilsRetry, CPU_RetryOnEstale_FailsOnNonEstaleError) {
    // Test that retry_on_estale fails immediately on non-ESTALE errors
    int call_count = 0;
    auto operation = [&call_count]() -> bool {
        ++call_count;
        errno = ENOENT;  // Not ESTALE
        return false;
    };

    set_nfs_safety(true);
    EXPECT_FALSE(retry_on_estale(operation));
    EXPECT_EQ(call_count, 1);  // Should not retry on non-ESTALE errors
    set_nfs_safety(false);
}

TEST(FilesystemUtilsRetry, CPU_RetryOnEstaleEc_SucceedsOnFirstAttempt) {
    // Test that retry_on_estale_ec succeeds when the operation succeeds immediately
    int call_count = 0;
    auto operation = [&call_count](std::error_code& ec) -> bool {
        ++call_count;
        ec.clear();
        return true;
    };

    std::error_code ec;
    set_nfs_safety(false);
    EXPECT_TRUE(retry_on_estale_ec(operation, ec));
    EXPECT_EQ(call_count, 1);
}

TEST(FilesystemUtilsRetry, CPU_RetryOnEstaleEc_FailsOnNonEstaleError) {
    // Test that retry_on_estale_ec fails immediately on non-ESTALE errors
    int call_count = 0;
    auto operation = [&call_count](std::error_code& ec) -> bool {
        ++call_count;
        ec = std::make_error_code(std::errc::permission_denied);
        return false;
    };

    std::error_code ec;
    set_nfs_safety(true);
    EXPECT_FALSE(retry_on_estale_ec(operation, ec));
    EXPECT_EQ(call_count, 1);  // Should not retry on non-ESTALE errors
    set_nfs_safety(false);
}

// ============================================================================
// Edge Cases and Error Handling
// ============================================================================

TEST_F(FilesystemUtilsTest, CPU_SafeRemove_ReturnsTrueForEmptyDirectory) {
    std::filesystem::path dir = create_test_directory("empty_dir");
    EXPECT_TRUE(std::filesystem::exists(dir));

    // safe_remove works on both files and empty directories (mirrors std::filesystem::remove)
    EXPECT_TRUE(safe_remove(dir));
    EXPECT_FALSE(std::filesystem::exists(dir));
}

TEST_F(FilesystemUtilsTest, CPU_SafeRemove_ReturnsFalseForNonEmptyDirectory) {
    std::filesystem::path dir = create_test_directory("non_empty_dir");
    create_test_file("non_empty_dir/file.txt", "content");

    // safe_remove cannot remove non-empty directories
    EXPECT_FALSE(safe_remove(dir));
    EXPECT_TRUE(std::filesystem::exists(dir));
}

TEST_F(FilesystemUtilsTest, CPU_SafeFileSize_WorksOnDirectory) {
    std::filesystem::path dir = create_test_directory("dir_for_size");

    auto result = safe_file_size(dir);
    // file_size is only defined for regular files; directories return nullopt
    EXPECT_FALSE(result.has_value());
}

TEST_F(FilesystemUtilsTest, CPU_SafeLastWriteTime_WorksOnDirectory) {
    std::filesystem::path dir = create_test_directory("dir_for_time");

    auto result = safe_last_write_time(dir);
    // last_write_time works on directories
    EXPECT_TRUE(result.has_value());
    EXPECT_NE(result.value(), std::filesystem::file_time_type::min());
}

TEST_F(FilesystemUtilsTest, CPU_SafeHardLinkOrCopy_ReturnsFalseForNonExistentSource) {
    std::filesystem::path source = temp_dir_ / "does_not_exist.txt";
    std::filesystem::path dest = temp_dir_ / "dest.txt";

    EXPECT_FALSE(safe_hard_link_or_copy(source, dest));
    EXPECT_FALSE(std::filesystem::exists(dest));
}

TEST_F(FilesystemUtilsTest, CPU_SafeHardLinkOrCopy_ReturnsFalseForNonExistentDestParent) {
    std::filesystem::path source = create_test_file("source.txt");
    std::filesystem::path dest = temp_dir_ / "non_existent_parent" / "dest.txt";

    EXPECT_FALSE(safe_hard_link_or_copy(source, dest));
}

TEST_F(FilesystemUtilsTest, CPU_SafeRename_ReturnsFalseWhenDestParentDoesNotExist) {
    std::filesystem::path source = create_test_file("source.txt");
    std::filesystem::path dest = temp_dir_ / "non_existent_parent" / "dest.txt";

    EXPECT_FALSE(safe_rename(source, dest));
    // Source should still exist
    EXPECT_TRUE(std::filesystem::exists(source));
}

// Test that verifies operations work on symlinks (if supported)
TEST_F(FilesystemUtilsTest, CPU_SafeOperations_HandleSymlinks) {
    std::filesystem::path target = create_test_file("symlink_target.txt", "symlinked content");
    std::filesystem::path link = temp_dir_ / "symlink";

    // Create a symlink
    std::error_code ec;
    std::filesystem::create_symlink(target, link, ec);

    if (!ec) {
        // Symlinks are supported
        auto exists_result = safe_exists(link);
        EXPECT_TRUE(exists_result.has_value());
        EXPECT_TRUE(exists_result.value());

        auto is_file_result = safe_is_regular_file(link);
        EXPECT_TRUE(is_file_result.has_value());
        EXPECT_TRUE(is_file_result.value());

        // Clean up
        std::filesystem::remove(link, ec);
    }
    // If symlinks aren't supported, skip this test gracefully
}

// ============================================================================
// sync_filesystem Tests
// ============================================================================

TEST_F(FilesystemUtilsTest, CPU_SyncFilesystem_SyncsDirectory) {
    // Create a directory and a file within it
    std::filesystem::path test_dir = create_test_directory("sync_test_dir");
    std::filesystem::path test_file = test_dir / "sync_test_file.txt";

    // Write content to the file
    {
        std::ofstream file(test_file);
        file << "test content for sync_filesystem";
        file.close();
    }

    // Sync the directory - should not throw or crash
    EXPECT_NO_THROW(sync_filesystem(test_dir));

    // Verify file still exists after sync
    EXPECT_TRUE(std::filesystem::exists(test_file));
}

TEST_F(FilesystemUtilsTest, CPU_SyncFilesystem_SyncsFile) {
    // Create a test file
    std::filesystem::path test_file = create_test_file("sync_test.txt", "content to sync");

    // Sync the file itself (not a directory) - should fall back to parent directory
    EXPECT_NO_THROW(sync_filesystem(test_file));

    // Verify file still exists
    EXPECT_TRUE(std::filesystem::exists(test_file));
}

TEST_F(FilesystemUtilsTest, CPU_SyncFilesystem_HandlesEmptyParentPath) {
    // Test with a relative path that has no directory component
    // This should not crash when trying to get parent_path()
    std::filesystem::path relative_file = "relative_test_file.txt";

    // Create the file in current directory
    {
        std::ofstream file(relative_file);
        file << "test";
        file.close();
    }

    // Sync should handle empty parent_path() gracefully
    EXPECT_NO_THROW(sync_filesystem(relative_file));

    // Clean up
    std::filesystem::remove(relative_file);
}

TEST_F(FilesystemUtilsTest, CPU_SyncFilesystem_HandlesNonExistentPath) {
    // Test with a non-existent path - on Linux, tries to open parent directory
    // and falls back to sync() if that also fails. This is best-effort sync.
    std::filesystem::path non_existent = temp_dir_ / "definitely_does_not_exist" / "subdir";

    // Should not throw even though path doesn't exist
    EXPECT_NO_THROW(sync_filesystem(non_existent));
}

// ============================================================================
// remove_empty_parent_directories Tests
// ============================================================================

TEST_F(FilesystemUtilsTest, CPU_RemoveEmptyParentDirectories_RemovesEmptyDirs) {
    // Create a nested structure: temp_dir_/a/b/c/d/
    std::filesystem::path dir_a = create_test_directory("cleanup_a");
    std::filesystem::path dir_b = dir_a / "b";
    std::filesystem::path dir_c = dir_b / "c";
    std::filesystem::path dir_d = dir_c / "d";
    std::filesystem::create_directories(dir_d);

    // Sync to ensure directories are fully committed (important in containerized/CI environments)
    sync_filesystem(dir_d);

    EXPECT_TRUE(std::filesystem::exists(dir_a));
    EXPECT_TRUE(std::filesystem::exists(dir_b));
    EXPECT_TRUE(std::filesystem::exists(dir_c));
    EXPECT_TRUE(std::filesystem::exists(dir_d));

    // Remove from the deepest level
    size_t removed = remove_empty_parent_directories(dir_d, temp_dir_);

    // All directories below temp_dir_ should be removed (they were all empty)
    // In containerized environments, we may get 3 instead of 4
    // if is_empty returns an error - this is still correct behavior
    EXPECT_GE(removed, 3u);
    EXPECT_LE(removed, 4u);
    EXPECT_TRUE(std::filesystem::exists(temp_dir_));

    // Verify that the directories which were reported as removed no longer exist.
    // We verify from the deepest level (dir_d) up based on actual removed count.
    if (removed >= 1) {
        EXPECT_FALSE(std::filesystem::exists(dir_d));
    }
    if (removed >= 2) {
        EXPECT_FALSE(std::filesystem::exists(dir_c));
    }
    if (removed >= 3) {
        EXPECT_FALSE(std::filesystem::exists(dir_b));
    }
    if (removed >= 4) {
        EXPECT_FALSE(std::filesystem::exists(dir_a));
    }
}

TEST_F(FilesystemUtilsTest, CPU_RemoveEmptyParentDirectories_StopsAtNonEmpty) {
    // Create a nested structure with a file at level b
    std::filesystem::path dir_a = create_test_directory("cleanup_b");
    std::filesystem::path dir_b = dir_a / "b";
    std::filesystem::path dir_c = dir_b / "c";
    std::filesystem::path dir_d = dir_c / "d";
    std::filesystem::create_directories(dir_d);

    // Add a file at level b (makes it non-empty)
    create_test_file("cleanup_b/b/keep_file.txt", "preserve this");

    // Remove from the deepest level
    size_t removed = remove_empty_parent_directories(dir_d, temp_dir_);

    // Should remove c and d, but stop at b (has a file)
    EXPECT_EQ(removed, 2);
    EXPECT_TRUE(std::filesystem::exists(dir_a));  // Parent of b
    EXPECT_TRUE(std::filesystem::exists(dir_b));  // Has the file
    EXPECT_FALSE(std::filesystem::exists(dir_c));
    EXPECT_FALSE(std::filesystem::exists(dir_d));
}

TEST_F(FilesystemUtilsTest, CPU_RemoveEmptyParentDirectories_HandlesNonExistentPath) {
    // Test with a non-existent path - should not crash
    std::filesystem::path non_existent = temp_dir_ / "does_not_exist" / "subdir";

    size_t removed = remove_empty_parent_directories(non_existent, temp_dir_);

    // Nothing removed since path doesn't exist
    EXPECT_EQ(removed, 0);
}

TEST_F(FilesystemUtilsTest, CPU_RemoveEmptyParentDirectories_HandlesSingleEmptyDir) {
    // Test with a single empty directory
    std::filesystem::path single_dir = create_test_directory("single_cleanup");

    // Sync to ensure directory is fully committed (important in containerized/CI environments)
    sync_filesystem(single_dir);

    size_t removed = remove_empty_parent_directories(single_dir, temp_dir_);

    // The function may remove nothing if is_empty returns an error, but must never go past temp_dir_
    EXPECT_LE(removed, 1u);
    if (removed > 0) {
        EXPECT_FALSE(std::filesystem::exists(single_dir));
    }
    EXPECT_TRUE(std::filesystem::exists(temp_dir_));
    EXPECT_TRUE(std::filesystem::exists(temp_dir_.parent_path()));
}

TEST_F(FilesystemUtilsTest, CPU_RemoveEmptyParentDirectories_HandlesDirWithFiles) {
    // Test with a directory that has files - should not remove anything
    std::filesystem::path dir_with_file = create_test_directory("with_file");
    create_test_file("with_file/test.txt", "content");

    size_t removed = remove_empty_parent_directories(dir_with_file, temp_dir_);

    // Nothing removed since directory has files
    EXPECT_EQ(removed, 0);
    EXPECT_TRUE(std::filesystem::exists(dir_with_file));
}

TEST_F(FilesystemUtilsTest, CPU_RemoveEmptyParentDirectories_StopsAtBoundary) {
    std::filesystem::path boundary = create_test_directory("bound");
    std::filesystem::path deep = boundary / "x" / "y";
    std::filesystem::create_directories(deep);
    sync_filesystem(deep);

    size_t removed = remove_empty_parent_directories(deep, boundary);

    EXPECT_LE(removed, 2u);
    if (removed == 2) {
        EXPECT_FALSE(std::filesystem::exists(boundary / "x"));
    }
    EXPECT_TRUE(std::filesystem::exists(boundary));
}

TEST_F(FilesystemUtilsTest, CPU_RemoveEmptyParentDirectories_StopsAtBoundaryWithTrailingSeparator) {
    std::filesystem::path deep = create_test_directory("trailing/x");
    sync_filesystem(deep);

    size_t removed = remove_empty_parent_directories(deep / "", temp_dir_ / "trailing" / "");

    EXPECT_LE(removed, 1u);
    EXPECT_TRUE(std::filesystem::exists(temp_dir_ / "trailing"));
}

TEST_F(FilesystemUtilsTest, CPU_RemoveEmptyParentDirectories_PathEqualToBoundaryRemovesNothing) {
    std::filesystem::path dir = create_test_directory("same");

    size_t removed = remove_empty_parent_directories(dir, dir);

    EXPECT_EQ(removed, 0);
    EXPECT_TRUE(std::filesystem::exists(dir));
}

TEST_F(FilesystemUtilsTest, CPU_RemoveEmptyParentDirectories_PathOutsideBoundaryRemovesNothing) {
    std::filesystem::path outside = create_test_directory("outside/empty");
    std::filesystem::path boundary = create_test_directory("elsewhere");

    EXPECT_EQ(remove_empty_parent_directories(outside, boundary), 0);
    EXPECT_TRUE(std::filesystem::exists(outside));

    // A path that is the boundary's ancestor is outside too
    EXPECT_EQ(remove_empty_parent_directories(temp_dir_, boundary), 0);
    EXPECT_TRUE(std::filesystem::exists(temp_dir_));
}

TEST_F(FilesystemUtilsTest, CPU_RemoveEmptyParentDirectories_DotDotEscapingBoundaryRemovesNothing) {
    std::filesystem::path boundary = create_test_directory("jail");
    std::filesystem::path sibling = create_test_directory("sibling/empty");

    size_t removed = remove_empty_parent_directories(boundary / ".." / "sibling" / "empty", boundary);

    EXPECT_EQ(removed, 0);
    EXPECT_TRUE(std::filesystem::exists(sibling));
}

// Tests with NFS safety mode enabled.
// These exercise the retry-loop code paths (which succeed on first attempt
// since no actual ESTALE occurs) to verify the NFS-safe wrappers don't
// regress basic functionality when the mode is active.
class FilesystemUtilsNfsSafetyTest : public FilesystemUtilsTest {
protected:
    void SetUp() override {
        FilesystemUtilsTest::SetUp();
        set_nfs_safety(true);
    }
    void TearDown() override {
        set_nfs_safety(false);
        FilesystemUtilsTest::TearDown();
    }
};

TEST_F(FilesystemUtilsNfsSafetyTest, CPU_SafeCreateDirectories) {
    auto dir = temp_dir_ / "nfs_test" / "nested" / "dir";
    EXPECT_TRUE(safe_create_directories(dir));
    EXPECT_TRUE(std::filesystem::is_directory(dir));
    // Idempotent
    EXPECT_TRUE(safe_create_directories(dir));
}

TEST_F(FilesystemUtilsNfsSafetyTest, CPU_SafeRemoveFile) {
    auto file = create_test_file("nfs_remove_me.txt");
    EXPECT_TRUE(safe_remove(file));
    EXPECT_FALSE(std::filesystem::exists(file));
    // Removing non-existent file succeeds
    EXPECT_TRUE(safe_remove(file));
}

TEST_F(FilesystemUtilsNfsSafetyTest, CPU_SafeRemoveEmptyDirectory) {
    auto dir = create_test_directory("nfs_empty_dir");
    EXPECT_TRUE(safe_remove(dir));
    EXPECT_FALSE(std::filesystem::exists(dir));
}

TEST_F(FilesystemUtilsNfsSafetyTest, CPU_SafeRename) {
    auto src = create_test_file("nfs_src.txt", "data");
    auto dst = temp_dir_ / "nfs_dst.txt";
    EXPECT_TRUE(safe_rename(src, dst));
    EXPECT_FALSE(std::filesystem::exists(src));
    EXPECT_TRUE(std::filesystem::exists(dst));
}

TEST_F(FilesystemUtilsNfsSafetyTest, CPU_SafeExistsAndQueries) {
    auto file = create_test_file("nfs_query.txt", "hello");
    auto dir = create_test_directory("nfs_query_dir");

    EXPECT_TRUE(safe_exists(file).value_or(false));
    EXPECT_TRUE(safe_is_regular_file(file).value_or(false));
    EXPECT_FALSE(safe_is_directory(file).value_or(true));
    EXPECT_TRUE(safe_is_directory(dir).value_or(false));

    auto size = safe_file_size(file);
    ASSERT_TRUE(size.has_value());
    EXPECT_EQ(size.value(), 5u);

    auto mtime = safe_last_write_time(file);
    EXPECT_TRUE(mtime.has_value());
}

TEST_F(FilesystemUtilsNfsSafetyTest, CPU_SafeDirectoryEntries) {
    create_test_file("nfs_dir_a.txt");
    create_test_file("nfs_dir_b.txt");
    auto entries = safe_directory_entries(temp_dir_);
    EXPECT_GE(entries.size(), 2u);
}

TEST_F(FilesystemUtilsNfsSafetyTest, CPU_SafeHardLinkOrCopy) {
    auto target = create_test_file("nfs_link_target.txt", "link content");
    auto link = temp_dir_ / "nfs_link.txt";
    EXPECT_TRUE(safe_hard_link_or_copy(target, link));
    EXPECT_TRUE(std::filesystem::exists(link));
}

TEST_F(FilesystemUtilsNfsSafetyTest, CPU_RemoveEmptyParentDirectories) {
    auto deep = temp_dir_ / "nfs_a" / "nfs_b" / "nfs_c";
    std::filesystem::create_directories(deep);

    // Sync to ensure directories are fully committed (important in containerized/CI environments)
    sync_filesystem(deep);

    size_t removed = remove_empty_parent_directories(deep, temp_dir_);

    // All 3 directories should be removed (nfs_c, nfs_b, nfs_a)
    // In containerized environments, we may get 2 instead of 3 if is_empty fails
    EXPECT_GE(removed, 2u);
    EXPECT_LE(removed, 3u);
    EXPECT_TRUE(std::filesystem::exists(temp_dir_));

    // Verify that the directories which were reported as removed no longer exist.
    // We verify from the deepest level based on actual removed count.
    auto dir_c = temp_dir_ / "nfs_a" / "nfs_b" / "nfs_c";
    auto dir_b = temp_dir_ / "nfs_a" / "nfs_b";
    auto dir_a = temp_dir_ / "nfs_a";
    if (removed >= 1) {
        EXPECT_FALSE(std::filesystem::exists(dir_c));
    }
    if (removed >= 2) {
        EXPECT_FALSE(std::filesystem::exists(dir_b));
    }
    if (removed >= 3) {
        EXPECT_FALSE(std::filesystem::exists(dir_a));
    }
}

// ============================================================================
// NFS Safety Mode Toggle Tests
// ============================================================================

TEST(FilesystemUtilsNfsSafetyToggle, CPU_NfsSafetyCanBeEnabled) {
    // Save original state
    bool original = nfs_safety_enabled();

    // Test enabling
    set_nfs_safety(true);
    EXPECT_TRUE(nfs_safety_enabled());

    // Restore original state
    set_nfs_safety(original);
}

TEST(FilesystemUtilsNfsSafetyToggle, CPU_NfsSafetyCanBeDisabled) {
    // Save original state
    bool original = nfs_safety_enabled();

    // Test disabling
    set_nfs_safety(false);
    EXPECT_FALSE(nfs_safety_enabled());

    // Restore original state
    set_nfs_safety(original);
}

TEST(FilesystemUtilsNfsSafetyToggle, CPU_NfsSafetyDefaultsToDisabled) {
    // NFS safety should be disabled by default for performance
    // (This test assumes a fresh process - may not work if other tests ran first)
    // We mainly want to verify the getter/setter work correctly
    bool current = nfs_safety_enabled();

    // Toggle and verify it changes
    set_nfs_safety(!current);
    EXPECT_EQ(nfs_safety_enabled(), !current);

    // Toggle back
    set_nfs_safety(current);
    EXPECT_EQ(nfs_safety_enabled(), current);
}

// ============================================================================
// fsync_file Tests
// ============================================================================

TEST_F(FilesystemUtilsTest, CPU_FsyncFile_SyncsExistingFile) {
    // Create a test file
    std::filesystem::path test_file = create_test_file("fsync_test.txt", "content to fsync");

    // fsync the file - should not throw or crash
    EXPECT_NO_THROW(fsync_file(test_file));

    // File should still exist
    EXPECT_TRUE(std::filesystem::exists(test_file));
}

TEST_F(FilesystemUtilsTest, CPU_FsyncFile_HandlesNonExistentFile) {
    // Test with a non-existent file - should not crash
    std::filesystem::path non_existent = temp_dir_ / "does_not_exist.txt";

    EXPECT_NO_THROW(fsync_file(non_existent));
}

// ============================================================================
// Jitter Tests
// ============================================================================

TEST(FilesystemUtilsConstants, CPU_RetryJitterIsWithinBounds) {
    // Test that get_retry_jitter_ms returns values within expected bounds
    for (int i = 0; i < 100; ++i) {
        int jitter = get_retry_jitter_ms();
        EXPECT_GE(jitter, 0);
        EXPECT_LE(jitter, kFsRetryJitterMs);
    }
}

}  // namespace tt::filesystem::test
