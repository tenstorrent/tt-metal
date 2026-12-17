// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// What a capture's files promise: each read's offset finds its bytes in the .bin, and a capture never replaces another
// or leaves a half-written one behind. And how a tool run beside a run finds its rank's manifest and capture record.
// No device.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <unistd.h>

#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_files.hpp"
#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_load.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

namespace tt::tt_fabric::capture {
namespace {

// An empty directory of its own for each test, removed afterwards.
class CaptureFilesTest : public ::testing::Test {
protected:
    void SetUp() override {
        directory_ =
            std::filesystem::temp_directory_path() / ("fabric_capture_files_" + std::to_string(::getpid()) + "_" +
                                                      ::testing::UnitTest::GetInstance()->current_test_info()->name());
        std::filesystem::remove_all(directory_);
        std::filesystem::create_directories(directory_);
    }
    void TearDown() override { std::filesystem::remove_all(directory_); }

    std::filesystem::path directory_;
};

std::vector<std::byte> make_bytes(std::initializer_list<int> values) {
    std::vector<std::byte> bytes;
    bytes.reserve(values.size());
    for (const int value : values) {
        bytes.push_back(static_cast<std::byte>(value));
    }
    return bytes;
}

std::vector<std::byte> read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    const std::string chars((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::span<const std::byte> bytes = std::as_bytes(std::span(chars));
    return {bytes.begin(), bytes.end()};
}

// Each recorded read's offset finds the bytes it was captured with, and a failed read keeps its error and has no
// offset.
void expect_reads_find_their_bytes(
    const std::vector<ReadRecord>& records,
    const std::vector<CapturedRead>& captured,
    const std::vector<std::byte>& bin) {
    ASSERT_EQ(records.size(), captured.size());
    for (size_t i = 0; i < records.size(); ++i) {
        const ReadRecord& read = records[i];
        EXPECT_EQ(read.address, captured[i].address);
        EXPECT_EQ(read.t_ns, captured[i].t_ns);
        if (captured[i].error.has_value()) {
            EXPECT_FALSE(read.bin_offset.has_value());
            EXPECT_EQ(read.error, captured[i].error);
            continue;
        }
        ASSERT_TRUE(read.bin_offset.has_value());
        const auto start = bin.begin() + static_cast<std::ptrdiff_t>(*read.bin_offset);
        EXPECT_EQ(std::vector<std::byte>(start, start + read.size_bytes), captured[i].bytes);
    }
}

// Every read's offset finds its bytes in the .bin, a round's as well as the full read's.
TEST_F(CaptureFilesTest, EachReadsOffsetFindsItsBytes) {
    const RouterTarget e0{.router = {.path = manifest::parse_router_path("M0/C0/E0")}, .location = CoreLocation::FOUND};
    const RouterTarget e1{.router = {.path = manifest::parse_router_path("M0/C0/E1")}, .location = CoreLocation::FOUND};
    // E0 has two rounds, the second of which failed, then a full read whose last register read failed. E1 has no
    // rounds and one read.
    const std::vector<CapturedRound> e0_rounds = {
        {.round = 0,
         .t_ns = 1,
         .reads =
             {{.address = 0x10, .size_bytes = 4, .t_ns = 1, .bytes = make_bytes({5, 6, 7, 8})},
              {.address = 0x40, .size_bytes = 2, .t_ns = 2, .bytes = make_bytes({30, 31})}}},
        {.round = 1, .t_ns = 3, .reads = {{.address = 0x10, .size_bytes = 4, .t_ns = 3, .error = "timed out"}}},
    };
    const CapturedCore e0_core{
        .reads = {
            {.address = 0x10, .size_bytes = 4, .t_ns = 4, .bytes = make_bytes({1, 2, 3, 4})},
            {.address = 0, .size_bytes = 6, .t_ns = 5, .bytes = make_bytes({10, 11, 12, 13, 14, 15})},
            {.address = 0x20, .size_bytes = 4, .t_ns = 6, .error = "timed out"},
        }};
    const CapturedCore e1_core{.reads = {{.address = 0, .size_bytes = 2, .t_ns = 7, .bytes = make_bytes({20, 21})}}};

    const std::filesystem::path bin_path = directory_ / "capture.bin";
    CaptureBinWriter writer(bin_path);
    const RouterRecord e0_record = writer.append_router(e0, e0_rounds, e0_core);
    const RouterRecord e1_record = writer.append_router(e1, {}, e1_core);
    const visualizer::FileDigest finished = writer.finish();

    const std::vector<std::byte> bin = read_file(bin_path);
    ASSERT_EQ(e0_record.rounds.size(), e0_rounds.size());
    for (size_t round = 0; round < e0_rounds.size(); ++round) {
        EXPECT_EQ(e0_record.rounds[round].round, e0_rounds[round].round);
        EXPECT_EQ(e0_record.rounds[round].t_ns, e0_rounds[round].t_ns);
        expect_reads_find_their_bytes(e0_record.rounds[round].reads, e0_rounds[round].reads, bin);
    }
    expect_reads_find_their_bytes(e0_record.reads, e0_core.reads, bin);
    EXPECT_TRUE(e1_record.rounds.empty());
    expect_reads_find_their_bytes(e1_record.reads, e1_core.reads, bin);
    EXPECT_EQ(finished.file, "capture.bin");
    EXPECT_EQ(finished.size_bytes, bin.size());
    EXPECT_EQ(finished.blake3, compute_blake3_hex(bin));
}

TEST_F(CaptureFilesTest, NeverReplacesACaptureOrLeavesAHalfOne) {
    // directory_ stands in for a run's folder; the capture's files go in its captures/first/.
    const CaptureFilePaths paths = make_capture_file_paths(directory_, "first", 0, 1);
    EXPECT_EQ(paths.bin_path, directory_ / "captures" / "first" / "fabric_capture_rank_1_of_1.bin");

    // A writer that isn't finished leaves no file behind.
    {
        CaptureBinWriter writer(paths.bin_path);
        writer.append_router(
            {.router = {.path = manifest::parse_router_path("M0/C0/E0")}, .location = CoreLocation::FOUND},
            {},
            {.reads = {{.size_bytes = 2, .bytes = make_bytes({1, 2})}}});
    }
    EXPECT_TRUE(std::filesystem::is_empty(paths.bin_path.parent_path()));

    // A .bin already under the name isn't replaced, by a new capture or by a writer that started before it appeared.
    CaptureBinWriter writer(paths.bin_path);
    std::ofstream(paths.bin_path) << "an earlier capture";
    EXPECT_THROW(make_capture_file_paths(directory_, "first", 0, 1), std::exception);
    EXPECT_THROW(writer.finish(), std::exception);
    EXPECT_EQ(read_file(paths.bin_path).size(), std::string("an earlier capture").size());
}

// Two overlapping writers in the same process for the same destination use distinct temporary files: the first to
// finish publishes its own intact bytes, and the second neither truncates them on open, mutates them while open, nor
// overwrites them on finish.
TEST_F(CaptureFilesTest, OverlappingWritersInSameProcessDoNotClobberEachOther) {
    const std::filesystem::path bin_path = directory_ / "shared.bin";
    const RouterTarget router{
        .router = {.path = manifest::parse_router_path("M0/C0/E0")}, .location = CoreLocation::FOUND};
    // Larger than std::ofstream's buffer so writes flush to the OS file before close.
    constexpr uint32_t k_chunk_size = 16 * 1024;
    const std::vector<std::byte> first_bytes(k_chunk_size, std::byte{0x11});
    const std::vector<std::byte> second_bytes(k_chunk_size, std::byte{0x22});

    {
        CaptureBinWriter first(bin_path);
        first.append_router(router, {}, {.reads = {{.size_bytes = k_chunk_size, .bytes = first_bytes}}});

        // Constructing and writing to a second writer for the same path must not truncate or overwrite `first`'s bytes.
        CaptureBinWriter second(bin_path);
        second.append_router(router, {}, {.reads = {{.size_bytes = k_chunk_size, .bytes = second_bytes}}});

        const visualizer::FileDigest digest = first.finish();
        EXPECT_EQ(digest.size_bytes, first_bytes.size());
        EXPECT_EQ(read_file(bin_path), first_bytes);

        // Appending more to the still-open second writer must not mutate the published file, and finish() must fail.
        second.append_router(router, {}, {.reads = {{.size_bytes = k_chunk_size, .bytes = second_bytes}}});
        EXPECT_EQ(read_file(bin_path), first_bytes);
        EXPECT_THROW(second.finish(), std::exception);
    }

    // After both writers are gone, only the published .bin remains (no leftover temp files).
    EXPECT_EQ(read_file(bin_path), first_bytes);
    size_t entries = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory_)) {
        (void)entry;
        ++entries;
    }
    EXPECT_EQ(entries, 1u);
}

// Capture IDs must be a single directory name so captures stay under <run>/captures/<capture_id>/.
TEST_F(CaptureFilesTest, RejectsInvalidCaptureIds) {
    for (const std::string_view bad_id : {"", ".", "..", "../escape", "nested/id", "nested\\id", "/abs/id"}) {
        SCOPED_TRACE(std::string(bad_id));
        EXPECT_FALSE(visualizer::is_single_path_component(bad_id));
        EXPECT_THROW(make_capture_file_paths(directory_, bad_id, 0, 1), std::exception);
    }
    const std::string nul_id("abc\0def", 7);
    EXPECT_FALSE(visualizer::is_single_path_component(nul_id));
    EXPECT_THROW(make_capture_file_paths(directory_, nul_id, 0, 1), std::exception);

    EXPECT_TRUE(visualizer::is_single_path_component("20261105T221500Z"));
    EXPECT_TRUE(visualizer::is_single_path_component("capture.1-a_b"));
}

// Sets an environment variable, or unsets it for null, until the end of the scope, then puts back what was there.
class ScopedEnvironmentVariable {
public:
    ScopedEnvironmentVariable(const char* name, const char* value) : name_(name) {
        if (const char* previous = std::getenv(name); previous != nullptr) {
            previous_value_ = previous;
        }
        set(value);
    }
    ~ScopedEnvironmentVariable() { set(previous_value_.has_value() ? previous_value_->c_str() : nullptr); }
    ScopedEnvironmentVariable(const ScopedEnvironmentVariable&) = delete;
    ScopedEnvironmentVariable& operator=(const ScopedEnvironmentVariable&) = delete;

private:
    void set(const char* value) const {
        if (value == nullptr) {
            ::unsetenv(name_);
        } else {
            ::setenv(name_, value, 1);
        }
    }

    const char* name_;
    std::optional<std::string> previous_value_;
};

// A rank takes tt-run's rank over MPI's, and a job of one when neither launched it.
TEST(FindRankFiles, JobRankComesFromTtRunThenMpi) {
    {
        const ScopedEnvironmentVariable tt_run_rank("TT_RUN_RANK", nullptr);
        const ScopedEnvironmentVariable mpi_rank("OMPI_COMM_WORLD_RANK", nullptr);
        const ScopedEnvironmentVariable world_size("OMPI_COMM_WORLD_SIZE", nullptr);
        const visualizer::JobRank rank = visualizer::get_job_rank();
        EXPECT_EQ(rank.mpi_rank, 0u);
        EXPECT_EQ(rank.world_size, 1u);
    }
    {
        const ScopedEnvironmentVariable tt_run_rank("TT_RUN_RANK", nullptr);
        const ScopedEnvironmentVariable mpi_rank("OMPI_COMM_WORLD_RANK", "2");
        const ScopedEnvironmentVariable world_size("OMPI_COMM_WORLD_SIZE", "4");
        const visualizer::JobRank rank = visualizer::get_job_rank();
        EXPECT_EQ(rank.mpi_rank, 2u);
        EXPECT_EQ(rank.world_size, 4u);
    }
    {
        const ScopedEnvironmentVariable tt_run_rank("TT_RUN_RANK", "3");
        const ScopedEnvironmentVariable mpi_rank("OMPI_COMM_WORLD_RANK", "2");
        const ScopedEnvironmentVariable world_size("OMPI_COMM_WORLD_SIZE", "4");
        EXPECT_EQ(visualizer::get_job_rank().mpi_rank, 3u);
    }
}

// The logs folder is TT_METAL_LOGS_PATH, else the working folder.
TEST(FindRankFiles, LogsDirectoryComesFromTtMetalLogsPath) {
    {
        const ScopedEnvironmentVariable logs_path("TT_METAL_LOGS_PATH", "/some/logs");
        EXPECT_EQ(visualizer::get_logs_directory(), std::filesystem::path("/some/logs"));
    }
    {
        const ScopedEnvironmentVariable logs_path("TT_METAL_LOGS_PATH", nullptr);
        EXPECT_EQ(visualizer::get_logs_directory(), std::filesystem::current_path());
    }
}

// A rank's manifest is in the newest run that holds it: a newer run without it, such as another subcontext's, is
// passed over.
TEST_F(CaptureFilesTest, FindsTheRanksManifestInTheNewestRunHoldingIt) {
    const visualizer::JobRank rank{.mpi_rank = 1, .world_size = 2};
    EXPECT_FALSE(visualizer::find_latest_manifest(directory_, rank).has_value());

    const std::string file_name = visualizer::make_manifest_file_name(rank.mpi_rank, rank.world_size);
    for (const char* run_id : {"20261101T000000Z-aaaaaaaa", "20261102T000000Z-bbbbbbbb"}) {
        const std::filesystem::path run_directory = visualizer::make_run_directory(directory_, run_id);
        std::filesystem::create_directories(run_directory);
        std::ofstream(run_directory / file_name) << "{}";
    }
    const std::filesystem::path other_rank_run =
        visualizer::make_run_directory(directory_, "20261103T000000Z-cccccccc");
    std::filesystem::create_directories(other_rank_run);
    std::ofstream(other_rank_run / visualizer::make_manifest_file_name(0, 2)) << "{}";

    EXPECT_EQ(
        visualizer::find_latest_manifest(directory_, rank),
        visualizer::make_run_directory(directory_, "20261102T000000Z-bbbbbbbb") / file_name);
}

TEST_F(CaptureFilesTest, LoadCaptureReportsRecordDigest) {
    const std::filesystem::path bin_path = directory_ / "capture.bin";
    CaptureBinWriter writer(bin_path);
    const visualizer::FileDigest bin_digest = writer.finish();

    const std::filesystem::path record_path = directory_ / "capture.json";
    write_capture_record(record_path, CaptureRecord{.bin = bin_digest});

    const LoadedCapture loaded = load_capture(record_path);
    const std::vector<std::byte> record_bytes = read_file(record_path);
    EXPECT_EQ(loaded.get_record_digest().file, "capture.json");
    EXPECT_EQ(loaded.get_record_digest().size_bytes, record_bytes.size());
    EXPECT_EQ(loaded.get_record_digest().blake3, compute_blake3_hex(record_bytes));
}

// Writes an empty file at `path`, and the folders it's in.
void write_empty_file(const std::filesystem::path& path) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path) << "{}";
}

// A capture id's record is in the newest run that has it, whether or not a newer run has the rank's manifest.
TEST_F(CaptureFilesTest, FindsACapturesRecordInTheNewestRunHoldingIt) {
    const visualizer::JobRank rank{.mpi_rank = 1, .world_size = 2};
    const std::string record_file_name = visualizer::make_capture_record_file_name(rank.mpi_rank, rank.world_size);
    EXPECT_EQ(record_file_name, "fabric_capture_rank_2_of_2.json");
    EXPECT_FALSE(visualizer::find_capture_record(directory_, rank, "first").has_value());

    const std::filesystem::path older_run = visualizer::make_run_directory(directory_, "20261101T000000Z-aaaaaaaa");
    const std::filesystem::path newer_run = visualizer::make_run_directory(directory_, "20261102T000000Z-bbbbbbbb");
    write_empty_file(visualizer::make_capture_directory(older_run, "first") / record_file_name);
    write_empty_file(visualizer::make_capture_directory(newer_run, "second") / record_file_name);
    // Another rank's record of the same capture doesn't count.
    write_empty_file(
        visualizer::make_capture_directory(newer_run, "first") / visualizer::make_capture_record_file_name(0, 2));

    EXPECT_EQ(
        visualizer::find_capture_record(directory_, rank, "first"),
        visualizer::make_capture_directory(older_run, "first") / record_file_name);
    EXPECT_EQ(
        visualizer::find_capture_record(directory_, rank, "second"),
        visualizer::make_capture_directory(newer_run, "second") / record_file_name);
    EXPECT_FALSE(visualizer::find_capture_record(directory_, rank, "third").has_value());
}

// With no capture id, the record is the rank's in the newest capture of the newest run with the rank's manifest: the
// run capture finds by default. An older run's capture isn't taken when that run has none.
TEST_F(CaptureFilesTest, FindsTheLatestCaptureRecordInTheNewestRunWithTheRanksManifest) {
    const visualizer::JobRank rank{.mpi_rank = 1, .world_size = 2};
    const std::string manifest_file_name = visualizer::make_manifest_file_name(rank.mpi_rank, rank.world_size);
    const std::string record_file_name = visualizer::make_capture_record_file_name(rank.mpi_rank, rank.world_size);
    EXPECT_FALSE(visualizer::find_latest_capture_record(directory_, rank).has_value());

    const std::filesystem::path older_run = visualizer::make_run_directory(directory_, "20261101T000000Z-aaaaaaaa");
    write_empty_file(older_run / manifest_file_name);
    write_empty_file(visualizer::make_capture_directory(older_run, "20261101T010000Z") / record_file_name);
    const std::filesystem::path newer_run = visualizer::make_run_directory(directory_, "20261102T000000Z-bbbbbbbb");
    write_empty_file(newer_run / manifest_file_name);
    EXPECT_FALSE(visualizer::find_latest_capture_record(directory_, rank).has_value());

    write_empty_file(visualizer::make_capture_directory(newer_run, "20261102T010000Z") / record_file_name);
    write_empty_file(visualizer::make_capture_directory(newer_run, "20261102T020000Z") / record_file_name);
    // A newer capture without this rank's record, such as one another rank alone was captured in, is passed over.
    const std::filesystem::path other_rank_capture = visualizer::make_capture_directory(newer_run, "20261102T030000Z");
    write_empty_file(other_rank_capture / visualizer::make_capture_record_file_name(0, 2));
    EXPECT_EQ(
        visualizer::find_latest_capture_record(directory_, rank),
        visualizer::make_capture_directory(newer_run, "20261102T020000Z") / record_file_name);
}

// Changes the working directory until the end of the scope, then puts back what was there.
class ScopedCurrentPath {
public:
    explicit ScopedCurrentPath(const std::filesystem::path& path) : previous_(std::filesystem::current_path()) {
        std::filesystem::current_path(path);
    }
    ~ScopedCurrentPath() { std::filesystem::current_path(previous_); }
    ScopedCurrentPath(const ScopedCurrentPath&) = delete;
    ScopedCurrentPath& operator=(const ScopedCurrentPath&) = delete;

private:
    std::filesystem::path previous_;
};

TEST_F(CaptureFilesTest, FindsRunDirectoryOfRelativeCaptureRecordPath) {
    const std::filesystem::path run = visualizer::make_run_directory(directory_, "20261102T000000Z-bbbbbbbb");
    const std::filesystem::path cap1 = visualizer::make_capture_directory(run, "cap1");
    const std::filesystem::path cap2 = visualizer::make_capture_directory(run, "cap2");
    const std::string record_name = visualizer::make_capture_record_file_name(0, 1);
    write_empty_file(cap1 / record_name);
    std::filesystem::create_directories(cap2);

    const std::filesystem::path expected_run = std::filesystem::canonical(run);
    EXPECT_EQ(visualizer::get_run_directory_of_capture_record(expected_run / "captures" / "cap1" / record_name), expected_run);
    {
        const ScopedCurrentPath cwd(cap1);
        EXPECT_EQ(visualizer::get_run_directory_of_capture_record(record_name), expected_run);
        EXPECT_EQ(visualizer::get_run_directory_of_capture_record(std::filesystem::path(".") / record_name), expected_run);
    }
    {
        const ScopedCurrentPath cwd(visualizer::make_captures_directory(run));
        EXPECT_EQ(visualizer::get_run_directory_of_capture_record(std::filesystem::path("cap1") / record_name), expected_run);
    }
    {
        const ScopedCurrentPath cwd(cap2);
        EXPECT_EQ(
            visualizer::get_run_directory_of_capture_record(std::filesystem::path("..") / "cap1" / record_name),
            expected_run);
    }
}

}  // namespace
}  // namespace tt::tt_fabric::capture
