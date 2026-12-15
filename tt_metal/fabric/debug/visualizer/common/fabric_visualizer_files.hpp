// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// What the fabric visualizer's stages agree on about each other's files: each file's kind and version, its name, and
// the folder it lives in, and how a tool run beside the run finds its rank's files. The stage that writes a file and
// the stage that reads it both use these, so they can't drift. Header-only, with no dependencies, so every stage can
// include it whatever it links.
//
// Each fabric run's files sit in one folder, named by the run id rank 0 made at fabric init, and each capture of the
// run in a folder of its own, named by its capture id:
//   <logs_dir>/generated/fabric_debug/runs/<run_id>/
//       fabric_manifest_rank_<r>_of_<n>.json    one per rank on this host
//       captures/<capture_id>/
//           fabric_capture_rank_<r>_of_<n>.json  the capture record
//           fabric_capture_rank_<r>_of_<n>.bin   the bytes it read
//           fabric_decoded_rank_<r>_of_<n>.json  what decode made of them
//
// Every file is written to a temporary name beside it and then moved to its own, so a file under its name is always
// complete.

#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace tt::tt_fabric::visualizer {

// A manifest's file_kind and manifest_version. The version changes when readers can't take the new shape as it is.
inline constexpr std::string_view k_manifest_file_kind = "fabric_manifest";
inline constexpr uint32_t k_manifest_version = 1;

// A capture record's file_kind and capture_version. The version changes as the manifest's does.
inline constexpr std::string_view k_capture_file_kind = "fabric_capture";
inline constexpr uint32_t k_capture_version = 1;

// A file one stage wrote and a later one read: its name, without its folder, its size and the BLAKE3 hash of its
// bytes, so the reader can tell it has the bytes that were written.
struct FileDigest {
    std::string file;
    uint64_t size_bytes = 0;
    std::string blake3;

    bool operator==(const FileDigest&) const = default;
};

// A decoded file's file_kind and decoded_version. The manifest within keeps its own manifest_version.
inline constexpr std::string_view k_decoded_file_kind = "fabric_decoded";
inline constexpr uint32_t k_decoded_version = 1;

// One rank's decoded file name, by its rank in the whole job: fabric_decoded_rank_<mpi_rank + 1>_of_<world_size>.json.
inline std::string make_decoded_file_name(uint32_t mpi_rank, uint32_t world_size) {
    return "fabric_decoded_rank_" + std::to_string(mpi_rank + 1) + "_of_" + std::to_string(world_size) + ".json";
}

// Where a file is written before it's moved to `path`: beside it, so the move stays on one filesystem, and unique per
// writer so overlapping writers in the same process don't share a temporary file.
inline std::filesystem::path make_temporary_path(const std::filesystem::path& path) {
    static std::atomic<uint64_t> next_id{0};
    const uint64_t id = next_id.fetch_add(1, std::memory_order_relaxed);
    return path.string() + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(id);
}

// Moves `from` to `to`, and returns why it couldn't. Without `replace`, fails if `to` already exists: a hard link
// refuses an existing name, where a rename would replace it. With it, a rename replaces whatever is at `to`.
inline std::error_code move_into_place(
    const std::filesystem::path& from, const std::filesystem::path& to, bool replace) {
    std::error_code error;
    if (replace) {
        std::filesystem::rename(from, to, error);
        return error;
    }
    std::filesystem::create_hard_link(from, to, error);
    if (!error) {
        std::filesystem::remove(from, error);
    }
    return error;
}

// One rank's manifest file name, by its rank in the whole job:
// fabric_manifest_rank_<mpi_rank + 1>_of_<world_size>.json.
inline std::string make_manifest_file_name(uint32_t mpi_rank, uint32_t world_size) {
    return "fabric_manifest_rank_" + std::to_string(mpi_rank + 1) + "_of_" + std::to_string(world_size) + ".json";
}

// The folder every fabric run's folder sits in.
inline std::filesystem::path make_runs_directory(const std::filesystem::path& logs_dir) {
    return logs_dir / "generated" / "fabric_debug" / "runs";
}

// One fabric run's folder.
inline std::filesystem::path make_run_directory(const std::filesystem::path& logs_dir, std::string_view run_id) {
    return make_runs_directory(logs_dir) / run_id;
}

// The folder in `parent` that holds `file_name`, which can be a path within it, with the newest copy of it: the one
// written last, or the last by name if the write times are equal. (Run ids and capture ids start with the UTC time to
// the second, so folders made within one second can't be told apart by name alone.) Null when no folder holds it.
inline std::optional<std::filesystem::path> find_last_directory_holding(
    const std::filesystem::path& parent, const std::filesystem::path& file_name) {
    std::optional<std::filesystem::path> latest;
    std::filesystem::file_time_type latest_write_time;
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(parent, error)) {
        const std::filesystem::path file = entry.path() / file_name;
        if (!entry.is_directory() || !std::filesystem::exists(file)) {
            continue;
        }
        const auto write_time = std::filesystem::last_write_time(file, error);
        if (!latest.has_value() || write_time > latest_write_time ||
            (write_time == latest_write_time && entry.path().filename() > latest->filename())) {
            latest = entry.path();
            latest_write_time = write_time;
        }
    }
    return latest;
}

// The newest run's folder under `logs_dir` that holds `file_name`, such as one rank's manifest. Null when no run's
// folder holds it.
inline std::optional<std::filesystem::path> find_latest_run_directory(
    const std::filesystem::path& logs_dir, const std::filesystem::path& file_name) {
    return find_last_directory_holding(make_runs_directory(logs_dir), file_name);
}

// A process's rank in its job, and the job's size.
struct JobRank {
    uint32_t mpi_rank = 0;
    uint32_t world_size = 1;
};

// This process's rank in its job: tt-run's TT_RUN_RANK, else MPI's OMPI_COMM_WORLD_RANK, else 0. The job's size is
// OMPI_COMM_WORLD_SIZE, else 1. A tool launched with the run's tt-run command gets the run's rank this way.
inline JobRank get_job_rank() {
    const char* rank = std::getenv("TT_RUN_RANK");
    if (rank == nullptr) {
        rank = std::getenv("OMPI_COMM_WORLD_RANK");
    }
    const char* world_size = std::getenv("OMPI_COMM_WORLD_SIZE");
    return JobRank{
        .mpi_rank = rank == nullptr ? 0 : static_cast<uint32_t>(std::stoul(rank)),
        .world_size = world_size == nullptr ? 1 : static_cast<uint32_t>(std::stoul(world_size)),
    };
}

// The logs folder tt-metal writes a run's files under: TT_METAL_LOGS_PATH, else the working folder.
inline std::filesystem::path get_logs_directory() {
    const char* logs_path = std::getenv("TT_METAL_LOGS_PATH");
    return logs_path == nullptr ? std::filesystem::current_path() : std::filesystem::path(logs_path);
}

// `rank`'s manifest in the newest run under `logs_dir` that holds one. Null when no run does.
inline std::optional<std::filesystem::path> find_latest_manifest(const std::filesystem::path& logs_dir, JobRank rank) {
    const std::string file_name = make_manifest_file_name(rank.mpi_rank, rank.world_size);
    const std::optional<std::filesystem::path> run_directory = find_latest_run_directory(logs_dir, file_name);
    if (!run_directory.has_value()) {
        return std::nullopt;
    }
    return *run_directory / file_name;
}

// Whether `name` is a single non-empty path component (no path separators, not "." or "..", no embedded NUL).
inline bool is_single_path_component(std::string_view name) {
    return !name.empty() && name != "." && name != ".." && name.find('/') == std::string_view::npos &&
           name.find('\\') == std::string_view::npos && name.find('\0') == std::string_view::npos;
}

// The folder every capture of a run sits in.
inline std::filesystem::path make_captures_directory(const std::filesystem::path& run_directory) {
    return run_directory / "captures";
}

// One capture's folder in its run's folder. A run can be captured many times, and each capture's files sit in a
// folder named by its capture id.
inline std::filesystem::path make_capture_directory(
    const std::filesystem::path& run_directory, std::string_view capture_id) {
    return make_captures_directory(run_directory) / capture_id;
}

// The run's folder a capture record is in: <run>/captures/<capture_id>/<record>.
inline std::filesystem::path get_run_directory_of_capture_record(const std::filesystem::path& record_path) {
    return std::filesystem::absolute(record_path).lexically_normal().parent_path().parent_path().parent_path();
}

// One rank's capture file name without its extension, by its rank in the whole job.
inline std::string make_capture_file_stem(uint32_t mpi_rank, uint32_t world_size) {
    return "fabric_capture_rank_" + std::to_string(mpi_rank + 1) + "_of_" + std::to_string(world_size);
}

// One rank's capture record file name, by its rank in the whole job. Its .bin has the same stem.
inline std::string make_capture_record_file_name(uint32_t mpi_rank, uint32_t world_size) {
    return make_capture_file_stem(mpi_rank, world_size) + ".json";
}

// `rank`'s record of capture `capture_id`, in the newest run under `logs_dir` that has one. Null when no run does.
inline std::optional<std::filesystem::path> find_capture_record(
    const std::filesystem::path& logs_dir, JobRank rank, std::string_view capture_id) {
    const std::filesystem::path record_in_run =
        make_capture_directory("", capture_id) / make_capture_record_file_name(rank.mpi_rank, rank.world_size);
    const std::optional<std::filesystem::path> run_directory = find_latest_run_directory(logs_dir, record_in_run);
    if (!run_directory.has_value()) {
        return std::nullopt;
    }
    return *run_directory / record_in_run;
}

// `rank`'s record in the newest capture of the newest run that has the rank's manifest: the run capture finds by
// default, and its latest capture. Null when that run has no capture with the rank's record, or there's no such run.
inline std::optional<std::filesystem::path> find_latest_capture_record(
    const std::filesystem::path& logs_dir, JobRank rank) {
    const std::optional<std::filesystem::path> run_directory =
        find_latest_run_directory(logs_dir, make_manifest_file_name(rank.mpi_rank, rank.world_size));
    if (!run_directory.has_value()) {
        return std::nullopt;
    }
    const std::string record_file_name = make_capture_record_file_name(rank.mpi_rank, rank.world_size);
    const std::optional<std::filesystem::path> capture_directory =
        find_last_directory_holding(make_captures_directory(*run_directory), record_file_name);
    if (!capture_directory.has_value()) {
        return std::nullopt;
    }
    return *capture_directory / record_file_name;
}

}  // namespace tt::tt_fabric::visualizer
