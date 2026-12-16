// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "pch.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <tt-logger/tt-logger.hpp>

#include "common/stable_hash.hpp"
#include "depend.hpp"
#include "jit_build_utils.hpp"

namespace tt::jit_build {

namespace fs = std::filesystem;

namespace {

// GCC does not build the same .gch twice, so ccache (with pch_external_checksum) hashes
// <gch>.sum in place of the .gch bytes. The sum covers every input of the .gch: the PCH key
// (compiler, flags, umbrella text) and the contents of each header the build read, as listed
// in its depfile. Best effort: without the sum, ccache hashes the .gch bytes, which is
// correct but misses whenever the PCH is rebuilt.
void write_pch_checksum(
    const std::string& key, const fs::path& depfile, const fs::path& build_dir, const fs::path& sum) {
    const fs::path sum_temp = utils::FileRenamer::generate_temp_path(sum);
    std::error_code ec;
    try {
        std::ifstream deps_file(depfile);
        if (!deps_file.is_open()) {
            throw std::runtime_error("cannot open " + depfile.string());
        }
        const ParsedDependencies deps = parse_dependency_file(deps_file);
        if (deps.size() != 1) {
            throw std::runtime_error("cannot parse " + depfile.string());
        }
        tt::StableHasher hasher;
        hasher.update(key);
        for (const std::string& dep : deps.begin()->second) {
            // ccache may make paths relative to the build's working directory.
            const auto bytes = utils::read_file_bytes((build_dir / dep).string());
            hasher.update(static_cast<uint64_t>(bytes.size()));
            hasher.update(bytes.data(), bytes.size());
        }
        const std::string checksum = fmt::format("{:016x}\n", hasher.digest());
        std::ofstream sum_file(sum_temp);
        sum_file << checksum;
        sum_file.close();
        if (sum_file.fail()) {
            throw std::runtime_error("cannot write " + sum_temp.string());
        }
        // Concurrent processes build the same PCH, and ccache won't store a compile whose .sum
        // changes while it runs. So the .sum is linked into place, never replaced unless it
        // holds a different checksum.
        fs::create_hard_link(sum_temp, sum, ec);
        if (ec) {  // a .sum exists, or this filesystem has no hard links
            std::error_code exists_ec;
            const bool matches = fs::exists(sum, exists_ec) && [&] {
                const auto existing = utils::read_file_bytes(sum.string());
                return std::equal(existing.begin(), existing.end(), checksum.begin(), checksum.end());
            }();
            ec.clear();
            if (!matches) {
                fs::rename(sum_temp, sum, ec);
            }
        }
        if (ec) {
            throw std::runtime_error("cannot publish " + sum.string() + ": " + ec.message());
        }
        fs::remove(sum_temp, ec);
    } catch (const std::exception& e) {
        fs::remove(sum_temp, ec);
        // A .sum left from an earlier build would stand for this new .gch.
        fs::remove(sum, ec);
        log_warning(
            tt::LogBuildKernels, "No PCH checksum for kernel ccache, which keys on the .gch bytes: {}", e.what());
    }
}

}  // namespace

std::string ensure_pch(
    const std::string& gpp,
    const std::string& opt_level,
    const std::string& cflags,
    const fs::path& umbrella,
    const fs::path& pch_root) {
    // The umbrella's own text is part of the key, so editing it produces a new artifact
    // instead of silently reusing the one built from the previous contents. Re-reading a
    // ~1 KB file per compile costs nothing next to spawning a compiler.
    const auto umbrella_bytes = utils::read_file_bytes(umbrella.string());

    tt::StableHasher hasher;
    hasher.update(gpp);
    hasher.update(utils::compiler_version(gpp));
    hasher.update(opt_level);
    hasher.update(cflags);
    hasher.update(umbrella_bytes.data(), umbrella_bytes.size());
    const std::string key = fmt::format("{:016x}", hasher.digest());
    const fs::path dir = fs::absolute(pch_root / key);

    // A server handles multiple cache roots in one process; keep their staged paths
    // separate even when the compiler flags and umbrella text match.
    // Built at most once per directory per process. The map also caches failure (an empty string),
    // so a flag set whose PCH cannot be built is not retried on every compile.
    static std::mutex mutex;
    static std::unordered_map<std::string, std::string> staged;
    std::lock_guard lock(mutex);
    if (auto it = staged.find(dir.string()); it != staged.end()) {
        return it->second;
    }
    std::string& result = staged[dir.string()];

    const fs::path header = dir / umbrella.filename();
    const fs::path gch = header.string() + ".gch";

    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        log_warning(tt::LogBuildKernels, "Skipping the shared PCH: cannot create {}: {}", dir.string(), ec.message());
        return result;
    }

    // GCC looks for <header>.gch beside the header it is told to include, so the umbrella is
    // staged into the cache next to the artifact rather than compiled in the source tree.
    //
    // Copied to a private name and renamed into place. Overwriting the staged header directly
    // would truncate it, and a concurrent process could then build its .gch from the truncated
    // text: a PCH that GCC accepts but that holds nothing, so every later compile reparses the
    // standard headers while the cache looks populated.
    const fs::path header_temp = utils::FileRenamer::generate_temp_path(header);
    fs::copy_file(umbrella, header_temp, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        log_warning(tt::LogBuildKernels, "Skipping the shared PCH: cannot stage {}: {}", header.string(), ec.message());
        return result;
    }
    fs::rename(header_temp, header, ec);
    if (ec) {
        fs::remove(header_temp, ec);
        log_warning(
            tt::LogBuildKernels, "Skipping the shared PCH: cannot publish {}: {}", header.string(), ec.message());
        return result;
    }

    if (fs::exists(gch)) {  // built by an earlier run against this same cache
        result = header.string();
        return result;
    }

    std::vector<std::string> args = utils::tokenize_flags(gpp);
    args.emplace_back("-x");
    args.emplace_back("c++-header");
    args.push_back("-" + opt_level);
    for (std::string& tok : utils::tokenize_flags(cflags)) {
        args.push_back(std::move(tok));
    }
    // -MMD leaves out system headers, which are all the umbrella includes. -MD lists them,
    // for the .gch checksum.
    std::erase(args, "-MMD");
    const fs::path depfile = utils::FileRenamer::generate_temp_path(gch.string() + ".d");
    // A fixed target, so the per-process -o name doesn't reach ccache's key for this build.
    args.insert(args.end(), {"-MD", "-MF", depfile.string(), "-MT", gch.filename().string()});
    args.push_back(header.string());
    args.emplace_back("-o");

    // Compile to a private name and rename into place, so concurrent processes sharing one
    // cache cannot observe a half-written .gch.
    const fs::path temp = utils::FileRenamer::generate_temp_path(gch);
    args.push_back(temp.string());

    const std::string log_path = (dir / "build.log").string();
    if (!utils::exec_command(args, dir.string(), log_path)) {
        log_warning(
            tt::LogBuildKernels,
            "Skipping the shared PCH: {} failed, see {}. Compiles will parse the standard headers "
            "as before.",
            fmt::join(args, " "),
            log_path);
        fs::remove(temp, ec);
        fs::remove(depfile, ec);
        return result;
    }
    // Before the .gch is published, so no compile sees the .gch without its checksum.
    write_pch_checksum(key, depfile, dir, gch.string() + ".sum");
    fs::remove(depfile, ec);
    fs::rename(temp, gch, ec);
    if (ec) {
        fs::remove(temp, ec);
        log_warning(tt::LogBuildKernels, "Skipping the shared PCH: cannot publish {}: {}", gch.string(), ec.message());
        return result;
    }

    result = header.string();
    return result;
}

}  // namespace tt::jit_build
