// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "pch.hpp"

#include <filesystem>
#include <mutex>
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

std::string ensure_pch(
    const std::string& gpp,
    const std::string& opt_level,
    const std::string& cflags,
    const fs::path& umbrella,
    const fs::path& pch_root,
    const std::string& includes,
    const std::string& defines) {
    // The umbrella's own text is part of the key, so editing it produces a new artifact
    // instead of silently reusing the one built from the previous contents. Re-reading a
    // ~1 KB file per compile costs nothing next to spawning a compiler.
    const auto umbrella_bytes = utils::read_file_bytes(umbrella.string());

    tt::StableHasher hasher;
    hasher.update(gpp);
    hasher.update(utils::compiler_version(gpp));
    hasher.update(opt_level);
    hasher.update(cflags);
    hasher.update(includes);
    hasher.update(defines);
    hasher.update(umbrella_bytes.data(), umbrella_bytes.size());
    const std::string key = fmt::format("{:016x}", hasher.digest());
    const fs::path dir = fs::absolute(pch_root / key);
    const std::string name = umbrella.filename().string();

    const bool tracks_headers = !includes.empty();
    const fs::path header = dir / umbrella.filename();
    const fs::path gch = header.string() + ".gch";
    const fs::path dephash = header.string() + std::string(PCH_DEPHASH_SUFFIX);

    // A server handles multiple cache roots in one process; keep their staged paths
    // separate even when the compiler flags and umbrella text match.
    // Built once per directory per process, and again only if a header it read has changed. The map also caches
    // failure (an empty string), so a flag set whose PCH cannot be built is not retried on every compile.
    static std::mutex mutex;
    static std::unordered_map<std::string, std::string> staged;
    std::lock_guard lock(mutex);
    if (auto it = staged.find(dir.string()); it != staged.end()) {
        const bool current = it->second.empty() || !tracks_headers || dependencies_up_to_date_file(dephash.string());
        if (current) {
            return it->second;
        }
    }
    std::string& result = staged[dir.string()];
    result.clear();

    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        log_warning(tt::LogBuildKernels, "Skipping the {} PCH: cannot create {}: {}", name, dir.string(), ec.message());
        return result;
    }

    // GCC looks for <header>.gch beside the header it is told to include, so the umbrella is
    // staged into the cache next to the artifact rather than compiled in the source tree.
    //
    // Copied to a private name and renamed into place. Overwriting the staged header directly
    // would truncate it, and a concurrent process could then build its .gch from the truncated
    // text: a PCH that GCC accepts but that holds nothing, so every later compile reparses the
    // umbrella's headers while the cache looks populated.
    const fs::path header_temp = utils::FileRenamer::generate_temp_path(header);
    fs::copy_file(umbrella, header_temp, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        log_warning(
            tt::LogBuildKernels, "Skipping the {} PCH: cannot stage {}: {}", name, header.string(), ec.message());
        return result;
    }
    fs::rename(header_temp, header, ec);
    if (ec) {
        fs::remove(header_temp, ec);
        log_warning(
            tt::LogBuildKernels, "Skipping the {} PCH: cannot publish {}: {}", name, header.string(), ec.message());
        return result;
    }

    // Built by an earlier run against this same cache. GCC checks a PCH's flags when it loads it,
    // not the headers it was built from, so one that tracks its headers is reused only if none has changed.
    if (fs::exists(gch) && (!tracks_headers || dependencies_up_to_date_file(dephash.string()))) {
        result = header.string();
        return result;
    }

    // Compile to private names and rename into place, so concurrent processes sharing one
    // cache cannot observe a half-written file.
    const fs::path temp = utils::FileRenamer::generate_temp_path(gch);
    const fs::path depfile = fs::path(temp).replace_extension(".d");
    const fs::path dephash_temp = utils::FileRenamer::generate_temp_path(dephash);

    std::vector<std::string> args = utils::tokenize_flags(gpp);
    args.emplace_back("-x");
    args.emplace_back("c++-header");
    args.push_back("-" + opt_level);
    for (std::string& tok : utils::tokenize_flags(cflags + " " + includes + " " + defines)) {
        args.push_back(std::move(tok));
    }
    // The recipe's -MMD would drop a stray depfile beside the artifact. An umbrella read through `includes` gets its
    // own depfile instead, for the hashes of its headers; the STL umbrella's only dependencies are toolchain headers.
    std::erase(args, "-MMD");
    if (tracks_headers) {
        args.insert(args.end(), {"-MMD", "-MF", depfile.string()});
    }
    args.push_back(header.string());
    args.emplace_back("-o");
    args.push_back(temp.string());

    const std::string log_path = (dir / "build.log").string();
    std::error_code ignored;
    if (!utils::exec_command(args, dir.string(), log_path)) {
        log_warning(
            tt::LogBuildKernels,
            "Skipping the {} PCH: {} failed, see {}. Compiles will parse its headers as before.",
            name,
            fmt::join(args, " "),
            log_path);
        fs::remove(temp, ignored);
        fs::remove(depfile, ignored);
        return result;
    }
    if (tracks_headers) {
        write_dependency_hashes(dir.string(), temp.string(), dephash_temp.string());
        fs::remove(depfile, ignored);
        if (!fs::exists(dephash_temp)) {
            fs::remove(temp, ignored);
            log_warning(tt::LogBuildKernels, "Skipping the {} PCH: cannot hash the headers it read", name);
            return result;
        }
    }

    // The hashes go last: a .gch is reused only if they show that no header it read has changed.
    fs::rename(temp, gch, ec);
    if (!ec && tracks_headers) {
        fs::rename(dephash_temp, dephash, ec);
    }
    if (ec) {
        fs::remove(temp, ignored);
        fs::remove(dephash_temp, ignored);
        log_warning(
            tt::LogBuildKernels, "Skipping the {} PCH: cannot publish it in {}: {}", name, dir.string(), ec.message());
        return result;
    }

    result = header.string();
    return result;
}

}  // namespace tt::jit_build
