// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "pch.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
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
    // -MMD would drop a stray depfile beside the artifact. The umbrella's only dependencies are
    // toolchain headers, and its own text is already part of the key.
    std::erase(args, "-MMD");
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
        return result;
    }
    fs::rename(temp, gch, ec);
    if (ec) {
        fs::remove(temp, ec);
        log_warning(tt::LogBuildKernels, "Skipping the shared PCH: cannot publish {}: {}", gch.string(), ec.message());
        return result;
    }

    result = header.string();
    return result;
}

namespace {

// Names from the "#undef NAME" lines of `g++ -E -dU` output, which lists each macro a header tested while it was
// undefined. Names starting with an underscore are the implementation's own.
std::vector<std::string> tested_undefined_macros(const fs::path& preprocessed) {
    std::ifstream in(preprocessed);
    std::vector<std::string> names;
    std::string line;
    while (std::getline(in, line)) {
        constexpr std::string_view prefix = "#undef ";
        if (line.starts_with(prefix) && line.size() > prefix.size() && line[prefix.size()] != '_') {
            names.push_back(line.substr(prefix.size()));
        }
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names;
}

// One name per line, as written next to the PCH.
std::vector<std::string> read_names(const fs::path& path) {
    std::ifstream in(path);
    return {std::istream_iterator<std::string>(in), std::istream_iterator<std::string>()};
}

}  // namespace

ProjectPch ensure_project_pch(
    const std::string& gpp,
    const std::string& opt_level,
    const std::string& cflags,
    const std::string& includes,
    const std::vector<std::string>& defines,
    const fs::path& umbrella,
    const fs::path& pch_root) {
    const auto umbrella_bytes = utils::read_file_bytes(umbrella.string());

    tt::StableHasher hasher;
    hasher.update(gpp);
    hasher.update(utils::compiler_version(gpp));
    hasher.update(opt_level);
    hasher.update(cflags);
    hasher.update(includes);
    for (const std::string& define : defines) {
        hasher.update(define);
        hasher.update("\n");
    }
    hasher.update(umbrella_bytes.data(), umbrella_bytes.size());
    const std::string key = fmt::format("{:016x}", hasher.digest());
    const fs::path dir = fs::absolute(pch_root / key);

    // Checked and, if needed, rebuilt at most once per directory per process; failure is cached too.
    static std::mutex mutex;
    static std::unordered_map<std::string, ProjectPch> staged;
    std::lock_guard lock(mutex);
    if (auto it = staged.find(dir.string()); it != staged.end()) {
        return it->second;
    }
    ProjectPch& result = staged[dir.string()];

    const fs::path header = dir / umbrella.filename();
    const fs::path gch = header.string() + ".gch";
    const fs::path dephash = gch.string() + ".dephash";
    const fs::path macros = gch.string() + ".macros";

    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        log_warning(tt::LogBuildKernels, "Skipping the compute PCH: cannot create {}: {}", dir.string(), ec.message());
        return result;
    }
    // Staged under a private name and renamed into place, as in ensure_pch.
    const fs::path header_temp = utils::FileRenamer::generate_temp_path(header);
    fs::copy_file(umbrella, header_temp, fs::copy_options::overwrite_existing, ec);
    if (!ec) {
        fs::rename(header_temp, header, ec);
    }
    if (ec) {
        fs::remove(header_temp, ec);
        log_warning(
            tt::LogBuildKernels, "Skipping the compute PCH: cannot stage {}: {}", header.string(), ec.message());
        return result;
    }

    // GCC checks a PCH's flags and macros when it loads it, not the contents of the headers it was built from, so a
    // PCH built before a header changed would be used anyway. Reuse it only while every header it read is unchanged.
    if (fs::exists(gch) && fs::exists(macros) && dependencies_up_to_date_file(dephash.string())) {
        result = {header.string(), dephash.string(), read_names(macros)};
        return result;
    }

    std::vector<std::string> args = utils::tokenize_flags(gpp);
    args.emplace_back("-" + opt_level);
    for (std::string& tok : utils::tokenize_flags(cflags)) {
        args.push_back(std::move(tok));
    }
    std::erase(args, "-MMD");
    for (std::string& tok : utils::tokenize_flags(includes)) {
        args.push_back(std::move(tok));
    }
    args.insert(args.end(), defines.begin(), defines.end());
    args.emplace_back("-x");
    args.emplace_back("c++-header");
    args.push_back(header.string());

    // The macros the headers tested while undefined: a kernel that defines one of them after the PCH is loaded would
    // not see the headers it expects, so such a kernel compiles without this PCH (see conflicts_with).
    const fs::path preprocessed = utils::FileRenamer::generate_temp_path(macros);
    std::vector<std::string> macro_args = args;
    // -w: as the main file of a preprocess-only run, the umbrella's #pragma once is a warning, which -Werror would
    // fail.
    macro_args.insert(macro_args.end(), {"-E", "-dU", "-w", "-o", preprocessed.string()});
    const std::string log_path = (dir / "build.log").string();
    const bool preprocessed_ok = utils::exec_command(macro_args, dir.string(), log_path);
    const std::vector<std::string> tested_macros = tested_undefined_macros(preprocessed);
    fs::remove(preprocessed, ec);
    if (!preprocessed_ok) {
        log_warning(
            tt::LogBuildKernels, "Skipping the compute PCH: {} failed, see {}.", fmt::join(macro_args, " "), log_path);
        return result;
    }
    const fs::path macros_temp = utils::FileRenamer::generate_temp_path(macros);
    {
        std::ofstream out(macros_temp);
        for (const std::string& name : tested_macros) {
            out << name << '\n';
        }
    }

    // Compile to private names and rename into place, so concurrent processes sharing one cache cannot observe a
    // half-written .gch or hash file. -MD -MT lists every header the PCH read under the .gch's own name.
    const fs::path gch_temp = utils::FileRenamer::generate_temp_path(gch);
    const fs::path depfile = gch_temp.string() + ".d";
    args.insert(args.end(), {"-MD", "-MF", depfile.string(), "-MT", gch.string(), "-o", gch_temp.string()});
    if (!utils::exec_command(args, dir.string(), log_path)) {
        log_warning(
            tt::LogBuildKernels,
            "Skipping the compute PCH: {} failed, see {}. Compute kernels will use the standard-library PCH.",
            fmt::join(args, " "),
            log_path);
        fs::remove(gch_temp, ec);
        fs::remove(depfile, ec);
        fs::remove(macros_temp, ec);
        return result;
    }

    const fs::path dephash_temp = utils::FileRenamer::generate_temp_path(dephash);
    {
        std::ifstream deps_in(depfile);
        std::ofstream hash_out(dephash_temp);
        write_dependency_hashes(parse_dependency_file(deps_in), dir.string(), gch.string(), hash_out);
        if (!hash_out) {
            ec = std::make_error_code(std::errc::io_error);
        }
    }
    std::error_code ignored;
    fs::remove(depfile, ignored);
    if (!ec) {
        fs::rename(macros_temp, macros, ec);
    }
    if (!ec) {
        fs::rename(gch_temp, gch, ec);
    }
    if (!ec) {
        fs::rename(dephash_temp, dephash, ec);
    }
    if (ec) {
        fs::remove(gch_temp, ignored);
        fs::remove(dephash_temp, ignored);
        fs::remove(macros_temp, ignored);
        log_warning(tt::LogBuildKernels, "Skipping the compute PCH: cannot publish {}: {}", gch.string(), ec.message());
        return result;
    }

    result = {header.string(), dephash.string(), tested_macros};
    return result;
}

bool conflicts_with(const ProjectPch& pch, const std::vector<std::string>& macros) {
    return std::any_of(macros.begin(), macros.end(), [&pch](const std::string& macro) {
        return std::binary_search(pch.tested_macros.begin(), pch.tested_macros.end(), macro);
    });
}

}  // namespace tt::jit_build
