// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/program/kernel_prewarm.hpp"
#include "impl/program/prewarm_failure.hpp"
#include "common/stable_hash.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <capnp/message.h>
#include <capnp/serialize.h>
#include <kj/io.h>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>

#include "impl/jit_server/rpc.capnp.h"
#include "jit_build/build.hpp"
#include "jit_build/build_cache_telemetry.hpp"
#include "jit_build/depend.hpp"
#include "jit_build/jit_build_utils.hpp"
#include "jit_build/types.hpp"
#include "common/executor.hpp"

namespace tt::tt_metal::kernel_prewarm {

namespace fs = std::filesystem;

namespace {

const char* env_or_null(const char* name) {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? v : nullptr;
}

// True only for an explicit truthy value (1/true/on). Every prewarm control env var uses this same
// spelling, so an explicit 0/false/off disables rather than accidentally enabling on mere presence.
bool env_truthy(const char* name) {
    const char* v = env_or_null(name);
    if (v == nullptr) {
        return false;
    }
    std::string_view s{v};
    return s == "1" || s == "true" || s == "on";
}

// Prewarm is opt-in: capture-arming and the device-init auto-launch both stay off until
// TT_METAL_KERNEL_PREWARM is set truthy, so a stock device init is byte-for-byte the pre-prewarm
// behavior. The self-bootstrapping default-on path is not adopted on main until it is proven safe;
// the prewarm tool is invoked explicitly instead (TT_METAL_KERNEL_PREWARM=1 opts the auto-path in).
bool prewarm_globally_disabled() { return !env_truthy("TT_METAL_KERNEL_PREWARM"); }

// Runtime-settable so one process can flip capture-only ON for a manifest-capture warmup pass and OFF
// for the batch compile + real run (the in-process cold-start). Initial value is the env flag, parsed
// with the same truthy spelling as TT_METAL_KERNEL_PREWARM so 0/false/off disables it.
std::atomic<bool> g_capture_only{env_truthy("TT_METAL_KERNEL_CAPTURE_ONLY")};

// Build-only warm-up flag (see program_build_only() in the header).
std::atomic<bool> g_program_build_only{env_truthy("TT_METAL_PROGRAM_BUILD_ONLY")};

// Compile-only warm-up flag (see program_compile_only() in the header).
std::atomic<bool> g_program_compile_only{env_truthy("TT_METAL_PROGRAM_COMPILE_ONLY")};

// out_kernel_root is "<cache_root>/<build_key>/kernels/"; the manifest lives at the cache root so a
// single file serves every build_key (arch + compile config) on this machine -- entries are
// build_key-tagged and filtered on read. The cache root already moves with TT_METAL_CACHE, so this is
// correct on any box without configuration.
std::string default_manifest_path(const std::string& out_kernel_root) {
    fs::path p(out_kernel_root);
    if (p.filename().empty()) {
        p = p.parent_path();
    }
    return (p.parent_path().parent_path() / "kernel_prewarm.manifest").string();
}

// "<cache_root><build_key>/kernel_prewarm.live": touched each time a device opens with that build_key
// (maybe_launch_prewarm), so the offline prewarm can tell the build keys this machine still uses
// from ones a past mesh or firmware config left in the shared manifest. Those old keys never get
// asked for again, and against today's sources most of their kernels fail to compile (cs04, 11-16:
// 19192 entries of a 09-29 key held the offline pass for 15 min after the live key built in 90 s).
std::string live_stamp_path(const std::string& out_kernel_root) {
    fs::path p(out_kernel_root);
    if (p.filename().empty()) {
        p = p.parent_path();
    }
    return (p.parent_path() / "kernel_prewarm.live").string();
}

void touch_live_stamp(const std::string& out_kernel_root) {
    const fs::path stamp = live_stamp_path(out_kernel_root);
    std::error_code ec;
    fs::create_directories(stamp.parent_path(), ec);
    std::ofstream(stamp, std::ios::trunc).flush();
    fs::last_write_time(stamp, fs::file_time_type::clock::now(), ec);
}

// ------------------------------------------------------------------------------------------------
// Build one target from a portable recipe.
//
// This mirrors build_target()/compile_one()/link_one() in
// tools/jit_compile_server/jit_compile_server.cpp. It is copied (not shared) on purpose: the
// prewarm must run in-process with no RPC and no MetalContext, exactly like the server's copy which
// "cannot have dependency on MetalContext". Once both stabilize they should be unified (the server
// already carries that TODO). The one behavioral difference: no CompileResponse blob is produced,
// and .build_state is intentionally left untouched -- on a warm build_key the existing .build_state
// still matches (source/header *content* is not part of build_state_hash_), so refreshing
// .o/.elf/.dephash is enough to turn the later op-by-op build into a cache hit.
// ------------------------------------------------------------------------------------------------

bool need_compile(const std::string& out_dir, const std::string& obj) {
    return !fs::exists(out_dir + obj) || !jit_build::dependencies_up_to_date(out_dir, obj);
}

bool need_link(const std::string& out_dir, const std::string& target_name) {
    std::string elf_path = out_dir + target_name + ".elf";
    return !fs::exists(elf_path) || !jit_build::dependencies_up_to_date(out_dir, elf_path);
}

// True when build_target() has nothing to compile or link: every object and the ELF are present and
// their recorded dependency hashes still match.
bool target_is_current(const std::string& out_dir, const jit_build::TargetRecipe& target) {
    if (target.srcs.size() != target.objs.size()) {
        return false;
    }
    for (const auto& obj : target.objs) {
        if (need_compile(out_dir, obj)) {
            return false;
        }
    }
    return !need_link(out_dir, target.target_name);
}

void append_tokenized(std::vector<std::string>& args, const std::string& flags) {
    auto tokens = jit_build::utils::tokenize_flags(flags);
    args.insert(args.end(), std::make_move_iterator(tokens.begin()), std::make_move_iterator(tokens.end()));
}

void compile_one(
    const std::string& gpp,
    const jit_build::TargetRecipe& target,
    const std::string& out_dir,
    size_t src_index,
    const std::string& temp_obj) {
    std::vector<std::string> args;
    append_tokenized(args, gpp);
    args.push_back("-" + target.compiler_opt_level);
    append_tokenized(args, target.cflags);
    append_tokenized(args, target.includes);

    std::string obj_path = out_dir + target.objs[src_index];
    std::string obj_temp_path = out_dir + temp_obj;
    std::string temp_d_path = fs::path(obj_temp_path).replace_extension("d").string();
    args.push_back("-c");
    args.push_back("-o");
    args.push_back(obj_temp_path);
    args.push_back(target.srcs[src_index]);
    args.push_back("-MF");
    args.push_back(temp_d_path);
    args.insert(args.end(), target.defines.begin(), target.defines.end());

    const auto result = failure::command(args, out_dir);
    if (!result.success()) {
        throw failure::CompileFailure(result, /*compiling=*/true);
    }
    jit_build::write_dependency_hashes(out_dir, obj_temp_path, obj_temp_path + ".dephash");
    fs::remove(temp_d_path);
}

void link_one(
    const std::string& gpp,
    const jit_build::TargetRecipe& target,
    const std::string& out_dir,
    const std::vector<std::string>& link_obj_paths) {
    std::vector<std::string> args;
    append_tokenized(args, gpp);
    args.push_back("-" + target.linker_opt_level);

    std::vector<std::string> link_deps = {target.linker_script};
    if (!target.weakened_firmware_name.empty()) {
        link_deps.push_back(target.weakened_firmware_name);
        if (!target.firmware_is_kernel_object) {
            args.push_back("-Wl,--just-symbols=" + target.weakened_firmware_name);
        } else {
            args.push_back(target.weakened_firmware_name);
        }
    }

    append_tokenized(args, target.lflags);
    append_tokenized(args, target.extra_link_objs);
    args.insert(args.end(), link_obj_paths.begin(), link_obj_paths.end());
    std::string elf_name = out_dir + target.target_name + ".elf";
    jit_build::utils::FileRenamer elf_file(elf_name);
    args.push_back("-o");
    args.push_back(elf_file.path());

    const auto result = failure::command(args, out_dir);
    if (!result.success()) {
        throw failure::CompileFailure(result, /*compiling=*/false);
    }

    jit_build::utils::FileRenamer dephash_file(elf_name + ".dephash");
    std::ofstream hash_file(dephash_file.path());
    jit_build::write_dependency_hashes({{elf_name, std::move(link_deps)}}, out_dir, elf_name, hash_file);
    hash_file.close();
    if (hash_file.fail()) {
        fs::remove(dephash_file.path());
    }
}

void build_target(const std::string& gpp, const jit_build::TargetRecipe& target, const std::string& out_dir) {
    if (target.srcs.size() != target.objs.size()) {
        throw std::runtime_error("srcs and objs must have the same size for target " + target.target_name);
    }

    fs::create_directories(out_dir);

    const size_t num_objs = target.objs.size();
    std::vector<std::string> temp_objs;
    temp_objs.reserve(num_objs);
    for (const auto& obj : target.objs) {
        temp_objs.push_back(jit_build::utils::FileRenamer::generate_temp_path(obj));
    }

    std::vector<bool> compiled(num_objs, false);
    for (size_t i = 0; i < num_objs; ++i) {
        if (need_compile(out_dir, target.objs[i])) {
            compiled[i] = true;
        }
    }

    const size_t recompiled = std::count(compiled.begin(), compiled.end(), true);
    bool needs_link = need_link(out_dir, target.target_name);

    for (size_t i = 0; i < num_objs; ++i) {
        if (compiled[i]) {
            compile_one(gpp, target, out_dir, i, temp_objs[i]);
        }
    }

    if (recompiled > 0 || needs_link) {
        std::vector<std::string> link_obj_paths;
        link_obj_paths.reserve(num_objs);
        for (size_t i = 0; i < num_objs; ++i) {
            std::string temp_path = out_dir + temp_objs[i];
            if (!compiled[i]) {
                std::error_code ec;
                fs::create_hard_link(out_dir + target.objs[i], temp_path, ec);
                if (ec) {
                    fs::copy_file(out_dir + target.objs[i], temp_path, fs::copy_options::overwrite_existing);
                }
            }
            link_obj_paths.push_back(std::move(temp_path));
        }
        link_one(gpp, target, out_dir, link_obj_paths);
    }

    for (size_t i = 0; i < num_objs; ++i) {
        fs::path src_path = out_dir + temp_objs[i];
        fs::path dst_path = out_dir + target.objs[i];
        if (compiled[i]) {
            fs::rename(src_path, dst_path);
            fs::rename(fs::path(src_path).concat(".dephash"), fs::path(dst_path).concat(".dephash"));
        } else if (fs::exists(src_path)) {
            fs::remove(src_path);
        }
    }

    // Publish the .build_state gate (mirrors JitBuildState::write_build_state_hash). Without this, a
    // cold build_key (e.g. the profiler build_key, whose subtree has no prior .build_state) makes the
    // op-by-op JitBuildState force a full recompile even though .o/.elf/.dephash are already warm.
    if (target.build_state_hash != 0) {
        jit_build::utils::FileRenamer bs_file(out_dir + ".build_state");
        std::ofstream f(bs_file.path());
        f << target.build_state_hash;
    }
}

void write_generated_files(const std::string& kernel_dir, const std::vector<jit_build::GeneratedFile>& files) {
    if (files.empty()) {
        return;
    }
    fs::create_directories(kernel_dir);
    for (const auto& file : files) {
        std::string target_path = kernel_dir + file.name;
        jit_build::utils::FileRenamer tmp(target_path);
        std::ofstream out(tmp.path(), std::ios::binary);
        if (!out.is_open()) {
            throw std::runtime_error("Cannot create generated file: " + target_path);
        }
        out.write(
            reinterpret_cast<const char*>(file.content.data()), static_cast<std::streamsize>(file.content.size()));
        if (!out) {
            throw std::runtime_error("Failed to write generated file: " + target_path);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Manifest serialization -- a stream of capnp CompileRequest messages (existing rpc.capnp schema).
// ------------------------------------------------------------------------------------------------

std::mutex g_manifest_mutex;
int g_manifest_fd = -1;

// Resolved once at device init (maybe_launch_prewarm): the manifest path this process appends to, or
// empty when capture is disabled.
std::string g_capture_path;

// Guards g_capture_path/g_captured_keys writes. Kept distinct from g_manifest_mutex (which serializes
// the append fd) so a capture dedup lookup never blocks on an in-flight file write.
std::mutex g_capture_mutex;

// (build_key + "/" + kernel_name) already recorded, so capture appends each unique kernel build once.
// Seeded from the on-disk manifest at init so warm runs re-append only genuinely new kernels.
std::unordered_set<std::string> g_captured_keys;

// Full commit of the tree this process runs from, stamped on every captured entry (empty: unknown).
// Set once at device init, before capture is enabled.
std::string g_tree_commit;

void fill_target_recipe(jit_server::rpc::TargetRecipe::Builder builder, const jit_build::TargetRecipe& t) {
    builder.setTargetName(t.target_name);
    builder.setCflags(t.cflags);
    auto defines = builder.initDefines(t.defines.size());
    for (std::size_t i = 0; i < t.defines.size(); ++i) {
        defines.set(i, t.defines[i]);
    }
    builder.setIncludes(t.includes);
    builder.setPchUmbrella(t.pch_umbrella);
    builder.setCompilerOptLevel(t.compiler_opt_level);
    auto srcs = builder.initSrcs(t.srcs.size());
    for (std::size_t i = 0; i < t.srcs.size(); ++i) {
        srcs.set(i, t.srcs[i]);
    }
    auto objs = builder.initObjs(t.objs.size());
    for (std::size_t i = 0; i < t.objs.size(); ++i) {
        objs.set(i, t.objs[i]);
    }
    builder.setLflags(t.lflags);
    builder.setExtraLinkObjs(t.extra_link_objs);
    builder.setLinkerScript(t.linker_script);
    builder.setWeakenedFirmwareName(t.weakened_firmware_name);
    builder.setFirmwareIsKernelObject(t.firmware_is_kernel_object);
    builder.setLinkerOptLevel(t.linker_opt_level);
    builder.setBuildStateHash(t.build_state_hash);
}

jit_build::TargetRecipe read_target_recipe(jit_server::rpc::TargetRecipe::Reader r) {
    jit_build::TargetRecipe t;
    t.target_name = r.getTargetName().cStr();
    t.cflags = r.getCflags().cStr();
    for (auto d : r.getDefines()) {
        t.defines.push_back(d.cStr());
    }
    t.includes = r.getIncludes().cStr();
    t.pch_umbrella = r.getPchUmbrella().cStr();
    t.compiler_opt_level = r.getCompilerOptLevel().cStr();
    for (auto s : r.getSrcs()) {
        t.srcs.push_back(s.cStr());
    }
    for (auto o : r.getObjs()) {
        t.objs.push_back(o.cStr());
    }
    t.lflags = r.getLflags().cStr();
    t.extra_link_objs = r.getExtraLinkObjs().cStr();
    t.linker_script = r.getLinkerScript().cStr();
    t.weakened_firmware_name = r.getWeakenedFirmwareName().cStr();
    t.firmware_is_kernel_object = r.getFirmwareIsKernelObject();
    t.linker_opt_level = r.getLinkerOptLevel().cStr();
    t.build_state_hash = r.getBuildStateHash();
    return t;
}

std::vector<jit_server::CompileRequest> read_manifest(const std::string& path) {
    std::vector<jit_server::CompileRequest> out;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return out;
    }
    kj::AutoCloseFd afd(fd);
    kj::FdInputStream fd_in(afd.get());
    kj::BufferedInputStreamWrapper buffered(fd_in);
    while (buffered.tryGetReadBuffer().size() > 0) {
        try {
            capnp::InputStreamMessageReader message(buffered);
            auto r = message.getRoot<jit_server::rpc::CompileRequest>();
            jit_server::CompileRequest req;
            req.build_key = r.getBuildKey();
            req.kernel_name = r.getKernelName().cStr();
            req.gpp = r.getGpp().cStr();
            req.tree_commit = r.getTreeCommit().cStr();
            for (auto t : r.getTargets()) {
                req.targets.push_back(read_target_recipe(t));
            }
            for (auto f : r.getGeneratedFiles()) {
                jit_build::GeneratedFile gf;
                gf.name = f.getName().cStr();
                auto c = f.getContent();
                gf.content.assign(c.begin(), c.end());
                req.generated_files.push_back(std::move(gf));
            }
            out.push_back(std::move(req));
        } catch (const std::exception& e) {
            // A partial trailing frame (a concurrent writer mid-append, or an interrupted run) must
            // degrade to "prewarm what parsed cleanly", never abort. The dropped kernels just compile
            // op-by-op and get re-captured.
            log_warning(tt::LogMetal, "kernel prewarm: manifest truncated after {} entries: {}", out.size(), e.what());
            break;
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------------------
// Prewarm orchestration.
// ------------------------------------------------------------------------------------------------

// The recipe stores weakened_firmware_name as a filename only (see export_target_recipe); resolve it
// to the local firmware ELF path. Firmware ELFs are few (one per processor target), so scan once.
std::unordered_map<std::string, std::string> build_firmware_filename_map(const std::string& firmware_root) {
    std::unordered_map<std::string, std::string> m;
    std::error_code ec;
    if (!fs::exists(firmware_root, ec)) {
        return m;
    }
    for (fs::recursive_directory_iterator it(firmware_root, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->is_regular_file(ec)) {
            m[it->path().filename().string()] = it->path().string();
        }
    }
    return m;
}

std::once_flag g_launch_once;
std::mutex g_prewarm_join_mutex;
// A process can exit without compiling a kernel covered by the batch, so no compile barrier joins it.
// The explicit exit handler joins before lazy build dependencies; jthread remains an auto-join fallback.
std::jthread g_prewarm_thread;

// True once a prewarm batch has been spawned for this process's build_key. Gates the op-by-op
// barrier: on a cold cache (no batch) the compile path skips the barrier entirely.
std::atomic<bool> g_batch_launched{false};

// Base kernel names (Kernel::name(), i.e. the out_dir prefix before the per-kernel hash) that
// the launched prewarm batch is (re)building. Written exactly once under g_launch_once, before
// g_prewarm_thread is created, then only read; g_prewarm_names_ready publishes it with
// release/acquire ordering so any thread that can observe an in-flight batch also observes this
// set. Empty/false when prewarm is disabled.
std::unordered_set<std::string> g_prewarm_kernel_names;
std::atomic<bool> g_prewarm_names_ready{false};

// Captured recipes store kernel_name as "<base>/<hash>" (see build_kernel_descriptor), whereas the
// op-by-op gate compares against Kernel::name(), which is just "<base>". Strip the hash so the two
// use the same key.
std::string base_kernel_name(const std::string& kernel_name) {
    const auto pos = kernel_name.find('/');
    return pos == std::string::npos ? kernel_name : kernel_name.substr(0, pos);
}

// Command-queue dispatch (cq_*) and fabric (*fabric*) kernels are compiled during device
// initialization -- before the host reaches any idle (weight-load / warmup) window -- and form a
// set DISJOINT from model kernels: their kernel names are distinct, so their cache out_dirs
// (<root>/<name>/<hash>/<target>/) can never coincide with a model kernel's. Excluding them from
// the prewarm batch lets device-init compile them concurrently with the batch (no shared out_dir,
// so no FileRenamer temp collision), instead of forcing the first ProgramImpl::compile (a
// device-init dispatch/fabric program) to block on the entire batch. Misclassifying only costs
// overlap, never correctness: a kept device-init kernel would still gate its program via
// prewarm_warms_kernel(); an excluded model kernel would just compile cold.
bool is_device_init_kernel(const std::string& base_name) {
    return base_name.starts_with("cq_") || base_name.find("fabric") != std::string::npos;
}

void hash_field(tt::StableHasher& hash, std::string_view value) {
    hash.update(static_cast<uint64_t>(value.size()));
    hash.update(value);
}

void hash_file(tt::StableHasher& hash, const fs::path& path) {
    hash_field(hash, fs::canonical(path).string());
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("unreadable context file");
    }
    std::array<char, 65536> buffer{};
    while (file) {
        file.read(buffer.data(), buffer.size());
        hash.update(buffer.data(), file.gcount());
    }
    if (!file.eof()) {
        throw std::runtime_error("incomplete context file");
    }
    hash.update(static_cast<uint64_t>(fs::file_size(path)));
}

// Like compiler_version's process cache, this snapshot requires a stable toolchain during a pass.
// Hash the entire SFPI installation (not just the driver/version: cc1plus, libraries, specs, etc.).
// Unknown wrappers/installations remain retryable rather than guessing their identity.
std::optional<std::string> toolchain_context(const std::string& gpp) {
    try {
        auto args = jit_build::utils::tokenize_flags(gpp);
        if (args.size() != 1 || !fs::path(args[0]).is_absolute()) {
            return std::nullopt;
        }
        const auto compiler = fs::canonical(args[0]);
        const auto root = compiler.parent_path().parent_path();
        if (compiler.parent_path().filename() != "bin" || root.string().find("/sfpi/") == std::string::npos) {
            return std::nullopt;
        }
        // GCC's environment and flags can redirect its internal executable/spec/plugin search.
        for (const char* name : {"GCC_EXEC_PREFIX", "COMPILER_PATH", "LD_PRELOAD"}) {
            if (env_or_null(name)) {
                return std::nullopt;
            }
        }
        std::vector<fs::path> files;
        for (const auto& item : fs::recursive_directory_iterator(root)) {
            if (item.is_symlink() && item.is_directory()) {
                return std::nullopt;
            }
            if (item.is_regular_file()) {
                files.push_back(item.path());
            }
        }
        if (const char* search = env_or_null("LD_LIBRARY_PATH")) {
            std::istringstream paths(search);
            std::string directory;
            while (std::getline(paths, directory, ':')) {
                if (directory.empty() || !fs::path(directory).is_absolute()) {
                    return std::nullopt;
                }
                if (!fs::exists(directory)) {
                    continue;
                }
                for (const auto& item : fs::directory_iterator(directory)) {
                    if (item.is_regular_file()) {
                        files.push_back(item.path());
                    }
                }
            }
        }
        std::sort(files.begin(), files.end());
        tt::StableHasher hash;
        hash_field(hash, "prewarm-failure-context-v2");
        hash_field(hash, jit_build::utils::compiler_version(gpp));
        for (const auto& file : files) {
            hash_file(hash, file);
        }
        std::vector<std::string> environment;
        for (auto entry = ::environ; *entry; ++entry) {
            const std::string_view variable(*entry);
            const auto name = variable.substr(0, variable.find('='));
            // Session/service metadata cannot affect the directly invoked SFPI compiler. Keep
            // every other variable (even unknown ones) so compiler search, locale and injected
            // flags retain conservative invalidation; unsupported toolchains still retry.
            constexpr std::string_view ignored[] = {
                "TT_METAL_KERNEL_PREWARM_RETRY_FAILED",
                "INVOCATION_ID",
                "SYSTEMD_EXEC_PID",
                "SSH_CONNECTION",
                "SSH_CLIENT",
                "SSH_TTY",
                "JOURNAL_STREAM",
                "XDG_SESSION_ID",
                "XDG_SESSION_TYPE",
                "XDG_SEAT",
                "XDG_VTNR",
                "SHLVL",
                "_"};
            if (std::find(std::begin(ignored), std::end(ignored), name) != std::end(ignored)) {
                continue;
            }
            environment.emplace_back(*entry);
        }
        std::sort(environment.begin(), environment.end());
        for (const auto& entry : environment) {
            hash_field(hash, entry);
        }
        return std::to_string(hash.digest());
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::optional<std::string> failure_context(
    const jit_server::CompileRequest& request,
    const jit_build::TargetRecipe& target,
    const std::string& out_dir,
    const std::optional<std::string>& toolchain) {
    if (!toolchain) {
        return std::nullopt;
    }
    tt::StableHasher hash;
    hash_field(hash, *toolchain);
    hash_field(hash, out_dir);
    hash_field(hash, request.gpp);
    hash_field(hash, request.kernel_name);
    hash.update(request.build_key);
    for (const auto* field :
         {&target.target_name,
          &target.cflags,
          &target.includes,
          &target.pch_umbrella,
          &target.compiler_opt_level,
          &target.lflags,
          &target.extra_link_objs,
          &target.linker_script,
          &target.weakened_firmware_name,
          &target.linker_opt_level}) {
        hash_field(hash, *field);
    }
    for (const auto* values : {&target.defines, &target.srcs, &target.objs}) {
        hash.update(static_cast<uint64_t>(values->size()));
        for (const auto& value : *values) {
            hash_field(hash, value);
        }
    }
    hash.update(static_cast<uint64_t>(target.firmware_is_kernel_object));
    hash.update(target.build_state_hash);
    for (const auto& file : request.generated_files) {
        hash_field(hash, file.name);
        hash.update(static_cast<uint64_t>(file.content.size()));
        hash.update(file.content.data(), file.content.size());
    }
    for (const auto& src : target.srcs) {
        std::vector<std::string> args;
        append_tokenized(args, request.gpp);
        args.push_back("-" + target.compiler_opt_level);
        append_tokenized(args, target.cflags);
        append_tokenized(args, target.includes);
        args.insert(args.end(), target.defines.begin(), target.defines.end());
        // These may inject dependencies outside normal preprocessing; fail open (retry).
        for (const auto& arg : args) {
            if (arg.starts_with("@") || arg.starts_with("-fplugin") || arg.starts_with("-specs") ||
                arg.starts_with("--specs") || arg.starts_with("-B")) {
                return std::nullopt;
            }
        }
        args.insert(args.end(), {"-M", "-MF", "-", "-MT", "prewarm", src});
        // Resolve includes afresh on EVERY comparison: a newly added/shadowing header invalidates
        // even when old .d/.dephash files and build_key are unchanged. -M includes system headers.
        const auto deps = failure::command(args, out_dir, std::chrono::minutes(1), 512 * 1024);
        if (!deps.success() || deps.bytes > deps.head.size() + deps.tail.size()) {
            return std::nullopt;
        }
        std::istringstream input(deps.diagnostic());
        const auto parsed = jit_build::parse_dependency_file(input);
        const auto found = parsed.find("prewarm");
        if (found == parsed.end() || found->second.empty()) {
            return std::nullopt;
        }
        hash_field(hash, deps.diagnostic());
        for (const auto& dep : found->second) {
            const fs::path path(dep);
            hash_file(hash, path.is_absolute() ? path : fs::path(out_dir) / path);
        }
    }
    if (target.srcs.empty()) {
        return std::nullopt;
    }
    return std::to_string(hash.digest());
}

// Full commit of the source tree at root_dir, or empty when it cannot be told. A tree path reused
// across commits (a deploy slot rebuilt in place) keeps its build_key, so a manifest entry carries the
// commit that captured it and run_prewarm replays only the current tree's own. Sources, in order:
// TT_METAL_KERNEL_PREWARM_TREE_COMMIT, <root>/.git (HEAD, through a loose or packed ref, also for a
// worktree's gitdir file), then the first word of <root>/.ltx-build-stamp (written after each deploy).
bool is_commit_id(const std::string& s) {
    return (s.size() == 40 || s.size() == 64) && std::all_of(s.begin(), s.end(), [](unsigned char c) {
               return std::isxdigit(c) != 0;
           });
}

std::string read_first_line(const fs::path& path) {
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
        line.pop_back();
    }
    return line;
}

std::string resolve_git_ref(const fs::path& git_dir, const std::string& ref) {
    std::error_code ec;
    std::vector<fs::path> dirs{git_dir};
    if (fs::exists(git_dir / "commondir", ec)) {  // linked worktree: refs live in the common dir
        dirs.push_back((git_dir / read_first_line(git_dir / "commondir")).lexically_normal());
    }
    for (const auto& dir : dirs) {
        if (std::string id = read_first_line(dir / ref); is_commit_id(id)) {
            return id;
        }
        std::ifstream packed(dir / "packed-refs");
        for (std::string line; std::getline(packed, line);) {
            const auto sp = line.find(' ');
            if (sp != std::string::npos && line.compare(sp + 1, std::string::npos, ref) == 0 &&
                is_commit_id(line.substr(0, sp))) {
                return line.substr(0, sp);
            }
        }
    }
    return {};
}

std::string current_tree_commit(const std::string& root_dir) {
    if (const char* v = env_or_null("TT_METAL_KERNEL_PREWARM_TREE_COMMIT")) {
        std::string id(v);
        std::transform(id.begin(), id.end(), id.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return is_commit_id(id) ? id : std::string();
    }
    if (root_dir.empty()) {
        return {};
    }
    const fs::path root(root_dir);
    std::error_code ec;
    fs::path git_dir = root / ".git";
    if (fs::is_regular_file(git_dir, ec)) {  // "gitdir: <path>" of a linked worktree or submodule
        const std::string line = read_first_line(git_dir);
        git_dir = line.starts_with("gitdir: ") ? (root / line.substr(8)).lexically_normal() : fs::path();
    }
    if (!git_dir.empty() && fs::is_directory(git_dir, ec)) {
        const std::string head = read_first_line(git_dir / "HEAD");
        if (is_commit_id(head)) {
            return head;
        }
        if (head.starts_with("ref: ")) {
            if (std::string id = resolve_git_ref(git_dir, head.substr(5)); !id.empty()) {
                return id;
            }
        }
    }
    std::ifstream stamp(root / ".ltx-build-stamp");
    std::string id;
    stamp >> id;
    return is_commit_id(id) ? id : std::string();
}

// An entry captured by another commit of this tree path. Entries without a commit (manifests from
// before the field) and an unknown current commit never match: those keep the path filter plus the
// live-stamp and stale-limit logic.
bool from_other_commit(const std::string& entry_commit, const std::string& tree_commit) {
    return !entry_commit.empty() && !tree_commit.empty() && entry_commit != tree_commit;
}

// TT_METAL_KERNEL_PREWARM_STOP_FILE names a file whose existence stops the batch: a worker that
// gives its device back to a waiting job creates it (ltx-server, worker._prewarm_stop). The batch
// otherwise runs to its end (13517 kernels, 37-39 s on blx06) and every join waits for it: the
// compile barrier in ProgramImpl::compile and the exit-time wait_for_prewarm. Once the file exists
// the pool threads take no new kernel or target, so a join returns after the builds in flight.
// One access() per kernel and per target (about a microsecond each) against builds of milliseconds.
bool stop_file_present(const char* stop_file) { return stop_file != nullptr && ::access(stop_file, F_OK) == 0; }

std::size_t run_prewarm(
    const std::vector<jit_server::CompileRequest>& requests,
    const std::string& out_kernel_root,
    const std::string& firmware_root,
    std::uint64_t build_key,
    const std::string& root_dir,
    bool skip_device_init) {
    if (requests.empty()) {
        log_warning(tt::LogMetal, "kernel prewarm: manifest empty or unreadable; skipping");
        return 0;
    }
    auto t0 = std::chrono::steady_clock::now();

    const auto fw_map = build_firmware_filename_map(firmware_root);

    std::vector<std::shared_future<void>> events;
    std::atomic<size_t> successful{0}, failed{0}, previously_failed{0};
    std::atomic<size_t> deferred{0}, genfiles_failed{0};
    std::unordered_map<std::string, std::optional<std::string>> toolchains;
    const bool retry_failed = env_truthy("TT_METAL_KERNEL_PREWARM_RETRY_FAILED");
    // A shared manifest keeps every build_key this cache root has seen, and the foreign-tree filter
    // below keys on the tree's path only. A build_key last captured by an older commit of the SAME
    // path passes both filters, and its recipes (old compile-time args, defines, generated bindings)
    // replayed against the new sources mostly fail: on cs04 (2026-11-16, ltx-rt 6796f8d2b3e) a 09-29
    // build_key's 26200 targets gave 21409 failures and 4791 successes in ~10 min after the live
    // build_key built clean in 90 s. Once this many targets have failed (or were skipped as
    // previously failed) and failures are at least twice the successes, the build_key is stale: stop
    // queueing its work. A live build_key fails a handful at most. 0 disables the cutoff.
    std::size_t stale_limit = 256;
    if (const char* v = env_or_null("TT_METAL_KERNEL_PREWARM_STALE_LIMIT")) {
        stale_limit = std::strtoull(v, nullptr, 10);
    }
    std::atomic<bool> stale{false};
    const std::string tree_commit = current_tree_commit(root_dir);
    std::atomic<size_t> abandoned{0};
    const char* stop_file = env_or_null("TT_METAL_KERNEL_PREWARM_STOP_FILE");
    std::atomic<bool> stop{false};
    std::atomic<size_t> stopped{0}, kernels_started{0};
    // Latched: once seen, no thread stats the file again.
    const auto stop_requested = [&]() {
        if (stop.load(std::memory_order_relaxed)) {
            return true;
        }
        if (stop_file_present(stop_file)) {
            stop.store(true, std::memory_order_relaxed);
            return true;
        }
        return false;
    };
    const auto note_failure = [&]() {
        const size_t fails = failed.load() + previously_failed.load();
        if (stale_limit != 0 && fails >= stale_limit && fails >= 2 * successful.load() && !stale.exchange(true)) {
            log_warning(
                tt::LogMetal,
                "kernel prewarm: build_key {} abandoned after {} failed and {} built targets; its manifest "
                "entries were captured by an older source tree and mostly no longer compile. Set "
                "TT_METAL_KERNEL_PREWARM_STALE_LIMIT=0 to disable this cutoff.",
                build_key,
                fails,
                successful.load());
        }
    };
    size_t skipped_build_key = 0;
    size_t skipped_dup = 0;
    size_t skipped_device_init = 0;
    size_t skipped_foreign_tree = 0;
    size_t skipped_foreign_commit = 0;
    // A kernel is captured once per program instance, so shared kernels (dispatch, fabric, reused
    // ops) appear many times with the SAME out_dir. FileRenamer temp names are per-process, so two
    // concurrent builds of one out_dir collide on the temp .o and destructively corrupt the final
    // .elf (leaving "no ELF magic" for the op-by-op reader). Build each unique out_dir exactly once.
    std::unordered_set<std::string> built_out_dirs;
    struct TargetWork {
        const jit_server::CompileRequest* request;
        jit_build::TargetRecipe target;
    };
    struct KernelWork {
        const jit_server::CompileRequest* request;
        std::string directory;
        std::vector<TargetWork> targets;
    };
    std::vector<KernelWork> kernels;
    std::unordered_map<std::string, size_t> kernel_indices;
    for (const auto& req : requests) {
        if (req.build_key != build_key) {
            ++skipped_build_key;
            continue;
        }
        // JitBuildEnv starts includes with the working directories and source root. SFPI can
        // be installed outside that root, so its compiler path does not identify the tree.
        if (!root_dir.empty() &&
            (req.targets.empty() || !std::all_of(req.targets.begin(), req.targets.end(), [&](const auto& target) {
                 const auto includes = jit_build::utils::tokenize_flags(target.includes);
                 if (includes.empty()) {
                     // Preprocessed captures lack includes; retain their local compiler identity.
                     const auto compiler = jit_build::utils::tokenize_flags(req.gpp);
                     if (!(compiler.size() == 1 ||
                           (compiler.size() == 3 && compiler[0] == "ccache" &&
                            compiler[1] == "sloppiness=pch_defines,time_macros")) ||
                         !fs::path(compiler.back()).is_absolute()) {
                         return false;
                     }
                     const auto relative = fs::path(compiler.back()).lexically_normal().lexically_relative(
                         fs::path(root_dir).lexically_normal());
                     return !relative.empty() && !relative.is_absolute() && *relative.begin() != "..";
                 }
                 return includes.size() >= 3 && includes[0] == "-I." && includes[1] == "-I.." &&
                        includes[2].starts_with("-I") &&
                        (fs::path(includes[2].substr(2)) / "").lexically_normal() ==
                            (fs::path(root_dir) / "").lexically_normal();
             }))) {
            ++skipped_foreign_tree;
            continue;
        }
        // The path matches, but a slot path reused across commits (tt-metal-ltx-rt-b) matches every
        // commit it ever held. Replaying an older commit's recipe against today's sources mostly
        // fails (cs04, 09-29 key: 21409 of 26200), so skip entries another commit captured.
        if (from_other_commit(req.tree_commit, tree_commit)) {
            ++skipped_foreign_commit;
            continue;
        }
        // Device-init dispatch/fabric kernels are compiled concurrently by device init (disjoint
        // out_dirs); skip them here so the batch overlaps device init instead of racing it. The
        // offline pass (no device to overlap) clears skip_device_init so the reservation later does no
        // compilation at all.
        if (skip_device_init && is_device_init_kernel(base_kernel_name(req.kernel_name))) {
            ++skipped_device_init;
            continue;
        }
        // Generated files live in the kernel dir (parent of the per-target dirs); target srcs
        // reference them via "../". Write once per kernel dir (stable wrappers, identical content).
        const std::string kernel_dir = out_kernel_root + req.kernel_name + "/";
        const auto [kernel_it, inserted] = kernel_indices.try_emplace(kernel_dir, kernels.size());
        if (inserted) {
            kernels.push_back({&req, kernel_dir, {}});
        }
        if (!toolchains.contains(req.gpp)) {
            toolchains.emplace(req.gpp, toolchain_context(req.gpp));
        }
        for (const auto& target : req.targets) {
            const std::string out_dir = kernel_dir + target.target_name + "/";
            if (!built_out_dirs.insert(out_dir).second) {
                ++skipped_dup;
                continue;
            }
            jit_build::TargetRecipe resolved = target;
            if (!resolved.weakened_firmware_name.empty()) {
                auto it = fw_map.find(fs::path(resolved.weakened_firmware_name).filename().string());
                if (it != fw_map.end()) {
                    resolved.weakened_firmware_name = it->second;
                }
            }
            kernels[kernel_it->second].targets.push_back({&req, std::move(resolved)});
        }
    }
    // Queue data only, never lock descriptors. Each active worker owns one kernel through
    // genfiles, all distinct targets (including split manifest entries), and failure publication.
    // Completion, skip and exceptions release the lock before the future becomes ready.
    for (const auto& kernel : kernels) {
        launch_build_step(
            [&, kernel]() {
                const auto& kernel_dir = kernel.directory;
                if (stale.load()) {
                    abandoned += kernel.targets.size();
                    return;
                }
                if (stop_requested()) {
                    stopped += kernel.targets.size();
                    return;
                }
                ++kernels_started;
                std::optional<failure::KernelLock> lock;
                try {
                    lock.emplace(kernel_dir + ".prewarm.lock");
                    if (!lock->acquired()) {
                        deferred += kernel.targets.size();
                        return;
                    }
                    write_generated_files(kernel_dir, kernel.request->generated_files);
                } catch (const std::exception& e) {
                    ++genfiles_failed;
                    deferred += kernel.targets.size();
                    log_warning(
                        tt::LogMetal,
                        "kernel prewarm: genfiles/lock failed for {}: {}",
                        kernel.request->kernel_name,
                        e.what());
                    return;
                }
                for (size_t index = 0; index != kernel.targets.size(); ++index) {
                    if (stale.load()) {
                        abandoned += kernel.targets.size() - index;
                        break;
                    }
                    if (stop_requested()) {
                        stopped += kernel.targets.size() - index;
                        break;
                    }
                    const auto& work = kernel.targets[index];
                    const auto& req = *work.request;
                    const auto& resolved = work.target;
                    const auto& toolchain = std::as_const(toolchains).at(req.gpp);
                    const std::string out_dir = kernel_dir + resolved.target_name + "/";
                    if (resolved.target_name.empty() || resolved.target_name == "." || resolved.target_name == ".." ||
                        resolved.target_name.find('/') != std::string::npos) {
                        ++failed;
                        log_warning(tt::LogMetal, "kernel prewarm: invalid target name");
                        note_failure();
                        continue;
                    }
                    const std::string failed_state = kernel_dir + ".prewarm-failed-" + resolved.target_name;
                    // A target that is already built and has no recorded failure cannot fail: skip the
                    // failure fingerprint, whose include scan costs one g++ -M per target (about 11 ms,
                    // 27 s for 2342 built targets). build_target() still runs, to refresh .build_state.
                    std::error_code state_ec;
                    if (!fs::exists(failed_state, state_ec) && !state_ec && target_is_current(out_dir, resolved)) {
                        try {
                            build_target(req.gpp, resolved, out_dir);
                            ++successful;
                            continue;
                        } catch (const std::exception&) {
                            // fall through: the regular path records the failure
                        }
                    }
                    const auto result = failure::target(
                        failed_state,
                        retry_failed,
                        [&]() {
                            fs::create_directories(out_dir);
                            return failure_context(req, resolved, out_dir, toolchain);
                        },
                        [&]() { build_target(req.gpp, resolved, out_dir); },
                        [&]() { fs::remove_all(out_dir); });
                    switch (result.outcome) {
                        case failure::Outcome::Successful: ++successful; break;
                        case failure::Outcome::PreviouslyFailed:
                            ++previously_failed;
                            note_failure();
                            break;
                        case failure::Outcome::Failed:
                            ++failed;
                            log_warning(
                                tt::LogMetal, "kernel prewarm: build {} failed: {}", out_dir, result.diagnostic);
                            note_failure();
                            break;
                    }
                }
            },
            events);
    }
    sync_build_steps(events);
    if (stop.load()) {
        log_info(
            tt::LogMetal,
            "kernel prewarm: stopped by TT_METAL_KERNEL_PREWARM_STOP_FILE after {} of {} kernels; {} targets "
            "not built",
            kernels_started.load(),
            kernels.size(),
            stopped.load());
    }
    auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    log_info(
        tt::LogMetal,
        "kernel prewarm: attempted={} successful={} failed={} previously-failed-skipped={} in {}ms "
        "(duplicate-targets={} device-init-entries={} build-key-mismatch-entries={} foreign-tree-entries={} "
        "deferred-targets={} genfiles-or-lock-failures={} stale-abandoned-targets={} "
        "stop-file-targets={}); best-effort",
        successful.load() + failed.load(),
        successful.load(),
        failed.load(),
        previously_failed.load(),
        elapsed_ms,
        skipped_dup,
        skipped_device_init,
        skipped_build_key,
        skipped_foreign_tree,
        deferred.load(),
        genfiles_failed.load(),
        abandoned.load(),
        stopped.load());
    if (skipped_foreign_commit > 0) {
        log_info(
            tt::LogMetal,
            "kernel prewarm: {} manifest entries for build_key {} were captured by another commit of this "
            "tree ({}) and were skipped; the current commit is {}.",
            skipped_foreign_commit,
            build_key,
            root_dir,
            tree_commit);
    }
    if (skipped_foreign_tree > 0) {
        log_warning(
            tt::LogMetal,
            "kernel prewarm: {} manifest entries for this build_key were captured by a different source "
            "tree and were skipped; this cache root is shared with another tree ({}). Give each tree its "
            "own TT_METAL_CACHE to keep the prewarm effective.",
            skipped_foreign_tree,
            root_dir);
    }
    return successful.load();
}

void initialize_prewarm_shutdown_dependencies() {
    (void)detail::GetExecutorMutex();
    (void)detail::GetExecutor();
    jit_build::initialize_file_hash_cache();
    // dependencies_up_to_date() records into this singleton on every pool-thread compile, so its
    // destructor must also be ordered after the exit join. With precompiled firmware nothing builds
    // before launch, so an unwarmed singleton would first construct on a pool thread -- after the
    // join handler -- and tear down before it.
    (void)BuildCacheTelemetry::inst();
}

}  // namespace

const char* manifest_write_path() {
    // Resolved at device init (maybe_launch_prewarm): explicit override or the cache-root default.
    return g_capture_path.empty() ? nullptr : g_capture_path.c_str();
}

bool capture_needed(std::uint64_t build_key, const std::string& kernel_name) {
    if (g_capture_path.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_capture_mutex);
    return g_captured_keys.insert(std::to_string(build_key) + "/" + kernel_name).second;
}

bool capture_only() { return g_capture_only.load(std::memory_order_acquire); }

void set_capture_only(bool enabled) { g_capture_only.store(enabled, std::memory_order_release); }

bool program_build_only() { return g_program_build_only.load(std::memory_order_acquire); }

bool set_program_build_only(bool enabled) { return g_program_build_only.exchange(enabled, std::memory_order_acq_rel); }

bool program_compile_only() { return g_program_compile_only.load(std::memory_order_acquire); }

bool set_program_compile_only(bool enabled) {
    return g_program_compile_only.exchange(enabled, std::memory_order_acq_rel);
}

bool capture_only_skip_gcc(const std::string& kernel_base_name) {
    // Device-init (cq_/fabric) kernels are compiled + loaded during CreateDevice/fabric bring-up via
    // the slow-dispatch configure() path, before any pipeline op; they MUST have real binaries or the
    // device never comes up. Only model kernels (compiled later, op-by-op) are skipped and left to the
    // off-device prewarm.
    return capture_only() && !is_device_init_kernel(kernel_base_name);
}

void append_manifest_entry(const jit_server::CompileRequest& request) {
    const char* path = manifest_write_path();
    if (path == nullptr) {
        return;
    }

    capnp::MallocMessageBuilder mb;
    auto root = mb.initRoot<jit_server::rpc::CompileRequest>();
    root.setBuildKey(request.build_key);
    root.setKernelName(request.kernel_name);
    root.setGpp(request.gpp);
    root.setTreeCommit(g_tree_commit);
    auto targets = root.initTargets(request.targets.size());
    for (std::size_t i = 0; i < request.targets.size(); ++i) {
        fill_target_recipe(targets[i], request.targets[i]);
    }
    if (!request.generated_files.empty()) {
        auto files = root.initGeneratedFiles(request.generated_files.size());
        for (std::size_t i = 0; i < request.generated_files.size(); ++i) {
            files[i].setName(request.generated_files[i].name);
            files[i].setContent(
                kj::arrayPtr(request.generated_files[i].content.data(), request.generated_files[i].content.size()));
        }
    }

    // capnp writeMessageToFd emits several write() calls; hold the lock across the whole message so
    // concurrent pool threads never interleave framed messages in the append stream.
    std::lock_guard<std::mutex> lk(g_manifest_mutex);
    if (g_manifest_fd < 0) {
        g_manifest_fd = ::open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (g_manifest_fd < 0) {
            log_warning(tt::LogMetal, "kernel prewarm: cannot open manifest {} for write", path);
            return;
        }
    }
    // A shared cache dir can be written by concurrent runs (e.g. CI). flock serializes the multi-write
    // capnp frame across processes; O_APPEND keeps each write at EOF so frames stay contiguous.
    ::flock(g_manifest_fd, LOCK_EX);
    capnp::writeMessageToFd(g_manifest_fd, mb);
    ::flock(g_manifest_fd, LOCK_UN);
}

void maybe_launch_prewarm(
    const std::string& out_kernel_root,
    const std::string& firmware_root,
    std::uint64_t build_key,
    const std::string& root_dir) {
    if (prewarm_globally_disabled()) {
        return;
    }
    std::call_once(g_launch_once, [&]() {
        // Best effort: an unwritable cache only costs the offline pass its live-key filter.
        touch_live_stamp(out_kernel_root);
        const std::string tree_commit = current_tree_commit(root_dir);
        {
            std::lock_guard<std::mutex> lk(g_capture_mutex);
            g_tree_commit = tree_commit;
        }
        // Enable capture unconditionally (explicit override else cache-root default). On a cold cache
        // this run's op-by-op compiles populate the manifest; that reuse is what makes the *next* run
        // fast with no manual setup.
        const char* write_override = env_or_null("TT_METAL_KERNEL_MANIFEST_WRITE");
        g_capture_path =
            write_override != nullptr ? std::string(write_override) : default_manifest_path(out_kernel_root);

        const char* read_override = env_or_null("TT_METAL_KERNEL_PREWARM_MANIFEST");
        const std::string read_path =
            read_override != nullptr ? std::string(read_override) : default_manifest_path(out_kernel_root);

        std::error_code ec;
        if (!fs::exists(read_path, ec) || fs::file_size(read_path, ec) == 0) {
            // Cold cache: nothing to prewarm yet. Capture above records this run so the next is warm.
            return;
        }

        // Read + parse the manifest on this (device-init) thread so the batch's kernel-name set is
        // PUBLISHED before g_prewarm_thread is created. That guarantees any later ProgramImpl::compile
        // that can observe the in-flight batch also observes the set (via prewarm_warms_kernel), so the
        // precise barrier is race-free without a condition variable.
        std::vector<jit_server::CompileRequest> requests = read_manifest(read_path);
        bool have_this_build_key = false;
        {
            // Seed the capture dedup set with everything already on disk so warm runs append only
            // genuinely new kernels, keeping the manifest at the working-set size. Entries another
            // commit captured do not count: this commit has to record its own, or the commit filter
            // in run_prewarm would find none of them on the next run.
            std::lock_guard<std::mutex> lk(g_capture_mutex);
            for (const auto& req : requests) {
                if (from_other_commit(req.tree_commit, tree_commit)) {
                    continue;
                }
                g_captured_keys.insert(std::to_string(req.build_key) + "/" + req.kernel_name);
                if (req.build_key != build_key) {
                    continue;
                }
                have_this_build_key = true;
                std::string base = base_kernel_name(req.kernel_name);
                if (is_device_init_kernel(base)) {
                    continue;
                }
                g_prewarm_kernel_names.insert(std::move(base));
            }
        }
        g_prewarm_names_ready.store(true, std::memory_order_release);

        if (!have_this_build_key) {
            // Manifest exists but has no entries for this build_key (e.g. first profiler run against a
            // normal-only manifest). Nothing to build; capture will record this build_key's kernels.
            return;
        }

        if (stop_file_present(env_or_null("TT_METAL_KERNEL_PREWARM_STOP_FILE"))) {
            // The worker already decided to give the device back (it set the file before or during
            // the open): launching would only make its close wait. Capture stays armed above.
            log_info(tt::LogMetal, "kernel prewarm: not launched, TT_METAL_KERNEL_PREWARM_STOP_FILE exists");
            return;
        }
        g_batch_launched.store(true, std::memory_order_release);
        // These function-local statics must be registered for teardown before the prewarm exit
        // handler. The handler is then newer and runs first in the shared LIFO atexit queue.
        initialize_prewarm_shutdown_dependencies();
        g_prewarm_thread =
            std::jthread([reqs = std::move(requests), out_kernel_root, firmware_root, build_key, root_dir]() mutable {
                try {
                    run_prewarm(reqs, out_kernel_root, firmware_root, build_key, root_dir, /*skip_device_init=*/true);
                } catch (const std::exception& e) {
                    log_warning(tt::LogMetal, "kernel prewarm aborted: {}", e.what());
                }
            });
        if (std::atexit(wait_for_prewarm) != 0) {
            log_warning(tt::LogMetal, "kernel prewarm: could not register early shutdown join; joining now");
            wait_for_prewarm();
        }
    });
}

std::size_t prewarm_manifest_offline(const std::string& out_root, const std::string& root_dir) {
    // JitBuildEnv concatenates: out_kernel_root is "<out_root><build_key>/kernels/", and the manifest
    // sits two levels above that (default_manifest_path). A single parent_path() of out_root lands
    // there for either spelling, because the spelling decides the layout: "<X>/tt-metal-cache/" makes
    // the build_key a subdir ("<X>/tt-metal-cache/<bk>/") whose manifest dir is "<X>/tt-metal-cache",
    // while "<X>/tt-metal-cache" makes it a suffix ("<X>/tt-metal-cache<bk>/") whose manifest dir is
    // "<X>". Do not "normalize" the trailing slash away: that breaks the former.
    const std::string manifest_path = (fs::path(out_root).parent_path() / "kernel_prewarm.manifest").string();
    const auto read_start = std::chrono::steady_clock::now();
    std::vector<jit_server::CompileRequest> requests = read_manifest(manifest_path);
    if (requests.empty()) {
        log_warning(tt::LogMetal, "kernel prewarm (offline): no entries in {} (cold cache or empty)", manifest_path);
        return 0;
    }
    log_info(
        tt::LogMetal,
        "kernel prewarm (offline): read {} manifest entries in {} ms",
        requests.size(),
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - read_start).count());

    std::unordered_map<std::uint64_t, std::size_t> entries_per_key;
    for (const auto& req : requests) {
        entries_per_key[req.build_key]++;
    }

    // Build only the keys a device opened here within live_days (their kernel_prewarm.live stamp).
    // A cache from before the stamps existed has none: build every key then, as before; the first
    // device run stamps its key. TT_METAL_KERNEL_PREWARM_ALL_KEYS=1 builds every key regardless.
    std::uint64_t live_days = 14;
    if (const char* v = env_or_null("TT_METAL_KERNEL_PREWARM_LIVE_DAYS"); v != nullptr && *v != '\0') {
        live_days = std::strtoull(v, nullptr, 10);
    }
    const auto now = fs::file_time_type::clock::now();
    std::vector<std::uint64_t> stamped;
    for (const auto& [bk, n] : entries_per_key) {
        std::error_code ec;
        const auto t = fs::last_write_time(live_stamp_path(out_root + std::to_string(bk) + "/kernels/"), ec);
        if (!ec && now - t <= std::chrono::hours(24 * live_days)) {
            stamped.push_back(bk);
        }
    }
    std::vector<std::uint64_t> build_keys;
    if (stamped.empty() || env_truthy("TT_METAL_KERNEL_PREWARM_ALL_KEYS")) {
        for (const auto& [bk, n] : entries_per_key) {
            build_keys.push_back(bk);
        }
    } else {
        build_keys = stamped;
        for (const auto& [bk, n] : entries_per_key) {
            if (std::find(stamped.begin(), stamped.end(), bk) == stamped.end()) {
                log_info(
                    tt::LogMetal,
                    "kernel prewarm (offline): build_key {} skipped ({} entries): no device opened it here in {} "
                    "days (no fresh kernel_prewarm.live)",
                    bk,
                    n,
                    live_days);
            }
        }
    }

    std::size_t total = 0;
    for (std::uint64_t bk : build_keys) {
        // String concat (not fs::path /) to match JitBuildEnv's fmt "{}{}/kernels/", which places the
        // build_key directly after out_root -- e.g. ".../tt-metal-cache" + "1234" = ".../tt-metal-cache1234".
        const std::string out_kernel_root = out_root + std::to_string(bk) + "/kernels/";
        // Firmware: mirror BuildEnvManager::add_build_env_locked -- prefer the pre-compiled bundle at
        // <root_dir>tt_metal/pre-compiled/<bk>/ (the runtime default) that the link's --just-symbols
        // needs, else the jit firmware subtree. Both hold byte-identical firmware for a build_key, so
        // the choice only affects whether a later op-by-op relink is needed, never the kernel binary.
        std::string firmware_root = out_root + std::to_string(bk) + "/firmware/";
        if (!root_dir.empty()) {
            const std::string precompiled = root_dir + "tt_metal/pre-compiled/" + std::to_string(bk) + "/";
            std::error_code ec;
            if (fs::is_directory(precompiled, ec)) {
                firmware_root = precompiled;
            }
        }
        total += run_prewarm(requests, out_kernel_root, firmware_root, bk, root_dir, /*skip_device_init=*/false);
    }
    log_info(
        tt::LogMetal,
        "kernel prewarm (offline): built {} targets across {} build_key(s) from {}",
        total,
        build_keys.size(),
        manifest_path);
    return total;
}

void wait_for_prewarm() {
    // ProgramImpl::compile may run on more than one thread; serialize the join so only one thread
    // joins the prewarm thread (joining a std::jthread from two threads is UB).
    std::lock_guard<std::mutex> lk(g_prewarm_join_mutex);
    if (g_prewarm_thread.joinable()) {
        g_prewarm_thread.join();
    }
}

bool prewarm_enabled() { return g_batch_launched.load(std::memory_order_acquire); }

bool cold_start_needed() {
    // manifest_write_path() != nullptr means capture is armed (maybe_launch_prewarm ran and prewarm is
    // not globally disabled). !prewarm_enabled() means no batch was launched for this build_key -- cold
    // cache or a build_key the manifest does not cover -- so the real run would compile op-by-op.
    // !capture_only() excludes an externally forced capture pass (which captures the whole process).
    return manifest_write_path() != nullptr && !prewarm_enabled() && !capture_only();
}

bool prewarm_warms_kernel(const std::string& kernel_name) {
    if (!g_prewarm_names_ready.load(std::memory_order_acquire)) {
        return false;
    }
    return g_prewarm_kernel_names.contains(kernel_name);
}

}  // namespace tt::tt_metal::kernel_prewarm
