// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <bitset>
#include <span>
#include <tt_stl/aligned_allocator.hpp>
#include <tt_stl/assert.hpp>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <tt-metalium/vocabulary/hal_types.hpp>
#include "jit_build/types.hpp"
#include "jit_build_options.hpp"
#include <tt-umd/types/arch.hpp>

namespace tt::llrt {
class RunTimeOptions;
}

namespace tt::tt_metal {

struct JitDeviceConfig;
struct KernelSource;
class Hal;

static constexpr uint32_t CACHE_LINE_ALIGNMENT = 64;

template <typename T>
using vector_cache_aligned = std::vector<T, ttsl::aligned_allocator<T, CACHE_LINE_ALIGNMENT>>;

class JitBuildSettings;

// Root of the tt-metal cache: TT_METAL_CACHE as captured by `rtoptions` if set, else
// get_default_root_path().
std::string get_cache_root(const llrt::RunTimeOptions& rtoptions);

// $XDG_CACHE_HOME/tt-metal-cache/, else $HOME/.cache/tt-metal-cache/, else the same under
// the passwd entry's home directory if it is ours and not shared, else get_per_user_tmp_cache_root().
std::string get_default_root_path();

// True if `dir` can hold the cache as a passwd home: a directory we own, can write and
// traverse, and that isn't group/world-writable (service accounts often have homes like / or /tmp).
bool is_private_home_dir(const std::string& dir);

// ${TMPDIR:-/tmp}/tt-metal-cache-<uid>/, created 0700 (TMPDIR only if it is an absolute,
// existing directory). Throws if it isn't a directory owned by the user with mode 0700.
std::string get_per_user_tmp_cache_root();

struct JitBuiltStateConfig {
    HalProgrammableCoreType core_type{};
    HalProcessorClassType processor_class{};
    int processor_id = 0;
    bool is_fw = false;
    uint32_t dispatch_message_addr = 0;
    bool fds_signalling = false;
    // Set `is_cooperative` when Metal FW/Kernel code is loaded on risc with some base FW running.
    // In this case Metal FW will need to facilitate context switching to base FW (e.g. code running on WH active
    // eriscs)
    bool is_cooperative = false;
};

// The build environment
// Includes the path to the src/output and global defines, flags, etc
// Device specific
class JitBuildEnv {
    friend class JitBuildState;

public:
    JitBuildEnv();
    void init(
        uint64_t build_key,
        const JitDeviceConfig& config,
        const tt::llrt::RunTimeOptions& rtoptions,
        const std::map<std::string, std::string>& device_kernel_defines);

    tt::ARCH get_arch() const { return arch_; }
    uint32_t get_max_dfbs() const { return max_dfbs_; };
    // Not on a frozen environment (freeze()): it has no runtime options, and a build must not ask for them.
    const tt::llrt::RunTimeOptions& get_rtoptions() const {
        TT_FATAL(rtoptions_ != nullptr, "A frozen build environment has no runtime options");
        return *rtoptions_;
    }
    // The runtime options a build reads while it runs: live, or the values freeze() took.
    struct BuildTimeOptions {
        bool force_jit_compile = false;
        bool build_map = false;
        bool streaming_profiler = false;
        bool log_commands = false;
        bool watcher = false;
        bool dump_commands = false;
        bool profiler = false;
    };
    BuildTimeOptions build_time_options() const;
    // Take the build-time option values now and drop the pointer to the runtime options (for get_frozen_build_env).
    void freeze();
    const std::string& get_root_path() const { return root_; }
    const std::string& get_out_root_path() const { return out_root_; }
    const std::string& get_out_kernel_root_path() const { return out_kernel_root_; }
    const std::string& get_gpp() const { return gpp_; }
    const std::string& get_out_firmware_root_path() const {
        return out_firmware_root_;
    }  // Path to the firmware directory for this device
    uint64_t get_build_key() const { return build_key_; }
    // The "-DNAME[=VALUE] " flags every kernel build gets (debug tools, profiler, device defines).
    const std::string& get_defines() const { return defines_; }

    // Where firmware binaries are loaded/linked from. Defaults to out_firmware_root_.
    // May differ when binaries are provided from an external source.
    const std::string& get_firmware_binary_root() const { return firmware_binary_root_; }
    void set_firmware_binary_root(const std::string& path) { firmware_binary_root_ = path; }

private:
    const tt::llrt::RunTimeOptions* rtoptions_{nullptr};
    std::optional<BuildTimeOptions> frozen_options_;

    tt::ARCH arch_{tt::ARCH::Invalid};
    uint32_t max_dfbs_{};

    // Paths
    std::string root_;
    std::string out_root_;
    std::string out_firmware_root_;
    std::string out_kernel_root_;
    std::string firmware_binary_root_;

    // Tools
    std::string gpp_;
    std::string gpp_include_dir_;

    // Compilation options
    std::string cflags_;
    std::string defines_;
    std::string includes_;
    std::string lflags_;

    std::uint64_t build_key_{};
};

// All the state used for a build in an abstract base class
// Contains everything needed to do a build (all settings, methods, etc)
class alignas(CACHE_LINE_ALIGNMENT) JitBuildState {
protected:
    const JitBuildEnv& env_;

    bool is_fw_;
    bool is_xip_{};
    bool process_defines_at_compile_{};
    bool firmware_is_kernel_object_{};

    std::string out_path_;
    std::string target_name_;
    std::string target_full_path_;

    std::string cflags_;
    std::string defines_;
    std::string includes_;
    std::string lflags_;
    std::string linker_script_;

    vector_cache_aligned<std::string> srcs_;
    vector_cache_aligned<std::string> objs_;
    vector_cache_aligned<std::string> temp_objs_;

    std::string extra_link_objs_;
    std::string weakened_firmware_name_;

    // True for every TENSIX compute (TRISC) state; the replay opt-out applies to all three.
    bool is_compute_{};
    // HAL-provided compile flags enabling RVV codegen on this state; empty when the arch or
    // processor does not support it. Appended to a kernel's recipe cflags only when that
    // kernel opted in (JitBuildSettings::get_rvv_enabled), so default builds are unchanged.
    std::string rvv_cflags_;

    // Default compiler optimization setting
    // Used when JitBuildSettings is not provided
    std::string default_compile_opt_level_;

    // Default linker optimization setting
    // Used when JitBuildSettings is not provided
    std::string default_linker_opt_level_;

    // Hash of all effective compilation/linking parameters (including HAL-populated flags).
    // Used to detect when build flags change between runs so that stale cached objects
    // are not reused.  Written to a ".build_state" file in the output directory.
    uint64_t build_state_hash_{};

    // Upper bound for compile objects.
    // Current max obj count is 2 -- very sufficient for now.
    static constexpr size_t kMaxBuildBitset = 64;

    bool build_state_matches(const std::string& out_dir) const;

    bool need_compile(const std::string& out_dir, const std::string& obj) const;
    std::bitset<kMaxBuildBitset> compile(
        const std::string& out_dir, const JitBuildSettings* settings, bool state_changed) const;
    void compile_one(const std::string& out_dir, const JitBuildSettings* settings, size_t src_index) const;
    bool need_link(const std::string& out_dir) const;
    void link(const std::string& out_dir, const JitBuildSettings* settings, const std::string& link_objs) const;
    void weaken(const std::string& out_dir) const;
    void xipify(const std::string& out_dir) const;
    void extract_zone_src_locations(const std::string& out_dir) const;

public:
    JitBuildState(const JitBuildEnv& env, const JitBuiltStateConfig& build_config, const Hal& hal);
    // `other` as it is, reading `env`, a copy of the environment `other` reads (BuildEnvManager::get_frozen_build_env).
    JitBuildState(const JitBuildState& other, const JitBuildEnv& env);

    void build(const JitBuildSettings* settings, std::span<const JitBuildState* const> link_targets = {}) const;

    const std::string& get_out_path() const { return this->out_path_; }
    const std::string& get_target_name() const { return this->target_name_; }
    const std::string& get_target_full_path() const { return this->target_full_path_; }
    std::string get_target_out_path(const std::string& kernel_name) const {
        return this->out_path_ + kernel_name + target_full_path_;
    }

    // Build a transport-ready target recipe from this build state and
    // kernel-specific settings.  Replaces the PoC pattern of exposing
    // individual getters for every internal field.
    tt::jit_build::TargetRecipe export_target_recipe(const JitBuildSettings* settings) const;

    // Write the effective-recipe hash to a ".build_state" file in out_dir. Callers producing a
    // reusable cache (preprocess-and-ship) stamp this with the real recipe so a later local build
    // detects recipe changes not reflected in the kernel-hash path.
    void write_build_state_hash(const std::string& out_dir) const;

    // True if a warmed preprocess-and-ship ELF for `kernel_name` is present and still valid: the
    // ".build_state" recipe stamp matches and the source-complete FULL_DEPHASH_SUFFIX sidecar is up
    // to date, so compile+link (local build) or the remote round-trip can be skipped and the cached
    // ELF loaded directly. Validates only this build state's single ELF; callers loop over a kernel's
    // per-processor build states. Ordinary local builds never write the sidecar, so this returns
    // false for them.
    bool warmed_elf_reusable(std::string_view kernel_name) const;

    // Write the preprocess-and-ship reuse cache (FULL_DEPHASH_SUFFIX sidecar + ".build_state") for
    // this build state's ELF, from the .d files the -E step left in the target dir plus the link
    // inputs. Call only after the remote compile succeeds and the ELF is on disk, so the cache never
    // points at a missing or stale ELF. Validates on the next run via warmed_elf_reusable.
    void write_reuse_cache(std::string_view kernel_name) const;
    const std::string& get_weakened_firmware_name() const { return weakened_firmware_name_; }
    bool get_firmware_is_kernel_object() const { return firmware_is_kernel_object_; }
    bool is_xip() const { return is_xip_; }

    // Produce <elf_path>.xip.elf from <elf_path> via temp file + atomic rename.
    // Used at build time (local and remote JIT) so loads never write to the cache.
    static void write_xip_elf(const std::string& elf_path);
};

// Extracts a slice of builds from JitBuildStates
// Used for parallel building a subset of the builds, builds all members in one call
using JitBuildStateSubset = std::span<const JitBuildState>;

void jit_build(const JitBuildState& build, const JitBuildSettings* settings);
void jit_build_subset(JitBuildStateSubset build_subset, const JitBuildSettings* settings);

// Build for multiple processors that share the same source: the first target compiles,
// and all targets (including the first) are linked. Writes the success marker once after all succeed.
void jit_build_for_processors(std::span<const JitBuildState* const> targets, const JitBuildSettings* settings);

void launch_build_step(const std::function<void()>& build_func, std::vector<std::shared_future<void>>& events);
void sync_build_steps(std::vector<std::shared_future<void>>& events);

// Execute build_fn exactly once for a given hash.
// Concurrent callers with the same hash block until the build completes.
// Returns immediately if hash was already built.
// If build_fn throws, subsequent callers will retry.
void jit_build_once(size_t hash, const std::function<void()>& build_fn);

// Like jit_build_once(), but returns false instead of occupying the caller while
// another thread builds the same hash.
bool jit_build_once_no_wait(size_t hash, const std::function<void()>& build_fn);

// One kernel's build, on values: build_kernel() takes the build environment, the kernel's settings, its source and a
// plan. The constructor path (Kernel::generate_binaries) gives it the live kernel and the device's environment; a build
// queued by a dry run gives it a KernelBuildJob's own copies.

// Which source files the build generates before it compiles.
enum class KernelGenfiles : uint8_t { KernelInclude, TriscsSrc };
// How the kernel's targets are built: each compiles and links on its own, side by side on the executor or one after
// the other; or the first target compiles and every target, the first included, links those objects.
enum class KernelBuildGrouping : uint8_t { EachInParallel, EachInTurn, CompileFirstLinkAll };

// What a kernel class knows about its build besides its settings. The targets are build states of the
// DeviceBuildEnv the plan was made for, which has to outlive the plan.
struct KernelBuildPlan {
    KernelGenfiles genfiles = KernelGenfiles::KernelInclude;
    KernelBuildGrouping grouping = KernelBuildGrouping::EachInTurn;
    std::vector<const JitBuildState*> targets;
};

// Writes the kernel's generated sources and builds every target of the plan.
void build_kernel(
    const JitBuildEnv& env,
    const JitBuildSettings& settings,
    const KernelSource& kernel_src,
    const KernelBuildPlan& plan);

// The one wrapper around a kernel's build, for the constructor path and for queued builds: once per kernel_hash in
// the process (JitBuildCache) it writes the descriptor files of `options` and runs `generate`. A std::runtime_error
// is thrown on as "Failed to generate binaries for <kernel_name> <what>". With no_wait it returns InProgress
// instead of waiting while another thread builds the same hash.
enum class KernelBuildOnce : uint8_t { BuiltByCaller, AlreadyBuilt, InProgress };
KernelBuildOnce jit_build_kernel_once(
    size_t kernel_hash,
    const std::string& kernel_name,
    const JitBuildEnv& env,
    const JitBuildOptions& options,
    const std::function<void()>& generate,
    bool no_wait = false);

// Clear the JIT build cache so that subsequent jit_build_once() calls re-execute.
// The queue of kernel_build_job.hpp forgets the hashes it has built, failed or dropped; listed jobs stay listed.
void jit_build_cache_clear();

}  // namespace tt::tt_metal
