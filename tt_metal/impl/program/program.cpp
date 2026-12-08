// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/emulation/emule_hooks.hpp"
#include <tt-metalium/mesh/allocator.hpp>
#include "impl/buffers/buffer_impl.hpp"
#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/observability/capture_hooks.hpp>
#include <enchantum/enchantum.hpp>
#include <fmt/ranges.h>
#include "tt_metal/detail/reports/memory_reporter.hpp"
#include "impl/buffers/semaphore.hpp"
#include <numeric>
#include <ranges>
#include <tt-metalium/utils/math.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include "tt-metalium/memory/buffer/buffer.hpp"
#include "tt-metalium/memory/buffer/buffer_types.hpp"
#include "impl/buffers/circular_buffer.hpp"
#include "impl/dataflow_buffer/cross_node_dfb.hpp"
#include "impl/dataflow_buffer/prefetcher_pipe.hpp"
#include "tt-metalium/workload/legacy/circular_buffer_constants.h"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "impl/context/metal_context.hpp"
#include "context/metal_env_accessor.hpp"
#include "impl/context/context_types.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "impl/device/device_impl.hpp"
#include "impl/memory_tracking/memory_stats_shm.hpp"
#include "tt-metalium/memory/buffer/mesh_buffer.hpp"
#include "tt-metalium/mesh/mesh_device.hpp"
#include "tt-metalium/workload/mesh_workload.hpp"
#include "tt-metalium/memory/tensor/mesh_tensor.hpp"
#include <unistd.h>
#include "jit_build/build.hpp"
#include "jit_build/kernel_build_job.hpp"
#include "jit_build/build_cache_telemetry.hpp"
#include <tt_stl/enum.hpp>
#include "jit_build/jit_build_options.hpp"
#include "tt-metalium/workload/legacy/kernel_types.hpp"
#include "lightmetal/host_api_capture_helpers.hpp"
#include "lightmetal/lightmetal_capture.hpp"
#include <tt-logger/tt-logger.hpp>
#include "program_command_sequence.hpp"
#include "program_device_map.hpp"
#include "program_impl.hpp"
#include "slow_dispatch.hpp"
#include "kernel_config_buffer_impl.hpp"
#include "tt-metalium/workload/program.hpp"
#include <tt-metalium/experimental/kernel_cores.hpp>
#include <tt_stl/span.hpp>
#include <tt_stl/strong_type.hpp>
#include <tt_stl/overloaded.hpp>
#include "tt-metalium/mesh/sub_device_types.hpp"
#include "tt_memory.h"
#include "tt_metal/impl/debug/inspector/inspector.hpp"
#include "tt_metal/impl/dispatch/data_collection.hpp"
#include "tt_metal/impl/dispatch/device_command.hpp"
#include "tt_metal/impl/dispatch/dispatch_core_common.hpp"
#include "tt_metal/impl/program/dispatch.hpp"
#include "tt_metal/jit_build/build_env_manager.hpp"
#include "tt_metal/jit_build/genfiles.hpp"
#include "tt_metal/jit_build/jit_build_utils.hpp"
#include "impl/jit_server/remote_compile_coordinator.hpp"
#include "common/executor.hpp"
#include "impl/program/queued_builds.hpp"
#include "kernel_compile_utils.hpp"
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-umd/types/xy_pair.hpp>
#include "tt-metalium/workload/legacy/host_api.hpp"
#include "tt-metalium/execution/slow_dispatch.hpp"  // WriteRuntimeArgsToDevice
#include "kernels/kernel.hpp"
#include <tt-metalium/experimental/blaze/named_kernel_args.hpp>
#include <tt-metalium/experimental/op_profiler_support.hpp>
#include <tt_stl/reflection.hpp>
#include <impl/dispatch/dispatch_query_manager.hpp>
#include <llrt/tt_cluster.hpp>
#include "impl/allocator/allocator.hpp"
#include <internal/service/service_core_manager.hpp>
#include "impl/internal/service/service_core_manager_impl.hpp"
#include "tt_metal/tools/profiler/tracy_debug_zones.hpp"
#include "distributed/mesh_device_impl.hpp"

namespace tt {
enum CBIndex : std::uint8_t;
namespace tt_metal::experimental {
class GlobalCircularBuffer;
}  // namespace tt_metal::experimental
}  // namespace tt

namespace {

using namespace tt::tt_metal;

// `runs_on_dispatch_cores`: see ProgramImpl::set_runs_on_dispatch_cores.
size_t get_ringbuffer_size(
    IDevice* device, HalProgrammableCoreType programmable_core_type, bool runs_on_dispatch_cores = false) {
    const auto& hal = MetalContext::instance(extract_context_id(device)).hal();
    if (programmable_core_type == HalProgrammableCoreType::TENSIX) {
        const DeviceAddr window_end =
            runs_on_dispatch_cores
                ? hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED)
                : device->allocator_impl()->get_config().l1_unreserved_base;
        return window_end - hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::KERNEL_CONFIG);
    }
    return hal.get_dev_size(programmable_core_type, HalL1MemAddrType::KERNEL_CONFIG);
}

// End of a kernel group's packed binaries. finalize_kernel_bins sizes the kernel text section by the
// largest end, so the group with it is the text-sizing group.
uint32_t kernel_text_end(const KernelGroup& kg) {
    const auto sizes = kg.launch_msg.view().kernel_config().kernel_text_size();
    uint32_t end = 0;
    for (uint32_t p = 0; p < kg.kernel_text_offsets.size(); p++) {
        end = std::max(end, kg.kernel_text_offsets[p] + sizes[p]);
    }
    return end;
}

// The rows as "  label  value" lines, one per row, for the TT_FATAL message.
std::string format_rows(const SummaryRows& rows) {
    std::string out;
    for (const auto& [label, value] : rows) {
        fmt::format_to(std::back_inserter(out), "\n  {:<28} {}", label, value);
    }
    return out;
}

// A program's kernel config buffer use as (label, value) rows. Each section is sized by the kernel group
// that needs the most of it; kernel text dominates in practice, so the rows also give each RISC's binary
// size, cores and kernels for the text-sizing group.
SummaryRows program_config_breakdown(
    const MetalContext& metal_ctx,
    HalProgrammableCoreType core_type,
    const detail::ProgramOffsetsState& state,
    const std::vector<std::shared_ptr<KernelGroup>>& kernel_groups,
    const std::unordered_map<KernelHandle, std::shared_ptr<Kernel>>& kernels) {
    const auto bytes = [](uint32_t b) { return fmt::format("{} B", b); };
    const uint32_t rta_size = state.sem_offset - state.rta_offset;
    SummaryRows rows = {
        {"runtime args", bytes(rta_size)},
        {"semaphores", bytes(state.sem_size)},
        {"circular buffers", bytes(state.cb_size)},
        {"dataflow buffers", bytes(state.dfb_size)},
    };
    // Alignment padding and the cross-node DFB and prefetcher pipe regions. Listed before kernel text so
    // the text rows below follow their section.
    const uint32_t listed = rta_size + state.sem_size + state.cb_size + state.dfb_size + state.kernel_text_size;
    TT_ASSERT(state.offset >= listed, "Program config sections ({} B) exceed its size ({} B)", listed, state.offset);
    if (state.offset > listed) {
        rows.emplace_back("other", bytes(state.offset - listed));
    }
    rows.emplace_back("kernel text", bytes(state.kernel_text_size));
    // No packed text (binaries not stored in the config buffer, or not finalized): no group sizes it.
    if (state.kernel_text_size == 0) {
        return rows;
    }
    const auto& hal = metal_ctx.hal();
    const uint32_t num_processors = hal.get_num_risc_processors(core_type);
    // kernel_text_size > 0 means some group packed text, so kernel_groups is not empty.
    const KernelGroup& sizing_group =
        **std::ranges::max_element(kernel_groups, {}, [](const auto& kg) { return kernel_text_end(*kg); });
    auto sizes = sizing_group.launch_msg.view().kernel_config().kernel_text_size();
    for (uint32_t p = 0; p < num_processors; p++) {
        const auto [processor_class, processor_id] = hal.get_processor_class_and_type_from_index(core_type, p);
        rows.emplace_back(
            "  " + hal.get_jit_build_query().target_name(
                       {false, core_type, processor_class, processor_id, metal_ctx.rtoptions()}),
            bytes(sizes[p]));
    }
    std::vector<std::string> names;
    for (const auto kernel_id : sizing_group.kernel_ids) {
        auto name = kernels.at(kernel_id)->name();
        if (std::find(names.begin(), names.end(), name) == names.end()) {
            names.push_back(std::move(name));
        }
    }
    rows.emplace_back("  text-sizing group, cores", sizing_group.core_ranges.str());
    std::string joined_names;
    for (size_t i = 0; i < names.size(); ++i) {
        joined_names += (i == 0 ? "" : ", ") + names[i];
    }
    rows.emplace_back("  text-sizing group, kernels", joined_names);
    return rows;
}

void validate_kernel_placement(bool force_slow_dispatch, std::shared_ptr<Kernel> kernel, tt::ChipId physical_chip_id) {
    // Placement rules:
    //  Fast dispatch (tensix):
    //      - tensix kernels cannot be on dispatch cores
    //  Fast dispatch (ethernet):
    //      - eth kernels cannot be on idle eth cores
    MetalContext& metal_ctx = MetalContext::instance(kernel->get_context_id());
    bool slow_dispatch = !(metal_ctx.rtoptions().get_fast_dispatch());

    const auto& dispatch_core_config = metal_ctx.get_dispatch_core_manager().get_dispatch_core_config();
    tt::CoreType dispatch_core_type = resolve_dispatch_core_type(
        MetalEnvAccessor(metal_ctx.get_env()).impl(), physical_chip_id, dispatch_core_config);

    // Kernels used to implement fast dispatch can be placed on dispatch cores
    if (not slow_dispatch and not force_slow_dispatch) {
        const std::vector<CoreCoord>& dispatch_cores =
            metal_ctx.get_dispatch_query_manager().get_logical_dispatch_cores_on_user_chips();
        const auto& service_claims = metal_ctx.get_service_core_manager().impl();
        bool on_dispatch_core = std::any_of(
            dispatch_cores.begin(),
            dispatch_cores.end(),
            [&kernel, &dispatch_core_type, &service_claims, physical_chip_id](const CoreCoord& dispatch_core) {
                if (kernel->get_kernel_core_type() != dispatch_core_type) {
                    return false;
                }
                // Claimed service cores are permitted to run user kernels in FD mode.
                if (service_claims.is_service_core(physical_chip_id, dispatch_core)) {
                    return false;
                }
                return kernel->is_on_logical_core(dispatch_core);
            });

        TT_FATAL(
            not on_dispatch_core,
            "Illegal kernel placement for {}, Kernels cannot be placed on dispatch cores!",
            kernel->name());
    }
};

// Blackhole and Quasar: Fp8_e4m3 / Lf8 dataformats require fp32_dest_acc_en=true in the associated
// compute kernel. This is due to FP8/LF8 being considered "A" exp width formats, instead of "B" exp
// width formats that are supported mostly in tt-metal. This conservative check fires whenever a
// compute kernel shares a core with any FP8 CB — the old Program API has no way to know which CB
// a given kernel actually reads, so we err on the side of catching the misconfiguration.
void check_fp8_dest_acc(const Kernel& kernel, const JitBuildOptions& build_options) {
    if ((build_options.build_env.get_arch() == tt::ARCH::BLACKHOLE ||
         build_options.build_env.get_arch() == tt::ARCH::QUASAR) &&
        kernel.get_kernel_processor_class() == HalProcessorClassType::COMPUTE &&
        std::any_of(
            build_options.hlk_desc.buf_dataformat_arr.begin(),
            build_options.hlk_desc.buf_dataformat_arr.end(),
            tt::is_fp8_format)) {
        TT_FATAL(
            build_options.fp32_dest_acc_en,
            "Fp8_e4m3 / Lf8 require fp32_dest_acc_en=true in ComputeConfig. The DEST "
            "register must be in 32-bit (family-agnostic) mode when any CB on the same core uses "
            "an 8-bit float format. Kernel: {}",
            kernel.name());
    }
}

}  // namespace

namespace tt::tt_metal {

using detail::ProgramImpl;

namespace {

// Similar to Kernel::generate_binaries(), but does not run the compiler.  Used by remote compilation.
void generate_kernel_source_files(
    IDevice* device, const JitBuildOptions& build_options, const std::shared_ptr<Kernel>& kernel) {
    const auto& env = MetalContext::instance(extract_context_id(device))
                          .build_env_manager()
                          .get_device_build_env(device->build_id())
                          .build_env;
    jit_build_genfiles_descriptors(env, build_options);
    if (kernel->get_kernel_processor_class() == HalProcessorClassType::COMPUTE) {
        jit_build_genfiles_triscs_src(env, *kernel, kernel->kernel_source());
    } else {
        jit_build_genfiles_kernel_include(env, *kernel, kernel->kernel_source());
    }
}

// Returns true if every expected ELF for this kernel is already present locally and still valid, so
// the client can skip the remote round-trip (preprocess + RPC + ELF transfer) entirely and let
// read_binaries() load the cached ELF. The reuse sidecar lists the kernel's generated sources as
// dependencies, so call this only after generate_kernel_source_files().
bool remote_kernel_cached(IDevice* device, const std::shared_ptr<Kernel>& kernel) {
    uint32_t core_type = MetalContext::instance(kernel->get_context_id())
                             .hal()
                             .get_programmable_core_type_index(kernel->get_kernel_programmable_core_type());
    uint32_t proc_class = enchantum::to_underlying(kernel->get_kernel_processor_class());
    int num_binaries = kernel->expected_num_binaries();
    if (num_binaries <= 0) {
        return false;
    }
    BuildEnvManager& build_env_manager = MetalContext::instance(extract_context_id(device)).build_env_manager();
    for (int i = 0; i < num_binaries; ++i) {
        const JitBuildState& bs = build_env_manager.get_kernel_build_state(
            device->build_id(), core_type, proc_class, kernel->get_kernel_processor_type(i));
        if (!bs.warmed_elf_reusable(kernel->get_full_kernel_name())) {
            return false;
        }
    }
    return true;
}

// Write the preprocess-and-ship reuse cache for every binary of this kernel, from the .d files the -E
// step left on disk plus the link inputs. Called only after the remote compile succeeds and the ELFs
// are on disk, so a failed compile leaves no validatable cache to reuse a stale ELF.
void finalize_preprocess_reuse_cache(IDevice* device, const std::shared_ptr<Kernel>& kernel) {
    uint32_t core_type = MetalContext::instance(kernel->get_context_id())
                             .hal()
                             .get_programmable_core_type_index(kernel->get_kernel_programmable_core_type());
    uint32_t proc_class = enchantum::to_underlying(kernel->get_kernel_processor_class());
    int num_binaries = kernel->expected_num_binaries();
    BuildEnvManager& build_env_manager = MetalContext::instance(extract_context_id(device)).build_env_manager();
    for (int i = 0; i < num_binaries; ++i) {
        const JitBuildState& bs = build_env_manager.get_kernel_build_state(
            device->build_id(), core_type, proc_class, kernel->get_kernel_processor_type(i));
        bs.write_reuse_cache(kernel->get_full_kernel_name());
    }
}

// Build a KernelCompileDescriptor to be submitted to RemoteCompileCoordinator.
KernelCompileDescriptor build_kernel_descriptor(
    IDevice* device,
    const std::shared_ptr<Kernel>& kernel,
    const JitBuildOptions& build_options,
    std::size_t kernel_hash) {
    BuildEnvManager& build_env_manager = MetalContext::instance(extract_context_id(device)).build_env_manager();
    const auto& build_env = build_env_manager.get_device_build_env(device->build_id());

    uint32_t core_type = MetalContext::instance(kernel->get_context_id())
                             .hal()
                             .get_programmable_core_type_index(kernel->get_kernel_programmable_core_type());
    uint32_t proc_class = enchantum::to_underlying(kernel->get_kernel_processor_class());

    KernelCompileDescriptor desc;
    desc.kernel_hash = kernel_hash;
    desc.request.build_key = build_env.build_key();
    desc.request.kernel_name = kernel->name() + "/" + std::to_string(kernel_hash);
    desc.request.gpp = build_env.build_env.get_gpp();
    // Ship our build root so the server can re-root the sfpi toolchain / linker script / hw link
    // objects to its own tree — lets a client whose tree is at a different path compile remotely
    // without the server needing the client's filesystem layout.
    desc.request.client_root = build_env.build_env.get_root_path();
    static const bool preprocess_and_ship = std::getenv("TT_METAL_JIT_PREPROCESS") != nullptr;
    // Non-preprocess mode ships the generated source tree for the server to compile. In
    // preprocess-and-ship mode the shipped .ii units are self-contained (headers/defines inlined), so
    // the source tree is neither read nor sent -- saving client I/O and RPC bandwidth on the farm path.
    if (!preprocess_and_ship) {
        static const std::vector<std::string> extensions = {".h", ".hpp", ".cpp"};
        desc.request.generated_files = tt::jit_build::utils::read_directory_files(build_options.path, extensions);
    }

    int num_binaries = kernel->expected_num_binaries();
    for (int i = 0; i < num_binaries; ++i) {
        const JitBuildState& bs = build_env_manager.get_kernel_build_state(
            device->build_id(), core_type, proc_class, kernel->get_kernel_processor_type(i));
        desc.request.targets.push_back(bs.export_target_recipe(kernel.get()));
        desc.expected_elf_paths.push_back(bs.get_target_out_path(kernel->get_full_kernel_name()));
        desc.expected_elf_is_xip.push_back(bs.is_xip());
    }

    // Preprocess-and-ship (TT_METAL_JIT_PREPROCESS=1): run each source through the preprocessor (-E)
    // on the client and ship the self-contained .ii (headers/defines inlined). The server then
    // compiles the .ii with no include tree, no defines, and no source file on its filesystem --
    // only the toolchain. The .ii travels over the generated_files content channel, is written into
    // the per-kernel cache dir on the server, and is referenced as a sibling of the target output
    // dir ("../<name>").
    if (preprocess_and_ship) {
        // When the device profiler is on, the remotely-compiled kernels' zone-source locations are
        // never harvested locally (the compiler ran on the server), so recover them from each .ii below.
        const bool profiler_enabled = MetalContext::instance().rtoptions().get_profiler_enabled();
        for (std::size_t t = 0; t < desc.request.targets.size(); ++t) {
            auto& target = desc.request.targets[t];
            const std::string client_out_dir = std::filesystem::path(desc.expected_elf_paths[t]).parent_path().string();
            std::filesystem::create_directories(client_out_dir);
            for (std::size_t i = 0; i < target.srcs.size(); ++i) {
                const std::string ii_name =
                    target.target_name + "__" + std::filesystem::path(target.objs[i]).filename().string() + ".ii";
                const std::string ii_path = client_out_dir + "/" + ii_name;
                // Preprocess with the EXACT compile flags via the shared argv builder + exec_command
                // (posix_spawn, NO shell). A shell command string would mangle defines carrying
                // shell metacharacters, like -DFULL_KERNEL_NAME="<name>" (quotes/parens/commas).
                // cwd = client_out_dir so -I. / -I.. resolve to the target + generated-files dirs,
                // identical to the real compile env — which is also what lets the named-CT-arg-map
                // header's bare -include resolve here. -MMD (in
                // cflags) leaves a .d next to each .ii; the reuse-cache sidecar is built from those
                // only after a successful compile (see JitBuildState::write_reuse_cache).
                //
                // Processes sharing a TT_METAL_CACHE can preprocess the same kernel at the same time.
                // The compiler writes into per-process temp files, which are then renamed into place,
                // so nobody reads a .ii or .d another process is still writing: a torn .ii fails to
                // compile, and a torn .d builds a sidecar that misses headers. The temp names end in
                // .tmp, so write_reuse_cache's scan for .d files never picks one up.
                const std::string d_path = std::filesystem::path(ii_path).replace_extension(".d").string();
                const std::string tmp_ii = tt::jit_build::utils::FileRenamer::generate_temp_path(ii_path) + ".tmp";
                const std::string tmp_d = tt::jit_build::utils::FileRenamer::generate_temp_path(d_path) + ".tmp";
                const auto args = tt::jit_build::utils::build_gpp_argv(
                    desc.request.gpp,
                    target.compiler_opt_level,
                    target.cflags,
                    target.includes,
                    target.defines,
                    target.srcs[i],
                    tt::jit_build::utils::GppAction::Preprocess,
                    tmp_ii,
                    tmp_d);
                const auto remove_temps = [&] {
                    std::error_code ec;
                    std::filesystem::remove(tmp_ii, ec);
                    std::filesystem::remove(tmp_d, ec);
                };
                if (!tt::jit_build::utils::exec_command(args, client_out_dir, ii_path + ".log")) {
                    remove_temps();
                    TT_THROW("preprocess-and-ship: -E failed for {} (log: {})", target.srcs[i], ii_path + ".log");
                }
                // Read this process's own output before the rename: the final path may be replaced
                // by another process's (identical) .ii at any time.
                std::vector<std::uint8_t> bytes;
                try {
                    bytes = tt::jit_build::utils::read_file_bytes(tmp_ii);
                    std::filesystem::rename(tmp_ii, ii_path);
                    std::filesystem::rename(tmp_d, d_path);
                } catch (...) {
                    remove_temps();
                    throw;
                }
                if (profiler_enabled) {
                    tt::jit_build::utils::harvest_zone_src_locations_from_ii(bytes);
                }
                tt::jit_build::GeneratedFile gf;
                gf.name = ii_name;
                gf.content.assign(bytes.begin(), bytes.end());
                desc.request.generated_files.push_back(std::move(gf));
                // Server compiles this self-contained unit instead of the original source path.
                target.srcs[i] = "../" + ii_name;
            }
            // The .ii has includes + defines baked in; the server must not need the tree.
            target.includes.clear();
            target.defines.clear();
        }
    }

    return desc;
}

// The precompiled-kernel policy, for compile() and for a dry run's listing: the directory to load the kernel's
// binaries from, or nothing when it is to be built. Throws when the policy makes missing binaries an error.
std::optional<std::string> precompiled_kernel_binaries(
    const std::shared_ptr<Kernel>& kernel, const IDevice* device, size_t kernel_hash) {
    const auto& precompiled_config = kernel->precompiled_config();
    if (!precompiled_config.has_value()) {
        return std::nullopt;
    }
    if (kernel->binaries_exist_on_disk(device, precompiled_config->precompiled_dir)) {
        log_debug(
            tt::LogBuildKernels,
            "Using precompiled kernel binaries. kernel_name={}, compile_hash={}, precompiled_dir={}",
            kernel->name(),
            kernel_hash,
            precompiled_config->precompiled_dir);
        return precompiled_config->precompiled_dir;
    }
    if (precompiled_config->fallback_policy == experimental::PrecompiledKernelConfig::FallbackPolicy::Error) {
        throw experimental::PrecompiledKernelNotFoundError(
            kernel->name(), kernel_hash, precompiled_config->precompiled_dir, precompiled_config->fallback_policy);
    }
    return std::nullopt;
}

// With no_wait, returns nullopt instead of waiting while another thread builds kernel_hash.
std::optional<std::string> ensure_kernel_binaries(
    const std::shared_ptr<Kernel>& kernel,
    IDevice* device,
    JitBuildOptions& build_options,
    const DeviceBuildEnv& build_env,
    size_t kernel_hash,
    bool no_wait = false) {
    if (auto precompiled_dir = precompiled_kernel_binaries(kernel, device, kernel_hash)) {
        return precompiled_dir;
    }
    const auto status = jit_build_kernel_once(
        kernel_hash,
        kernel->name(),
        build_env.build_env,
        build_options,
        [&] { kernel->generate_binaries(device, build_options); },
        no_wait);
    if (status == KernelBuildOnce::InProgress) {
        return std::nullopt;
    }
    return build_env.build_env.get_out_kernel_root_path();
}
}  // namespace

namespace {

// The stage of kernel builds queued by a dry run, on the remote compile server. It runs after the programs, devices
// and contexts are gone, so it works on values (KernelBuildJob) and has its own copy of the submit steps above;
// compile() keeps main's per-kernel functions (generate_kernel_source_files ... build_kernel_descriptor) unchanged.

// One queued kernel for the remote compile server, as values from its KernelBuildJob. Nothing below reads a device or
// a Metal context.
struct QueuedRemoteBuild {
    std::size_t kernel_hash = 0;
    uint64_t build_key = 0;
    const JitBuildEnv& env;
    const JitBuildOptions& options;
    const JitBuildSettings& settings;
    const KernelSource& source;
    KernelGenfiles genfiles = KernelGenfiles::KernelInclude;
    // One per binary.
    std::span<const JitBuildState* const> targets;
};

// Similar to build_kernel(), but does not run the compiler.  Used by remote compilation.
void generate_queued_kernel_source_files(const QueuedRemoteBuild& build) {
    jit_build_genfiles_descriptors(build.env, build.options);
    switch (build.genfiles) {
        case KernelGenfiles::TriscsSrc: jit_build_genfiles_triscs_src(build.env, build.settings, build.source); break;
        case KernelGenfiles::KernelInclude:
            jit_build_genfiles_kernel_include(build.env, build.settings, build.source);
            break;
    }
}

// Returns true if every expected ELF for this kernel is already present locally and still valid, so
// the client can skip the remote round-trip (preprocess + RPC + ELF transfer) entirely and let
// read_binaries() load the cached ELF.
bool queued_kernel_cached(const QueuedRemoteBuild& build) {
    if (build.targets.empty()) {
        return false;
    }
    return std::ranges::all_of(build.targets, [&](const JitBuildState* target) {
        return target->warmed_elf_reusable(build.settings.get_full_kernel_name());
    });
}

// Write the preprocess-and-ship reuse cache for every binary of this kernel, from the .d files the -E
// step left on disk plus the link inputs. Called only after the remote compile succeeds and the ELFs
// are on disk, so a failed compile leaves no validatable cache to reuse a stale ELF.
void finalize_queued_reuse_cache(const QueuedRemoteBuild& build) {
    for (const JitBuildState* target : build.targets) {
        target->write_reuse_cache(build.settings.get_full_kernel_name());
    }
}

// Build a KernelCompileDescriptor to be submitted to RemoteCompileCoordinator.
KernelCompileDescriptor queued_kernel_descriptor(const QueuedRemoteBuild& build) {
    const std::size_t kernel_hash = build.kernel_hash;
    const JitBuildOptions& build_options = build.options;

    KernelCompileDescriptor desc;
    desc.kernel_hash = kernel_hash;
    desc.request.build_key = build.build_key;
    // The kernel's full name, "<name>/<hash>/", without the closing separator.
    desc.request.kernel_name = build.settings.get_full_kernel_name();
    if (!desc.request.kernel_name.empty() && desc.request.kernel_name.back() == '/') {
        desc.request.kernel_name.pop_back();
    }
    desc.request.gpp = build.env.get_gpp();
    static const bool preprocess_and_ship = std::getenv("TT_METAL_JIT_PREPROCESS") != nullptr;
    // Non-preprocess mode ships the generated source tree for the server to compile. In
    // preprocess-and-ship mode the shipped .ii units are self-contained (headers/defines inlined), so
    // the source tree is neither read nor sent -- saving client I/O and RPC bandwidth on the farm path.
    if (!preprocess_and_ship) {
        static const std::vector<std::string> extensions = {".h", ".hpp", ".cpp"};
        desc.request.generated_files = tt::jit_build::utils::read_directory_files(build_options.path, extensions);
    }

    for (const JitBuildState* target : build.targets) {
        desc.request.targets.push_back(target->export_target_recipe(&build.settings));
        desc.expected_elf_paths.push_back(target->get_target_out_path(build.settings.get_full_kernel_name()));
    }

    // Preprocess-and-ship (TT_METAL_JIT_PREPROCESS=1): run each source through the preprocessor (-E)
    // on the client and ship the self-contained .ii (headers/defines inlined). The server then
    // compiles the .ii with no include tree, no defines, and no source file on its filesystem --
    // only the toolchain. The .ii travels over the generated_files content channel, is written into
    // the per-kernel cache dir on the server, and is referenced as a sibling of the target output
    // dir ("../<name>").
    if (preprocess_and_ship) {
        for (std::size_t t = 0; t < desc.request.targets.size(); ++t) {
            auto& target = desc.request.targets[t];
            const std::string client_out_dir = std::filesystem::path(desc.expected_elf_paths[t]).parent_path().string();
            std::filesystem::create_directories(client_out_dir);
            for (std::size_t i = 0; i < target.srcs.size(); ++i) {
                const std::string ii_name =
                    target.target_name + "__" + std::filesystem::path(target.objs[i]).filename().string() + ".ii";
                const std::string ii_path = client_out_dir + "/" + ii_name;
                // Preprocess with the EXACT compile flags via the shared argv builder + exec_command
                // (posix_spawn, NO shell). A shell command string would mangle defines carrying
                // shell metacharacters, like -DFULL_KERNEL_NAME="<name>" (quotes/parens/commas).
                // cwd = client_out_dir so -I. / -I.. resolve to the target + generated-files dirs,
                // identical to the real compile env — which is also what lets the named-CT-arg-map
                // header's bare -include resolve here. -MMD (in
                // cflags) leaves a .d next to each .ii; the reuse-cache sidecar is built from those
                // only after a successful compile (see JitBuildState::write_reuse_cache).
                //
                // Processes sharing a TT_METAL_CACHE can preprocess the same kernel at the same time.
                // The compiler writes into per-process temp files, which are then renamed into place,
                // so nobody reads a .ii or .d another process is still writing: a torn .ii fails to
                // compile, and a torn .d builds a sidecar that misses headers. The temp names end in
                // .tmp, so write_reuse_cache's scan for .d files never picks one up.
                const std::string d_path = std::filesystem::path(ii_path).replace_extension(".d").string();
                const std::string tmp_ii = tt::jit_build::utils::FileRenamer::generate_temp_path(ii_path) + ".tmp";
                const std::string tmp_d = tt::jit_build::utils::FileRenamer::generate_temp_path(d_path) + ".tmp";
                const auto args = tt::jit_build::utils::build_gpp_argv(
                    desc.request.gpp,
                    target.compiler_opt_level,
                    target.cflags,
                    target.includes,
                    target.defines,
                    target.srcs[i],
                    tt::jit_build::utils::GppAction::Preprocess,
                    tmp_ii,
                    tmp_d);
                const auto remove_temps = [&] {
                    std::error_code ec;
                    std::filesystem::remove(tmp_ii, ec);
                    std::filesystem::remove(tmp_d, ec);
                };
                if (!tt::jit_build::utils::exec_command(args, client_out_dir, ii_path + ".log")) {
                    remove_temps();
                    TT_THROW("preprocess-and-ship: -E failed for {} (log: {})", target.srcs[i], ii_path + ".log");
                }
                // Read this process's own output before the rename: the final path may be replaced
                // by another process's (identical) .ii at any time.
                std::vector<std::uint8_t> bytes;
                try {
                    bytes = tt::jit_build::utils::read_file_bytes(tmp_ii);
                    std::filesystem::rename(tmp_ii, ii_path);
                    std::filesystem::rename(tmp_d, d_path);
                } catch (...) {
                    remove_temps();
                    throw;
                }
                tt::jit_build::GeneratedFile gf;
                gf.name = ii_name;
                gf.content.assign(bytes.begin(), bytes.end());
                desc.request.generated_files.push_back(std::move(gf));
                // Server compiles this self-contained unit instead of the original source path.
                target.srcs[i] = "../" + ii_name;
            }
            // The .ii has includes + defines baked in; the server must not need the tree.
            target.includes.clear();
            target.defines.clear();
        }
    }

    return desc;
}

// One queued kernel's submit step: the generated files are written and the descriptor is made only by the caller
// that owns the kernel hash in the coordinator's dedup.
void submit_queued_kernel_build(RemoteCompileCoordinator& coordinator, const QueuedRemoteBuild& build) {
    coordinator.submit(build.kernel_hash, [&build] {
        generate_queued_kernel_source_files(build);
        return queued_kernel_descriptor(build);
    });
}

// The kernels of a stage, prepared for the server on all CPUs: each one's generated files are written and its
// descriptor is made, which preprocesses every source when TT_METAL_JIT_PREPROCESS is set (~0.1 s a source). Made one
// at a time, this is most of a stage: the server receives nothing until every kernel is prepared. Each entry holds the
// kernel's descriptor or the error that stopped it. Runners take the kernels in order, as build_queued_kernels does.
std::vector<std::variant<KernelCompileDescriptor, std::string>> prepare_queued_kernel_builds(
    const std::vector<QueuedRemoteBuild>& builds) {
    std::vector<std::variant<KernelCompileDescriptor, std::string>> prepared(builds.size(), std::string{});
    if (builds.empty()) {
        return prepared;
    }
    std::atomic<size_t> next{0};
    const auto run = [&]() noexcept {
        for (size_t i = next.fetch_add(1); i < builds.size(); i = next.fetch_add(1)) {
            try {
                generate_queued_kernel_source_files(builds[i]);
                prepared[i] = queued_kernel_descriptor(builds[i]);
            } catch (const std::exception& e) {
                prepared[i] = std::string(e.what());
            } catch (...) {
                prepared[i] = std::string("an exception that is not a std::exception");
            }
        }
    };
    const size_t runners = std::min(builds.size() - 1, std::max<size_t>(1, detail::GetExecutor().num_workers()));
    std::vector<std::shared_future<void>> on_executor;
    on_executor.reserve(runners);
    try {
        for (size_t i = 0; i < runners && next.load() < builds.size(); i++) {
            on_executor.push_back(detail::async(run));
        }
    } catch (...) {
        // The executor took no more: the runners it has, and this thread, prepare the rest.
    }
    run();
    for (auto& runner : on_executor) {
        runner.wait();
    }
    return prepared;
}

// The firmware a job's kernels link against, as the remote compile server needs it, from the job's environment.
std::vector<RemoteCompileCoordinator::FirmwareSource> firmware_sources_of(const DeviceBuildEnv& env) {
    std::vector<RemoteCompileCoordinator::FirmwareSource> sources;
    for (const auto& fw_state : env.firmware_build_states) {
        sources.push_back(
            {.target_name = fw_state.get_target_name(),
             .path = fw_state.get_weakened_firmware_name(),
             .is_kernel_object = fw_state.get_firmware_is_kernel_object()});
    }
    return sources;
}

QueuedRemoteBuild queued_remote_build_of(const KernelBuildJob& job) {
    return {
        .kernel_hash = job.kernel_hash,
        .build_key = job.env->build_key(),
        .env = job.env->build_env,
        .options = job.options,
        .settings = *job.settings,
        .source = job.source,
        .genfiles = job.plan.genfiles,
        .targets = job.plan.targets};
}

// The stage of queued builds on the remote compile server, one coordinator per build key and endpoint. The kernels
// are prepared on all CPUs (prepare_queued_kernel_builds); the sends and finish() run on the calling thread: a
// coordinator's RPC sessions belong to the thread that creates them. A job that cannot be prepared or submitted fails
// alone. finish() throws at the first kernel that failed and drops the binaries of the kernels after it, so after a
// batch error each job is asked for again, alone: a kernel the batch got is not sent twice, one it dropped comes from
// the server's cache, and one that does not compile fails with its own message. A retry that fails for another reason
// than a compile ends the retries, and the jobs left are reported failed with that error. One endpoint per
// coordinator, split as the coordinator splits (kernel hash modulo the endpoints): finish() stops at the first endpoint
// that fails, and kernels left pending on another endpoint of the same coordinator would stay claimed in its dedup
// table, so a retry of one of them would wait for ever.
void build_queued_kernels_remotely(const std::vector<std::string>& endpoints) {
    static const bool preprocess_and_ship = std::getenv("TT_METAL_JIT_PREPROCESS") != nullptr;
    const std::vector<KernelBuildJob> jobs = take_listed_kernel_builds();
    std::map<std::pair<uint64_t, size_t>, std::vector<const KernelBuildJob*>> by_build_key_and_endpoint;
    for (const auto& job : jobs) {
        by_build_key_and_endpoint[{job.env->build_key(), job.kernel_hash % endpoints.size()}].push_back(&job);
    }
    for (const auto& [key, batch] : by_build_key_and_endpoint) {
        const uint64_t build_key = key.first;
        const std::vector<std::string> endpoint{endpoints[key.second]};
        std::vector<const KernelBuildJob*> submitted;
        std::string batch_error;
        try {
            RemoteCompileCoordinator coordinator(endpoint, build_key, firmware_sources_of(*batch.front()->env));
            std::vector<const KernelBuildJob*> to_send;
            std::vector<QueuedRemoteBuild> builds;
            for (const KernelBuildJob* job : batch) {
                try {
                    QueuedRemoteBuild build = queued_remote_build_of(*job);
                    if (queued_kernel_cached(build)) {
                        end_kernel_build(*job, QueuedBuildState::Built, {}, /*built_here=*/false);
                        continue;
                    }
                    to_send.push_back(job);
                    builds.push_back(std::move(build));
                } catch (const std::exception& e) {
                    end_kernel_build(*job, QueuedBuildState::Failed, e.what());
                } catch (...) {
                    end_kernel_build(*job, QueuedBuildState::Failed, "an exception that is not a std::exception");
                }
            }
            auto prepared = prepare_queued_kernel_builds(builds);
            for (size_t i = 0; i < to_send.size(); ++i) {
                const KernelBuildJob* job = to_send[i];
                if (const auto* error = std::get_if<std::string>(&prepared[i])) {
                    end_kernel_build(*job, QueuedBuildState::Failed, *error);
                    continue;
                }
                try {
                    coordinator.submit(
                        job->kernel_hash, [&] { return std::move(std::get<KernelCompileDescriptor>(prepared[i])); });
                    submitted.push_back(job);
                } catch (const std::exception& e) {
                    end_kernel_build(*job, QueuedBuildState::Failed, e.what());
                } catch (...) {
                    end_kernel_build(*job, QueuedBuildState::Failed, "an exception that is not a std::exception");
                }
            }
            coordinator.finish();
            if (preprocess_and_ship) {
                for (const KernelBuildJob* job : submitted) {
                    finalize_queued_reuse_cache(queued_remote_build_of(*job));
                }
            }
        } catch (const std::exception& e) {
            batch_error = e.what();
        } catch (...) {
            batch_error = "an exception that is not a std::exception";
        }
        bool retry = !batch_error.empty();
        for (const KernelBuildJob* job : submitted) {
            if (retry) {
                try {
                    const QueuedRemoteBuild build = queued_remote_build_of(*job);
                    RemoteCompileCoordinator alone(endpoint, build_key, firmware_sources_of(*job->env));
                    submit_queued_kernel_build(alone, build);
                    alone.finish();
                    if (preprocess_and_ship) {
                        finalize_queued_reuse_cache(build);
                    }
                    batch_error.clear();
                } catch (const std::exception& e) {
                    batch_error = e.what();
                    retry = batch_error.find("Remote JIT compile failed") != std::string::npos;
                } catch (...) {
                    batch_error = "an exception that is not a std::exception";
                    retry = false;
                }
            }
            if (batch_error.empty()) {
                end_kernel_build(*job, QueuedBuildState::Built);
            } else {
                end_kernel_build(*job, QueuedBuildState::Failed, batch_error);
            }
        }
        // Jobs of a batch whose coordinator could not be made.
        for (const KernelBuildJob* job : batch) {
            if (queued_build_state(job->kernel_hash) == QueuedBuildState::Building) {
                end_kernel_build(*job, QueuedBuildState::Failed, batch_error);
            }
        }
    }
}
}  // namespace

QueuedBuildsResult detail::finish_queued_kernel_builds(bool drop_listed) {
    if (drop_listed || !jit_server::JitCompileRpcClient::enabled()) {
        return build_queued_kernels(drop_listed);
    }
    // With the remote compile server on, programs compile there, and so does the queue.
    const QueuedBuildsResult before = queued_builds_result();
    try {
        const auto endpoints = jit_server::JitCompileRpcClient::endpoints_from_env();
        if (endpoints.empty()) {
            // The first program that compiles reports the missing endpoints.
            return build_queued_kernels(/*drop_listed=*/true);
        }
        build_queued_kernels_remotely(endpoints);
    } catch (const std::exception& e) {
        log_warning(tt::LogBuildKernels, "The remote stage of queued kernel builds ended early: {}", e.what());
    } catch (...) {
        log_warning(tt::LogBuildKernels, "The remote stage of queued kernel builds ended early");
    }
    QueuedBuildsResult stage = queued_builds_result();
    stage.built -= before.built;
    stage.present -= before.present;
    stage.failed -= before.failed;
    stage.dropped -= before.dropped;
    stage.failures.erase(
        stage.failures.begin(),
        stage.failures.begin() + static_cast<std::ptrdiff_t>(std::min(before.failures.size(), stage.failures.size())));
    for (const auto& failure : stage.failures) {
        log_warning(tt::LogBuildKernels, "A kernel build queued by a dry run failed: {}", failure);
    }
    return stage;
}

namespace experimental {

void ClearKernelCache() {
    jit_build_cache_clear();
    RemoteCompileCoordinator::clear_dedup_cache();
}

}  // namespace experimental

std::atomic<uint64_t> detail::ProgramImpl::program_counter = 0;

detail::ProgramImpl::ProgramImpl(ContextId context_id) :

    cached_device_hash_(std::nullopt),
    context_id_(context_id),
    programmable_core_count_(MetalContext::instance(context_id).hal().get_programmable_core_type_count()),
    max_dfbs_(MetalContext::instance(context_id).hal().get_num_dataflow_buffers()),
    id(program_counter++) {
    for (uint32_t i = 0; i < programmable_core_count_; i++) {
        kernels_.push_back({});
        grid_extent_.push_back({});
        kernel_groups_.push_back({});
        core_to_kernel_group_index_table_.push_back({});
    }

    TT_ASSERT(
        cb_mask_width_ >= max_dfbs_,
        "CB mask width ({}) is insufficient for architecture's {} DFBs",
        cb_mask_width_,
        max_dfbs_);

    program_configs_.resize(programmable_core_count_);
    program_config_sizes_.resize(programmable_core_count_ + 2);

    Inspector::program_created(this);
}

detail::ProgramImpl::~ProgramImpl() noexcept {
    // Deallocate circular buffers and unregister from devices
    deallocate_circular_buffers();
    cb_allocation_metadata_.seals.clear();
    dfb_allocation_metadata_.seals.clear();
    Inspector::program_destroyed(this);
}

Program::Program() : internal_(std::make_shared<detail::ProgramImpl>()) {
    LIGHT_METAL_TRACE_FUNCTION_ENTRY();
    LIGHT_METAL_TRACE_FUNCTION_CALL(CaptureProgramConstructor, *this);
}

Program::Program(std::shared_ptr<detail::ProgramImpl> impl) : internal_(std::move(impl)) {
    LIGHT_METAL_TRACE_FUNCTION_ENTRY();
    LIGHT_METAL_TRACE_FUNCTION_CALL(CaptureProgramConstructor, *this);
}

Program::Program(const ProgramDescriptor& descriptor) : internal_(std::make_shared<detail::ProgramImpl>()) {
    LIGHT_METAL_TRACE_FUNCTION_ENTRY();
    LIGHT_METAL_TRACE_FUNCTION_CALL(CaptureProgramConstructor, *this);
    populate_from_descriptor(descriptor);
}

Program::Program(distributed::MeshDevice& mesh_device, const ProgramDescriptor& descriptor) :
    internal_(std::make_shared<detail::ProgramImpl>(mesh_device.impl().get_context_id())) {
    LIGHT_METAL_TRACE_FUNCTION_ENTRY();
    LIGHT_METAL_TRACE_FUNCTION_CALL(CaptureProgramConstructor, *this);
    populate_from_descriptor(descriptor);
}

void Program::populate_from_descriptor(const ProgramDescriptor& descriptor) {
    ScopedBusyClock build_busy(kProgramBuildBusy);

    if (descriptor.reload_table.has_value()) {
        internal_->set_reload_table(descriptor.reload_table->address, descriptor.reload_table->cores);
    }

    for (const auto& cb_descriptor : descriptor.cbs) {
        internal_->add_circular_buffer_(std::make_shared<CircularBufferImpl>(cb_descriptor));
    }

    for (const auto& semaphore_descriptor : descriptor.semaphores) {
        internal_->add_semaphore(
            semaphore_descriptor.core_ranges,
            semaphore_descriptor.id,
            semaphore_descriptor.initial_value,
            semaphore_descriptor.core_type);
    }

    for (const auto& kernel_descriptor : descriptor.kernels) {
        bool is_file = kernel_descriptor.source_type == KernelDescriptor::SourceType::FILE_PATH;
        std::vector<uint32_t> compile_args(
            kernel_descriptor.compile_time_args.begin(), kernel_descriptor.compile_time_args.end());
        std::map<std::string, std::string> defines(kernel_descriptor.defines.begin(), kernel_descriptor.defines.end());
        std::unordered_map<std::string, uint32_t> named_compile_args(
            kernel_descriptor.named_compile_time_args.begin(), kernel_descriptor.named_compile_time_args.end());

        std::vector<std::filesystem::path> compiler_include_paths(
            kernel_descriptor.compiler_include_paths.begin(), kernel_descriptor.compiler_include_paths.end());

        auto config = std::visit(
            ttsl::overloaded{
                [&](const ReaderConfigDescriptor&) -> std::variant<DataMovementConfig, ComputeConfig> {
                    return ReaderDataMovementConfig{
                        std::move(compile_args),
                        std::move(defines),
                        std::move(named_compile_args),
                        kernel_descriptor.opt_level.value_or(KernelBuildOptLevel::O2),
                        std::move(compiler_include_paths)};
                },
                [&](const WriterConfigDescriptor&) -> std::variant<DataMovementConfig, ComputeConfig> {
                    return WriterDataMovementConfig{
                        std::move(compile_args),
                        std::move(defines),
                        std::move(named_compile_args),
                        kernel_descriptor.opt_level.value_or(KernelBuildOptLevel::O2),
                        std::move(compiler_include_paths)};
                },
                [&](const DataMovementConfigDescriptor& dm_descriptor)
                    -> std::variant<DataMovementConfig, ComputeConfig> {
                    return DataMovementConfig{
                        .processor = dm_descriptor.processor,
                        .noc = dm_descriptor.noc,
                        .noc_mode = dm_descriptor.noc_mode,
                        .compile_args = std::move(compile_args),
                        .defines = std::move(defines),
                        .named_compile_args = std::move(named_compile_args),
                        .opt_level = kernel_descriptor.opt_level.value_or(KernelBuildOptLevel::O2),
                        .compiler_include_paths = std::move(compiler_include_paths),
                    };
                },
                [&](const ComputeConfigDescriptor& compute_descriptor)
                    -> std::variant<DataMovementConfig, ComputeConfig> {
                    return ComputeConfig{
                        .math_fidelity = compute_descriptor.math_fidelity,
                        .fp32_dest_acc_en = compute_descriptor.fp32_dest_acc_en,
                        .dst_full_sync_en = compute_descriptor.dst_full_sync_en,
                        .unpack_to_dest_mode = compute_descriptor.unpack_to_dest_mode,
                        .bfp8_pack_precise = compute_descriptor.bfp8_pack_precise,
                        .math_approx_mode = compute_descriptor.math_approx_mode,
                        .enable_trisc2_rvv = compute_descriptor.enable_trisc2_rvv,
                        .compile_args = std::move(compile_args),
                        .defines = std::move(defines),
                        .named_compile_args = std::move(named_compile_args),
                        .opt_level = kernel_descriptor.opt_level.value_or(KernelBuildOptLevel::O3),
                        .compiler_include_paths = std::move(compiler_include_paths),
                    };
                },
            },
            kernel_descriptor.config);

        auto kernel_handle =
            is_file
                ? CreateKernel(*this, kernel_descriptor.kernel_source, kernel_descriptor.core_ranges, config)
                : CreateKernelFromString(*this, kernel_descriptor.kernel_source, kernel_descriptor.core_ranges, config);

        ////////////////////////////////////////////////////////////
        // Blaze-only experimental named args
        // Removal is tracked by issue #50953
        if (!kernel_descriptor.blaze_named_args.empty() || !kernel_descriptor.named_compile_time_args.empty()) {
            experimental::blaze::process_named_args(*this, kernel_descriptor, kernel_handle);
        } else {
            ////////////////////////////////////////////////////////////
            // Regular (non-Blaze) code path
            for (const auto& [core_coord, core_runtime_args] : kernel_descriptor.runtime_args) {
                SetRuntimeArgs(*this, kernel_handle, core_coord, core_runtime_args);
            }
            SetCommonRuntimeArgs(*this, kernel_handle, kernel_descriptor.common_runtime_args);
        }
    }
}

namespace {

std::bitset<MAX_PROCESSOR_TYPES_COUNT> get_kernel_processor_set(const Kernel& kernel) {
    std::bitset<MAX_PROCESSOR_TYPES_COUNT> set;
    for (int i = 0; i < kernel.expected_num_binaries(); i++) {
        int processor_id = kernel.get_kernel_processor_type(i);
        TT_ASSERT(0 <= processor_id && processor_id < MAX_PROCESSOR_TYPES_COUNT);
        set.set(processor_id);
    }
    return set;
}

}  // namespace

KernelHandle detail::ProgramImpl::add_kernel(
    const std::shared_ptr<Kernel>& kernel, const HalProgrammableCoreType& programmable_core_type) {
    TT_FATAL(this->compiled_.empty(), "Cannot add kernel to an already compiled program {}", this->id);

    // Metal 2.0 kernels (with named bindings, e.g. dfb::/tensor::/args::) are only legal on Metal 2.0 Programs
    if (kernel->is_metal2_kernel()) {
        TT_FATAL(
            this->created_from_spec_,
            "Internal error: Metal 2.0 named bindings (dfb::/sem::/tensor::/args::) are only valid in a "
            "Metal 2.0 Program (created from a ProgramSpec).");
    }

    // Id is unique across all kernels on all core types
    KernelHandle id = this->num_kernels();
    uint32_t index = MetalContext::instance(context_id_).hal().get_programmable_core_type_index(programmable_core_type);

    auto new_kernel_core_type = kernel->get_kernel_programmable_core_type();
    auto new_kernel_processor_class = kernel->get_kernel_processor_class();

    std::set<CoreCoord> kernel_logical_cores = kernel->logical_cores();
    auto new_kernel_processor_set = get_kernel_processor_set(*kernel);
    for (size_t i = 0; i < this->num_kernels(); i++) {
        // Note, looks like id is program specific, and increments naturally as kernels are added.
        //  add_kernel -> id = num_kernels -> kernel is inserted -> next num_kernels() increments.
        std::shared_ptr<Kernel> check_kernel = this->get_kernel(i);
        auto check_kernel_core_type = check_kernel->get_kernel_programmable_core_type();
        auto check_kernel_processor_class = check_kernel->get_kernel_processor_class();
        if (check_kernel_core_type == new_kernel_core_type &&
            check_kernel_processor_class == new_kernel_processor_class &&
            (new_kernel_processor_set & get_kernel_processor_set(*check_kernel)).any()) {
            // Two kernels are using the same processor, need to check core ranges.
            std::set<CoreCoord> check_kernel_logical_cores = check_kernel->logical_cores();
            for (CoreCoord coreCoord : kernel_logical_cores) {
                TT_FATAL(
                    !check_kernel_logical_cores.contains(coreCoord),
                    "Core Overlap Between (\"{}\") and new kernel (\"{}\") at {}",
                    check_kernel->name(),
                    kernel->name(),
                    coreCoord.str());
            }
        }
    }

    kernels_[index].insert({id, kernel});
    kernel_groups_[index].resize(0);
    core_to_kernel_group_index_table_[index].clear();
    return id;
}

std::shared_ptr<Kernel> detail::ProgramImpl::get_kernel(KernelHandle kernel_id) const {
    // TT_ASSERT(kernel_id < this->kernels_.size(), "Expected Kernel with ID {} to be in Program {}", kernel_id,
    // this->id);
    //  find coretype based on kernel_id
    for (const auto& kernels : this->kernels_) {
        if (const auto it = kernels.find(kernel_id); it != kernels.end()) {
            return it->second;
        }
    }

    TT_ASSERT(false, "Did not find kernel id across all core types!");
    return nullptr;
}

// ============================================================================
// Metal 2.0 Name Registry Methods
// ============================================================================

void ProgramImpl::register_kernel_spec_name(const std::string& name, KernelHandle handle) {
    if (!metal2_registry_) {
        metal2_registry_ = Metal2NameRegistry{};
    }
    auto [it, inserted] = metal2_registry_->kernel_handles.try_emplace(name, handle);
    TT_FATAL(inserted, "Duplicate kernel spec name: {}", name);
}

void ProgramImpl::set_dfb_alias(uint32_t primary_id, uint32_t secondary_id) {
    TT_FATAL(
        primary_id < dataflow_buffers_.size(),
        "set_dfb_alias: primary DFB id {} has not been created yet (only {} DFBs exist). "
        "Both DFBs must be created via add_dataflow_buffer before aliasing.",
        primary_id,
        dataflow_buffers_.size());
    TT_FATAL(
        secondary_id < dataflow_buffers_.size(),
        "set_dfb_alias: secondary DFB id {} has not been created yet (only {} DFBs exist). "
        "Both DFBs must be created via add_dataflow_buffer before aliasing.",
        secondary_id,
        dataflow_buffers_.size());
    TT_FATAL(
        primary_id != secondary_id,
        "set_dfb_alias: cannot alias a DFB with itself. Primary and secondary DFB IDs must be different");

    auto& primary_dfb = dataflow_buffers_[primary_id];
    auto& secondary_dfb = dataflow_buffers_[secondary_id];

    TT_FATAL(
        !primary_dfb->alias_primary_id.has_value(),
        "set_dfb_alias: primary DFB id {} is already a secondary of DFB id {}. Alias chains are not allowed.",
        primary_id,
        primary_dfb->alias_primary_id.value());
    TT_FATAL(
        !secondary_dfb->alias_primary_id.has_value(),
        "set_dfb_alias: secondary DFB id {} is already aliased to primary DFB id {}.",
        secondary_id,
        secondary_dfb->alias_primary_id.value());

    dataflow_buffers_[primary_id]->alias_secondary_ids.push_back(secondary_id);
    dataflow_buffers_[secondary_id]->alias_primary_id = primary_id;
}

void ProgramImpl::register_dfb_spec_name(const std::string& name, uint32_t dfb_id) {
    if (!metal2_registry_) {
        metal2_registry_ = Metal2NameRegistry{};
    }
    auto [it, inserted] = metal2_registry_->dfb_handles.try_emplace(name, dfb_id);
    TT_FATAL(inserted, "Duplicate DFB spec name: {}", name);
}

void ProgramImpl::register_semaphore_spec_name(const std::string& name, uint32_t sem_id) {
    if (!metal2_registry_) {
        metal2_registry_ = Metal2NameRegistry{};
    }
    auto [it, inserted] = metal2_registry_->semaphore_handles.try_emplace(name, sem_id);
    TT_FATAL(inserted, "Duplicate semaphore spec name: {}", name);
}

KernelHandle ProgramImpl::get_kernel_handle(const std::string& name) const {
    TT_FATAL(metal2_registry_, "Metal 2.0 registry not initialized (program was not created from ProgramSpec)");
    auto it = metal2_registry_->kernel_handles.find(name);
    TT_FATAL(it != metal2_registry_->kernel_handles.end(), "Unknown kernel spec name: {}", name);
    return it->second;
}

uint32_t ProgramImpl::get_dfb_handle(const std::string& name) const {
    TT_FATAL(metal2_registry_, "Metal 2.0 registry not initialized (program was not created from ProgramSpec)");
    auto it = metal2_registry_->dfb_handles.find(name);
    TT_FATAL(it != metal2_registry_->dfb_handles.end(), "Unknown DFB spec name: {}", name);
    return it->second;
}

uint32_t ProgramImpl::get_semaphore_handle(const std::string& name) const {
    TT_FATAL(metal2_registry_, "Metal 2.0 registry not initialized (program was not created from ProgramSpec)");
    auto it = metal2_registry_->semaphore_handles.find(name);
    TT_FATAL(it != metal2_registry_->semaphore_handles.end(), "Unknown semaphore spec name: {}", name);
    return it->second;
}

void ProgramImpl::register_kernel_rta_schema(const std::string& name, const KernelRTASchema& schema) {
    if (!metal2_registry_) {
        metal2_registry_ = Metal2NameRegistry{};
    }
    auto [it, inserted] = metal2_registry_->kernel_rta_schemas.try_emplace(name, schema);
    TT_FATAL(inserted, "Duplicate kernel RTA schema for: {}", name);
}

const ProgramImpl::KernelRTASchema* ProgramImpl::get_kernel_rta_schema(const std::string& name) const {
    if (!metal2_registry_) {
        return nullptr;
    }
    auto it = metal2_registry_->kernel_rta_schemas.find(name);
    if (it == metal2_registry_->kernel_rta_schemas.end()) {
        return nullptr;
    }
    return &it->second;
}

std::vector<std::string> ProgramImpl::get_registered_kernel_names() const {
    std::vector<std::string> names;
    if (metal2_registry_) {
        names.reserve(metal2_registry_->kernel_handles.size());
        for (const auto& [name, handle] : metal2_registry_->kernel_handles) {
            names.push_back(name);
        }
    }
    return names;
}

void ProgramImpl::reserve_runtime_arg_buffers() {
    if (!metal2_registry_) {
        return;
    }

    for (const std::string& kernel_name : get_registered_kernel_names()) {
        const KernelRTASchema* schema = get_kernel_rta_schema(kernel_name);
        if (schema == nullptr) {
            continue;
        }

        std::shared_ptr<Kernel> kernel = get_kernel_by_spec_name(kernel_name);
        if (kernel == nullptr) {
            continue;
        }

        // CRTA word count is fully determined by ProgramSpec resolution:
        //   [ named | tensor bindings | scratchpads | common varargs ]
        // vararg_section_offset == named + bindings + scratchpads.
        const KernelCrtaLayout layout = kernel->get_crta_layout();
        const size_t crta_words =
            static_cast<size_t>(layout.vararg_section_offset) + schema->num_common_runtime_varargs;

        // Per-node RTAs: [ named | per-node tensor bindings | fabric connections | varargs ], with the vararg count
        // from the schema.
        const size_t rta_vararg_offset = kernel->get_rta_layout().vararg_section_offset;

        // Reserve unique RTAs first so set_common_runtime_args can validate against
        // max_runtime_args_per_core_ once CRTAs are installed.
        for (const CoreCoord& core : kernel->logical_cores()) {
            size_t vararg_words = 0;
            if (auto it = schema->num_runtime_varargs_per_node.find(core);
                it != schema->num_runtime_varargs_per_node.end()) {
                vararg_words = it->second;
            }
            const size_t rta_words = rta_vararg_offset + vararg_words;
            if (rta_words == 0) {
                continue;
            }
            // set_runtime_args may only allocate on the first call; skip if already sized
            // (e.g. Program::set_program_run_args ran earlier on a non-factory path).
            if (!kernel->runtime_args(core).empty()) {
                continue;
            }
            std::vector<uint32_t> zeros(rta_words, 0u);
            kernel->set_runtime_args(core, zeros);
        }
        // Fabric connection words are fixed at construction, so they do not depend on Program::set_program_run_args.
        kernel->write_fabric_connection_runtime_args();

        if (crta_words == 0) {
            continue;
        }
        // set_common_runtime_args may only be called once; Program::set_program_run_args overwrites in place after.
        if (!kernel->common_runtime_args().empty()) {
            continue;
        }
        std::vector<uint32_t> zeros(crta_words, 0u);
        kernel->set_common_runtime_args(zeros);
    }
}

std::vector<ProgramImpl::DeviceSpecificRuntimeArgs> ProgramImpl::device_specific_runtime_args(
    const distributed::MeshCoordinateRange& range) const {
    std::vector<DeviceSpecificRuntimeArgs> runs;
    for (const auto& kernels_of_core_type : this->kernels_) {
        for (const auto& [kernel_handle, kernel] : kernels_of_core_type) {
            for (const auto& handle : kernel->fabric_connection_binding_handles()) {
                for (const CoreCoord& node : kernel->logical_cores()) {
                    const std::vector<uint32_t>& own_words = handle.words_by_device.front().second.at(node);
                    DeviceSpecificRuntimeArgs run{
                        .kernel = kernel_handle,
                        .core = node,
                        .first_word = handle.rta_word,
                        .num_words = static_cast<uint32_t>(own_words.size())};
                    bool differs = false;
                    for (const auto& coord : range) {
                        const auto device = std::ranges::find(
                            handle.words_by_device, coord, [](const auto& entry) { return entry.first; });
                        TT_FATAL(
                            device != handle.words_by_device.end(),
                            "Program {} was not built to run on device {}",
                            this->id,
                            coord);
                        const std::vector<uint32_t>& words = device->second.at(node);
                        differs = differs || words != own_words;
                        run.values_in_range_order.insert(run.values_in_range_order.end(), words.begin(), words.end());
                    }
                    if (differs) {
                        runs.push_back(std::move(run));
                    }
                }
            }
        }
    }
    return runs;
}

void ProgramImpl::register_tensor_parameter(
    const std::string& name, const TensorSpec& spec, const TensorSpecRelaxations& relaxations) {
    if (!metal2_registry_) {
        metal2_registry_ = Metal2NameRegistry{};
    }
    auto [it, inserted] = metal2_registry_->tensor_parameter_layouts.try_emplace(
        name, Metal2NameRegistry::RegisteredTensorParameter{spec, relaxations});
    TT_FATAL(inserted, "Duplicate tensor parameter name: {}", name);
}

void ProgramImpl::register_sram_arena_parameter(
    const std::string& name,
    const experimental::SRAMArenaProperties& properties,
    const distributed::MeshDevice& device) {
    if (!metal2_registry_) {
        metal2_registry_ = Metal2NameRegistry{};
    }
    const auto [it, inserted] = metal2_registry_->sram_arena_parameters.try_emplace(
        name, RegisteredSRAMArenaParameter{properties, std::cref(device)});
    TT_FATAL(inserted, "Duplicate SRAM arena parameter name: {}", name);
}

const std::unordered_map<std::string, ProgramImpl::RegisteredSRAMArenaParameter>&
ProgramImpl::get_sram_arena_parameters() const {
    static const std::unordered_map<std::string, RegisteredSRAMArenaParameter> empty;
    return metal2_registry_ ? metal2_registry_->sram_arena_parameters : empty;
}

const TensorSpec* ProgramImpl::get_tensor_parameter_layout(const std::string& name) const {
    if (!metal2_registry_) {
        return nullptr;
    }
    auto it = metal2_registry_->tensor_parameter_layouts.find(name);
    if (it == metal2_registry_->tensor_parameter_layouts.end()) {
        return nullptr;
    }
    return &it->second.spec;
}

TensorSpecRelaxations ProgramImpl::get_tensor_parameter_relaxations(const std::string& name) const {
    if (!metal2_registry_) {
        return {};
    }
    auto it = metal2_registry_->tensor_parameter_layouts.find(name);
    if (it == metal2_registry_->tensor_parameter_layouts.end()) {
        return {};
    }
    return it->second.relaxations;
}

std::vector<std::string> ProgramImpl::get_registered_tensor_parameter_names() const {
    std::vector<std::string> names;
    if (metal2_registry_) {
        names.reserve(metal2_registry_->tensor_parameter_layouts.size());
        for (const auto& [name, entry] : metal2_registry_->tensor_parameter_layouts) {
            names.push_back(name);
        }
    }
    return names;
}

void ProgramImpl::register_global_semaphore_parameter(const std::string& name, const distributed::MeshDevice& device) {
    if (!metal2_registry_) {
        metal2_registry_ = Metal2NameRegistry{};
    }
    const auto [it, inserted] = metal2_registry_->global_semaphore_parameters.try_emplace(name, &device);
    TT_FATAL(inserted, "Duplicate GlobalSemaphore parameter name: {}", name);
}

const distributed::MeshDevice* ProgramImpl::get_global_semaphore_parameter_device(const std::string& name) const {
    if (!metal2_registry_) {
        return nullptr;
    }
    auto it = metal2_registry_->global_semaphore_parameters.find(name);
    return it == metal2_registry_->global_semaphore_parameters.end() ? nullptr : it->second;
}

std::vector<std::string> ProgramImpl::get_registered_global_semaphore_parameter_names() const {
    std::vector<std::string> names;
    if (metal2_registry_) {
        names.reserve(metal2_registry_->global_semaphore_parameters.size());
        for (const auto& [name, device] : metal2_registry_->global_semaphore_parameters) {
            names.push_back(name);
        }
    }
    return names;
}

void ProgramImpl::register_mesh_socket_parameter(
    const std::string& name, const distributed::MeshDevice& device, const distributed::MeshCoordinateRange& devices) {
    if (!metal2_registry_) {
        metal2_registry_ = Metal2NameRegistry{};
    }
    const auto [it, inserted] = metal2_registry_->mesh_socket_parameters.try_emplace(
        name, RegisteredMeshSocketParameter{.device = &device, .devices = devices});
    TT_FATAL(inserted, "Duplicate MeshSocket parameter name: {}", name);
}

const ProgramImpl::RegisteredMeshSocketParameter* ProgramImpl::get_mesh_socket_parameter(
    const std::string& name) const {
    if (!metal2_registry_) {
        return nullptr;
    }
    auto it = metal2_registry_->mesh_socket_parameters.find(name);
    return it == metal2_registry_->mesh_socket_parameters.end() ? nullptr : &it->second;
}

std::vector<std::string> ProgramImpl::get_registered_mesh_socket_parameter_names() const {
    std::vector<std::string> names;
    if (metal2_registry_) {
        names.reserve(metal2_registry_->mesh_socket_parameters.size());
        for (const auto& [name, parameter] : metal2_registry_->mesh_socket_parameters) {
            names.push_back(name);
        }
    }
    return names;
}

detail::BoundTensorFootprint detail::make_bound_tensor_footprint(const MeshTensor& tensor) {
    const auto& mesh_buffer = tensor.mesh_buffer();
    return BoundTensorFootprint{
        .buffer_type = mesh_buffer.device_local_config().buffer_type,
        .address = mesh_buffer.address(),
        .size_per_bank = mesh_buffer.get_reference_buffer()->aligned_size_per_bank(),
        .buffer_id = mesh_buffer.unique_id()};
}

void ProgramImpl::set_bound_tensor_footprint(const std::string& name, const detail::BoundTensorFootprint& footprint) {
    if (!metal2_registry_) {
        return;
    }
    auto it = metal2_registry_->tensor_parameter_layouts.find(name);
    if (it != metal2_registry_->tensor_parameter_layouts.end()) {
        it->second.bound = footprint;
    }
}

const detail::BoundTensorFootprint* ProgramImpl::get_bound_tensor_footprint(const std::string& name) const {
    if (!metal2_registry_) {
        return nullptr;
    }
    auto it = metal2_registry_->tensor_parameter_layouts.find(name);
    if (it == metal2_registry_->tensor_parameter_layouts.end() || !it->second.bound.has_value()) {
        return nullptr;
    }
    return &*it->second.bound;
}

void ProgramImpl::register_dfb_storage_binding(DFBStorageBinding binding) {
    if (!metal2_registry_) {
        metal2_registry_ = Metal2NameRegistry{};
    }
    metal2_registry_->dfb_storage_bindings.push_back(std::move(binding));
}

const std::vector<ProgramImpl::DFBStorageBinding>& ProgramImpl::get_dfb_storage_bindings() const {
    static const std::vector<DFBStorageBinding> empty;
    if (!metal2_registry_) {
        return empty;
    }
    return metal2_registry_->dfb_storage_bindings;
}
// ============================================================================

std::vector<detail::KernelMeta> experimental::collect_kernel_meta(
    const Program& program, distributed::MeshDevice& mesh_device) {
    return program.impl().collect_kernel_meta(&mesh_device);
}

CoreRangeSet experimental::GetKernelCores(const Program& program) { return program.impl().tensix_kernel_cores(); }

CoreRangeSet ProgramImpl::tensix_kernel_cores() const {
    const uint32_t index =
        MetalContext::instance(context_id_).hal().get_programmable_core_type_index(HalProgrammableCoreType::TENSIX);
    CoreRangeSet cores;
    for (const auto& [handle, kernel] : kernels_.at(index)) {
        cores = cores.merge(kernel->core_range_set());
    }
    return cores;
}

std::vector<detail::KernelMeta> ProgramImpl::collect_kernel_meta(IDevice* device) const {
    std::vector<detail::KernelMeta> result;
    result.reserve(this->num_kernels());
    for (const auto& m : this->kernels_) {
        for (const auto& [id, kernel] : m) {
            result.push_back(kernel->meta(device));
        }
    }
    return result;
}

KernelGroup::KernelGroup(
    const detail::ProgramImpl& program,
    uint32_t programmable_core_type_index,
    std::vector<KernelHandle> kernel_ids,
    uint64_t local_cb_mask,
    uint32_t num_local_dfbs,
    uint32_t min_remote_cb_start_index,
    const CoreRangeSet& new_ranges,
    const dev_msgs::Factory& dev_msgs_factory) :
    programmable_core_type_index(programmable_core_type_index),
    context_id_(program.get_context_id()),

    kernel_ids(std::move(kernel_ids)),
    launch_msg(dev_msgs_factory.create<dev_msgs::launch_msg_t>()),
    go_msg(dev_msgs_factory.create<dev_msgs::go_msg_t>()),
    num_local_dfbs(num_local_dfbs) {
    this->core_ranges = this->core_ranges.merge(new_ranges);

    auto kernel_config = this->launch_msg.view().kernel_config();
    kernel_config.brisc_noc_mode() = NOC_MODE::DM_DEDICATED_NOC;

    // Slow dispatch uses fixed addresses for the kernel config, configured here statically
    // Fast dispatch kernel config management happens under the CQ and will re-program the base
    const auto& hal = MetalContext::instance(context_id_).hal();
    for (uint32_t index = 0; index < hal.get_programmable_core_type_count(); index++) {
        kernel_config.kernel_config_base()[index] =
            hal.get_dev_addr(hal.get_programmable_core_type(index), HalL1MemAddrType::KERNEL_CONFIG);
    }

    std::set<NOC_MODE> noc_modes;
    bool brisc_specifies_noc = false;
    for (auto kernel_id : this->kernel_ids) {
        const auto kernel = program.get_kernel(kernel_id);
        auto num_binaries = kernel->expected_num_binaries();
        for (uint32_t i = 0; i < num_binaries; i++) {
            std::vector<uint32_t> processor_indices = kernel->get_processor_indices_for_binary(i);
            for (uint32_t processor_index : processor_indices) {
                kernel_config.watcher_kernel_ids()[processor_index] = kernel->get_watcher_kernel_id();
                kernel_config.enables() |= 1u << processor_index;
            }
        }

        // Dynamic NOC assignment is only supported on certain core types
        const bool is_tensix_core =
            hal.get_programmable_core_type(programmable_core_type_index) == HalProgrammableCoreType::TENSIX;
        const bool is_supported_eth_core =
            hal.get_programmable_core_type(programmable_core_type_index) == HalProgrammableCoreType::ACTIVE_ETH &&
            !hal.get_eth_fw_is_cooperative();
        if (is_tensix_core || is_supported_eth_core) {
            std::visit(
                [&](auto&& arg) {
                    using T = std::decay_t<decltype(arg)>;
                    if constexpr (std::is_same_v<T, DataMovementConfig> || std::is_same_v<T, EthernetConfig>) {
                        // The code below sets the brisc_noc_id for use by the device firmware
                        // Use 0 if neither brisc nor ncrisc specify a noc
                        if (kernel->get_kernel_processor_type(0) ==
                            ttsl::as_underlying_type<DataMovementProcessor>(DataMovementProcessor::RISCV_0)) {
                            noc_modes.insert(arg.noc_mode);
                            // Use brisc's noc if brisc specifies a noc
                            kernel_config.brisc_noc_id() = arg.noc;
                            brisc_specifies_noc = true;
                            // if noc mode is already set to DM_DYNAMIC_NOC then we can't change back to
                            // DM_DEDICATED_NOC
                            if (arg.noc_mode == NOC_MODE::DM_DYNAMIC_NOC) {
                                kernel_config.brisc_noc_mode() = NOC_MODE::DM_DYNAMIC_NOC;
                            }
                        } else if (
                            kernel->get_kernel_processor_type(0) ==
                            ttsl::as_underlying_type<DataMovementProcessor>(DataMovementProcessor::RISCV_1)) {
                            noc_modes.insert(arg.noc_mode);
                            // Use 1-ncrisc's noc (the other noc) unless brisc specifies a noc: the two agree
                            // except when both kernels share one dedicated noc, where brisc's is the one in use
                            if (!brisc_specifies_noc) {
                                kernel_config.brisc_noc_id() = 1 - arg.noc;
                            }
                            // if noc mode is already set to DM_DYNAMIC_NOC then we can't change back to
                            // DM_DEDICATED_NOC
                            if (arg.noc_mode == NOC_MODE::DM_DYNAMIC_NOC) {
                                kernel_config.brisc_noc_mode() = NOC_MODE::DM_DYNAMIC_NOC;
                            }
                        }
                    }
                },
                kernel->config());
        }

        // Quasar: set per-processor num_sw_threads and kernel_thread_id for dm/runtime access
        if (auto* qk = dynamic_cast<experimental::quasar::QuasarDataMovementKernel*>(kernel.get())) {
            auto config = std::get<experimental::quasar::QuasarDataMovementConfig>(qk->config());
            const auto& dm_cores = qk->get_dm_processors();
            for (uint32_t thread_idx = 0; thread_idx < dm_cores.size(); thread_idx++) {
                uint32_t processor_index = hal.get_processor_index(
                    hal.get_programmable_core_type(programmable_core_type_index),
                    HalProcessorClassType::DM,
                    qk->get_kernel_processor_type(static_cast<int>(thread_idx)));
                kernel_config.num_sw_threads()[processor_index] = config.num_threads_per_cluster;
                kernel_config.kernel_thread_id()[processor_index] = thread_idx;
            }
        } else if (auto* dk = dynamic_cast<experimental::quasar::DispatchEngineKernel*>(kernel.get())) {
            // A dispatch-engine kernel is one thread on one DM. Left at 0, get_num_threads() would make
            // thread-partitioned device code (PrefetcherPipe::owns_receiver) divide by zero.
            const uint32_t processor_index = hal.get_processor_index(
                hal.get_programmable_core_type(programmable_core_type_index),
                HalProcessorClassType::DM,
                dk->get_kernel_processor_type(0));
            kernel_config.num_sw_threads()[processor_index] = 1;
            kernel_config.kernel_thread_id()[processor_index] = 0;
        }
        // Quasar: set per-processor num_sw_threads and kernel_thread_id for trisc/runtime access
        if (auto* qk = dynamic_cast<experimental::quasar::QuasarComputeKernel*>(kernel.get())) {
            auto config = std::get<experimental::quasar::QuasarComputeConfig>(qk->config());
            const auto& compute_cores = qk->get_compute_processors();
            // Track which NEOs have been used to ensure we don't use the same NEO multiple times

            // Every trisc core in a single NEO/Tensix engine shares the same num_sw_threads and kernel_thread_id
            std::set<uint32_t> neo_indices_set;
            for (auto compute_core : compute_cores) {
                switch (compute_core) {
                    case experimental::quasar::QuasarComputeProcessor::NEO_0_COMPUTE_0:
                    case experimental::quasar::QuasarComputeProcessor::NEO_0_COMPUTE_1:
                    case experimental::quasar::QuasarComputeProcessor::NEO_0_COMPUTE_2:
                    case experimental::quasar::QuasarComputeProcessor::NEO_0_COMPUTE_3:
                        neo_indices_set.insert(0);
                        break;
                    case experimental::quasar::QuasarComputeProcessor::NEO_1_COMPUTE_0:
                    case experimental::quasar::QuasarComputeProcessor::NEO_1_COMPUTE_1:
                    case experimental::quasar::QuasarComputeProcessor::NEO_1_COMPUTE_2:
                    case experimental::quasar::QuasarComputeProcessor::NEO_1_COMPUTE_3:
                        neo_indices_set.insert(1);
                        break;
                    case experimental::quasar::QuasarComputeProcessor::NEO_2_COMPUTE_0:
                    case experimental::quasar::QuasarComputeProcessor::NEO_2_COMPUTE_1:
                    case experimental::quasar::QuasarComputeProcessor::NEO_2_COMPUTE_2:
                    case experimental::quasar::QuasarComputeProcessor::NEO_2_COMPUTE_3:
                        neo_indices_set.insert(2);
                        break;
                    case experimental::quasar::QuasarComputeProcessor::NEO_3_COMPUTE_0:
                    case experimental::quasar::QuasarComputeProcessor::NEO_3_COMPUTE_1:
                    case experimental::quasar::QuasarComputeProcessor::NEO_3_COMPUTE_2:
                    case experimental::quasar::QuasarComputeProcessor::NEO_3_COMPUTE_3:
                        neo_indices_set.insert(3);
                        break;
                }
            }
            std::vector<uint32_t> neo_indices_used(neo_indices_set.begin(), neo_indices_set.end());
            TT_ASSERT(
                neo_indices_used.size() == config.num_threads_per_cluster,
                "Number of NEOs used must match number of threads per cluster");
            // Now that we know which NEOs have been used, we can set the num_sw_threads and kernel_thread_id for each
            // Tensix engine
            for (uint32_t thread_idx = 0; thread_idx < config.num_threads_per_cluster; thread_idx++) {
                uint32_t neo_id = neo_indices_used[thread_idx];
                // First set of indices are used for DM cores, second set are used for Tensix engines
                uint32_t config_index = experimental::quasar::QUASAR_NUM_DM_CORES_PER_CLUSTER + neo_id;
                kernel_config.num_sw_threads()[config_index] = config.num_threads_per_cluster;
                kernel_config.kernel_thread_id()[config_index] = thread_idx;
            }
        }
    }
    TT_FATAL(noc_modes.size() <= 1, "KernelGroup must have the same noc mode for all kernels");

    kernel_config.exit_erisc_kernel() = false;
    kernel_config.reload_table_addr() = program.get_reload_table_addr(this->core_ranges);
    kernel_config.local_cb_mask() = local_cb_mask;
    kernel_config.min_remote_cb_start_index() = min_remote_cb_start_index;
    this->go_msg.view().signal() = dev_msgs::RUN_MSG_GO;
}

CoreType KernelGroup::get_core_type() const {
    return MetalContext::instance(context_id_).hal().get_core_type(this->programmable_core_type_index);
};

std::vector<std::shared_ptr<KernelGroup>>& detail::ProgramImpl::get_kernel_groups(
    uint32_t programmable_core_type_index) {
    update_kernel_groups(programmable_core_type_index);
    return kernel_groups_[programmable_core_type_index];
}

std::unordered_map<KernelHandle, std::shared_ptr<Kernel>>& detail::ProgramImpl::get_kernels(
    uint32_t programmable_core_type_index) {
    return this->kernels_.at(programmable_core_type_index);
}

KernelGroup* detail::ProgramImpl::kernels_on_core(const CoreCoord& core, uint32_t programmable_core_type_index) {
    update_kernel_groups(programmable_core_type_index);
    if (core.x >= grid_extent_[programmable_core_type_index].x ||
        core.y >= grid_extent_[programmable_core_type_index].y) {
        return nullptr;
    }
    uint8_t index = core_to_kernel_group_index_table_[programmable_core_type_index].at(
        (core.y * grid_extent_[programmable_core_type_index].x) + core.x);
    return (index == core_to_kernel_group_invalid_index) ? nullptr
                                                         : kernel_groups_[programmable_core_type_index].at(index).get();
}

void detail::ProgramImpl::update_kernel_groups(uint32_t programmable_core_type_index) {
    if (core_to_kernel_group_index_table_[programmable_core_type_index].empty()) {
        // Get the extent of the kernels in x, y
        CoreCoord base = {std::numeric_limits<decltype(base.x)>::max(), std::numeric_limits<decltype(base.y)>::max()};
        grid_extent_[programmable_core_type_index] = {0, 0};
        const auto& handle_to_kernel = kernels_[programmable_core_type_index];
        for (const auto& [id, kernel] : handle_to_kernel) {
            for (auto core : kernel->logical_cores()) {
                grid_extent_[programmable_core_type_index].x =
                    std::max(core.x, grid_extent_[programmable_core_type_index].x);
                grid_extent_[programmable_core_type_index].y =
                    std::max(core.y, grid_extent_[programmable_core_type_index].y);
                base.x = std::min(core.x, base.x);
                base.y = std::min(core.y, base.y);
            }
        }
        grid_extent_[programmable_core_type_index].x++;
        grid_extent_[programmable_core_type_index].y++;

        // grid maps cores to sets-of-kernels running on that core
        size_t grid_size = grid_extent_[programmable_core_type_index].x * grid_extent_[programmable_core_type_index].y;
        std::vector<bool> valid(grid_size, false);
        std::vector<std::set<KernelHandle>> grid(grid_size);
        for (const auto& [id, kernel] : handle_to_kernel) {
            for (auto core : kernel->logical_cores()) {
                int core_index = (core.y * grid_extent_[programmable_core_type_index].x) + core.x;
                valid[core_index] = true;
                grid[core_index].insert(id);
            }
        }

        // Flip the mapping to get sets-of-kernels to cores
        std::map<std::set<KernelHandle>, std::set<CoreRange>> map;
        for (auto y = base.y; y < grid_extent_[programmable_core_type_index].y; y++) {
            for (auto x = base.x; x < grid_extent_[programmable_core_type_index].x; x++) {
                int index = (y * grid_extent_[programmable_core_type_index].x) + x;
                if (valid[index]) {
                    // grid is not used any more. Avoid copy construction by moving.
                    auto [it, inserted] = map.try_emplace(std::move(grid[index]));
                    it->second.insert(CoreRange({x, y}, {x, y}));
                }
            }
        }

        // Build the list of KernelGroups with merged core range sets from the
        // mapping of sets-of-kernels to cores
        TT_ASSERT(map.size() < core_to_kernel_group_invalid_index);
        kernel_groups_.reserve(map.size());
        int index = 0;
        core_to_kernel_group_index_table_[programmable_core_type_index].resize(
            grid_extent_[programmable_core_type_index].x * grid_extent_[programmable_core_type_index].y,
            core_to_kernel_group_invalid_index);
        const auto& hal = MetalContext::instance(context_id_).hal();
        for (auto& [kernels, cores] : map) {
            // Start inclusive, max exclusive
            uint32_t max_local_cb_end_index = 0;
            uint32_t min_remote_cb_start_index = max_dfbs_;
            uint64_t local_cb_mask = 0;
            uint32_t num_dfbs = 0;

            // Map from core X,Y back to the unique KernelGroup
            for (CoreRange range : cores) {
                bool logged_noncontiguous = false;
                for (auto y = range.start_coord.y; y <= range.end_coord.y; y++) {
                    for (auto x = range.start_coord.x; x <= range.end_coord.x; x++) {
                        core_to_kernel_group_index_table_[programmable_core_type_index]
                                                         [(y * grid_extent_[programmable_core_type_index].x) + x] =
                                                             index;

                        if (not hal.get_supports_cbs(programmable_core_type_index)) {
                            continue;
                        }
                        auto core = CoreCoord({x, y});
                        auto local_val = per_core_local_cb_indices_.find(core);
                        if (local_val != per_core_local_cb_indices_.end() && local_val->second.any()) {
                            uint64_t used_cbs = local_val->second.to_ullong();
                            local_cb_mask |= used_cbs;
                            uint32_t calculated_index =
                                cb_mask_width_ - static_cast<uint32_t>(__builtin_clzll(used_cbs));
                            max_local_cb_end_index = std::max(max_local_cb_end_index, calculated_index);
                            if (!logged_noncontiguous) {
                                // Zeroes out the contiguous run of set bits starting at zero. Anything remaining is
                                // above a zero bit.
                                uint64_t non_contiguous_cbs = used_cbs & (used_cbs + 1);
                                if (non_contiguous_cbs) {
                                    // ~used_cbs is always nonzero, because otherwise all CBs are in use and therefore
                                    // contiguous.
                                    uint32_t first_unused_index = static_cast<uint32_t>(__builtin_ctzll(~used_cbs));
                                    std::string kernels_str;
                                    for (auto id : kernels) {
                                        std::shared_ptr<Kernel> kernel = handle_to_kernel.at(id);
                                        if (!kernels_str.empty()) {
                                            kernels_str += ", ";
                                        }
                                        kernels_str += kernel->kernel_source().name();
                                    }

                                    static std::mutex m;
                                    std::lock_guard lock(m);
                                    // Keep track of which programs have been logged to avoid spamming the log. This is
                                    // particularly important for mesh devices.
                                    static std::set<std::tuple<uint64_t, uint32_t, std::string>> logged;
                                    auto cb_tuple =
                                        std::make_tuple(non_contiguous_cbs, first_unused_index, kernels_str);

                                    if (!logged.contains(cb_tuple)) {
                                        logged.insert(cb_tuple);
                                        // This code should be modified to log the core type index if it isn't obvious.
                                        TT_ASSERT(
                                            programmable_core_type_index ==
                                            MetalContext::instance(context_id_)
                                                .hal()
                                                .get_programmable_core_type_index(HalProgrammableCoreType::TENSIX));

                                        std::string cb_ids;
                                        for (uint32_t i = 0; i < max_dfbs_; i++) {
                                            if (non_contiguous_cbs & (1ULL << i)) {
                                                if (!cb_ids.empty()) {
                                                    cb_ids += ",";
                                                }
                                                cb_ids += std::to_string(i);
                                            }
                                        }
                                        log_debug(
                                            tt::LogMetal,
                                            "Circular buffer indices are not contiguous starting at 0. This will hurt "
                                            "dispatch performance. Non-contiguous indices: {}. "
                                            "First unused index: {}. Kernels: {}",
                                            cb_ids,
                                            first_unused_index,
                                            kernels_str);
                                    }
                                    logged_noncontiguous = true;
                                }
                            }
                        }
                        auto remote_val = per_core_remote_cb_indices_.find(core);
                        if (remote_val != per_core_remote_cb_indices_.end() && remote_val->second.any()) {
                            min_remote_cb_start_index = std::min(
                                min_remote_cb_start_index,
                                static_cast<uint32_t>(__builtin_ctzll(remote_val->second.to_ullong())));
                        }

                        if (not hal.get_supports_dfbs(programmable_core_type_index)) {
                            continue;
                        }
                        auto local_dfb_val = per_core_num_dfbs_.find(core);
                        if (local_dfb_val != per_core_num_dfbs_.end()) {
                            num_dfbs = local_dfb_val->second;
                        }
                    }
                }
            }
            TT_FATAL(
                max_local_cb_end_index <= min_remote_cb_start_index,
                "Circular buffer indices overlap for KernelGroup {} on programmable core type {}. Local end index {}, "
                "Remote start index {}",
                index,
                programmable_core_type_index,
                max_local_cb_end_index,
                min_remote_cb_start_index);
            TT_FATAL(
                !(local_cb_mask != 0 && num_dfbs != 0),
                "Cannot use both circular buffers and dataflow buffers on the same core. "
                "local_cb_mask: {}, num_dfbs: {}",
                local_cb_mask,
                num_dfbs);
            std::vector<KernelHandle> kernel_ids(kernels.begin(), kernels.end());
            // Sort kernel ids by processor index, so loops over this array will be in processor order
            std::sort(kernel_ids.begin(), kernel_ids.end(), [&](KernelHandle a, KernelHandle b) {
                auto ka = handle_to_kernel.at(a);
                auto kb = handle_to_kernel.at(b);
                auto idx_a = hal.get_processor_index(
                    hal.get_programmable_core_type(programmable_core_type_index),
                    ka->get_kernel_processor_class(),
                    ka->get_kernel_processor_type(0));
                auto idx_b = hal.get_processor_index(
                    hal.get_programmable_core_type(programmable_core_type_index),
                    kb->get_kernel_processor_class(),
                    kb->get_kernel_processor_type(0));
                return idx_a < idx_b;
            });
            kernel_groups_[programmable_core_type_index].push_back(std::make_shared<KernelGroup>(
                *this,
                programmable_core_type_index,
                std::move(kernel_ids),
                local_cb_mask,
                num_dfbs,
                min_remote_cb_start_index,
                cores,
                hal.get_dev_msgs_factory(hal.get_programmable_core_type(programmable_core_type_index))));
            index++;
        }
        for (const auto& kg : kernel_groups_[programmable_core_type_index]) {
            RecordKernelGroup(
                this->get_context_id(), *this, hal.get_programmable_core_type(programmable_core_type_index), *kg);
        }
    }
}

CBHandle detail::ProgramImpl::add_circular_buffer_(const std::shared_ptr<CircularBufferImpl>& circular_buffer) {
    // Metal 2.0 programs use DataflowBuffers, never legacy circular buffers.
    TT_FATAL(
        !this->created_from_spec_,
        "Cannot add a legacy circular buffer to a Metal 2.0 Program; "
        "Metal 2.0 Programs use DataflowBuffers, and cannot be modified after construction.");

    // The deserialization constructor sets these sets independently, so local and remote are not
    // guaranteed to be subsets of buffer_indices; all three index the per-core bitsets below.
    const CircularBufferConfig& config = circular_buffer->config();
    for (const auto* indices :
         {&config.buffer_indices(), &config.local_buffer_indices(), &config.remote_buffer_indices()}) {
        for (uint32_t buffer_index : *indices) {
            if (buffer_index >= max_dfbs_) {
                TT_THROW(
                    "Buffer index ({}) exceeds max number of circular buffers per core ({})", buffer_index, max_dfbs_);
            }
        }
    }

    // Globally allocated circular buffer do not invalidate allocation because their addresses are tracked by memory
    // allocator
    if (not circular_buffer->globally_allocated()) {
        this->invalidate_circular_buffer_allocation();
    } else {
        if (!cb_buffer_is_unbound(circular_buffer->config())) {
            circular_buffer->assign_global_address();
        }
        // invalidate_circular_buffer_allocation() would have done this; adding a buffer still means
        // the program has to be laid out again.
        this->compile_and_allocate_needed_ = true;
    }

    // Mark which buffer indices are being used on each core the circular buffer is used on
    for (const CoreRange& core_range : circular_buffer->core_ranges().ranges()) {
        for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
            for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                CoreCoord logical_core(x, y);
                std::bitset<NUM_CIRCULAR_BUFFERS>& cb_indices = this->per_core_cb_indices_[logical_core];
                std::bitset<NUM_CIRCULAR_BUFFERS>& local_cb_indices = this->per_core_local_cb_indices_[logical_core];
                std::bitset<NUM_CIRCULAR_BUFFERS>& remote_cb_indices = this->per_core_remote_cb_indices_[logical_core];
                auto add_buffer_indices = [&cb_indices](
                                              const std::unordered_set<uint8_t>& buffer_indices,
                                              std::bitset<NUM_CIRCULAR_BUFFERS>& target_cb_indices) {
                    for (uint32_t buffer_index : buffer_indices) {
                        if (cb_indices[buffer_index]) {
                            TT_THROW(
                                "Invalid circular buffer index: Cannot add circular buffer at index {}, another "
                                "circular "
                                "buffer already exists",
                                buffer_index);
                        }
                        cb_indices[buffer_index] = true;
                        target_cb_indices[buffer_index] = true;
                    }
                };
                add_buffer_indices(circular_buffer->config().local_buffer_indices(), local_cb_indices);
                add_buffer_indices(circular_buffer->config().remote_buffer_indices(), remote_cb_indices);
            }
        }
    }
    // A globally allocated CB does need l1 allocation
    if (!circular_buffer->globally_allocated()) {
        register_ephemeral_allocation(this->cb_allocation_metadata_, circular_buffer->core_ranges());
    }

    this->circular_buffers_.push_back(circular_buffer);
    this->circular_buffers_bound_ = false;
    this->circular_buffer_by_id_.insert({circular_buffer->id(), circular_buffer});
    return circular_buffer->id();
}

CBHandle detail::ProgramImpl::add_circular_buffer(
    const CoreRangeSet& core_range_set, const CircularBufferConfig& config) {
    TT_FATAL(this->compiled_.empty(), "Cannot add circular buffer to an already compiled program {}", this->id);
    TT_FATAL(
        this->dataflow_buffers_.empty(), "Cannot add circular buffer to a program that already has dataflow buffers");
    // Merge ranges to reduce the number of multicasts needed to initialize CBs.
    std::shared_ptr<CircularBufferImpl> circular_buffer =
        std::make_shared<CircularBufferImpl>(core_range_set.merge_ranges(), config);
    return add_circular_buffer_(circular_buffer);
}

CBHandle detail::ProgramImpl::add_circular_buffer(
    const CoreRangeSet& core_range_set,
    const CircularBufferConfig& config,
    const experimental::GlobalCircularBuffer& global_circular_buffer) {
    TT_FATAL(this->compiled_.empty(), "Cannot add circular buffer to an already compiled program {}", this->id);
    TT_FATAL(
        this->dataflow_buffers_.empty(), "Cannot add circular buffer to a program that already has dataflow buffers");
    TT_FATAL(
        this->per_core_cross_node_dfbs_.empty(),
        "Cannot add a GlobalCircularBuffer to a program that already has CrossNodeDFB participants. "
        "GlobalCircularBuffer and CrossNodeDFB are mutually exclusive within a program.");
    TT_FATAL(
        this->per_core_prefetcher_pipes_.empty(),
        "Cannot add a GlobalCircularBuffer to a program that already has PrefetcherPipe attachments. "
        "GlobalCircularBuffer and PrefetcherPipe are mutually exclusive within a program.");
    // Merge ranges to reduce the number of multicasts needed to initialize CBs.
    std::shared_ptr<CircularBufferImpl> circular_buffer =
        std::make_shared<CircularBufferImpl>(core_range_set.merge_ranges(), config, global_circular_buffer);
    return add_circular_buffer_(circular_buffer);
}

uint8_t detail::ProgramImpl::add_cross_node_dfb(experimental::CrossNodeDFB gdfb) {
    TT_FATAL(this->compiled_.empty(), "Cannot add CrossNodeDFB to an already compiled program {}", this->id);
    // Check mutual exclusion: GlobalCircularBuffer and CrossNodeDFB cannot coexist in the same program.
    for (const auto& [core, remote_bits] : per_core_remote_cb_indices_) {
        TT_FATAL(
            !remote_bits.any(),
            "Cannot add a CrossNodeDFB to a program that already has GlobalCircularBuffers. "
            "GlobalCircularBuffer and CrossNodeDFB are mutually exclusive within a program.");
    }

    TT_FATAL(
        next_cross_node_dfb_slot_ < std::numeric_limits<uint8_t>::max(),
        "CrossNodeDFB id would wrap uint8_t (ids are [0, 255))");
    const uint8_t remote_dfb_id = next_cross_node_dfb_slot_++;
    const CoreRangeSet& cores = gdfb.all_cores();

    // Host map is sparse: only cores in this topology get a record for remote_dfb_id.
    // Independent CrossNodeDFBs may introduce new cores without requiring nested topologies.
    for (const auto& core_range : cores.ranges()) {
        for (const auto& core : core_range) {
            auto& participants = per_core_cross_node_dfbs_[core];
            for (const auto& a : participants) {
                TT_FATAL(
                    a.remote_dfb_id != remote_dfb_id,
                    "CrossNodeDFB slot {} already has a participant on core {}",
                    remote_dfb_id,
                    core.str());
            }
            participants.push_back(
                {remote_dfb_id, gdfb.config_address(), gdfb.entry_size(), std::numeric_limits<uint8_t>::max()});
        }
    }
    cross_node_dfbs_.emplace(remote_dfb_id, std::move(gdfb));
    return remote_dfb_id;
}

const detail::ProgramImpl::PrefetcherPipeSlot& detail::ProgramImpl::get_prefetcher_pipe_slot(
    uint8_t prefetcher_pipe_id) const {
    TT_FATAL(
        prefetcher_pipe_id < prefetcher_pipe_slots_.size(),
        "PrefetcherPipe slot {} does not exist in program {} ({} slot(s))",
        prefetcher_pipe_id,
        this->id,
        prefetcher_pipe_slots_.size());
    return prefetcher_pipe_slots_[prefetcher_pipe_id];
}

uint8_t detail::ProgramImpl::reserve_prefetcher_pipe_slot(
    const CoreRangeSet& cores,
    const CoreRangeSet& receiver_cores,
    const CoreRangeSet& extra_cores,
    uint32_t ring_size,
    uint32_t entry_size,
    uint32_t num_credit_lanes) {
    TT_FATAL(this->compiled_.empty(), "Cannot add a PrefetcherPipe slot to an already compiled program {}", this->id);

    for (const auto& [core, remote_bits] : per_core_remote_cb_indices_) {
        TT_FATAL(
            !remote_bits.any(),
            "Cannot attach PrefetcherPipe to a program that already has GlobalCircularBuffers. "
            "GlobalCircularBuffer and PrefetcherPipe are mutually exclusive within a program.");
    }

    TT_FATAL(
        prefetcher_pipe_slots_.size() < std::numeric_limits<uint8_t>::max(),
        "PrefetcherPipe id would wrap uint8_t (ids are [0, 255); 0xFF is NO_PREFETCHER_PIPE)");

    TT_FATAL(cores.num_cores() > 0, "PrefetcherPipe slot requires a non-empty core set");
    TT_FATAL(
        cores.intersection(receiver_cores).num_cores() == receiver_cores.num_cores(),
        "PrefetcherPipe slot receiver cores must be a subset of the slot cores");
    TT_FATAL(
        cores.contains(extra_cores) && !extra_cores.intersects(receiver_cores),
        "PrefetcherPipe slot extra cores {} must be a subset of the slot cores {} and disjoint from its receiver cores "
        "{}",
        extra_cores.str(),
        cores.str(),
        receiver_cores.str());

    const uint32_t l1_alignment = MetalContext::instance(this->get_context_id()).hal().get_alignment(HalMemType::L1);
    TT_FATAL(entry_size > 0, "PrefetcherPipe entry_size must be > 0");
    TT_FATAL(
        entry_size % l1_alignment == 0,
        "PrefetcherPipe entry_size {} must be a multiple of L1_ALIGNMENT {}",
        entry_size,
        l1_alignment);
    TT_FATAL(
        entry_size <= ring_size, "PrefetcherPipe entry_size {} must not exceed ring_size {}", entry_size, ring_size);

    TT_FATAL(num_credit_lanes >= 1, "PrefetcherPipe slot num_credit_lanes must be >= 1");
    if (receiver_cores.num_cores() == 0) {
        TT_FATAL(
            num_credit_lanes == 1, "PrefetcherPipe sender-only slot cannot declare {} credit lanes", num_credit_lanes);
    }
    // Lane mode needs an exact, P-divisible entry ring (lane_capacity_units asserts the same on
    // device). Checked again against the live pipe at bind, where the lane capacity is known.
    if (num_credit_lanes > 1) {
        TT_FATAL(
            ring_size % entry_size == 0,
            "PrefetcherPipe with {} credit lanes requires entry_size {} to divide ring_size {}",
            num_credit_lanes,
            entry_size,
            ring_size);
        TT_FATAL(
            (ring_size / entry_size) % num_credit_lanes == 0,
            "PrefetcherPipe ring holds {} entries of {} bytes, which is not a multiple of {} credit lanes",
            ring_size / entry_size,
            entry_size,
            num_credit_lanes);
    }

    const uint8_t prefetcher_pipe_id = static_cast<uint8_t>(prefetcher_pipe_slots_.size());
    for (const auto& core_range : cores.ranges()) {
        for (const auto& core : core_range) {
            auto& participants = per_core_prefetcher_pipes_[core];
            for (const auto& a : participants) {
                TT_FATAL(
                    a.prefetcher_pipe_id != prefetcher_pipe_id,
                    "PrefetcherPipe slot {} already has a participant on core {}",
                    prefetcher_pipe_id,
                    core.str());
            }
            participants.push_back(
                {.prefetcher_pipe_id = prefetcher_pipe_id,
                 .config_page_addr = 0,
                 .entry_size = entry_size,
                 .relay_dfb_id = std::numeric_limits<uint8_t>::max(),
                 .pipe_identity = experimental::PrefetcherPipeIdentity{0},
                 .num_credit_lanes = 1});
        }
    }
    prefetcher_pipe_slots_.push_back(
        {.cores = cores,
         .receiver_cores = receiver_cores,
         .extra_cores = extra_cores,
         .ring_size = ring_size,
         .entry_size = entry_size,
         .num_credit_lanes = num_credit_lanes,
         .relay_dfb_host_id = std::nullopt});
    return prefetcher_pipe_id;
}

void detail::ProgramImpl::check_prefetcher_pipe_slot_bind(
    uint8_t prefetcher_pipe_id,
    const CoreRangeSet& cores,
    const experimental::PrefetcherPipeImpl& prefetcher_pipe,
    experimental::PrefetcherPipeIdentity replaced,
    PrefetcherPipeBindPreflight& preflight) const {
    const PrefetcherPipeSlot& slot = get_prefetcher_pipe_slot(prefetcher_pipe_id);
    TT_FATAL(cores.num_cores() > 0, "PrefetcherPipe slot {} bind requires a non-empty core set", prefetcher_pipe_id);
    TT_FATAL(
        slot.cores.intersection(cores).num_cores() == cores.num_cores(),
        "PrefetcherPipe slot {} bind cores {} must be a subset of the slot cores {}",
        prefetcher_pipe_id,
        cores.str(),
        slot.cores.str());

    // The pipe must cover every bound core, and the slot's declared roles must be the pipe's.
    const CoreRangeSet& all_cores = prefetcher_pipe.all_cores();
    TT_FATAL(
        all_cores.intersection(cores).num_cores() == cores.num_cores(),
        "PrefetcherPipe slot bind cores must be a subset of the pipe's sender and receiver cores");
    TT_FATAL(
        prefetcher_pipe.ring_size() == slot.ring_size,
        "PrefetcherPipe slot {} was built for ring_size {} but the bound pipe has ring_size {}",
        prefetcher_pipe_id,
        slot.ring_size,
        prefetcher_pipe.ring_size());

    const CoreRangeSet& sender_cores = prefetcher_pipe.sender_cores();
    const uint32_t attached_sender_count = sender_cores.intersection(cores).num_cores();
    TT_FATAL(
        attached_sender_count == 0 || attached_sender_count == sender_cores.num_cores(),
        "A Program cannot bind a subset of a PrefetcherPipe's sender cores: bound {} of {} senders",
        attached_sender_count,
        sender_cores.num_cores());

    const CoreRangeSet& receiver_cores = prefetcher_pipe.receiver_cores();
    const uint32_t attached_receiver_count = receiver_cores.intersection(cores).num_cores();
    TT_FATAL(
        attached_receiver_count == 0 || attached_receiver_count == receiver_cores.num_cores(),
        "A Program cannot bind a subset of a PrefetcherPipe's receiver cores: bound {} of {} receivers",
        attached_receiver_count,
        receiver_cores.num_cores());
    {
        const CoreRangeSet pipe_receivers_here = receiver_cores.intersection(cores);
        const CoreRangeSet slot_receivers_here = slot.receiver_cores.intersection(cores);
        TT_FATAL(
            pipe_receivers_here.num_cores() == slot_receivers_here.num_cores() &&
                pipe_receivers_here.intersection(slot_receivers_here).num_cores() == slot_receivers_here.num_cores(),
            "PrefetcherPipe slot {} declares receiver cores {} on the bound cores, but the pipe's receivers there "
            "are {}",
            prefetcher_pipe_id,
            slot_receivers_here.str(),
            pipe_receivers_here.str());
    }

    // Sticky: a core binds one pipe object, until a pipe with the same binding key replaces it.
    for (const CoreCoord& core : corerange_to_cores(cores)) {
        const auto& participants = per_core_prefetcher_pipes_.at(core);
        auto participant = std::find_if(participants.begin(), participants.end(), [prefetcher_pipe_id](const auto& a) {
            return a.prefetcher_pipe_id == prefetcher_pipe_id;
        });
        TT_FATAL(
            participant != participants.end(),
            "Internal error: PrefetcherPipe slot {} missing on core {}",
            prefetcher_pipe_id,
            core.str());
        TT_FATAL(
            !participant->is_bound() || participant->pipe_identity == prefetcher_pipe.identity() ||
                participant->pipe_identity == replaced,
            "PrefetcherPipe slot {} on core {} is already bound to a different PrefetcherPipe object; a Program "
            "binds one pipe per slot, or one that replaces it at the same addresses with the same geometry",
            prefetcher_pipe_id,
            core.str());
        auto [claimed, first_claim] = preflight.claimed.try_emplace({prefetcher_pipe_id, core}, &prefetcher_pipe);
        TT_FATAL(
            first_claim || claimed->second == &prefetcher_pipe,
            "PrefetcherPipe slot {} on core {} is claimed by two different PrefetcherPipe objects in one "
            "Program::set_program_run_args; every node hosts one pipe per slot (two pipes carved with the same "
            "sender node cannot share a sender kernel)",
            prefetcher_pipe_id,
            core.str());
    }

    // The pipe's credit lanes were fixed when it was carved. Receivers bound here must consume it
    // with that many threads, and lane mode needs an exact, P-divisible entry ring at this slot's
    // entry size (a sender-only bind with a non-dividing entry size would otherwise assert on
    // device).
    if (attached_receiver_count != 0) {
        TT_FATAL(
            slot.num_credit_lanes == prefetcher_pipe.num_credit_lanes(),
            "PrefetcherPipe slot {} consumes its pipe with {} credit lane(s) (receiver kernel num_threads / relay "
            "num_producers), but the supplied pipe was carved with {}; carve it with num_credit_lanes = {}",
            prefetcher_pipe_id,
            slot.num_credit_lanes,
            prefetcher_pipe.num_credit_lanes(),
            slot.num_credit_lanes);
    }
    prefetcher_pipe.validate_lane_geometry(slot.entry_size);

    // Relay: the borrowed DFB aliases the pipe ring. Several pipes may share one slot (one per
    // node); a relay over them needs one ring address, so all must agree: with a pipe bound to
    // the slot earlier (committed), and with one checked earlier in this batch.
    if (slot.relay_dfb_host_id.has_value() && attached_receiver_count != 0) {
        auto relay_dfb = get_dataflow_buffer(*slot.relay_dfb_host_id);
        TT_FATAL(relay_dfb != nullptr, "Relay DFB host id {} does not exist", *slot.relay_dfb_host_id);
        if (relay_dfb->core_ranges.intersects(cores)) {
            std::optional<DeviceAddr> ring_addr;
            for (const CoreCoord& core : corerange_to_cores(relay_dfb->core_ranges)) {
                for (const auto& a : per_core_prefetcher_pipes_.at(core)) {
                    if (a.prefetcher_pipe_id == prefetcher_pipe_id && a.is_bound() &&
                        a.pipe_identity != prefetcher_pipe.identity()) {
                        ring_addr = relay_dfb->borrowed_addr_;
                    }
                }
            }
            if (auto pending = preflight.relay_rings.find(prefetcher_pipe_id); pending != preflight.relay_rings.end()) {
                ring_addr = pending->second;
            }
            TT_FATAL(
                !ring_addr.has_value() || *ring_addr == prefetcher_pipe.buffer_address(),
                "PrefetcherPipe slot {} relays several pipes through DFB {}, but their rings differ: 0x{:x} vs "
                "0x{:x}. Pipes relayed by one DFB must share a ring address (create them from one space).",
                prefetcher_pipe_id,
                *slot.relay_dfb_host_id,
                ring_addr.value_or(0),
                prefetcher_pipe.buffer_address());
            preflight.relay_rings[prefetcher_pipe_id] = prefetcher_pipe.buffer_address();
        }
    }
}

void detail::ProgramImpl::commit_prefetcher_pipe_slot_bind(
    uint8_t prefetcher_pipe_id, const CoreRangeSet& cores, const experimental::PrefetcherPipeImpl& prefetcher_pipe) {
    const PrefetcherPipeSlot& slot = get_prefetcher_pipe_slot(prefetcher_pipe_id);
    if (slot.relay_dfb_host_id.has_value() && prefetcher_pipe.receiver_cores().intersects(cores)) {
        auto relay_dfb = get_dataflow_buffer(*slot.relay_dfb_host_id);
        TT_FATAL(relay_dfb != nullptr, "Relay DFB host id {} does not exist", *slot.relay_dfb_host_id);
        if (relay_dfb->core_ranges.intersects(cores)) {
            relay_dfb->set_borrowed_memory_base_addr(prefetcher_pipe.buffer_address());
        }
    }

    for (const CoreCoord& core : corerange_to_cores(cores)) {
        auto& participants = per_core_prefetcher_pipes_.at(core);
        auto participant = std::find_if(participants.begin(), participants.end(), [prefetcher_pipe_id](const auto& a) {
            return a.prefetcher_pipe_id == prefetcher_pipe_id;
        });
        participant->pipe_identity = prefetcher_pipe.identity();
        participant->config_page_addr = prefetcher_pipe.config_address();
        participant->num_credit_lanes = prefetcher_pipe.num_credit_lanes();
    }
}

void detail::ProgramImpl::validate_prefetcher_pipe_consumer_threads(const KernelGroup& kernel_group) const {
    if (per_core_prefetcher_pipes_.empty()) {
        return;
    }
    // Thread counts of the Quasar DM kernels in this group (all cores of a group share kernels).
    std::vector<uint32_t> dm_thread_counts;
    for (const KernelHandle kernel_id : kernel_group.kernel_ids) {
        auto kernel = get_kernel(kernel_id);
        if (auto* qk = dynamic_cast<experimental::quasar::QuasarDataMovementKernel*>(kernel.get())) {
            dm_thread_counts.push_back(
                std::get<experimental::quasar::QuasarDataMovementConfig>(qk->config()).num_threads_per_cluster);
        }
    }
    if (dm_thread_counts.empty()) {
        return;  // WH/BH DataMovementKernel: capacity is 1 lane, so P == 1 always holds.
    }

    std::set<uint8_t> checked;
    for (const CoreRange& core_range : kernel_group.core_ranges.ranges()) {
        for (const CoreCoord& core : core_range) {
            auto it = per_core_prefetcher_pipes_.find(core);
            if (it == per_core_prefetcher_pipes_.end()) {
                continue;
            }
            for (const auto& participant : it->second) {
                if (!checked.insert(participant.prefetcher_pipe_id).second) {
                    continue;
                }
                const PrefetcherPipeSlot& slot = get_prefetcher_pipe_slot(participant.prefetcher_pipe_id);
                if (!slot.receiver_cores.contains(core)) {
                    continue;  // sender: partition-R uses the kernel's own thread count, no lane binding
                }
                // A pipe bound to a receiver slot was carved with the slot's P (checked at bind).
                const uint32_t lanes = slot.num_credit_lanes;
                // "Some" rather than "every": a receiver core may also host unrelated DM kernels.
                // Keeps the common single-kernel mismatch from becoming a silent device hang.
                if (std::find(dm_thread_counts.begin(), dm_thread_counts.end(), lanes) == dm_thread_counts.end()) {
                    std::string found;
                    for (const uint32_t n : dm_thread_counts) {
                        found += (found.empty() ? "" : ", ") + std::to_string(n);
                    }
                    TT_THROW(
                        "PrefetcherPipe slot {} on receiver core {} consumes with {} credit lane(s) "
                        "(receiver kernel num_threads / relay num_producers) but no Quasar DM kernel on that core "
                        "has num_threads_per_cluster == {} (found: {})",
                        participant.prefetcher_pipe_id,
                        core.str(),
                        lanes,
                        lanes,
                        found);
                }
            }
        }
    }
}

std::optional<uint8_t> detail::ProgramImpl::get_prefetcher_pipe_id_for_relay(uint32_t relay_dfb_host_id) const {
    for (size_t prefetcher_pipe_id = 0; prefetcher_pipe_id < prefetcher_pipe_slots_.size(); ++prefetcher_pipe_id) {
        if (prefetcher_pipe_slots_[prefetcher_pipe_id].relay_dfb_host_id == relay_dfb_host_id) {
            return static_cast<uint8_t>(prefetcher_pipe_id);
        }
    }
    return std::nullopt;
}

void detail::ProgramImpl::register_prefetcher_pipe_relay_dfb(uint8_t prefetcher_pipe_id, uint32_t relay_dfb_host_id) {
    TT_FATAL(
        this->compiled_.empty(), "Cannot register a PrefetcherPipe relay on an already compiled program {}", this->id);
    TT_FATAL(
        prefetcher_pipe_id < prefetcher_pipe_slots_.size(),
        "PrefetcherPipe slot {} does not exist",
        prefetcher_pipe_id);
    PrefetcherPipeSlot& slot = prefetcher_pipe_slots_[prefetcher_pipe_id];

    auto relay_dfb = get_dataflow_buffer(relay_dfb_host_id);
    TT_FATAL(relay_dfb != nullptr, "Relay DFB host id {} does not exist", relay_dfb_host_id);
    TT_FATAL(relay_dfb->borrows_memory(), "PrefetcherPipe relay DFB {} must use borrowed memory", relay_dfb_host_id);
    TT_FATAL(
        slot.receiver_cores.num_cores() > 0,
        "PrefetcherPipe slot {} has no receiver cores in this program; a relay lives on the receivers",
        prefetcher_pipe_id);
    TT_FATAL(
        slot.entry_size % relay_dfb->config.entry_size == 0,
        "PrefetcherPipe relay entry size {} must divide the slot entry_size {}: a relay pages each pipe entry as a "
        "whole number of its own entries",
        relay_dfb->config.entry_size,
        slot.entry_size);
    // The relay covers the ring the pipe uses: its whole entries, short of any trailing gap.
    const uint32_t usable_ring_size = slot.ring_size - slot.ring_size % slot.entry_size;
    TT_FATAL(
        relay_dfb->config.num_entries == usable_ring_size / relay_dfb->config.entry_size,
        "PrefetcherPipe relay depth {} must equal the {} relay entries that cover the pipe's whole entries ({} B of "
        "ring_size {} at entry_size {})",
        relay_dfb->config.num_entries,
        usable_ring_size / relay_dfb->config.entry_size,
        usable_ring_size,
        slot.ring_size,
        slot.entry_size);
    // The relay covers the slot's receivers and may extend over its extra nodes, like the receiver kernel.
    const CoreRangeSet& relay_cores = relay_dfb->core_ranges;
    TT_FATAL(
        relay_cores.contains(slot.receiver_cores) && slot.cores.contains(relay_cores),
        "Relay DFB core ranges {} must include every receiver core of PrefetcherPipe slot {} ({}) and lie within "
        "the slot's cores ({})",
        relay_cores.str(),
        prefetcher_pipe_id,
        slot.receiver_cores.str(),
        slot.cores.str());
    TT_FATAL(
        relay_dfb->device_slot < std::numeric_limits<uint8_t>::max(),
        "Relay DFB device slot {} cannot be represented in PrefetcherPipe receiver metadata",
        relay_dfb->device_slot);
    TT_FATAL(
        !slot.relay_dfb_host_id.has_value() || *slot.relay_dfb_host_id == relay_dfb_host_id,
        "PrefetcherPipe slot {} already has relay DFB host id {}",
        prefetcher_pipe_id,
        slot.relay_dfb_host_id.value_or(0));

    // The relay's producers are the receiver kernel's threads, i.e. the slot's credit lanes.
    const uint32_t num_producers = relay_dfb->config.num_producers;
    TT_FATAL(num_producers >= 1, "PrefetcherPipe relay num_producers must be >= 1");
    TT_FATAL(
        slot.num_credit_lanes == num_producers,
        "PrefetcherPipe slot {} receivers run {} credit lane(s) but relay DFB {} has num_producers {}",
        prefetcher_pipe_id,
        slot.num_credit_lanes,
        relay_dfb_host_id,
        num_producers);
    if (num_producers > 1) {
        TT_FATAL(
            (slot.ring_size / slot.entry_size) % num_producers == 0,
            "PrefetcherPipe ring holds {} entries of {} bytes, which is not a multiple of {} credit lanes",
            slot.ring_size / slot.entry_size,
            slot.entry_size,
            num_producers);
    }

    // Relays register at Program construction, before any pipe binds; commit_prefetcher_pipe_slot_bind
    // points the DFB at the ring.
    for (const CoreCoord& core : corerange_to_cores(relay_cores)) {
        for (const auto& a : per_core_prefetcher_pipes_.at(core)) {
            TT_FATAL(
                a.prefetcher_pipe_id != prefetcher_pipe_id || !a.is_bound(),
                "Internal error: PrefetcherPipe slot {} bound on core {} before its relay DFB was registered",
                prefetcher_pipe_id,
                core.str());
        }
    }

    slot.num_credit_lanes = num_producers;
    slot.relay_dfb_host_id = relay_dfb_host_id;
    const uint8_t relay_device_slot = static_cast<uint8_t>(relay_dfb->device_slot);
    for (const CoreCoord& core : corerange_to_cores(relay_cores)) {
        auto& participants = per_core_prefetcher_pipes_.at(core);
        auto participant = std::find_if(participants.begin(), participants.end(), [prefetcher_pipe_id](const auto& a) {
            return a.prefetcher_pipe_id == prefetcher_pipe_id;
        });
        TT_FATAL(
            participant != participants.end(),
            "PrefetcherPipe slot {} is not present on relay receiver core {}",
            prefetcher_pipe_id,
            core.str());
        TT_FATAL(
            participant->relay_dfb_id == std::numeric_limits<uint8_t>::max() ||
                participant->relay_dfb_id == relay_device_slot,
            "PrefetcherPipe slot {} already has relay device slot {} on core {}",
            prefetcher_pipe_id,
            participant->relay_dfb_id,
            core.str());
        participant->relay_dfb_id = relay_device_slot;
    }
}

void detail::ProgramImpl::register_prefetcher_pipe_parameter(
    const std::string& name, PrefetcherPipeParameterBinding&& binding) {
    auto [it, inserted] = prefetcher_pipe_parameters_.try_emplace(name, std::move(binding));
    TT_FATAL(inserted, "PrefetcherPipeParameter '{}' is already registered in program {}", name, this->id);
}

const detail::ProgramImpl::PrefetcherPipeParameterBinding* detail::ProgramImpl::get_prefetcher_pipe_parameter(
    const std::string& name) const {
    auto it = prefetcher_pipe_parameters_.find(name);
    return it == prefetcher_pipe_parameters_.end() ? nullptr : &it->second;
}

std::vector<std::string> detail::ProgramImpl::get_registered_prefetcher_pipe_parameter_names() const {
    std::vector<std::string> names;
    names.reserve(prefetcher_pipe_parameters_.size());
    for (const auto& [name, binding] : prefetcher_pipe_parameters_) {
        names.push_back(name);
    }
    std::sort(names.begin(), names.end());
    return names;
}

void detail::ProgramImpl::bind_prefetcher_pipe_parameters(std::span<const PrefetcherPipeParameterBind> binds) {
    // Pass 1: validate everything. Nothing below this loop may throw on a well-formed batch.
    struct Checked {
        const std::string* name;
        PrefetcherPipeParameterBinding* binding;
        const experimental::PrefetcherPipeImpl* pipe;
    };
    std::vector<Checked> to_commit;
    PrefetcherPipeBindPreflight preflight;
    for (const PrefetcherPipeParameterBind& bind : binds) {
        TT_FATAL(bind.pipe != nullptr, "PrefetcherPipeParameter '{}' bind supplies a null pipe", bind.name);
        const experimental::PrefetcherPipeImpl& prefetcher_pipe = *bind.pipe;
        auto it = prefetcher_pipe_parameters_.find(bind.name);
        TT_FATAL(
            it != prefetcher_pipe_parameters_.end(), "Program declares no PrefetcherPipeParameter '{}'", bind.name);
        PrefetcherPipeParameterBinding& binding = it->second;

        if (binding.is_bound() && binding.bound_pipe_identity == prefetcher_pipe.identity()) {
            continue;  // sticky: same object again is a no-op
        }
        TT_FATAL(
            binding.accepts(prefetcher_pipe),
            "PrefetcherPipeParameter '{}' is already bound to a different PrefetcherPipe object; a Program binds a "
            "parameter to one pipe, or to one that replaces it at the same addresses with the same geometry "
            "(re-supplying the same pipe is a no-op)",
            bind.name);
        TT_FATAL(
            prefetcher_pipe.get_device() == binding.device,
            "PrefetcherPipeParameter '{}' belongs to a Program built for a different MeshDevice than the supplied "
            "pipe was allocated on",
            bind.name);
        TT_FATAL(
            prefetcher_pipe.receiver_cores().num_cores() == binding.receivers.num_cores() &&
                prefetcher_pipe.receiver_cores().intersection(binding.receivers).num_cores() ==
                    binding.receivers.num_cores(),
            "PrefetcherPipeParameter '{}' declares receiver nodes {} but the supplied pipe's receivers are {}",
            bind.name,
            binding.receivers.str(),
            prefetcher_pipe.receiver_cores().str());
        TT_FATAL(
            prefetcher_pipe.ring_size() == binding.ring_size,
            "PrefetcherPipeParameter '{}' declares ring_size {} but the supplied pipe has ring_size {}",
            bind.name,
            binding.ring_size,
            prefetcher_pipe.ring_size());

        for (const auto& slot_cores : binding.slots) {
            // An extra node takes no part in the slot's pipes. Checked before the sender kernel's
            // placement, which an extra sender node would fail with a less direct message.
            const CoreRangeSet& extra_cores = get_prefetcher_pipe_slot(slot_cores.prefetcher_pipe_id).extra_cores;
            TT_FATAL(
                !extra_cores.intersects(prefetcher_pipe.sender_cores()),
                "PrefetcherPipeParameter '{}': the supplied pipe's sender {} is one of the extra_nodes {} of a kernel "
                "binding the pipe. Extra nodes take no part in the pipe: the sender kernel must not list its sender "
                "node, and the receiver kernel cannot also run on the sender.",
                bind.name,
                prefetcher_pipe.sender_cores().str(),
                extra_cores.str());
            check_prefetcher_pipe_slot_bind(
                slot_cores.prefetcher_pipe_id,
                prefetcher_pipe_slot_bind_cores(bind.name, slot_cores, prefetcher_pipe),
                prefetcher_pipe,
                binding.bound_pipe_identity,
                preflight);
        }
        to_commit.push_back({.name = &bind.name, .binding = &binding, .pipe = &prefetcher_pipe});
    }

    // Pass 2: commit.
    for (const Checked& checked : to_commit) {
        for (const auto& slot_cores : checked.binding->slots) {
            CoreRangeSet cores = prefetcher_pipe_slot_bind_cores(*checked.name, slot_cores, *checked.pipe);
            if (slot_cores.binds_extra_cores) {
                // Disjoint from the pipe's receivers, so the extra cores only add per-core records.
                cores = cores.merge(get_prefetcher_pipe_slot(slot_cores.prefetcher_pipe_id).extra_cores);
            }
            commit_prefetcher_pipe_slot_bind(slot_cores.prefetcher_pipe_id, cores, *checked.pipe);
        }
        checked.binding->bound_pipe_identity = checked.pipe->identity();
        checked.binding->bound_pipe_key = prefetcher_pipe_binding_key(*checked.pipe);
    }
}

detail::ProgramImpl::PrefetcherPipeBindingKey detail::ProgramImpl::prefetcher_pipe_binding_key(
    const experimental::PrefetcherPipeImpl& prefetcher_pipe) {
    return {
        .sender_core_type = prefetcher_pipe.sender_core_type(),
        .sender_cores = prefetcher_pipe.sender_cores(),
        .receiver_cores = prefetcher_pipe.receiver_cores(),
        .config_address = prefetcher_pipe.config_address(),
        .buffer_address = prefetcher_pipe.buffer_address(),
        .initial_entry_size = prefetcher_pipe.initial_entry_size(),
        .ring_size = prefetcher_pipe.ring_size(),
        .num_credit_lanes = prefetcher_pipe.num_credit_lanes()};
}

bool detail::ProgramImpl::PrefetcherPipeBindingKey::same_geometry(const PrefetcherPipeBindingKey& other) const {
    PrefetcherPipeBindingKey relocated = other;
    relocated.config_address = config_address;
    relocated.buffer_address = buffer_address;
    return *this == relocated;
}

bool detail::ProgramImpl::PrefetcherPipeParameterBinding::accepts(const experimental::PrefetcherPipeImpl& pipe) const {
    return !is_bound() || bound_pipe_identity == pipe.identity() || bound_pipe_key == prefetcher_pipe_binding_key(pipe);
}

CoreRangeSet detail::ProgramImpl::prefetcher_pipe_slot_bind_cores(
    const std::string& name,
    const PrefetcherPipeParameterBinding::SlotCores& slot_cores,
    const experimental::PrefetcherPipeImpl& prefetcher_pipe) {
    if (!slot_cores.sender_role) {
        return slot_cores.cores;
    }
    // The spec placed the sender kernel; the pipe says which of those nodes is its sender. A
    // DRAM-resident sender is never one of them, so such a pipe can only be bound as a receiver.
    const CoreCoord sender = prefetcher_pipe.sender_core();
    TT_FATAL(
        slot_cores.cores.contains(sender),
        "PrefetcherPipeParameter '{}' is bound by a sender kernel on nodes {}, but the supplied pipe's sender is "
        "({},{}). The sender kernel's WorkUnitSpec must place it on the pipe's sender node.",
        name,
        slot_cores.cores.str(),
        sender.x,
        sender.y);
    return CoreRangeSet(CoreRange(sender));
}

const experimental::CrossNodeDFB& detail::ProgramImpl::get_cross_node_dfb(uint8_t remote_dfb_id) const {
    auto it = cross_node_dfbs_.find(remote_dfb_id);
    TT_FATAL(it != cross_node_dfbs_.end(), "get_cross_node_dfb: slot {} is not in program {}", remote_dfb_id, this->id);
    return it->second;
}

experimental::CrossNodeDFB& detail::ProgramImpl::get_cross_node_dfb(uint8_t remote_dfb_id) {
    return const_cast<experimental::CrossNodeDFB&>(
        static_cast<const detail::ProgramImpl*>(this)->get_cross_node_dfb(remote_dfb_id));
}

void detail::ProgramImpl::register_cross_node_relay_dfb(
    const CoreRangeSet& receiver_cores, uint8_t remote_dfb_id, uint32_t relay_dfb_host_id) {
    TT_FATAL(
        this->compiled_.empty(), "Cannot register a CrossNodeDFB relay on an already compiled program {}", this->id);

    const experimental::CrossNodeDFB& gdfb = get_cross_node_dfb(remote_dfb_id);

    auto relay_dfb = get_dataflow_buffer(relay_dfb_host_id);
    TT_FATAL(relay_dfb != nullptr, "Relay DFB host id {} does not exist", relay_dfb_host_id);
    TT_FATAL(relay_dfb->borrows_memory(), "CrossNode relay DFB {} must use borrowed memory", relay_dfb_host_id);
    TT_FATAL(
        relay_dfb->config.entry_size == gdfb.entry_size(),
        "Relay DFB entry size {} must match CrossNodeDFB entry size {}",
        relay_dfb->config.entry_size,
        gdfb.entry_size());
    TT_FATAL(
        relay_dfb->config.num_entries == gdfb.num_entries(),
        "Relay DFB depth {} must match CrossNodeDFB depth {}",
        relay_dfb->config.num_entries,
        gdfb.num_entries());
    TT_FATAL(
        relay_dfb->core_ranges == receiver_cores.merge_ranges(),
        "Relay DFB core ranges must match the declared relay receiver cores");
    TT_FATAL(
        gdfb.receiver_cores().merge(receiver_cores).num_cores() == gdfb.receiver_cores().num_cores(),
        "CrossNode relay cores must be a subset of the CrossNodeDFB receiver cores");
    TT_FATAL(
        relay_dfb->device_slot < std::numeric_limits<uint8_t>::max(),
        "Relay DFB device slot {} cannot be represented in CrossNode receiver metadata",
        relay_dfb->device_slot);

    auto relay_it = cross_node_relay_host_ids_.find(remote_dfb_id);
    TT_FATAL(
        relay_it == cross_node_relay_host_ids_.end() || relay_it->second == relay_dfb_host_id,
        "CrossNodeDFB slot {} already has relay DFB host id {}",
        remote_dfb_id,
        relay_it != cross_node_relay_host_ids_.end() ? relay_it->second : 0);
    cross_node_relay_host_ids_[remote_dfb_id] = relay_dfb_host_id;

    relay_dfb->set_borrowed_memory_base_addr(gdfb.buffer_address());
    const uint8_t relay_device_slot = static_cast<uint8_t>(relay_dfb->device_slot);

    for (const CoreCoord& core : corerange_to_cores(receiver_cores)) {
        auto participant_it = per_core_cross_node_dfbs_.find(core);
        TT_FATAL(
            participant_it != per_core_cross_node_dfbs_.end(),
            "CrossNodeDFB must be created on relay receiver core {} before registering its relay",
            core.str());
        auto& participants = participant_it->second;
        auto participant = std::find_if(participants.begin(), participants.end(), [remote_dfb_id](const auto& a) {
            return a.remote_dfb_id == remote_dfb_id;
        });
        TT_FATAL(
            participant != participants.end(),
            "CrossNodeDFB slot {} is not present on relay receiver core {}",
            remote_dfb_id,
            core.str());
        TT_FATAL(
            participant->relay_dfb_id == std::numeric_limits<uint8_t>::max() ||
                participant->relay_dfb_id == relay_device_slot,
            "CrossNodeDFB slot {} already has relay device slot {} on core {}",
            remote_dfb_id,
            participant->relay_dfb_id,
            core.str());
        participant->relay_dfb_id = relay_device_slot;
    }
}

void detail::ProgramImpl::update_dynamic_cross_node_dfb_address(uint8_t remote_dfb_id, Buffer& buffer) {
    experimental::CrossNodeDFB& gdfb = get_cross_node_dfb(remote_dfb_id);
    gdfb.retarget_data_buffer(buffer);

    auto relay_it = cross_node_relay_host_ids_.find(remote_dfb_id);
    if (relay_it != cross_node_relay_host_ids_.end()) {
        auto relay_dfb = get_dataflow_buffer(relay_it->second);
        relay_dfb->set_borrowed_memory_base_addr(gdfb.buffer_address());
    }

    // Invalidate cached command sequences so they are re-assembled with new addresses. The runtime-arg views point
    // into them (and hold the current values): move the values back into the kernels first.
    for (auto& kernels : kernels_) {
        for (auto& [handle, kernel] : kernels) {
            kernel->reclaim_runtime_args_from_command_sequence();
        }
    }
    cached_program_command_sequences_.clear();
    trace_cached_program_command_sequences_.clear();
}

std::shared_ptr<CircularBufferImpl> detail::ProgramImpl::get_circular_buffer(CBHandle cb_id) const {
    const auto it = this->circular_buffer_by_id_.find(cb_id);
    TT_FATAL(
        it != this->circular_buffer_by_id_.end(),
        "No circular buffer with id {} exists in Program {}",
        cb_id,
        this->id);
    return it->second;
}

std::vector<std::shared_ptr<CircularBufferImpl>> detail::ProgramImpl::circular_buffers_on_core(
    const CoreCoord& core) const {
    std::vector<std::shared_ptr<CircularBufferImpl>> cbs_on_core;
    cbs_on_core.reserve(circular_buffers_.size());
    for (const auto& circular_buffer : circular_buffers_) {
        if (circular_buffer->is_on_logical_core(core)) {
            cbs_on_core.push_back(circular_buffer);
        }
    }
    return cbs_on_core;
}

std::vector<std::shared_ptr<CircularBufferImpl>> detail::ProgramImpl::circular_buffers_on_corerange(
    const CoreRange& cr) const {
    std::vector<std::shared_ptr<CircularBufferImpl>> cbs_on_core;
    cbs_on_core.reserve(circular_buffers_.size());
    for (const auto& circular_buffer : circular_buffers_) {
        if (circular_buffer->is_on_logical_corerange(cr)) {
            cbs_on_core.push_back(circular_buffer);
        }
    }
    return cbs_on_core;
}

std::vector<CoreRange> detail::ProgramImpl::circular_buffers_unique_coreranges() const {
    std::vector<CoreRange> core_ranges;
    size_t max_core_ranges = 0;
    for (const auto& circular_buffer : circular_buffers_) {
        max_core_ranges += circular_buffer->core_ranges().ranges().size();
    }
    core_ranges.reserve(max_core_ranges);

    for (const auto& circular_buffer : circular_buffers_) {
        for (const CoreRange& core_range : circular_buffer->core_ranges().ranges()) {
            if (std::find(core_ranges.begin(), core_ranges.end(), core_range) == core_ranges.end()) {
                core_ranges.push_back(core_range);
            }
        }
    }

    // Fast path: if no ranges overlap, return as-is.
    bool has_overlap = false;
    for (size_t i = 0; i < core_ranges.size() && !has_overlap; ++i) {
        for (size_t j = i + 1; j < core_ranges.size(); ++j) {
            if (core_ranges[i].intersects(core_ranges[j])) {
                has_overlap = true;
                break;
            }
        }
    }
    if (!has_overlap) {
        return core_ranges;
    }

    // Make ranges non-overlapping so that each core is targeted by exactly one
    // multicast during CB config dispatch.
    //
    // During dispatch, each CoreRange's payload is built from all CBs whose
    // core_ranges intersect it. If a range intersects two CBs with the same
    // buffer index but different configs (valid when their core_ranges don't
    // overlap), the second CB overwrites the first in the payload and the
    // multicast sends the wrong config to cores that need the other.
    //
    // Split every overlapping pair into three non-overlapping pieces (A\B, A∩B,
    // B\A) and repeat until no overlaps remain. Each resulting piece's boundaries
    // align with all original CB CoreRange edges, so it cannot straddle two
    // different configs for the same buffer index.
    std::vector<CoreRange> result = std::move(core_ranges);
    size_t i = 0;
    while (i < result.size()) {
        // Find the first range that overlaps with result[i].
        size_t j = i + 1;
        for (; j < result.size(); ++j) {
            if (result[i].intersects(result[j])) {
                break;
            }
        }
        if (j == result.size()) {
            ++i;  // No overlap, advance.
            continue;
        }
        // Split the overlapping pair into non-overlapping pieces: A\B, A∩B, B\A.
        CoreRangeSet a_set(result[i]), b_set(result[j]);
        result.erase(result.begin() + j);
        result.erase(result.begin() + i);
        auto a_only = a_set.subtract(b_set);
        auto b_only = b_set.subtract(a_set);
        auto common = a_set.intersection(b_set);
        result.insert(result.end(), a_only.ranges().begin(), a_only.ranges().end());
        result.insert(result.end(), b_only.ranges().begin(), b_only.ranges().end());
        result.insert(result.end(), common.ranges().begin(), common.ranges().end());
        i = 0;  // Restart — new pieces may overlap with earlier ranges.
    }
    return result;
}

void detail::ProgramImpl::invalidate_circular_buffer_allocation() {
    // Set unconditionally, before the early return below, so compile_and_allocate re-runs.
    this->compile_and_allocate_needed_ = true;
    if (this->local_circular_buffer_allocation_needed_) {
        return;
    }
    invalidate_ephemeral_allocation_metadata(this->cb_allocation_metadata_);
    this->local_circular_buffer_allocation_needed_ = true;
}

std::vector<detail::ProgramImpl::ScratchpadAllocationGroup> detail::ProgramImpl::scratchpad_allocation_groups() {
    std::vector<ScratchpadAllocationGroup> groups;
    std::unordered_map<ScratchpadBindingHandle::AllocationIdentifier, ScratchpadAllocationGroup> shared;
    for (const auto& kernels_of_core_type : kernels_) {
        for (const auto& [kernel_handle, kernel] : kernels_of_core_type) {
            for (auto& handle : kernel->scratchpad_binding_handles()) {
                // SRAMArena-backed bindings take their address from the bound arena.
                if (handle.allocation_override) {
                    continue;
                }
                const auto& cores = handle.placement;
                if (handle.shared_allocation_identifier) {
                    auto& group = shared[*handle.shared_allocation_identifier];
                    group.cores = group.cores.merge(cores);
                    group.bindings.emplace_back(kernel.get(), &handle);
                } else {
                    groups.push_back({cores, {{kernel.get(), &handle}}});
                }
            }
        }
    }
    // Allocate private bindings first, then shared specs.
    for (auto& [identifier, group] : shared) {
        groups.push_back(std::move(group));
    }
    return groups;
}

void detail::ProgramImpl::prepare_ephemeral_allocation(const IDevice* device) {
    // Register the ranges used by scratchpad allocation groups before preparing bases/seals
    // and allocating DFBs.
    for (const auto& group : scratchpad_allocation_groups()) {
        // Register each binding range and the union used by its allocation group.
        for (const auto& [kernel, handle] : group.bindings) {
            register_ephemeral_allocation(this->dfb_allocation_metadata_, handle->placement);
        }
        register_ephemeral_allocation(this->dfb_allocation_metadata_, group.cores);
    }

    auto& persistent_l1 = device->allocator_impl()->persistent_l1();
    tt::tt_metal::detail::prepare_ephemeral_allocation(this->cb_allocation_metadata_, persistent_l1);
    tt::tt_metal::detail::prepare_ephemeral_allocation(this->dfb_allocation_metadata_, persistent_l1);
}

// Scratchpad is a Metal 2.0-only construct.
void detail::ProgramImpl::allocate_scratchpads(const IDevice* device) {
    if (this->scratchpads_allocated_) {
        return;
    }

    const uint32_t alignment = device->allocator()->get_alignment(BufferType::DRAM);

    for (const auto& group : scratchpad_allocation_groups()) {
        const auto size_bytes = group.bindings.front().second->size_bytes;
        const DeviceAddr addr = allocate_scratchpad(this->dfb_allocation_metadata_, group.cores, size_bytes, alignment);
        for (const auto& [kernel, handle] : group.bindings) {
            SetScratchpadBindingAddress(*kernel, *handle, addr);
        }
    }

    this->scratchpads_allocated_ = true;
}

void detail::ProgramImpl::validate_scratchpad_bindings() const {
    // Mock devices are exempt, as for borrowed-memory DFBs: nothing they serialize reaches hardware (issue #57022).
    if (MetalContext::instance(this->context_id_).get_cluster().get_target_device_type() == tt::TargetDevice::Mock) {
        return;
    }
    for (const auto& kernels_of_core_type : this->kernels_) {
        for (const auto& [kernel_handle, kernel] : kernels_of_core_type) {
            for (const auto& binding : kernel->scratchpad_binding_handles()) {
                if (binding.allocation_override) {
                    TT_FATAL(
                        binding.allocated_address != 0,
                        "Scratchpad '{}' on kernel '{}' has no bound SRAMArena '{}'. "
                        "Supply its arena argument through Program::set_program_run_args before dispatch.",
                        binding.accessor_name,
                        kernel->name(),
                        binding.allocation_override->arena);
                }
            }
        }
    }
}

void detail::ProgramImpl::allocate_circular_buffers(const IDevice* device) {
    TTZoneScopedD(PROGRAM);

    // If device is a MeshDevice, we need to track all its sub-devices
    std::vector<const IDevice*> devices_to_track;
    const tt::tt_metal::distributed::MeshDevice* mesh_device =
        dynamic_cast<const tt::tt_metal::distributed::MeshDevice*>(device);
    if (mesh_device != nullptr) {
        // Mesh device: track all sub-devices
        const auto sub_devices = mesh_device->impl().get_devices();
        devices_to_track.reserve(sub_devices.size());
        for (IDevice* sub_device : sub_devices) {
            devices_to_track.push_back(sub_device);
        }
    } else {
        // Single device
        devices_to_track.push_back(device);
    }

    // Track which devices are NEW (not already tracked)
    std::vector<const IDevice*> new_devices;
    new_devices.reserve(devices_to_track.size());
    for (const IDevice* dev : devices_to_track) {
        auto [iter, inserted] = this->cb_devices_.insert(dev);
        if (inserted) {
            new_devices.push_back(dev);
        }
    }

    // If CB layout already calculated, skip allocation but report for new devices
    if (not this->local_circular_buffer_allocation_needed_) {
        // Report CB allocations for any NEW devices (using cached addresses)
        if (!new_devices.empty() && !this->circular_buffers_.empty()) {
            for (const IDevice* dev : new_devices) {
                for (const auto& circular_buffer : this->circular_buffers_) {
                    if (!circular_buffer->globally_allocated()) {
                        tt::tt_metal::GraphTracker::instance().track_allocate_cb(
                            circular_buffer->core_ranges(),
                            circular_buffer->address(),
                            circular_buffer->size(),
                            circular_buffer->globally_allocated(),
                            dev);
                    }
                }

                // Also register program with the NEW device
                auto* device_obj = dynamic_cast<Device*>(const_cast<IDevice*>(dev));
                if (device_obj) {
                    device_obj->register_program(this);
                    if (device_obj->get_shm_stats_provider()) {
                        device_obj->get_shm_stats_provider()->update_from_allocator(device_obj, getpid());
                    }
                }
            }
        }
        return;
    }

    for (const auto& circular_buffer : this->circular_buffers_) {
        if (circular_buffer->globally_allocated()) {
            // Track globally allocated CBs too (they use L1 memory from the allocator).
            // An unbound CB has no address yet, so it is tracked at address 0.
            for (const IDevice* dev : devices_to_track) {
                tt::tt_metal::GraphTracker::instance().track_allocate_cb(
                    circular_buffer->core_ranges(),
                    cb_buffer_is_unbound(circular_buffer->config()) ? 0 : circular_buffer->address(),
                    circular_buffer->size(),
                    circular_buffer->globally_allocated(),
                    dev);
            }
        } else {
            const uint64_t computed_addr = allocate_dfb(
                this->cb_allocation_metadata_,
                circular_buffer->core_ranges(),
                circular_buffer->size(),
                device->allocator()->get_alignment(BufferType::DRAM));
            // Report CB allocation for ALL devices being tracked
            for (const IDevice* dev : devices_to_track) {
                tt::tt_metal::GraphTracker::instance().track_allocate_cb(
                    circular_buffer->core_ranges(),
                    computed_addr,
                    circular_buffer->size(),
                    circular_buffer->globally_allocated(),
                    dev);
            }
            circular_buffer->set_locally_allocated_address(computed_addr);
        }
    }

    // Register program ONLY with NEW devices (prevents duplicate registration)
    for (const IDevice* dev : new_devices) {
        auto* device_obj = dynamic_cast<Device*>(const_cast<IDevice*>(dev));
        if (device_obj) {
            device_obj->register_program(this);
            // Update locally-allocated CB stats via query (accurate even for cached programs)
            if (device_obj->get_shm_stats_provider()) {
                device_obj->get_shm_stats_provider()->update_from_allocator(device_obj, getpid());
            }
        }
    }
    this->local_circular_buffer_allocation_needed_ = false;
}

namespace {
void merge_cb_stats_intervals(
    std::vector<std::pair<uint64_t, uint64_t>>& merged, const std::vector<std::pair<uint64_t, uint64_t>>& incoming) {
    for (const auto& region : incoming) {
        // Ends increase with starts because the accumulator contains disjoint intervals.
        auto first =
            std::lower_bound(merged.begin(), merged.end(), region.first, [](const auto& existing, uint64_t start) {
                return existing.second < start;
            });
        if (first != merged.end() && first->first <= region.first && first->second >= region.second) {
            continue;
        }
        auto combined = region;
        auto last = first;
        while (last != merged.end() && last->first <= combined.second) {
            combined.first = std::min(combined.first, last->first);
            combined.second = std::max(combined.second, last->second);
            ++last;
        }
        if (first == last) {
            merged.insert(first, combined);
        } else {
            *first = combined;
            merged.erase(first + 1, last);
        }
    }
}
}  // namespace

void detail::ProgramImpl::merge_cb_l1_regions_by_core_range(
    std::map<CoreRange, std::vector<std::pair<uint64_t, uint64_t>>>& regions_per_range) const {
    for (const auto& cb_allocator : cb_allocation_metadata_.regions) {
        merge_cb_stats_intervals(regions_per_range[cb_allocator.core_range], cb_allocator.l1_regions);
    }
}

std::map<CoreCoord, std::vector<std::pair<uint64_t, uint64_t>>> detail::ProgramImpl::expand_cb_l1_regions_per_core(
    const std::map<CoreRange, std::vector<std::pair<uint64_t, uint64_t>>>& regions_per_range) {
    std::map<CoreCoord, std::vector<std::pair<uint64_t, uint64_t>>> regions_per_core;
    for (const auto& [core_range, intervals] : regions_per_range) {
        for (uint32_t x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
            for (uint32_t y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                merge_cb_stats_intervals(regions_per_core[CoreCoord(x, y)], intervals);
            }
        }
    }
    return regions_per_core;
}

void detail::ProgramImpl::deallocate_circular_buffers() {
    // Deallocate all circular buffers for this program on ALL devices
    // This notifies the GraphTracker to report deallocations
    if (!this->cb_devices_.empty() && !this->circular_buffers_.empty()) {
        for (const IDevice* idevice : this->cb_devices_) {
            tt::tt_metal::GraphTracker::instance().track_deallocate_cb(idevice);
        }

        // Unregister program from ALL devices (matches registration)
        for (const IDevice* idevice : this->cb_devices_) {
            auto* device = dynamic_cast<Device*>(const_cast<IDevice*>(idevice));
            if (device) {
                device->unregister_program(this);
                // Update locally-allocated CB stats via query (accurate after deallocation)
                if (device->get_shm_stats_provider()) {
                    device->get_shm_stats_provider()->update_from_allocator(device, getpid());
                }
            }
        }

        this->cb_devices_.clear();  // Clear device set after deallocation
    }
}

void detail::ProgramImpl::validate_circular_buffer_region(const IDevice* device) {
    TTZoneScopedD(PROGRAM);

    // TODO: Circular buffer allocation and validation could be better optimized by determining usage per sub-device
    std::optional<DeviceAddr> lowest_address =
        device->lowest_occupied_compute_l1_address(this->determine_sub_device_ids(device));
    uint32_t max_l1_size = device->l1_size_per_core();
    const auto& allocator = device->allocator_impl();
    const bool hybrid_mode = allocator->get_config().allocator_mode == AllocatorMode::HYBRID;

    // In HYBRID mode, per-core allocations live on each per-device allocator (not the mesh
    // allocator). Collect the physical allocators we must consult so we can see per-core state.
    std::vector<AllocatorImpl*> physical_allocators;
    if (hybrid_mode) {
        if (const auto* mesh = dynamic_cast<const tt::tt_metal::distributed::MeshDevice*>(device)) {
            const auto mesh_devices = mesh->impl().get_devices();
            physical_allocators.reserve(mesh_devices.size());
            for (IDevice* dev : mesh_devices) {
                physical_allocators.push_back(dev->allocator_impl().get());
            }
        } else {
            physical_allocators.push_back(allocator.get());
        }
    }

    // Flatten MeshDevice into constituent physical devices so ServiceCoreManager (keyed by ChipId) can be queried per
    // core
    const auto& svc = tt::tt_metal::MetalContext::instance(context_id_).get_service_core_manager().impl();
    std::vector<const IDevice*> devices_for_svc_check;
    if (svc.has_any_claims()) {
        if (const auto* mesh = dynamic_cast<const tt::tt_metal::distributed::MeshDevice*>(device)) {
            const auto mesh_devices = mesh->impl().get_devices();
            devices_for_svc_check.reserve(mesh_devices.size());
            for (IDevice* dev : mesh_devices) {
                devices_for_svc_check.push_back(dev);
            }
        } else {
            devices_for_svc_check.push_back(device);
        }
    }

    for (const auto& cb_allocator : this->cb_allocation_metadata_.regions) {
        if (cb_allocator.l1_regions.empty()) {
            continue;
        }
        uint64_t cb_region_end = cb_allocator.l1_regions.back().second;  // cb_allocator.get_cb_region_end();
        if (cb_region_end > max_l1_size) {
            TT_THROW(
                "Statically allocated circular buffers on core range {} grow to {} B which is beyond max L1 size of {} "
                "B",
                cb_allocator.core_range.str(),
                cb_region_end,
                max_l1_size);
        }

        // Service cores allocate L1 independently per core (not lock-step like workers), growing down
        // from L1_END. CBs grow up from DEFAULT_UNRESERVED. Min frontier across the CB range catches
        // the most constrained core - collision if any frontier sits below the CB region end
        const bool on_service_core =
            std::any_of(devices_for_svc_check.begin(), devices_for_svc_check.end(), [&](const IDevice* dev) {
                return svc.is_service_core(dev->id(), cb_allocator.core_range.start_coord);
            });

        if (on_service_core) {
            std::optional<DeviceAddr> svc_lowest;
            for (const IDevice* dev : devices_for_svc_check) {
                for (const auto& core : cb_allocator.core_range) {
                    auto a = svc.lowest_allocated_address(dev->id(), core);
                    if (a.has_value()) {
                        svc_lowest = svc_lowest.has_value() ? std::make_optional(std::min(*svc_lowest, *a)) : a;
                    }
                }
            }
            if (svc_lowest.has_value() && svc_lowest.value() < cb_region_end) {
                TT_THROW(
                    "Circular buffers on service-core range {} in program {} clash with ServiceCoreManager-allocated "
                    "L1 (lowest service allocation at {}, CB region ends at {})",
                    cb_allocator.core_range.str(),
                    this->id,
                    svc_lowest.value(),
                    cb_region_end);
            }
            continue;  // Worker-grid checks below are irrelevant for service cores.
        }

        if (hybrid_mode) {
            // Per-core allocations (experimental_set_per_core_allocation) can land at different
            // addresses per core, so query only the banks this CB covers on each physical allocator.
            // Prevents per-core tensors on unrelated cores from spuriously tightening this CB's
            // budget, and lets us see per-core state that lives on per-device (not mesh) allocators.
            lowest_address = std::nullopt;
            for (const auto& core : cb_allocator.core_range) {
                for (auto* phys_alloc : physical_allocators) {
                    auto bank_id = phys_alloc->get_bank_ids_from_logical_core(BufferType::L1, core).front();
                    auto addr = phys_alloc->get_lowest_occupied_l1_address(bank_id);
                    if (addr.has_value()) {
                        lowest_address =
                            lowest_address.has_value() ? std::make_optional(std::min(*lowest_address, *addr)) : addr;
                    }
                }
            }
        }
        if (lowest_address.has_value() and lowest_address.value() < cb_region_end) {
            TT_THROW(
                "Statically allocated circular buffers in program {} clash with L1 buffers on core range {}. L1 buffer "
                "allocated at {} and static circular buffer region ends at {}",
                this->id,
                cb_allocator.core_range.str(),
                lowest_address.value(),
                cb_region_end);
        }
    }
}

namespace {
// Union of the cores claimed through ServiceCoreManager on the physical devices behind `device`
// (each chip of a MeshDevice, or the device itself).
std::unordered_set<CoreCoord> claimed_cores_behind(
    const tt::tt_metal::internal::ServiceCoreManagerImpl& svc, const IDevice* device) {
    if (const auto* mesh = dynamic_cast<const tt::tt_metal::distributed::MeshDevice*>(device)) {
        std::unordered_set<CoreCoord> claimed;
        for (auto device_id : mesh->get_device_ids()) {
            auto chip_claimed = svc.claimed_cores(device_id);
            claimed.insert(chip_claimed.begin(), chip_claimed.end());
        }
        return claimed;
    }
    return svc.claimed_cores(device->id());
}
}  // namespace

bool detail::ProgramImpl::cb_regions_touch_service_cores(const IDevice* device) const {
    const auto& svc = tt::tt_metal::MetalContext::instance(context_id_).get_service_core_manager().impl();
    if (!svc.has_any_claims()) {
        return false;
    }
    // Test the CB ranges against the claimed cores (usually a few dispatch-column cores), not core by core.
    const auto claimed = claimed_cores_behind(svc, device);
    auto range_touches = [&](const CoreRange& range) {
        return std::any_of(claimed.begin(), claimed.end(), [&](const CoreCoord& core) { return range.contains(core); });
    };
    for (const auto& cb_allocator : this->cb_allocation_metadata_.regions) {
        if (range_touches(cb_allocator.core_range)) {
            return true;
        }
    }
    for (const auto& cb : circular_buffers_) {
        for (const auto& range : cb->core_ranges().ranges()) {
            if (range_touches(range)) {
                return true;
            }
        }
    }
    return false;
}

void detail::ProgramImpl::cache_simple_l1_validation(const IDevice* device) {
    const auto& svc = MetalContext::instance(context_id_).get_service_core_manager().impl();
    // Claims change only sequentially (see ServiceCoreManagerImpl), so the generation read here matches
    // the claims the full validation just checked against.
    this->simple_l1_validation_claims_gen_ = svc.claims_generation();
    this->simple_l1_validation_touches_service_ = this->cb_regions_touch_service_cores(device);
    this->simple_l1_validation_cached_ =
        device->allocator_impl()->get_config().allocator_mode == AllocatorMode::LOCKSTEP;
    this->simple_l1_validation_manager_id_ = device->get_active_sub_device_manager_id();
}

bool detail::ProgramImpl::simple_l1_validation_usable(const IDevice* device) const {
    const auto& svc = MetalContext::instance(context_id_).get_service_core_manager().impl();
    // Service claims matter only to CB regions on a claimed core; with claims unchanged since the
    // last full validation and no such region, the lockstep frontier check is still complete.
    return this->simple_l1_validation_cached_ && !this->simple_l1_validation_touches_service_ &&
           this->simple_l1_validation_claims_gen_ == svc.claims_generation() &&
           device->get_active_sub_device_manager_id() == this->simple_l1_validation_manager_id_ &&
           device->allocator_impl()->get_config().allocator_mode == AllocatorMode::LOCKSTEP;
}

void detail::ProgramImpl::validate_circular_buffer_core_ranges(const IDevice* device) {
    auto grid_size = device->compute_with_storage_grid_size();
    // Flatten MeshDevice into constituent physical devices so ServiceCoreManager (keyed by ChipId) can be queried per
    // core. Mirrors validate_circular_buffer_region.
    const auto& svc = tt::tt_metal::MetalContext::instance(context_id_).get_service_core_manager().impl();
    std::unordered_set<CoreCoord> claimed;
    if (svc.has_any_claims()) {
        claimed = claimed_cores_behind(svc, device);
    }
    auto entirely_on_service_cores = [&](const CoreRange& cr) {
        if (claimed.empty()) {
            return false;
        }
        for (uint32_t x = cr.start_coord.x; x <= cr.end_coord.x; ++x) {
            for (uint32_t y = cr.start_coord.y; y <= cr.end_coord.y; ++y) {
                if (!claimed.contains(CoreCoord{x, y})) {
                    return false;
                }
            }
        }
        return true;
    };
    for (const auto& cb : circular_buffers_) {
        for (const auto& cr : cb->core_ranges().ranges()) {
            const bool in_worker_grid = cr.end_coord.x < grid_size.x && cr.end_coord.y < grid_size.y;
            TT_FATAL(
                in_worker_grid || entirely_on_service_cores(cr),
                "Circular buffer core range {} in program {} exceeds device compute grid ({}x{}) and is "
                "not entirely on cores claimed via ServiceCoreManager",
                cr.str(),
                this->id,
                grid_size.x,
                grid_size.y);
        }
    }
}

void detail::ProgramImpl::init_semaphores(
    const IDevice& device, const CoreCoord& logical_core, uint32_t programmable_core_type_index) const {
    MetalContext& metal_ctx = MetalContext::instance(context_id_);
    const auto& hal = metal_ctx.hal();
    HalProgrammableCoreType programmable_core_type = hal.get_programmable_core_type(programmable_core_type_index);
    uint64_t kernel_config_base = hal.get_dev_noc_addr(programmable_core_type, HalL1MemAddrType::KERNEL_CONFIG);
    uint64_t addr = kernel_config_base + this->program_configs_[programmable_core_type_index].sem_offset;
    CoreType core_type = hal.get_core_type(programmable_core_type_index);
    auto semaphores_on_core = this->semaphores_on_core(logical_core, core_type);
    for (auto semaphore : semaphores_on_core) {
        metal_ctx.get_cluster().write_core(
            device.id(),
            device.virtual_core_from_logical_core(logical_core, core_type),
            std::vector{semaphore.get().initial_value()},
            addr + semaphore.get().offset());
    }
}

void detail::ProgramImpl::validate_semaphore_id(
    const CoreRangeSet& crs, uint32_t semaphore_id, CoreType core_type) const {
    TT_FATAL(semaphore_id < NUM_SEMAPHORES, "Semaphore id {} exceeds max value {}", semaphore_id, NUM_SEMAPHORES - 1);

    for (const auto& core_range : crs.ranges()) {
        for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
            for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                CoreCoord logical_core(x, y);
                auto existing_semaphores = semaphores_on_core(logical_core, core_type);
                for (const auto& semaphore : existing_semaphores) {
                    TT_FATAL(
                        semaphore.get().id() != semaphore_id,
                        "Semaphore id {} already in use on core {}",
                        semaphore_id,
                        logical_core.str());
                }
            }
        }
    }
}

void detail::ProgramImpl::add_semaphore(
    const CoreRangeSet& crs, uint32_t semaphore_id, uint32_t init_value, CoreType core_type) {
    TT_FATAL(this->compiled_.empty(), "Cannot add semaphore to an already compiled program {}", this->id);
    validate_semaphore_id(crs, semaphore_id, core_type);
    const uint32_t l1_alignment = MetalContext::instance(context_id_).hal().get_alignment(HalMemType::L1);
    semaphores_.emplace_back(Semaphore(crs, semaphore_id, init_value, l1_alignment, core_type));
}

uint32_t detail::ProgramImpl::create_semaphore(const CoreRangeSet& crs, uint32_t initial_value, CoreType core_type) {
    TT_FATAL(!crs.ranges().empty(), "Expecting a non-empty CoreRangeSet!");
    TT_FATAL(
        MetalContext::instance(context_id_).is_coord_in_range(crs.ranges().back().end_coord, core_type),
        "Coordinates out of range");

    std::optional<uint32_t> semaphore_id;
    std::bitset<NUM_SEMAPHORES> used_semaphore_ids;
    for (const auto& core_range : crs.ranges()) {
        for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
            for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                CoreCoord logical_core(x, y);
                auto existing = this->semaphores_on_core(logical_core, core_type);
                if (existing.size() == NUM_SEMAPHORES) {
                    TT_THROW(
                        "Cannot add semaphore on core {}. Max number of semaphores ({}) reached!",
                        logical_core.str(),
                        NUM_SEMAPHORES);
                }
                for (const auto& semaphore : existing) {
                    used_semaphore_ids.set(semaphore.get().id());
                }
            }
        }
    }
    for (uint32_t sem_id = 0; sem_id < NUM_SEMAPHORES; sem_id++) {
        if (!used_semaphore_ids.test(sem_id)) {
            semaphore_id = sem_id;
            break;
        }
    }
    TT_FATAL(
        semaphore_id.has_value(),
        "Unable to initialize semaphore on CoreRangeSet {}: all {} IDs are in use",
        crs.str(),
        NUM_SEMAPHORES);

    this->add_semaphore(crs, *semaphore_id, initial_value, core_type);
    return *semaphore_id;
}

std::vector<std::vector<CoreCoord>> detail::ProgramImpl::logical_cores() const {
    std::vector<std::vector<CoreCoord>> cores_in_program;
    std::vector<std::set<CoreCoord>> unique_cores;
    for (uint32_t programmable_core_type_index = 0; programmable_core_type_index < kernels_.size();
         programmable_core_type_index++) {
        const auto& kernels = this->kernels_[programmable_core_type_index];
        cores_in_program.push_back({});
        unique_cores.push_back({});
        for (const auto& [id, kernel] : kernels) {
            for (auto core : kernel->logical_cores()) {
                if (unique_cores[programmable_core_type_index].contains(core)) {
                    continue;
                }
                unique_cores[programmable_core_type_index].insert(core);
                cores_in_program[programmable_core_type_index].push_back(core);
            }
        }
    }
    return cores_in_program;
}

void detail::ProgramImpl::set_remote_circular_buffer_init(const std::shared_ptr<Kernel>& kernel) const {
    const auto& kernel_defines = kernel->defines();
    const std::string reserved_defines[] = {"ALIGN_LOCAL_CBS_TO_REMOTE_CBS"};
    for (const auto& str : reserved_defines) {
        TT_FATAL(!kernel_defines.contains(str), "{} is a reserved define and can't be manually set", str);
    }
    std::string align_code;
    std::unordered_set<CBHandle> initialized_cbs;
    std::unordered_set<uint8_t> remote_cb_indices;
    for (auto logical_cr : kernel->logical_coreranges()) {
        const auto& cbs_on_core = this->circular_buffers_on_corerange(logical_cr);
        for (const auto& circular_buffer : cbs_on_core) {
            if (circular_buffer->remote_buffer_indices().empty() || initialized_cbs.contains(circular_buffer->id())) {
                continue;
            }
            initialized_cbs.insert(circular_buffer->id());
            auto remote_cb_index = *circular_buffer->remote_buffer_indices().begin();
            remote_cb_indices.insert(remote_cb_index);

            // We only need the first remote buffer index
            if (!circular_buffer->local_buffer_indices().empty()) {
                align_code += fmt::format(
                    "experimental::align_local_cbs_to_remote_cb<{}>({},{{",
                    circular_buffer->local_buffer_indices().size(),
                    remote_cb_index);
                for (auto buffer_index : circular_buffer->local_buffer_indices()) {
                    align_code += fmt::format("{},", buffer_index);
                }
                align_code.back() = '}';
                align_code.append(");");
            }
        }
    }
    if (!remote_cb_indices.empty()) {
        std::map<std::string, std::string> defines;
        if (!align_code.empty()) {
            defines["ALIGN_LOCAL_CBS_TO_REMOTE_CBS"] = align_code;
        }
        kernel->add_defines(defines);
    }
}

void detail::ProgramImpl::set_cb_data_fmt_and_tile(
    const std::vector<CoreRange>& crs, JitBuildOptions& build_options) const {
    TTZoneScopedD(PROGRAM);
    for (const auto& logical_cr : crs) {
        const auto& cbs_on_core = this->circular_buffers_on_corerange(logical_cr);
        for (const auto& circular_buffer : cbs_on_core) {
            for (auto buffer_index : circular_buffer->buffer_indices()) {
                const CBIndex cb_index = static_cast<CBIndex>(buffer_index);
                const DataFormat data_format = circular_buffer->data_format(buffer_index);
                const auto& tile_opt = circular_buffer->tile(buffer_index);
                const auto& unpack_geom = circular_buffer->unpack_face_geometry(buffer_index);
                build_options.set_cb_data_fmt_tile_and_face_geometry(cb_index, data_format, tile_opt, unpack_geom);
            }
        }
    }
}

void detail::ProgramImpl::populate_dispatch_data(IDevice* device) {
    // Devices without dispatch firmware take no dispatch commands
    if (!tt::tt_metal::MetalContext::instance(extract_context_id(device)).get_cluster().runs_dispatch_firmware()) {
        return;
    }

    auto extract_dst_noc_unicast_info =
        [&device](
            const auto& ranges, const CoreType core_type) -> std::vector<std::pair<transfer_info_cores, uint32_t>> {
        // This API extracts all the pairs of noc multicast encodings given a set of core ranges
        std::vector<std::pair<transfer_info_cores, uint32_t>> dst_noc_unicast_info;
        size_t num_cores = 0;
        for (const CoreRange& core_range : ranges) {
            num_cores += core_range.size();
        }
        dst_noc_unicast_info.reserve(num_cores);
        for (const CoreRange& core_range : ranges) {
            for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
                for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                    CoreCoord virtual_coord = device->virtual_core_from_logical_core(CoreCoord({x, y}), core_type);
                    dst_noc_unicast_info.push_back(std::make_pair(virtual_coord, /*num_mcast_dests=*/0));
                }
            }
        }
        return dst_noc_unicast_info;
    };

    // Circular Buffer Configs handled in progrm_dispatch::update_program_dispatch_commands

    // Assume here and in command queue that kg_buffers is populated with multicast buffers first then unicast buffers
    // Program Binaries and Go Signals
    // TODO: cleanup put the WORKERS and ETH logic together..

    // All program binaries will be packed into a single buffer in memory
    std::vector<uint32_t> binaries_data;
    // Map is used to look up transfer info by kernel id when we populate data ordered by core groups
    std::unordered_map<KernelHandle, kernel_bins_transfer_info> kernel_transfer_info;
    const uint64_t build_key = MetalContext::instance(extract_context_id(device))
                                   .build_env_manager()
                                   .get_device_build_env(device->build_id())
                                   .build_key();
    // This is generic for workers and eth cores
    for (const auto& kernels : this->kernels_) {
        for (const auto& [kernel_id, kernel] : kernels) {
            const auto& binaries = kernel->binaries(build_key);
            std::vector<uint32_t> dst_base_addrs;
            std::vector<uint32_t> page_offsets;
            std::vector<uint32_t> lengths;
            std::vector<uint32_t> processor_ids;
            uint32_t transfer_info_index = 0;

            for (size_t sub_kernel_index = 0; sub_kernel_index < binaries.size(); ++sub_kernel_index) {
                const ll_api::memory& kernel_bin = *binaries[sub_kernel_index];

                // TODO: Pack erisc spans too, and then everything is
                // one span
                uint32_t num_spans = kernel_bin.num_spans();
                dst_base_addrs.resize(dst_base_addrs.size() + num_spans);
                page_offsets.resize(page_offsets.size() + num_spans);
                lengths.resize(lengths.size() + num_spans);
                processor_ids.resize(processor_ids.size() + num_spans);

                kernel_bin.process_spans(
                    [&](std::vector<uint32_t>::const_iterator mem_ptr, uint64_t dst, uint32_t len) {
                        // Set dst for eth kernels until they move to ring buffer
                        dst_base_addrs[transfer_info_index] = dst;
                        page_offsets[transfer_info_index] =
                            binaries_data.size() * sizeof(uint32_t) / HostMemDeviceCommand::PROGRAM_PAGE_SIZE;
                        lengths[transfer_info_index] = len * sizeof(uint32_t);
                        processor_ids[transfer_info_index] = kernel->get_kernel_processor_type(sub_kernel_index);

                        binaries_data.insert(binaries_data.end(), mem_ptr, mem_ptr + len);
                        binaries_data.resize(
                            tt::align(binaries_data.size(), HostMemDeviceCommand::PROGRAM_PAGE_SIZE / sizeof(uint32_t)),
                            0);
                        transfer_info_index++;
                    });
            }

            kernel_transfer_info.emplace(
                kernel_id,
                kernel_bins_transfer_info{
                    .core_type = kernel->get_kernel_programmable_core_type(),
                    .processor_class = kernel->get_kernel_processor_class(),
                    .dst_base_addrs = std::move(dst_base_addrs),
                    .page_offsets = std::move(page_offsets),
                    .lengths = std::move(lengths),
                    .processor_ids = std::move(processor_ids),
                });
        }
    }

    if (!binaries_data.empty()) {
        this->program_transfer_info.binary_data = binaries_data;
    }

    std::uint32_t num_active_cores = 0;
    const auto& hal = MetalContext::instance(context_id_).hal();
    for (uint32_t index = 0; index < hal.get_programmable_core_type_count(); index++) {
        CoreType core_type = hal.get_core_type(index);
        for (const auto& kernel_group : this->get_kernel_groups(index)) {
            if (hal.get_supports_receiving_multicasts(index)) {
                // Below assumes core has a kernel config buffer
                std::vector<multicast_transfer_info> dst_noc_multicast_info =
                    extract_dst_noc_multicast_info(device, kernel_group->core_ranges.ranges(), core_type);
                std::vector<KernelHandle> kernel_ids;
                kernel_ids.reserve(kernel_group->kernel_ids.size());
                for (auto kernel_id : kernel_group->kernel_ids) {
                    KernelHandle device_local_kernel_id = program_dispatch::get_device_local_kernel_handle(kernel_id);
                    kernel_ids.push_back(device_local_kernel_id);
                    auto kernel = this->get_kernel(device_local_kernel_id);
                    auto processor_class = kernel->get_kernel_processor_class();
                    auto& transfer_info = kernel_transfer_info.at(device_local_kernel_id);
                    for (uint32_t span_idx = 0; span_idx < transfer_info.dst_base_addrs.size(); span_idx++) {
                        auto processor_type = transfer_info.processor_ids[span_idx];
                        auto processor_index = hal.get_processor_index(
                            hal.get_programmable_core_type(index), processor_class, processor_type);
                        transfer_info.dst_base_addrs[span_idx] = kernel_group->kernel_text_offsets[processor_index];
                    }
                }

                for (const auto& transfer_info : dst_noc_multicast_info) {
                    for (const auto& kernel_id : kernel_ids) {
                        this->program_transfer_info.kernel_bins.emplace_back(
                            transfer_info.cores, transfer_info.num_dests, kernel_transfer_info.at(kernel_id));
                    }
                }
            } else {
                // Non-multicast cores are dispatched via unicast. Historically this was only ETH, but
                // DRAM programmable cores (e.g. the tensor-prefetcher DRISC senders) are also unicast-only
                // and take the same path — extract_dst_noc_unicast_info handles either core type. The
                // branch above (get_supports_receiving_multicasts) is the authoritative hal query, so no
                // enumerated core-type check is needed here.
                std::vector<std::pair<transfer_info_cores, uint32_t>> dst_noc_unicast_info =
                    extract_dst_noc_unicast_info(kernel_group->core_ranges.ranges(), core_type);

                // No checks for max dispatch class
                // Validated during CreateKernel if the requested processor is supported
                std::vector<KernelHandle> kernel_ids;
                kernel_ids.reserve(kernel_group->kernel_ids.size());
                for (auto kernel_id : kernel_group->kernel_ids) {
                    KernelHandle device_local_kernel_id = program_dispatch::get_device_local_kernel_handle(kernel_id);
                    auto kernel = this->get_kernel(device_local_kernel_id);
                    kernel_ids.push_back(device_local_kernel_id);

                    // Update destination address by kernel config offset
                    if (hal.get_core_kernel_stored_in_config_buffer(hal.get_programmable_core_type(index))) {
                        auto processor_class = kernel->get_kernel_processor_class();
                        auto& transfer_info = kernel_transfer_info.at(device_local_kernel_id);
                        for (uint32_t span_idx = 0; span_idx < transfer_info.dst_base_addrs.size(); span_idx++) {
                            auto processor_type = transfer_info.processor_ids[span_idx];
                            auto processor_index = hal.get_processor_index(
                                hal.get_programmable_core_type(index), processor_class, processor_type);
                            transfer_info.dst_base_addrs[span_idx] = kernel_group->kernel_text_offsets[processor_index];
                        }
                    }
                }

                for (const auto& [cores, num_mcast_dsts] : dst_noc_unicast_info) {
                    for (const auto& kernel_id : kernel_ids) {
                        this->program_transfer_info.kernel_bins.emplace_back(
                            cores, num_mcast_dsts, kernel_transfer_info.at(kernel_id));
                    }
                }
            }
        }
        num_active_cores += this->logical_cores()[index].size();
    }

    this->program_transfer_info.num_active_cores = num_active_cores;
}

ProgramConfig& detail::ProgramImpl::get_program_config(uint32_t programmable_core_type_index) {
    return this->program_configs_[programmable_core_type_index];
}

const ProgramConfig& detail::ProgramImpl::get_program_config(uint32_t programmable_core_type_index) const {
    return this->program_configs_[programmable_core_type_index];
}

void detail::ProgramImpl::set_launch_msg_sem_offsets() {
    const auto& hal = MetalContext::instance(context_id_).hal();
    for (uint32_t kg_type_index = 0; kg_type_index < hal.get_programmable_core_type_count(); kg_type_index++) {
        for (auto& kg : this->get_kernel_groups(kg_type_index)) {
            auto sem_offset = kg->launch_msg.view().kernel_config().sem_offset();
            for (uint32_t sem_type_index = 0; sem_type_index < hal.get_programmable_core_type_count();
                 sem_type_index++) {
                sem_offset[sem_type_index] = this->program_configs_[sem_type_index].sem_offset;
            }
        }
    }
}

uint32_t& detail::ProgramImpl::get_program_config_size(uint32_t programmable_core_type_index) {
    return this->program_config_sizes_[programmable_core_type_index];
}

namespace {

// The objects whose configs fast dispatch writes to the kernel-config ring of every core they are on: WORKER
// semaphores (it writes no ETH ones) and circular and dataflow buffers. Calls visit(cores, name) for each, where
// name() describes the object for an error message.
template <typename Visit>
void for_each_dispatched_object(const detail::ProgramImpl& program, Visit&& visit) {
    for (const Semaphore& semaphore : program.semaphores()) {
        if (semaphore.core_type() == CoreType::WORKER) {
            visit(semaphore.core_range_set(), [&] { return fmt::format("semaphore {}", semaphore.id()); });
        }
    }
    for (const auto& circular_buffer : program.circular_buffers()) {
        visit(circular_buffer->core_ranges(), [&] {
            const auto& indices = circular_buffer->buffer_indices();
            return fmt::format(
                "circular buffer (indices {})", fmt::join(std::set<uint32_t>(indices.begin(), indices.end()), ", "));
        });
    }
    for (const auto& dataflow_buffer : program.dataflow_buffers()) {
        visit(dataflow_buffer->core_ranges, [&] { return fmt::format("dataflow buffer {}", dataflow_buffer->id); });
    }
}

}  // namespace

const std::vector<SubDeviceId>& detail::ProgramImpl::determine_sub_device_ids(const IDevice* device) {
    const auto& metal_ctx = MetalContext::instance(context_id_);
    const auto& hal = metal_ctx.hal();
    // We need to calculate the sub_device_id when we haven't compiled the program yet, or this is the first time we
    // are getting the sub_device_ids after compilation
    auto sub_device_manager_id = device->get_active_sub_device_manager_id();
    auto& sub_device_ids_map = this->sub_device_ids_[device->id()];
    auto sub_device_ids = sub_device_ids_map.find(sub_device_manager_id);
    if (this->compiled_.empty() || sub_device_ids == sub_device_ids_map.end()) {
        if (!metal_ctx.rtoptions().get_fast_dispatch() ||
            sub_device_manager_id == device->get_default_sub_device_manager_id()) {
            // No sub device manager, nothing to validate
            auto [sub_device_ids, _] =
                sub_device_ids_map.insert_or_assign(sub_device_manager_id, std::vector<SubDeviceId>{SubDeviceId{0}});
            return sub_device_ids->second;
        }
        std::unordered_set<SubDeviceId> used_sub_device_ids;
        auto find_sub_device_ids = [&](HalProgrammableCoreType core_type) {
            auto core_type_index = hal.get_programmable_core_type_index(core_type);
            if (core_type_index == -1) {
                return;
            }
            const auto& program_kgs = this->get_kernel_groups(hal.get_programmable_core_type_index(core_type));
            uint32_t num_intersections = 0;
            uint32_t num_cores = 0;
            for (const auto& kg : program_kgs) {
                for (size_t i = 0; i < device->num_sub_devices(); ++i) {
                    const auto& sub_device_cores =
                        device->worker_cores(core_type, SubDeviceId{static_cast<unsigned char>(i)});
                    auto intersection = sub_device_cores.intersection(kg->core_ranges);
                    if (!intersection.empty()) {
                        used_sub_device_ids.insert(SubDeviceId{static_cast<unsigned char>(i)});
                        num_intersections += intersection.num_cores();
                    }
                }
                num_cores += kg->core_ranges.num_cores();
            }
            TT_FATAL(
                num_intersections == num_cores,
                "Kernel group cores do not match sub device cores for programmable core type {}: program {} has "
                "kernels on {}, in no sub-device of the loaded sub-device manager",
                enchantum::to_string(core_type),
                this->get_id(),
                [&] {  // evaluated only on failure
                    CoreRangeSet kernel_cores;
                    for (const auto& kg : program_kgs) {
                        kernel_cores = kernel_cores.merge(kg->core_ranges);
                    }
                    for (size_t i = 0; i < device->num_sub_devices(); ++i) {
                        kernel_cores = kernel_cores.subtract(
                            device->worker_cores(core_type, SubDeviceId{static_cast<unsigned char>(i)}));
                    }
                    return kernel_cores.str();
                }());
        };
        find_sub_device_ids(HalProgrammableCoreType::TENSIX);
        find_sub_device_ids(HalProgrammableCoreType::ACTIVE_ETH);
        // Objects place the program too: their configs are ordered only against the program's own sub-device, so on
        // another sub-device's cores they would overwrite the configs of whatever runs there. Unlike kernels, objects
        // may sit on worker cores in no sub-device, where nothing runs.
        for_each_dispatched_object(*this, [&](const CoreRangeSet& cores, const auto& /*name*/) {
            for (size_t i = 0; i < device->num_sub_devices(); ++i) {
                const SubDeviceId sub_device_id{static_cast<unsigned char>(i)};
                if (cores.intersects(device->worker_cores(HalProgrammableCoreType::TENSIX, sub_device_id))) {
                    used_sub_device_ids.insert(sub_device_id);
                }
            }
        });
        // A program on several sub-devices, or on none, is refused when its workload is dispatched.
        auto [sub_device_ids, _] = sub_device_ids_map.insert_or_assign(
            sub_device_manager_id, std::vector<SubDeviceId>(used_sub_device_ids.begin(), used_sub_device_ids.end()));
        return sub_device_ids->second;
    }
    return sub_device_ids->second;
}

std::string detail::ProgramImpl::describe_on_sub_device(const IDevice* device, SubDeviceId sub_device_id) {
    const auto& hal = MetalContext::instance(context_id_).hal();
    std::vector<std::string> placed;
    for (const auto core_type : {HalProgrammableCoreType::TENSIX, HalProgrammableCoreType::ACTIVE_ETH}) {
        const auto core_type_index = hal.get_programmable_core_type_index(core_type);
        if (core_type_index == -1) {
            continue;
        }
        CoreRangeSet kernel_cores;
        for (const auto& kg : this->get_kernel_groups(core_type_index)) {
            kernel_cores = kernel_cores.merge(kg->core_ranges);
        }
        kernel_cores = kernel_cores.intersection(device->worker_cores(core_type, sub_device_id));
        if (!kernel_cores.empty()) {
            placed.push_back(fmt::format("{} kernels on {}", enchantum::to_string(core_type), kernel_cores.str()));
        }
    }
    for_each_dispatched_object(*this, [&](const CoreRangeSet& cores, const auto& name) {
        const CoreRangeSet cores_there =
            cores.intersection(device->worker_cores(HalProgrammableCoreType::TENSIX, sub_device_id));
        if (!cores_there.empty()) {
            placed.push_back(fmt::format("{} on {}", name(), cores_there.str()));
        }
    });
    return fmt::format("{}", fmt::join(placed, ", "));
}

void ProgramImpl::generate_dispatch_commands(distributed::MeshDevice* mesh_device, bool use_prefetcher_cache) {
    uint64_t command_hash = *mesh_device->get_active_sub_device_manager_id();

    uint64_t device_hash = mesh_device->impl()
                               .metal_context()
                               .build_env_manager()
                               .get_device_build_env(mesh_device->build_id())
                               .build_key();
    if (not mesh_device->impl().metal_env().get_hal().is_coordinate_virtualization_enabled()) {
        ttsl::hash::hash_combine(device_hash, mesh_device->id());
    }
    if (!is_cached()) {
        set_cached(device_hash);
    } else {
        TT_FATAL(
            *get_cached() == device_hash,
            "Enqueueing a Program across devices with different cores harvested is not supported, unless coordinate "
            "virtualization is enabled (only enabled on Wormhole and above).");
    }
    auto& cached_program_command_sequences = this->get_cached_program_command_sequences();
    if (!cached_program_command_sequences.contains(command_hash)) {
        // Programs currently only support spanning a single sub-device
        auto sub_device_id = this->determine_sub_device_ids(mesh_device).at(0);
        ProgramCommandSequence program_command_sequence{mesh_device->impl().metal_context()};
        program_dispatch::insert_empty_program_dispatch_preamble_cmd(program_command_sequence);
        program_dispatch::insert_stall_cmds(program_command_sequence, sub_device_id);
        program_dispatch::assemble_device_commands(
            program_command_sequence, *this, mesh_device, sub_device_id, use_prefetcher_cache);

        program_command_sequence.kernel_bins_sizeB = this->kernel_bins_sizeB;
        program_command_sequence.prefetcher_cache_used = use_prefetcher_cache;

        cached_program_command_sequences.insert({command_hash, std::move(program_command_sequence)});
    } else {
        TT_ASSERT(
            cached_program_command_sequences.at(command_hash).prefetcher_cache_used == use_prefetcher_cache,
            "Prefetcher cache used mismatch for program {} on device {}",
            this->get_id(),
            mesh_device->id());
    }
}

void ProgramImpl::generate_trace_dispatch_commands(distributed::MeshDevice* mesh_device, bool use_prefetcher_cache) {
    uint64_t command_hash = *mesh_device->get_active_sub_device_manager_id();

    uint64_t device_hash = mesh_device->impl()
                               .metal_context()
                               .build_env_manager()
                               .get_device_build_env(mesh_device->build_id())
                               .build_key();
    if (not mesh_device->impl().metal_env().get_hal().is_coordinate_virtualization_enabled()) {
        device_hash = (device_hash << 32) | (mesh_device->id());
    }
    if (!is_cached()) {
        set_cached(device_hash);
    } else {
        TT_FATAL(
            *get_cached() == device_hash,
            "Enqueueing a Program across devices with different cores harvested is not supported, unless coordinate "
            "virtualization is enabled (only enabled on Wormhole and above).");
    }
    auto& trace_cached_program_command_sequences = get_trace_cached_program_command_sequences();
    if (!trace_cached_program_command_sequences.contains(command_hash)) {
        // Programs currently only support spanning a single sub-device
        auto sub_device_id = this->determine_sub_device_ids(mesh_device).at(0);
        ProgramCommandSequence program_command_sequence{mesh_device->impl().metal_context()};
        program_dispatch::insert_empty_program_dispatch_preamble_cmd(program_command_sequence);
        program_dispatch::insert_stall_cmds(program_command_sequence, sub_device_id);
        program_dispatch::assemble_device_commands(
            program_command_sequence, *this, mesh_device, sub_device_id, use_prefetcher_cache);
        program_command_sequence.prefetcher_cache_used = use_prefetcher_cache;
        program_command_sequence.kernel_bins_sizeB = this->kernel_bins_sizeB;
        // TODO: We currently do not have a mechanism of removing entries in the cache when a manager is removed
        // This means programs will contain stale entries in the cache until the program is deleted
        trace_cached_program_command_sequences.insert({command_hash, std::move(program_command_sequence)});
    } else {
        TT_ASSERT(
            trace_cached_program_command_sequences.at(command_hash).prefetcher_cache_used == use_prefetcher_cache,
            "Prefetcher cache used mismatch for program {} on device {}",
            this->get_id(),
            mesh_device->id());
    }
}

// The context a program is compiled in, or its builds are queued for: the device's.
ContextId detail::ProgramImpl::check_compile_context(IDevice* device) const {
    const ContextId device_context_id = extract_context_id(device);
    // The no-argument CreateProgram() / Program() always store DEFAULT_CONTEXT_ID because no MetalEnv/device is
    // available at construction. MetalContext::instance(DEFAULT_CONTEXT_ID) already bridges that
    // case: when slot 0 is empty it aliases to a live non-default context (mock-only /
    // coexistence) instead of opening silicon. Allow DEFAULT programs on any device so that
    // bridge keeps working; do not overwrite context_id_. Reject only a real mismatch where the
    // program was explicitly bound (CreateProgram(MeshDevice&) or the Metal 2.0 Program constructor) to a
    // different context.
    TT_FATAL(
        context_id_ == DEFAULT_CONTEXT_ID || context_id_ == device_context_id,
        "Program {} was created for context_id {} but is being compiled on a device from context_id {}. "
        "A program bound to a non-default context must be compiled on a device from that same context "
        "(CreateProgram(MeshDevice&) / Metal 2.0 Program(MeshDevice&, const ProgramSpec&)).",
        this->id,
        context_id_.get(),
        device_context_id.get());
    return device_context_id;
}

// What a kernel's build is made of, for compile() and for queue_builds(): the build options and the kernel hash.
// It writes `kernel` (the remote circular buffer define, the full name): queue_builds() passes a private copy.
std::pair<JitBuildOptions, size_t> detail::ProgramImpl::prepare_kernel_build(
    const std::shared_ptr<Kernel>& kernel, const DeviceBuildEnv& build_env) const {
    JitBuildOptions build_options(build_env.build_env);
    kernel->set_build_options(build_options);
    if (this->compiled_.empty()) {
        this->set_remote_circular_buffer_init(kernel);
    }
    this->set_cb_data_fmt_and_tile(kernel->logical_coreranges(), build_options);
    this->set_dfb_data_fmt_and_tile(kernel->logical_coreranges(), build_options);
    this->set_dfb_page_order_define(kernel);

    check_fp8_dest_acc(*kernel, build_options);

    auto kernel_hash = detail::KernelCompileHash(kernel, build_options, build_env.build_key());

    const std::string kernel_path_suffix = kernel->name() + "/" + std::to_string(kernel_hash) + "/";
    kernel->set_full_name(kernel_path_suffix);
    build_options.set_name(kernel_path_suffix);

    return std::pair{std::move(build_options), kernel_hash};
}

void detail::ProgramImpl::queue_builds(IDevice* device, bool force_slow_dispatch) {
    // Through a const reference: listing builds changes nothing in the program or in its kernels.
    std::as_const(*this).list_kernel_builds(device, force_slow_dispatch);
}

void detail::ProgramImpl::list_kernel_builds(IDevice* device, bool force_slow_dispatch) const {
    auto& device_context = MetalContext::instance(this->check_compile_context(device));
    // Only a mock queues kernel builds; on any other device compile() builds them.
    TT_FATAL(
        device_context.get_cluster().get_target_device_type() == tt::TargetDevice::Mock,
        "The kernel builds of program {} can be queued only on a mock device",
        this->get_id());
    // A job is built after the device has closed, from a frozen copy of its build environment that it co-owns.
    const std::shared_ptr<const DeviceBuildEnv> build_env =
        device_context.build_env_manager().get_frozen_build_env(device->build_id());
    if (compiled_.contains(build_env->build_key())) {
        return;
    }
    TT_FATAL(
        device->is_initialized(),
        "Device needs to be initialized before the kernel builds of program {} are queued!",
        this->get_id());
    for (const auto& kernels : kernels_) {
        for (const auto& [id, kernel] : kernels) {
            validate_kernel_placement(force_slow_dispatch, kernel, device->build_id());
        }
    }

    for (const auto& kernels : kernels_) {
        for (const auto& [id, kernel] : kernels) {
            // The program's kernel is not written: the build is prepared on a private copy, which the job then
            // keeps as its settings.
            const std::shared_ptr<Kernel> snapshot = kernel->build_snapshot();
            // A kernel class without a snapshot is not queued; the real run builds it.
            if (snapshot == nullptr) {
                continue;
            }
            auto [build_options, kernel_hash] = this->prepare_kernel_build(snapshot, *build_env);
            // Precompiled binaries on disk are loaded, not built. Asked of the prepared copy: the lookup goes by the
            // kernel's full name, which the program's own kernel does not have before its compile.
            if (precompiled_kernel_binaries(snapshot, device, kernel_hash)) {
                continue;
            }
            if (!claim_kernel_build(kernel_hash)) {
                continue;
            }
            // A job owns what it holds: the options carry no pointer to caller memory.
            TT_ASSERT(build_options.hlk_desc.get_hlk_args() == nullptr);
            try {
                std::optional<KernelBuildPlan> plan =
                    kernel->build_plan(device_context.build_env_manager(), *build_env, device_context.hal());
                // Nor is one without a build plan.
                if (!plan.has_value()) {
                    unclaim_kernel_build(kernel_hash);
                    continue;
                }
                list_kernel_build(KernelBuildJob{
                    .kernel_hash = kernel_hash,
                    .kernel_name = snapshot->get_full_kernel_name(),
                    .env = build_env,
                    .settings = snapshot,
                    .source = snapshot->kernel_source(),
                    .plan = std::move(*plan),
                    .options = std::move(build_options)});
            } catch (...) {
                // What the plan throws is what compile() would throw; the hash can be listed again.
                unclaim_kernel_build(kernel_hash);
                throw;
            }
        }
    }
}

void detail::ProgramImpl::compile(IDevice* device, bool force_slow_dispatch) {
    // Always-on zone: tools/tracy reports "CompileProgram" as a default child call of ops.
    TTZoneScopedDN(PROGRAM, "CompileProgram");

    const ContextId device_context_id = this->check_compile_context(device);

    auto& device_context = MetalContext::instance(device_context_id);
    const auto& cluster = device_context.get_cluster();

    const auto& build_env = device_context.build_env_manager().get_device_build_env(device->build_id());

    if (compiled_.contains(build_env.build_key())) {
        Inspector::program_compile_already_exists(this, device, build_env.build_key());
        return;
    }
    ScopedBusyClock compile_busy(kProgramCompileBusy);
    // Forget sub-devices derived before the first compile, for every manager and device: they may predate the program's
    // last kernels and objects.
    if (compiled_.empty()) {
        this->sub_device_ids_.clear();
    }

    Inspector::program_compile_started(this, device, build_env.build_key());

    auto validate_kernel_placements = [&]() {
        for (const auto& kernels : kernels_) {
            for (const auto& [id, kernel] : kernels) {
                validate_kernel_placement(force_slow_dispatch, kernel, device->build_id());
            }
        }
    };

    // An emulated device builds its kernels for the host (tt-emule's JIT), not as RISC-V binaries. It runs the
    // placement and FP8 checks of the silicon path below, so a program silicon rejects is rejected here too.
    if (cluster.get_target_device_type() == tt::TargetDevice::Emule) {
        validate_kernel_placements();
        for (const auto& kernels : kernels_) {
            for (const auto& [id, kernel] : kernels) {
                JitBuildOptions build_options(build_env.build_env);
                kernel->set_build_options(build_options);
                this->set_cb_data_fmt_and_tile(kernel->logical_coreranges(), build_options);
                this->set_dfb_data_fmt_and_tile(kernel->logical_coreranges(), build_options);
                check_fp8_dest_acc(*kernel, build_options);
            }
        }
        Program program(shared_from_this());
        emule::compile_program(device, program, build_env);
        compiled_.insert(build_env.build_key());
        Inspector::program_compile_finished(this, device, build_env.build_key());
        return;
    }

    TT_FATAL(
        device->is_initialized(),
        "Device needs to be initialized before program {} compilation! Generating headers for banking information is "
        "dependent on information that is set during device initialization.",
        this->get_id());

    bool remote_enabled = jit_server::JitCompileRpcClient::enabled();
    std::vector<std::shared_future<void>> events;

    auto prep_kernel = [&](const std::shared_ptr<Kernel>& kernel) {
        return this->prepare_kernel_build(kernel, build_env);
    };

    auto load_kernel_binaries = [&](const std::shared_ptr<Kernel>& kernel,
                                    const JitBuildOptions& build_options,
                                    const std::string& binary_root) {
        kernel->read_binaries(device, binary_root);
        kernel->register_kernel_elf_paths_with_watcher(*device, binary_root);
        Inspector::program_kernel_compile_finished(this, device, kernel, build_options, binary_root);
    };

    // Validate every kernel before starting any build: a throw after a local task launches would unwind
    // locals it still references, and a throw after a remote submit would leave its dedup entry pending.
    validate_kernel_placements();

    if (remote_enabled) {
        // Remote path: prep and submit are sequential.  Parallelism is on compilation which happens on the remote
        // server.
        // TODO: precompiled kernel is not supported in remote mode
        auto endpoints = jit_server::JitCompileRpcClient::endpoints_from_env();
        TT_FATAL(
            !endpoints.empty(),
            "TT_METAL_JIT_SERVER_ENABLE is set but no compile-server endpoints are configured. "
            "Set TT_METAL_JIT_SERVER_ENDPOINTS or TT_METAL_JIT_SERVER_ENDPOINT.");
        RemoteCompileCoordinator coordinator(
            std::move(endpoints), extract_context_id(device), device->build_id(), build_env.build_key());

        static const bool preprocess_and_ship = std::getenv("TT_METAL_JIT_PREPROCESS") != nullptr;
        std::vector<std::pair<std::shared_ptr<Kernel>, JitBuildOptions>> submitted_kernels;
        // Kernels preprocess-and-shipped this run, whose reuse cache is written once the compile
        // succeeds (from the .d files left by the -E step).
        std::vector<std::shared_ptr<Kernel>> preprocessed_kernels;

        size_t total_kernels = 0;
        for (const auto& kernels : kernels_) {
            total_kernels += kernels.size();
        }
        submitted_kernels.reserve(total_kernels);
        preprocessed_kernels.reserve(total_kernels);

        for (auto& kernels : kernels_) {
            for (auto& [id, kernel] : kernels) {
                auto [build_options, kernel_hash] = prep_kernel(kernel);
                const auto result = coordinator.submit(kernel_hash, [&]() -> std::optional<KernelCompileDescriptor> {
                    // Generate first, as the local path does before build(): the reuse check
                    // validates the generated sources too, and a cache that was warmed elsewhere
                    // ships only the ELFs and their sidecars.
                    generate_kernel_source_files(device, build_options, kernel);
                    // Skip the remote round-trip when the ELF is already validly cached locally.
                    if (remote_kernel_cached(device, kernel)) {
                        return std::nullopt;
                    }
                    return build_kernel_descriptor(device, kernel, build_options, kernel_hash);
                });
                // Feed the JIT cache stats, as build() does on the local path: a kernel sent to a
                // server is a miss of the local cache, a reused one is a hit.
                const uint32_t num_binaries = kernel->expected_num_binaries();
                switch (result) {
                    case RemoteCompileCoordinator::SubmitResult::Sent:
                        BuildCacheTelemetry::inst().record_compile(num_binaries, num_binaries);
                        // The reuse sidecar is written once, by the submission that sent the kernel.
                        if (preprocess_and_ship) {
                            preprocessed_kernels.push_back(kernel);
                        }
                        break;
                    case RemoteCompileCoordinator::SubmitResult::Reused:
                        BuildCacheTelemetry::inst().record_compile(num_binaries, 0);
                        break;
                    case RemoteCompileCoordinator::SubmitResult::Deduplicated:
                        BuildCacheTelemetry::inst().record_jit_once_dedup();
                        break;
                }
                // Always recorded: cached kernels still need read_binaries() to load the on-disk ELF.
                submitted_kernels.emplace_back(kernel, std::move(build_options));
            }
        }

        // Throws on any compile failure; only past this point are all ELFs guaranteed on disk.
        bool remote_ok = true;
        try {
            coordinator.finish();
        } catch (const jit_server::RemoteCompileTransportError& e) {
            // The compile server became unavailable mid-batch (a response wedged / the connection
            // went half-open under load). This is infrastructure failure, NOT a real compile error,
            // so fall back to a LOCAL compile of this program instead of failing it. The kernels are
            // already prepped (submitted_kernels), so we reuse them directly — re-running prep_kernel
            // would re-add reserved defines and assert. ensure_kernel_binaries is cache-aware:
            // kernels the server did finish are read from disk; only the undelivered ones recompile.
            log_warning(
                tt::LogBuildKernels,
                "Remote JIT compile unavailable ({}); falling back to local compile for program {}.",
                e.what(),
                this->get_id());
            remote_ok = false;
        }

        if (remote_ok) {
            // Now that the compile succeeded, write the reuse cache. A failure above would have
            // thrown, so no sidecar is ever written for a missing or stale ELF. Skipped on the
            // fallback path: the local compile writes its own cache state.
            for (const auto& kernel : preprocessed_kernels) {
                finalize_preprocess_reuse_cache(device, kernel);
            }

            const std::string binary_root = build_env.build_env.get_out_kernel_root_path();
            for (const auto& [kernel, build_options] : submitted_kernels) {
                load_kernel_binaries(kernel, build_options, binary_root);
            }
        } else {
            // Same no_wait + deferred join as the local path below: a duplicate that waited inside a
            // build step would hold a compile worker.
            std::mutex deferred_mutex;
            std::vector<std::tuple<std::shared_ptr<Kernel>, JitBuildOptions*, size_t>> deferred;
            for (auto& [kernel, build_options] : submitted_kernels) {
                launch_build_step(
                    [&, kernel] {
                        auto kernel_hash = detail::KernelCompileHash(kernel, build_options, build_env.build_key());
                        const auto binary_root = ensure_kernel_binaries(
                            kernel, device, build_options, build_env, kernel_hash, /*no_wait=*/true);
                        if (!binary_root) {
                            std::lock_guard<std::mutex> lock(deferred_mutex);
                            deferred.emplace_back(kernel, &build_options, kernel_hash);
                            return;
                        }
                        load_kernel_binaries(kernel, build_options, *binary_root);
                    },
                    events);
            }
            sync_build_steps(events);
            for (auto& [kernel, build_options, kernel_hash] : deferred) {
                load_kernel_binaries(
                    kernel, *build_options, *ensure_kernel_binaries(kernel, device, *build_options, build_env, kernel_hash));
            }
        }
    } else {
        // Local path: parallel build via thread pool.
        std::mutex deferred_mutex;
        std::vector<std::tuple<std::shared_ptr<Kernel>, JitBuildOptions, size_t>> deferred;
        for (auto& kernels : kernels_) {
            for (auto& [id, kernel] : kernels) {
                launch_build_step(
                    [&, kernel] {
                        auto [build_options, kernel_hash] = prep_kernel(kernel);
                        // A duplicate that waited here would hold a compile worker, so it joins the
                        // build after the sync below.
                        const auto binary_root = ensure_kernel_binaries(
                            kernel, device, build_options, build_env, kernel_hash, /*no_wait=*/true);
                        if (!binary_root) {
                            std::lock_guard<std::mutex> lock(deferred_mutex);
                            deferred.emplace_back(kernel, std::move(build_options), kernel_hash);
                            return;
                        }
                        load_kernel_binaries(kernel, build_options, *binary_root);
                    },
                    events);
            }
        }
        sync_build_steps(events);
        // Join in-progress builds only now, once this Program's tasks have released their compile workers.
        for (auto& [kernel, build_options, kernel_hash] : deferred) {
            load_kernel_binaries(
                kernel, build_options, *ensure_kernel_binaries(kernel, device, build_options, build_env, kernel_hash));
        }
    }
    if (detail::MemoryReporter::enabled()) {
        detail::MemoryReporter::inst().flush_program_memory_usage(get_id(), device);
    }

    compiled_.insert(build_env.build_key());

    Inspector::program_compile_finished(this, device, build_env.build_key());
}

void detail::ProgramImpl::compile_and_allocate(IDevice* device, bool force_slow_dispatch) {
    // The compile and allocation steps below are individually guarded and would early-return:
    // nothing has changed since this program was compiled and laid out for this device. Skip them
    // outright, since this is called on every enqueue and the guards alone cost microseconds per
    // program. Validation still reads live device state. In the lockstep case,
    // one L1 frontier covers all static CB and DFB regions.
    if (not this->compile_and_allocate_needed_ and this->compile_and_allocate_device_ == device) {
        if (this->simple_l1_validation_usable(device)) {
            if (this->simple_l1_validation_region_end_ == 0) {
                return;
            }
            const auto lowest_address =
                device->lowest_occupied_compute_l1_address(this->determine_sub_device_ids(device));
            if (!lowest_address.has_value() || *lowest_address >= this->simple_l1_validation_region_end_) {
                return;
            }
            // Preserve the detailed collision error from the full validator.
        }
        this->validate_circular_buffer_core_ranges(device);
        this->validate_circular_buffer_region(device);
        this->validate_dataflow_buffer_region(device);
        this->cache_simple_l1_validation(device);
        return;
    }
    this->compile(device, force_slow_dispatch);
    this->prepare_ephemeral_allocation(device);
    this->allocate_circular_buffers(device);
    this->validate_circular_buffer_core_ranges(device);
    this->validate_circular_buffer_region(device);
    this->finalize_dataflow_buffer_configs();
    this->allocate_dataflow_buffers(device);

    // Pre-size Metal 2.0 RTA/CRTA host buffers from the registered schema before scratchpad allocation and
    // finalize_offsets. This is a no-op for programs without a Metal 2.0 registry.
    this->reserve_runtime_arg_buffers();

    // Metal 2.0 scratchpads stack on the DFB allocations and their locations are passed as implicit CRTAs.
    this->allocate_scratchpads(device);
    this->validate_dataflow_buffer_region(device);

    this->cache_simple_l1_validation(device);
    this->simple_l1_validation_region_end_ = 0;
    for (const auto& cb_allocator : this->cb_allocation_metadata_.regions) {
        if (!cb_allocator.l1_regions.empty()) {
            this->simple_l1_validation_region_end_ =
                std::max(this->simple_l1_validation_region_end_, cb_allocator.l1_regions.back().second);
        }
    }
    for (const auto& dfb_allocator : this->dfb_allocation_metadata_.regions) {
        if (!dfb_allocator.l1_regions.empty()) {
            this->simple_l1_validation_region_end_ =
                std::max(this->simple_l1_validation_region_end_, dfb_allocator.l1_regions.back().second);
        }
    }

    this->compile_and_allocate_needed_ = false;
    this->compile_and_allocate_device_ = device;
}

bool Program::is_compiled() const { return internal_->is_compiled(); }

void detail::ProgramImpl::set_runtime_id(ProgramId id) { this->runtime_id = id; }

void Program::set_runtime_id(ProgramId id) { internal_->set_runtime_id(id); }

uint32_t detail::ProgramImpl::get_sem_base_addr(IDevice* device, CoreCoord /*logical_core*/, CoreType core_type) {
    HalProgrammableCoreType programmable_core_type = tt::tt_metal::hal_programmable_core_type_from_core_type(core_type);
    uint32_t base_addr = program_dispatch::program_base_addr_on_core(*this, device, programmable_core_type);
    return base_addr +
           this->get_program_config(
                   MetalContext::instance(context_id_).hal().get_programmable_core_type_index(programmable_core_type))
               .sem_offset;
}

uint32_t detail::ProgramImpl::get_cb_base_addr(IDevice* device, CoreCoord /*logical_core*/, CoreType core_type) {
    HalProgrammableCoreType programmable_core_type = tt::tt_metal::hal_programmable_core_type_from_core_type(core_type);
    uint32_t base_addr = program_dispatch::program_base_addr_on_core(*this, device, programmable_core_type);
    return base_addr +
           this->get_program_config(
                   MetalContext::instance(context_id_).hal().get_programmable_core_type_index(programmable_core_type))
               .cb_offset;
}

void detail::ProgramImpl::set_last_used_command_queue_for_testing(HWCommandQueue* queue) {
    this->last_used_command_queue_for_testing = queue;
}

HWCommandQueue* detail::ProgramImpl::get_last_used_command_queue() const {
    return this->last_used_command_queue_for_testing;
}

uint32_t detail::ProgramImpl::get_sem_size(IDevice* device, CoreCoord logical_core, CoreType core_type) const {
    CoreCoord virtual_core = device->virtual_core_from_logical_core(logical_core, core_type);
    HalProgrammableCoreType programmable_core_type = device->get_programmable_core_type(virtual_core);
    uint32_t index = MetalContext::instance(context_id_).hal().get_programmable_core_type_index(programmable_core_type);

    return this->program_configs_[index].sem_size;
}

uint32_t detail::ProgramImpl::get_cb_size(IDevice* device, CoreCoord logical_core, CoreType core_type) const {
    CoreCoord virtual_core = device->virtual_core_from_logical_core(logical_core, core_type);
    HalProgrammableCoreType programmable_core_type = device->get_programmable_core_type(virtual_core);
    uint32_t index = MetalContext::instance(context_id_).hal().get_programmable_core_type_index(programmable_core_type);

    return this->program_configs_[index].cb_size;
}

// TODO: Too low level for program.cpp. Move this to HAL, once we have support.
bool detail::ProgramImpl::runs_on_noc_multicast_only_cores() {
    const auto& hal = MetalContext::instance(context_id_).hal();
    return (
        hal.get_programmable_core_type_index(HalProgrammableCoreType::TENSIX) != -1 and
        not this->get_kernel_groups(hal.get_programmable_core_type_index(HalProgrammableCoreType::TENSIX)).empty());
}

Program::Program(Program&& other) noexcept = default;

Program& Program::operator=(Program&& other) noexcept = default;

Program::~Program() noexcept = default;

ProgramId detail::ProgramImpl::get_id() const { return this->id; }

ProgramId detail::ProgramImpl::get_runtime_id() const { return this->runtime_id; }

ProgramId Program::get_runtime_id() const { return internal_->get_runtime_id(); }

size_t detail::ProgramImpl::num_kernels() const {
    size_t count = 0;
    for (const auto& kernels : kernels_) {
        count += kernels.size();
    }
    return count;
}

std::span<const std::shared_ptr<CircularBufferImpl>> detail::ProgramImpl::circular_buffers() const {
    return circular_buffers_;
}

void detail::ProgramImpl::check_circular_buffers_bound() {
    // A bound CB stays bound, so a passing check holds until a CB is added.
    if (circular_buffers_bound_) {
        return;
    }
    for (const auto& circular_buffer : circular_buffers_) {
        circular_buffer->check_bound();
    }
    circular_buffers_bound_ = true;
}

std::vector<std::shared_ptr<CircularBuffer>> Program::circular_buffers() const {
    std::ranges::transform_view res_view(impl().circular_buffers(), [](const auto& impl_ptr) {
        return std::make_shared<CircularBuffer>(impl_ptr.get());
    });
    return {res_view.begin(), res_view.end()};
}

const std::vector<Semaphore>& detail::ProgramImpl::semaphores() const { return semaphores_; }

void detail::ProgramImpl::add_buffer(std::shared_ptr<Buffer> buf) { owned_buffer_pool.push_back(std::move(buf)); }

void detail::ProgramImpl::release_buffers() { owned_buffer_pool = {}; }

std::vector<std::reference_wrapper<const Semaphore>> detail::ProgramImpl::semaphores_on_core(
    const CoreCoord& core, CoreType core_type) const {
    std::vector<std::reference_wrapper<const Semaphore>> semaphores;
    semaphores.reserve(this->semaphores_.size());
    for (const Semaphore& s : this->semaphores_) {
        if (s.initialized_on_logical_core(core) && s.core_type() == core_type) {
            semaphores.emplace_back(std::cref(s));
        }
    }
    return semaphores;
}

uint32_t kernel_text_footprint(const KernelGroup& kernel_group, const ProgramConfig& program_config) {
    return std::max(program_config.kernel_text_offset, kernel_text_end(kernel_group)) -
           program_config.kernel_text_offset;
}

bool detail::ProgramImpl::is_finalized() const { return this->finalized_; }
void detail::ProgramImpl::set_finalized() { this->finalized_ = true; }

const ProgramTransferInfo& detail::ProgramImpl::get_program_transfer_info() const noexcept {
    return program_transfer_info;
}

std::shared_ptr<Buffer> ProgramImpl::get_kernels_buffer(const distributed::MeshDevice& mesh_device) const noexcept {
    if (auto it = kernels_buffer_.find(mesh_device.id()); it != kernels_buffer_.end()) {
        return it->second;
    }
    return nullptr;
}

void detail::ProgramImpl::set_kernels_bin_buffer(
    const distributed::MeshDevice& mesh_device, const std::shared_ptr<Buffer>& buffer) {
    kernels_buffer_.insert({mesh_device.id(), buffer});
}

std::unordered_map<uint64_t, ProgramCommandSequence>&
detail::ProgramImpl::get_cached_program_command_sequences() noexcept {
    return cached_program_command_sequences_;
}

void detail::ProgramImpl::set_program_offsets_and_sizes(uint32_t index, const ProgramOffsetsState& state) {
    auto& program_config = get_program_config(index);
    program_config.rta_offset = state.rta_offset;
    program_config.sem_offset = state.sem_offset;
    program_config.sem_size = state.sem_size;
    program_config.cb_offset = state.cb_offset;
    program_config.cb_size = state.cb_size;
    program_config.local_cb_size = state.local_cb_size;
    program_config.dfb_offset = state.dfb_offset;
    program_config.dfb_size = state.dfb_size;
    program_config.cross_node_dfb_offset = state.cross_node_dfb_offset;
    program_config.prefetcher_pipe_offset = state.prefetcher_pipe_offset;
    program_config.kernel_text_offset = state.kernel_text_offset;
    program_config.kernel_text_size = state.kernel_text_size;
    program_config_sizes_[index] = state.offset;
}

void detail::ProgramImpl::set_program_attrs_across_core_types(IDevice* device) {
    program_config_sizes_[programmable_core_count_] = runs_on_noc_multicast_only_cores();
    // The dispatch-to-eth go-signal unicast path was removed; this slot (formerly
    // runs_on_noc_unicast_only_cores()) is retained to keep the worker config-buffer layout stable.
    program_config_sizes_[programmable_core_count_ + 1] = 0;
    set_launch_msg_sem_offsets();
    // TODO: This check is wrong - it populates dispatch data for dispatch kernels
    if (MetalContext::instance(context_id_).rtoptions().get_fast_dispatch()) {
        populate_dispatch_data(device);  // TODO: maybe rename
    }
}

void detail::ProgramImpl::finalize_offsets(IDevice* device) {
    if (is_finalized()) {
        return;
    }

    // Create proper function objects that capture 'this'
    detail::KernelsGetter kernels_getter =
        [this](uint32_t index) -> std::unordered_map<KernelHandle, std::shared_ptr<Kernel>>& {
        return this->get_kernels(index);
    };

    detail::KernelGroupsGetter kernel_groups_getter =
        [this](uint32_t index) -> std::vector<std::shared_ptr<KernelGroup>>& { return this->get_kernel_groups(index); };

    detail::SemaphoresGetter semaphores_getter = [this]() -> const std::vector<Semaphore>& {
        return this->semaphores();
    };

    // Create a span with just this program
    std::array<ProgramImpl*, 1> programs_array = {this};
    ttsl::Span<ProgramImpl*> programs(programs_array);

    (void)ProgramImpl::finalize_program_offsets(
        extract_context_id(device), device, kernels_getter, kernel_groups_getter, semaphores_getter, programs);

    set_finalized();
}

// Compute relative offsets (wrt the start of the kernel config block) and sizes of all program data
// structures in L1, per programmable core type. Will be used when assembling dispatch commands.
std::vector<detail::ProgramOffsetsState> detail::ProgramImpl::compute_program_offsets_and_size(
    ContextId context_id,
    IDevice* device,
    const KernelsGetter& kernels_getter,
    const KernelGroupsGetter& kernel_groups_getter,
    const SemaphoresGetter& semaphores_getter,
    ttsl::Span<ProgramImpl*> programs) {
    std::vector<ProgramOffsetsState> states;

    const MetalContext& metal_ctx = MetalContext::instance(context_id);
    const auto& hal = metal_ctx.hal();

    // Collect dataflow buffers from all programs
    std::vector<std::shared_ptr<tt::tt_metal::experimental::dfb::detail::DataflowBufferImpl>> dataflow_buffers;
    size_t total_dataflow_buffers = 0;
    for (ProgramImpl* program : programs) {
        total_dataflow_buffers += program->dataflow_buffers().size();
    }
    dataflow_buffers.reserve(total_dataflow_buffers);

    for (ProgramImpl* program : programs) {
        for (const auto& dfb : program->dataflow_buffers()) {
            dataflow_buffers.push_back(dfb);
        }
    }

    states.reserve(hal.get_programmable_core_type_count());
    for (uint32_t index = 0; index < hal.get_programmable_core_type_count(); index++) {
        ProgramOffsetsState& state = states.emplace_back();
        state.offset = program_dispatch::finalize_rt_args(
            metal_ctx,
            kernels_getter(index),
            kernel_groups_getter(index),
            state.config_base_offset,
            index,
            state.rta_offset);

        TT_ASSERT(state.offset == tt::align(state.offset, hal.get_alignment(HalMemType::L1)));

        state.offset = program_dispatch::finalize_sems(
            metal_ctx, index, state.offset, semaphores_getter(), state.sem_offset, state.sem_size);

        TT_ASSERT(state.offset == tt::align(state.offset, hal.get_alignment(HalMemType::L1)));

        state.offset = program_dispatch::finalize_cbs(
            metal_ctx,
            index,
            kernel_groups_getter(index),
            state.offset,
            state.cb_offset,
            state.cb_size,
            state.local_cb_size);

        TT_ASSERT(state.offset == tt::align(state.offset, hal.get_alignment(HalMemType::L1)));

        state.offset = tt::tt_metal::experimental::dfb::detail::finalize_dfbs(
            index, kernel_groups_getter(index), dataflow_buffers, state.offset, state.dfb_offset, state.dfb_size);

        // Only now that the CB and DFB config regions are placed may local_cb_mask describe the DFBs.
        if (!dataflow_buffers.empty()) {
            program_dispatch::finalize_dfb_masks(metal_ctx, kernel_groups_getter(index), dataflow_buffers);
        }

        TT_ASSERT(state.offset == tt::align(state.offset, hal.get_alignment(HalMemType::L1)));

        // CrossNodeDFB dense index; full pages live in program-owned config Buffers.
        // cross_node_dfb_offset is REMOTE_DFB_OFFSET_NONE if there are no participants.
        uint32_t prev_offset_before_cross_node_dfb = state.offset;
        state.offset = program_dispatch::finalize_cross_node_dfbs(metal_ctx, index, programs, state.offset);
        state.cross_node_dfb_offset = (state.offset > prev_offset_before_cross_node_dfb)
                                          ? (prev_offset_before_cross_node_dfb - state.config_base_offset)
                                          : REMOTE_DFB_OFFSET_NONE;

        TT_ASSERT(state.offset == tt::align(state.offset, hal.get_alignment(HalMemType::L1)));

        uint32_t prev_offset_before_prefetcher_pipe = state.offset;
        state.offset = program_dispatch::finalize_prefetcher_pipes(metal_ctx, index, programs, state.offset);
        state.prefetcher_pipe_offset = (state.offset > prev_offset_before_prefetcher_pipe)
                                           ? (prev_offset_before_prefetcher_pipe - state.config_base_offset)
                                           : REMOTE_DFB_OFFSET_NONE;

        TT_ASSERT(state.offset == tt::align(state.offset, hal.get_alignment(HalMemType::L1)));

        state.offset = program_dispatch::finalize_kernel_bins(
            device,
            index,
            kernels_getter(index),
            kernel_groups_getter(index),
            state.offset,
            state.kernel_text_offset,
            state.kernel_text_size);

        TT_ASSERT(state.offset == tt::align(state.offset, hal.get_alignment(HalMemType::L1)));
    }
    return states;
}

uint32_t detail::ProgramImpl::finalize_program_offsets(
    ContextId context_id,
    IDevice* device,
    const KernelsGetter& kernels_getter,
    const KernelGroupsGetter& kernel_groups_getter,
    const SemaphoresGetter& semaphores_getter,
    ttsl::Span<ProgramImpl*> programs) {
    const MetalContext& metal_ctx = MetalContext::instance(context_id);
    const auto& hal = metal_ctx.hal();

    const std::vector<ProgramOffsetsState> states = compute_program_offsets_and_size(
        context_id, device, kernels_getter, kernel_groups_getter, semaphores_getter, programs);

    for (uint32_t index = 0; index < hal.get_programmable_core_type_count(); index++) {
        HalProgrammableCoreType programmable_core_type = hal.get_programmable_core_type(index);
        const ProgramOffsetsState& state = states[index];

        size_t max_size = get_ringbuffer_size(
            device, programmable_core_type, !programs.empty() && programs.front()->runs_on_dispatch_cores_);
        const auto breakdown = [&] {
            return program_config_breakdown(
                metal_ctx, programmable_core_type, state, kernel_groups_getter(index), kernels_getter(index));
        };

        // Recorded here, not per program: `state` is computed once per core type and then copied
        // into every program in the span, so recording inside the loop below would log the same
        // numbers N times for an N-program MeshWorkload (inflating count/total, and making min==max).
        {
            const auto target = enchantum::to_string(programmable_core_type);
            const auto record_size = [&](std::string_view name, uint32_t bytes) {
                per_target_telemetry_token(name, target, "B").record(bytes);
            };
            // finalize_rt_args lays out unique RTAs and common RTAs back to back between rta_offset
            // and sem_offset, so this span covers both (plus alignment padding), not unique RTAs alone.
            record_size("program_config_size.rta_and_crta", state.sem_offset - state.rta_offset);
            record_size("program_config_size.semaphore", state.sem_size);
            record_size("program_config_size.circular_buffer", state.cb_size);
            record_size("program_config_size.local_circular_buffer", state.local_cb_size);
            record_size("program_config_size.dataflow_buffer", state.dfb_size);
            record_size("program_config_size.kernel_text", state.kernel_text_size);
            record_size("program_config_size.total", state.offset);
            // Bytes left in the kernel config buffer; its min is how close any program came to failing
            // check_kernel_config_fits. Core types the program doesn't use (offset 0) are skipped:
            // their headroom is the whole buffer, which would only inflate the metric's mean and max. So is
            // a block that outgrows the window, as one that runs from a kernel config buffer may: it has no
            // headroom there.
            if (state.offset != 0 && state.offset <= max_size) {
                const auto limit = static_cast<uint32_t>(max_size);
                const uint32_t headroom = limit - state.offset;
                record_size("program_config_size.headroom", headroom);
                BuildCacheTelemetry::inst().note_program_headroom(target, headroom, limit, breakdown);
            }
        }

        for (auto& program : programs) {
            program->set_program_offsets_and_sizes(index, state);
        }
    }

    // The sem offsets cross programmable_core_types so must be set after the loop above
    for (auto& program : programs) {
        program->set_program_attrs_across_core_types(device);
    }

    // Determine the DRAM kernel binary size per program and the max across all programs.
    // populate_dispatch_data (called above via set_program_attrs_across_core_types) packs all
    // kernel binaries from every core type into program_transfer_info.binary_data as a single,
    // page-aligned payload, so its size reflects the full padded binary data the prefetcher must cache.
    uint32_t max_program_sizeB = 0;
    for (auto& program : programs) {
        uint32_t binary_sizeB =
            static_cast<uint32_t>(program->get_program_transfer_info().binary_data.size() * sizeof(uint32_t));
        program->kernel_bins_sizeB = binary_sizeB;
        max_program_sizeB = std::max(max_program_sizeB, binary_sizeB);
    }
    return max_program_sizeB;
}

void detail::ProgramImpl::check_kernel_config_fits(
    IDevice* device, const experimental::KernelConfigBufferImpl* kernel_config_buffer) {
    if (!is_finalized()) {
        return;
    }
    detail::KernelsGetter kernels_getter =
        [this](uint32_t index) -> std::unordered_map<KernelHandle, std::shared_ptr<Kernel>>& {
        return this->get_kernels(index);
    };
    detail::KernelGroupsGetter kernel_groups_getter =
        [this](uint32_t index) -> std::vector<std::shared_ptr<KernelGroup>>& { return this->get_kernel_groups(index); };
    check_kernel_config_fits(
        extract_context_id(device), device, kernels_getter, kernel_groups_getter, *this, kernel_config_buffer);
}

bool detail::ProgramImpl::fits_kernel_config_window(ContextId context_id, IDevice* device, const ProgramImpl& program) {
    const auto& hal = MetalContext::instance(context_id).hal();
    for (uint32_t index = 0; index < hal.get_programmable_core_type_count(); index++) {
        if (program.program_config_sizes_[index] >
            get_ringbuffer_size(device, hal.get_programmable_core_type(index), program.runs_on_dispatch_cores_)) {
            return false;
        }
    }
    return true;
}

void detail::ProgramImpl::check_kernel_config_fits(
    ContextId context_id,
    IDevice* device,
    const KernelsGetter& kernels_getter,
    const KernelGroupsGetter& kernel_groups_getter,
    const ProgramImpl& program,
    const experimental::KernelConfigBufferImpl* kernel_config_buffer) {
    const MetalContext& metal_ctx = MetalContext::instance(context_id);
    const auto& hal = metal_ctx.hal();
    for (uint32_t index = 0; index < hal.get_programmable_core_type_count(); index++) {
        const HalProgrammableCoreType programmable_core_type = hal.get_programmable_core_type(index);
        const ProgramConfig& config = program.get_program_config(index);
        // With a kernel config buffer, the Tensix kernel binaries run from it, and the rest of the block, everything
        // before the text section, stays in the window.
        const bool binaries_in_buffer =
            kernel_config_buffer != nullptr && programmable_core_type == HalProgrammableCoreType::TENSIX;
        const uint32_t size = binaries_in_buffer ? config.kernel_text_offset : program.program_config_sizes_[index];
        const size_t max_size = get_ringbuffer_size(device, programmable_core_type, program.runs_on_dispatch_cores_);
        if (size > max_size) {
            // The layout finalize stored on the program, for the breakdown.
            ProgramOffsetsState state;
            state.offset = program.program_config_sizes_[index];
            state.rta_offset = config.rta_offset;
            state.sem_offset = config.sem_offset;
            state.sem_size = config.sem_size;
            state.cb_offset = config.cb_offset;
            state.cb_size = config.cb_size;
            state.local_cb_size = config.local_cb_size;
            state.dfb_offset = config.dfb_offset;
            state.dfb_size = config.dfb_size;
            state.cross_node_dfb_offset = config.cross_node_dfb_offset;
            state.prefetcher_pipe_offset = config.prefetcher_pipe_offset;
            state.kernel_text_offset = config.kernel_text_offset;
            state.kernel_text_size = config.kernel_text_size;
            TT_THROW(
                "Program size ({}{}) too large for kernel config buffer ({}) on {}, {} B over:{}",
                size,
                binaries_in_buffer ? ", without the kernel binaries the allocated kernel config buffer holds" : "",
                max_size,
                enchantum::to_string(programmable_core_type),
                size - max_size,
                format_rows(program_config_breakdown(
                    metal_ctx, programmable_core_type, state, kernel_groups_getter(index), kernels_getter(index))));
        }
        if (!binaries_in_buffer) {
            continue;
        }
        // Each core holds only its kernel group's binaries, in a shard sized for them.
        const ChipId device_id = device->id();
        for (const auto& kernel_group : kernel_groups_getter(index)) {
            const uint32_t footprint = kernel_text_footprint(*kernel_group, config);
            for (const CoreCoord& core : corerange_to_cores(kernel_group->core_ranges)) {
                const experimental::KernelConfigBufferImpl::Shards* shards =
                    kernel_config_buffer->find(device_id, core);
                TT_FATAL(
                    shards != nullptr,
                    "Allocated kernel config buffer has no shard on device {} core {}, where the program runs a "
                    "kernel",
                    device_id,
                    core);
                TT_FATAL(
                    footprint <= shards->size,
                    "Kernel binaries ({}) too large for allocated kernel config buffer ({}) on device {} core {}, {} B "
                    "over",
                    footprint,
                    shards->size,
                    device_id,
                    core,
                    footprint - shards->size);
            }
        }
    }
}

std::unordered_map<uint64_t, ProgramCommandSequence>&
ProgramImpl::get_trace_cached_program_command_sequences() noexcept {
    return trace_cached_program_command_sequences_;
}

detail::ProgramCompileGroup::~ProgramCompileGroup() { program_device_map_.clear(); }

void detail::ProgramCompileGroup::add_program(
    tt::tt_metal::IDevice* device, std::unique_ptr<tt::tt_metal::Program> program) {
    std::lock_guard lock(mutex_);
    TT_FATAL(!program_device_map_.contains(device), "Program already exists in the compile group.");
    program_device_map_[device] = std::move(program);
}

void detail::ProgramCompileGroup::compile_all(bool force_slow_dispatch) {
    std::lock_guard lock(mutex_);
    std::vector<std::shared_future<void>> events;
    for (auto& [device, program] : program_device_map_) {
        auto* pgm = program.get();
        launch_build_step(
            [device, pgm, force_slow_dispatch]() { pgm->impl().compile(device, force_slow_dispatch); }, events);
    }
    sync_build_steps(events);
}

void detail::ProgramCompileGroup::finalize_offsets() {
    std::lock_guard lock(mutex_);
    for (auto& [device, program] : program_device_map_) {
        if (!program->impl().is_finalized()) {
            program->impl().finalize_offsets(device);
        }
    }
}

void detail::ProgramCompileGroup::write_runtime_args(bool force_slow_dispatch) {
    std::lock_guard lock(mutex_);
    for (auto& [device, program] : program_device_map_) {
        slow_dispatch::WriteRuntimeArgsToDevice(*device, *program, force_slow_dispatch);
    }
}

std::unique_ptr<Program> detail::ProgramCompileGroup::remove_program(tt::tt_metal::IDevice* device) {
    std::lock_guard lock(mutex_);
    TT_FATAL(program_device_map_.contains(device), "Program not found in the compile group.");
    std::unique_ptr<Program> program = std::move(program_device_map_[device]);
    program_device_map_.erase(device);
    return program;
}

void detail::ProgramCompileGroup::clear() {
    std::lock_guard lock(mutex_);
    program_device_map_.clear();
}

bool detail::ProgramCompileGroup::contains(tt::tt_metal::IDevice* device) {
    std::lock_guard lock(mutex_);
    return program_device_map_.contains(device);
}

[[nodiscard]] distributed::MeshWorkload LaunchProgramAsync(distributed::MeshDevice& mesh_device, Program&& program) {
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device.shape()), std::move(program));
    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), workload, /*blocking=*/false);
    return workload;
}

distributed::MeshWorkload LaunchProgram(distributed::MeshDevice& mesh_device, Program&& program) {
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device.shape()), std::move(program));
    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), workload, /*blocking=*/true);
    return workload;
}

}  // namespace tt::tt_metal
