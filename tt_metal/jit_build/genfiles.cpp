// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "jit_build/genfiles.hpp"

#include "data_format.hpp"
#include <algorithm>
#include <cstdint>
#include <tt-metalium/data_formats/data_format.hpp>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iterator>
#include <tuple>
// Blaze-only experimental named args (removal tracked by issue #50953): <map>/<set> below
#include <map>
#include <set>
#include <iostream>
#include <ostream>
#include <fstream>
#include <sstream>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <tt_stl/assert.hpp>
#include <tt_stl/unreachable.hpp>
#include "build.hpp"
#include "hlk_desc.hpp"
#include "jit_build/jit_build_utils.hpp"
#include "jit_build/kernel_signature_parser.hpp"
#include "jit_build_options.hpp"
#include "jit_build_settings.hpp"
#include <tt-logger/tt-logger.hpp>
#include "impl/kernels/kernel_source.hpp"
#include "impl/data_format/hw_data_format.hpp"
#include "impl/metal2_host_api/llk_metadata.hpp"
#include "tt_metal/tools/profiler/tracy_debug_zones.hpp"

namespace tt::tt_metal {
enum class UnpackToDestMode : uint8_t;
}  // namespace tt::tt_metal

namespace fs = std::filesystem;

using namespace std;

namespace tt::tt_metal {

namespace {

string get_kernel_source_to_include(const KernelSource& kernel_src) {
    // Kernels define kernel_main() with no prior declaration (-Wmissing-prototypes). Not static:
    // that lets the compiler inline the only call and drop the symbol, which dump-consts.py and
    // llk-audit resolve by name.
    constexpr const char* kernel_main_decl = "void kernel_main();\n";
    switch (kernel_src.source_type_) {
        case KernelSource::FILE_PATH: {
            return kernel_main_decl + ("#include \"" + kernel_src.path_.string() + "\"\n");
        }
        case KernelSource::SOURCE_CODE: return kernel_main_decl + kernel_src.source_;
    }
    ttsl::unreachable();
}

// Generates TRISC prolog: #define + includes for JIT-generated headers and defines_generated.h
// Kernels using Metal 2.0 get additional JIT-generated headers (not included for legacy kernels)
string build_trisc_prolog(const char* trisc_define, bool is_metal2_kernel, bool has_blaze_experimental_ct_args) {
    ostringstream prolog;
    prolog << "#define " << trisc_define << "\n";
    // The kernel's defines come first, as -D flags would: the generated headers below pull in API headers
    // (e.g. compute_kernel_hw_startup.h) that test them, and #pragma once fixes what they saw.
    prolog << "#include \"defines_generated.h\"\n";
    if (is_metal2_kernel) {
        prolog << "#include \"kernel_bindings_generated.h\"\n";
        prolog << "#include \"kernel_args_generated.h\"\n";
    }
    ////////////////////////////////////////////////////////////
    // Blaze-only experimental named args
    // Removal is tracked by issue #50953
    // Blaze EXPERIMENTAL named blaze_ct_args::/blaze_rt_args:: header — presence-gated, NOT is_metal2-gated.
    if (has_blaze_experimental_ct_args) {
        prolog << "#include \"named_args_generated.h\"\n";
    }
    ////////////////////////////////////////////////////////////
    return prolog.str();
}

// Writes content to a file, throwing on failure
void write_file(const string& path, const string& content) {
    jit_build::utils::FileRenamer tmp(path);
    std::ofstream f(tmp.path());
    if (!f) {
        throw std::runtime_error("Cannot create file: " + path);
    }
    f << content;
    if (!f) {
        throw std::runtime_error("Failed to write file: " + path);
    }
}

// Writes the named compile-time-arg map header, which build.cpp force-includes (-include) in place
// of a -DKERNEL_COMPILE_TIME_ARG_MAP define; see NAMED_CT_ARG_MAP_HEADER for why the map cannot ride
// on the command line. Emitted only for the legacy map API, including Metal 2.0 kernels.
// Returns true if a header was written.
//
// Written here rather than in the build step so it lands in the kernel's generated-files directory
// alongside the other generated headers, which is what the remote JIT path uploads to the compile
// server (Program's read_directory_files) and what preprocess-and-ship inlines into the .ii. Every
// caller of jit_build_genfiles_* runs it immediately before jit_build(), so the file is in place for
// the local compile too.
bool write_named_ct_arg_map_header(const string& out_dir, const JitBuildSettings& settings) {
    std::unordered_map<std::string, uint32_t> named_args;
    settings.process_named_compile_time_args(
        [&named_args](const std::unordered_map<std::string, uint32_t>& args) { named_args = args; });
    if (named_args.empty()) {
        return false;
    }
    write_file(
        out_dir + string(jit_build::utils::NAMED_CT_ARG_MAP_HEADER),
        jit_build::utils::format_named_ct_arg_map_header(named_args));
    return true;
}

// DFBBindingToken template argument for a dfb::AccessPattern code (STRIDED 0, ALL 1, BLOCKED 2).
const char* dfb_access_name(uint8_t code) {
    switch (code) {
        case 0: return "dfb::AccessPattern::STRIDED";
        case 1: return "dfb::AccessPattern::ALL";
        case 2: return "dfb::AccessPattern::BLOCKED";
        default: TT_THROW("Unknown DFB access pattern code {}", code);
    }
}

/**
 * Emit get_token_if_present() helper for a given binding type.
 *
 * get_token_if_present() is a helper function on the device side that performs lookup of the resource binding token
 * by name. The function returns a pointer to the binding token if found, otherwise nullptr.
 *
 * This is used by kernels to check if a binding is present when kernel is meant to be reusable across different
 * programs.
 */
template <typename Entry>
void emit_programmatic_binding_token_getter(
    ostream& content, const vector<Entry>& entries, string_view null_binding_type) {
    // Function header
    content << "template <::internal::TemplateString name>\n"
            // Using auto here as the tokens could be templated differently depending on the name.
            << "constexpr auto get_token_if_present() {\n";

    // 4 space left pad.
    string padding(4, ' ');

    // If statements for each entry, switching between `if constexpr` and `else if constexpr`
    const char* if_kw = "if constexpr";
    for (const auto& entry : entries) {
        // Emits equivalent to:
        // if constexpr (name == "entry_name") {
        //     return &entry_name;
        // }
        content << padding << if_kw << " (name == \"" << entry.name << "\") {\n"
                << padding << padding << "return &" << entry.name << ";\n";

        if_kw = "} else if constexpr";
    }

    // Emit "cannot find binding" case
    //
    // equivalent to:
    // using null_token_ptr_t = const <null_binding_type>*;
    // return null_token_ptr_t{nullptr};
    if (entries.empty()) {
        content << padding << "using null_token_ptr_t = const " << null_binding_type << "*;\n"
                << padding << "return null_token_ptr_t{nullptr};\n";
    } else {
        content << padding << "} else {\n"
                << padding << padding << "using null_token_ptr_t = const " << null_binding_type << "*;\n"
                << padding << padding << "return null_token_ptr_t{nullptr};\n"
                << padding << "}\n";
    }

    // Function close
    content << "}\n";
}

// A binding whose token holds only the index of one word in the kernel's common runtime args.
struct CrtaWordBindingEntry {
    string_view token_type;  // the C++ type of the token
    string name;
    uint32_t addr_crta_word;
};

// Emits `namespace <ns> { constexpr <token_type> <name>{<addr_crta_word>u}; ... }`, one token for each entry.
// Emits nothing when entries is empty.
void emit_crta_word_binding_tokens(ostream& content, string_view ns, const vector<CrtaWordBindingEntry>& entries) {
    if (entries.empty()) {
        return;
    }
    content << "namespace " << ns << " {\n";
    for (const auto& entry : entries) {
        content << "constexpr " << entry.token_type << " " << entry.name << "{" << entry.addr_crta_word << "u};\n";
    }
    content << "}  // namespace " << ns << "\n";
}

// Generates the list of cached semaphores this kernel binds: each one's id and how many harts on
// this core use it. The list may be empty.
string generate_cached_semaphore_list(const JitBuildSettings& settings) {
    // Keyed by accessor name so the output is deterministic for the JIT build cache.
    map<string, string> cached_semaphore_entries;
    settings.process_semaphore_binding_handles(
        [&cached_semaphore_entries](const string& name, uint16_t id, SemScope scope, uint32_t total_binder_harts) {
            if (scope == SemScope::DM_LOCAL_CACHED) {
                cached_semaphore_entries.emplace(name, fmt::format("{{{}u, {}u}}", id, total_binder_harts));
            }
        });
    return fmt::format(
        "#include \"internal/tt-2xx/quasar/semaphore_cached_pool.h\"\n"
        "namespace sem_internal {{\n"
        // fmt's escape rule makes this look weird, trying to emit: kCachedSemaphores {{entry... }}
        "inline constexpr std::array<::sem_internal::CachedSemaphore, {}> kCachedSemaphores{{{{{}}}}};\n"
        "}}  // namespace sem_internal\n",
        cached_semaphore_entries.size(),
        fmt::join(views::values(cached_semaphore_entries), ", "));
}

// METAL 2.0 only:
// This is only invoked for Metal 2.0 kernels created via the new ProgramSpec host APIs.
// Legacy kernels (created via CreateKernel) do not get kernel_bindings_generated.h.
void write_kernel_bindings_generated_header(const string& out_dir, const JitBuildSettings& settings, tt::ARCH arch) {
    const string path = out_dir + "kernel_bindings_generated.h";

    // Get the DFB bindings from the settings callback
    // Sort them to ensure the file output is deterministic for the JIT build cache
    // (aka the on-disk per-object dephash cache)
    struct DfbEntry {
        string name;
        uint16_t id;
        bool is_relay;
        uint8_t prefetcher_pipe_id;
        std::optional<LLKMetadata> metadata;
        uint8_t pap;
        uint8_t cap;
        uint8_t trisc_roles;
        std::vector<NodeRange> watcher_node_ranges;
    };
    vector<DfbEntry> dfb_entries;
    settings.process_dataflow_buffer_binding_handles([&dfb_entries](
                                                         const string& name,
                                                         uint16_t id,
                                                         bool is_relay,
                                                         uint8_t prefetcher_pipe_id,
                                                         const std::optional<LLKMetadata>& metadata,
                                                         uint8_t pap,
                                                         uint8_t cap,
                                                         uint8_t trisc_roles) {
        dfb_entries.push_back({name, id, is_relay, prefetcher_pipe_id, metadata, pap, cap, trisc_roles, {}});
    });
    sort(dfb_entries.begin(), dfb_entries.end(), [](const auto& a, const auto& b) { return a.name < b.name; });

    // Get the semaphore bindings from the settings callback
    // Sort them to ensure the file output is deterministic, as explained above
    vector<tt::tt_metal::SemBindingEntry> sem_entries;
    settings.process_semaphore_binding_handles(
        [&sem_entries](const string& name, uint16_t id, SemScope scope, uint32_t total_binder_harts) {
            sem_entries.push_back({name, id, scope, total_binder_harts});
        });
    sort(sem_entries.begin(), sem_entries.end(), [](const auto& a, const auto& b) { return a.name < b.name; });

    // Watcher: the nodes each DFB and semaphore exists on, emitted next to its token for checking multicasts into it.
    const auto attach_node_ranges =
        [](auto& entries, const std::string& name, const std::vector<NodeRange>& node_ranges) {
            if (auto it = std::find_if(
                    entries.begin(), entries.end(), [&name](const auto& entry) { return entry.name == name; });
                it != entries.end()) {
                it->watcher_node_ranges = node_ranges;
            }
        };
    settings.process_watcher_node_ranges(
        [&](const std::string& name, const std::vector<NodeRange>& node_ranges) {
            attach_node_ranges(dfb_entries, name, node_ranges);
        },
        [&](const std::string& name, const std::vector<NodeRange>& node_ranges) {
            attach_node_ranges(sem_entries, name, node_ranges);
        });

    // Get the tensor binding handles from the settings callback
    // Tensor bindings come from a std::vector populated in user-specified order, so no sort is needed here.
    // (Kernel::compute_hash also hashes them in the same order... these two must be the same.)
    struct TaEntry {
        string name;
        uint32_t cta_offset;
        bool is_per_node;
        uint32_t addr_offset;
        LLKMetadata metadata;
    };
    vector<TaEntry> ta_entries;
    settings.process_tensor_binding_handles([&ta_entries](
                                                const string& name,
                                                uint32_t cta_offset,
                                                bool is_per_node,
                                                uint32_t addr_offset,
                                                uint32_t /*num_rt_words*/,
                                                const LLKMetadata& metadata) {
        ta_entries.push_back({name, cta_offset, is_per_node, addr_offset, metadata});
    });

    // Get the scratchpad bindings from the settings callback.
    // Like tensor bindings, these come from a std::vector in user-specified order, so no sort is needed
    // (Kernel::compute_hash hashes them in the same order — the two must agree).
    struct ScratchEntry {
        string name;
        uint32_t size_bytes;
        uint32_t addr_crta_word;
        std::optional<LLKMetadata> metadata;
    };
    vector<ScratchEntry> scratch_entries;
    settings.process_scratchpad_binding_handles([&scratch_entries](
                                                    const string& name,
                                                    uint32_t size_bytes,
                                                    uint32_t addr_crta_word,
                                                    const std::optional<LLKMetadata>& metadata) {
        scratch_entries.push_back({name, size_bytes, addr_crta_word, metadata});
    });

    // GlobalSemaphore bindings: like scratchpads, in user-specified order (matches Kernel::compute_hash).
    vector<CrtaWordBindingEntry> global_sem_entries;
    settings.process_global_semaphore_binding_handles(
        [&global_sem_entries](const string& name, uint32_t addr_crta_word) {
            global_sem_entries.push_back({"GlobalSemaphoreBindingToken", name, addr_crta_word});
        });

    // MeshSocket bindings: in user-specified order (matches Kernel::compute_hash).
    vector<CrtaWordBindingEntry> mesh_socket_entries;
    settings.process_mesh_socket_binding_handles([&mesh_socket_entries](const string& name, uint32_t addr_crta_word) {
        mesh_socket_entries.push_back({"MeshSocketBindingToken", name, addr_crta_word});
    });

    // Host-device socket bindings: in user-specified order (matches Kernel::compute_hash).
    vector<CrtaWordBindingEntry> host_device_socket_entries;
    settings.process_host_device_socket_binding_handles(
        [&host_device_socket_entries](const string& name, uint32_t addr_crta_word, bool is_h2d) {
            host_device_socket_entries.push_back(
                {is_h2d ? "H2DSocketBindingToken" : "D2HSocketBindingToken", name, addr_crta_word});
        });

    // Fabric connection bindings: in user-specified order (matches Kernel::compute_hash).
    struct FabricConnectionEntry {
        string name;
        uint32_t rta_word;
        uint32_t num_targets;
    };
    vector<FabricConnectionEntry> fabric_connection_entries;
    settings.process_fabric_connection_binding_handles(
        [&fabric_connection_entries](const string& name, uint32_t rta_word, uint32_t num_targets) {
            fabric_connection_entries.push_back({name, rta_word, num_targets});
        });

    // Fabric mux bindings: in user-specified order (matches Kernel::compute_hash), split by the version of the mux.
    struct FabricMuxEntry {
        string name;
        uint32_t rta_word;
        uint32_t num_buffers_per_client;
    };
    vector<FabricMuxEntry> fabric_mux_v1_entries;
    vector<FabricMuxEntry> fabric_mux_v2_entries;
    settings.process_fabric_mux_binding_handles(
        [&fabric_mux_v1_entries, &fabric_mux_v2_entries](
            const string& name, uint32_t version, uint32_t rta_word, uint32_t num_buffers_per_client) {
            (version == 1 ? fabric_mux_v1_entries : fabric_mux_v2_entries)
                .push_back({name, rta_word, num_buffers_per_client});
        });

    // PrefetcherPipe bindings: sorted by name for a deterministic header (Kernel::compute_hash
    // hashes them in binding order; both orders carry the same set, so the cache key is stable).
    struct PipeEntry {
        string name;
        uint8_t prefetcher_pipe_id;
    };
    vector<PipeEntry> pipe_entries;
    settings.process_prefetcher_pipe_binding_handles([&pipe_entries](const string& name, uint8_t prefetcher_pipe_id) {
        pipe_entries.push_back({name, prefetcher_pipe_id});
    });
    sort(pipe_entries.begin(), pipe_entries.end(), [](const auto& a, const auto& b) { return a.name < b.name; });

    // Tensor binding sequences: user order (matches Kernel::compute_hash); no sort.
    struct TensorBindingSequenceEntry {
        string name;
        vector<string> members;
    };
    vector<TensorBindingSequenceEntry> tensor_binding_sequence_entries;
    settings.process_tensor_binding_sequences(
        [&tensor_binding_sequence_entries](const string& name, const vector<string>& members) {
            tensor_binding_sequence_entries.push_back({name, members});
        });

    // Emit the header content:
    //  - DFB binding tokens are emitted into the dfb namespace
    //  - Semaphore binding tokens are emitted into the sem namespace
    //  - TensorBindings are emitted into the tensor namespace
    //  - Scratchpad binding tokens are emitted into the scratch namespace
    //
    // NOTE: DFB and semaphore tokens are emitted as constexpr variables, i.e. as implicit CTAs.
    //       This is a design decision; we could alternatively emit them as implicit CRTAs.
    //       (Or, we could give the user the choice via the Metal 2.0 host API, on a per-kernel or per-binding basis.)
    //       Implicit CTA is simpler and cheaper, but could theoretically cause unnecessary kernel cache hit misses.
    //       We are starting simple and can adjust later if problems arise.
    //       Legacy kernels passed semaphores both ways, kernel folks think this was more random than intentional.
    //
    //       TensorBindings are the first binding category to use implicit CRTAs (for the tensor base address).
    //       Each binding's tensor base address is specified per-enqueue, from the corresponding TensorArgument.
    //       The static layout tensor metadata (rank, shape, bank coords, etc.) comes in through positional CTAs,
    //       added automatically by the Metal 2.0 host API machinery.
    ostringstream content;
    content << "// AUTO-GENERATED — do not edit.\n\n"
               "#pragma once\n\n";

    // Quasar: DFB_TRISC_ROLE_* bits per DFB slot, ahead of the includes so dataflow_buffer.inl sees them when parsed.
    if (arch == tt::ARCH::QUASAR && !dfb_entries.empty()) {
        const uint16_t max_slot = std::ranges::max_element(dfb_entries, {}, &DfbEntry::id)->id;
        vector<uint8_t> roles(max_slot + 1, 0);
        for (const auto& entry : dfb_entries) {
            roles[entry.id] = entry.trisc_roles;
        }
        content << "#include <cstdint>\n"
                   "// DFB_TRISC_ROLE_* bits per DFB slot; 0 means use the runtime mask.\n"
                   "#define KERNEL_DFB_TRISC_ROLES 1\n"
                << fmt::format(
                       "namespace dfb_roles {{\nconstexpr std::uint8_t kernel_trisc_roles[{}] = {{{}}};\n}}\n\n",
                       roles.size(),
                       fmt::join(
                           roles | std::views::transform([](uint8_t r) { return fmt::format("0x{:x}u", r); }), ", "));
    }

    // Emit Includes:
    // Support get_token_if_present() helper.
    content << "#include \"internal/template_string.h\"\n";

    if (!dfb_entries.empty()) {
        content << "#include \"api/dataflow/dataflow_buffer.h\"\n";
    }
    if (!pipe_entries.empty()) {
        // Defines PrefetcherPipeBindingToken. Header-only and dependency-free (the token is just
        // the slot id); the kernel includes api/dataflow/prefetcher_pipe.h itself to use it.
        content << "#include \"api/dataflow/prefetcher_pipe_binding_token.h\"\n";
    }

    if (!sem_entries.empty()) {
        // Defines SemaphoreBindingToken and SemScope. Header-only and dependency-free,
        // so it is safe on compute builds too.
        content << "#include \"api/dataflow/semaphore_binding_token.h\"\n";
    }

    // This is included unconditionally for the `get_token_if_present()` helper, as it needs to see the full templated
    // definition of TensorBindingToken.
    content << "#include \"api/tensor/tensor_binding_token.h\"\n";

    if (!scratch_entries.empty()) {
        content << "#include \"api/scratchpad.h\"\n";
    }

    if (!global_sem_entries.empty()) {
        // The kernel includes api/dataflow/global_semaphore.h itself.
        content << "#include \"api/dataflow/global_semaphore_binding_token.h\"\n";
    }

    if (!mesh_socket_entries.empty()) {
        // The kernel includes api/socket_api.h itself.
        content << "#include \"api/dataflow/mesh_socket_binding_token.h\"\n";
    }

    if (!host_device_socket_entries.empty()) {
        // The kernel includes api/socket_api.h itself.
        content << "#include \"api/dataflow/host_device_socket_binding_token.h\"\n";
    }

    // Included unconditionally for the `get_token_if_present()` helper of the fabric namespace. The kernel includes the
    // fabric connection headers itself.
    content << "#include \"api/dataflow/fabric_connection_binding_token.h\"\n";
    // Likewise for the `get_token_if_present()` helpers of the fabric_mux namespaces.
    content << "#include \"api/dataflow/fabric_mux_binding_token.h\"\n";

    if (!tensor_binding_sequence_entries.empty()) {
        content << "#include <tuple>\n";
    }
    content << "\n";

    // get_token_if_present() is always emitted. When this kernel has no DFB / scratchpad bindings,
    // the headers that define those token types are omitted, but the empty getter still returns
    // const BindingTokenType*{nullptr} and needs those types in scope.
    if (dfb_entries.empty()) {
        // DFBBindingToken is a template (pattern pair), so it cannot be forward-declared here.
        content << "#include \"api/dataflow/dfb_binding_token.h\"\n";
    }
    if (scratch_entries.empty()) {
        content << "struct ScratchpadBindingToken;\n";
    }

    // Bit per DFB this kernel binds. Quasar's kernel-exit finish (dataflow_buffer_finish.h) walks these.
    // Only Quasar firmware reads the mask, and only Quasar caps a core at 32 DFB slots: Blackhole has 64,
    // so a WH/BH kernel binding slot 32 or higher must still build.
    if (arch == tt::ARCH::QUASAR) {
        uint32_t bound_dfb_mask = 0;
        for (const auto& entry : dfb_entries) {
            TT_FATAL(
                entry.id < 32,
                "DFB binding '{}' has device slot {}, outside the 32-bit bound mask",
                entry.name,
                entry.id);
            bound_dfb_mask |= 1u << entry.id;
        }
        content << fmt::format("#define KERNEL_BOUND_DFB_MASK 0x{:x}u\n", bound_dfb_mask);
    }

    // Emit DFB bindings
    tt::tt_metal::emit_watcher_node_ranges(content, "dfb", dfb_entries);
    content << "namespace dfb {\n";
    for (const auto& entry : dfb_entries) {
        if (entry.is_relay) {
            // PrefetcherPipe relays bake the persistent slot into the token so the TRISC
            // constructor can O(1)-align to the durable checkpoint; CrossNode relays
            // use the single-arg form (NO_PREFETCHER_PIPE default, no align needed).
            // Both sides' access patterns ride on the token for compile-time specialization.
            content << "constexpr RelayDFBBindingToken<" << dfb_access_name(entry.pap) << ", "
                    << dfb_access_name(entry.cap) << "> " << entry.name << "{" << entry.id;
            if (entry.prefetcher_pipe_id != 0xFF) {
                content << ", " << static_cast<uint32_t>(entry.prefetcher_pipe_id);
            }
            content << "};\n";
        } else {
            // Both sides' access patterns ride on the token so the device DataflowBuffer can
            // specialize on the pattern pair at compile time; LLK metadata, when the host set it,
            // rides as the second constructor argument, and Watcher node ranges after it.
            const string node_ranges =
                tt::tt_metal::watcher_node_ranges_args("dfb", entry.name, entry.watcher_node_ranges);
            content << "constexpr DFBBindingToken<" << dfb_access_name(entry.pap) << ", " << dfb_access_name(entry.cap)
                    << "> " << entry.name << "{" << entry.id;
            if (entry.metadata.has_value()) {
                content << ", ";
                content << serialize_llk_metadata(*entry.metadata, arch);
            }
            content << node_ranges << "};\n";
        }
    }
    emit_programmatic_binding_token_getter(
        content, dfb_entries, "DFBBindingToken<dfb::AccessPattern::UNKNOWN, dfb::AccessPattern::UNKNOWN>");
    content << "}  // namespace dfb\n";

    // Emit PrefetcherPipe bindings: one token per accessor, carrying the program slot id.
    if (!pipe_entries.empty()) {
        content << "namespace pipe {\n";
        for (const auto& entry : pipe_entries) {
            content << "constexpr PrefetcherPipeBindingToken " << entry.name << "{"
                    << static_cast<uint32_t>(entry.prefetcher_pipe_id) << "};\n";
        }
        content << "}  // namespace pipe\n";
    }

    // Emit Semaphore bindings
    tt::tt_metal::emit_semaphore_binding_tokens(content, sem_entries);

    // Emit Tensor bindings
    content << "namespace tensor {\n";
    // TensorBindingToken<CTA_OFFSET, ADDR_CRTA_OFFSET>: pairs the binding's
    // static layout metadata (TensorAccessorArgs<CTA_OFFSET>) with the byte offset of
    // its implicit base-address CRTA.
    // The kernel-side TensorAccessor (or LocalTensorAccessor) constructor unpacks both pieces.
    //
    // Per-binding type alias (`<name>_t`) lets the framework extend the underlying token
    // template with extra metadata in the future without touching kernel source.
    //
    // Per-node bindings get a PerNodeTensorBindingToken<CTA_OFFSET, ADDR_RTA_OFFSET> instead.
    //
    // Tensor binding sequences are constexpr std::tuple of those member tokens (members order).
    for (const auto& entry : ta_entries) {
        const char* token_type = entry.is_per_node ? "PerNodeTensorBindingToken" : "TensorBindingToken";
        content << "using " << entry.name << "_t = ::tensor_accessor::" << token_type << "<" << entry.cta_offset
                << "u, " << entry.addr_offset << "u>;\n";
        content << "constexpr " << entry.name << "_t " << entry.name << "{";
        content << serialize_llk_metadata(entry.metadata, arch);
        content << "};\n";
    }

    // Unlike other binding token types, TensorBindingToken has meaningful template parameters associated with it.
    // Thus, a dedicated type is needed to represent the absence of a binding.
    emit_programmatic_binding_token_getter(content, ta_entries, "::tensor_accessor::NullTensorBindingToken");

    // Emit TensorBindingToken sequences
    for (const auto& sequence : tensor_binding_sequence_entries) {
        content << fmt::format(
            "constexpr auto {} = std::make_tuple({});\n", sequence.name, fmt::join(sequence.members, ", "));
    }

    content << "}  // namespace tensor\n";

    // Emit Scratchpad bindings
    content << "namespace scratch {\n";

    // ScratchpadBindingToken scratchpad_accessor_name{ADDR_CRTA_WORD, SIZE_BYTES}
    // Carries the word index of the scratchpad's (framework-allocated) base-address CRTA
    // and the scratchpad's compile-time per-node size.
    // The kernel-side Scratchpad(token) constructor unpacks both.
    // The token's members are opaque, so the framework can extend it later without touching
    // kernel source.
    for (const auto& entry : scratch_entries) {
        if (entry.metadata.has_value()) {
            content << "constexpr ScratchpadBindingToken " << entry.name << "{" << entry.addr_crta_word << "u, "
                    << entry.size_bytes << "u, ";
            content << serialize_llk_metadata(*entry.metadata, arch);
            content << "};\n";
        } else {
            content << "constexpr ScratchpadBindingToken " << entry.name << "{" << entry.addr_crta_word << "u, "
                    << entry.size_bytes << "u};\n";
        }
    }

    emit_programmatic_binding_token_getter(content, scratch_entries, "ScratchpadBindingToken");

    content << "}  // namespace scratch\n";

    emit_crta_word_binding_tokens(content, "global_sem", global_sem_entries);
    emit_crta_word_binding_tokens(content, "mesh_socket", mesh_socket_entries);
    emit_crta_word_binding_tokens(content, "host_device_socket", host_device_socket_entries);

    content << "namespace fabric {\n";
    for (const auto& entry : fabric_connection_entries) {
        content << "constexpr FabricConnectionBindingToken " << entry.name << "{" << entry.rta_word << "u, "
                << entry.num_targets << "u};\n";
    }
    emit_programmatic_binding_token_getter(content, fabric_connection_entries, "FabricConnectionBindingToken");
    content << "}  // namespace fabric\n";

    content << "namespace fabric_mux {\n";
    const auto emit_fabric_mux_version =
        [&content](string_view version, const vector<FabricMuxEntry>& entries, string_view token_type) {
            content << "namespace " << version << " {\n";
            for (const auto& entry : entries) {
                content << "constexpr " << token_type << " " << entry.name << "{" << entry.rta_word << "u, "
                        << entry.num_buffers_per_client << "u};\n";
            }
            emit_programmatic_binding_token_getter(content, entries, token_type);
            content << "}  // namespace " << version << "\n";
        };
    emit_fabric_mux_version("v1", fabric_mux_v1_entries, "FabricMuxV1BindingToken");
    emit_fabric_mux_version("v2", fabric_mux_v2_entries, "FabricMuxV2BindingToken");
    content << "}  // namespace fabric_mux\n";

    write_file(path, content.str());
}

// METAL 2.0 only:
// Emits per-kernel accessors for named RTAs, CRTAs, and CTAs (scalar and array) inside the `args` namespace.
// Also emits get_vararg() / get_common_vararg() helpers with the named-args offset baked
// in, so that vararg indices in kernel code are stable across schema changes.
//
// NOTE: This is only invoked for Metal 2.0 kernels created via the new host API.
//       Legacy kernels do not get kernel_args_generated.h.
void write_kernel_args_generated_header(const std::filesystem::path& out_dir, const JitBuildSettings& settings) {
    const fs::path path = out_dir / "kernel_args_generated.h";

    // Named RTAs/CRTAs come straight from the settings as ordered vectors.
    const vector<string>& rta_names = settings.get_runtime_arg_names();
    const vector<string>& crta_names = settings.get_common_runtime_arg_names();

    // The kernel's CRTA buffer is laid out as three back-to-back sections:
    //   [ user-named CRTAs | TensorBinding section | varargs ]
    // The boundaries are precomputed at spec-resolution time and stored on the kernel,
    // so we read them directly here. The vararg helpers below need the vararg-section
    // start offset to skip past sections 1 and 2.
    const KernelCrtaLayout crta_layout = settings.get_crta_layout();
    const KernelRtaLayout rta_layout = settings.get_rta_layout();

    // Named CTAs come through the legacy unordered_map path (Kernel internal storage).
    // The order in which we emit them DOES matter!
    // We sort them to ensure the file output is deterministic for the JIT build cache
    // (aka the on-disk per-object dephash cache)
    vector<pair<string, uint32_t>> cta_entries;
    settings.process_named_compile_time_args(
        [&cta_entries](const std::unordered_map<std::string, uint32_t>& named_args) {
            for (const auto& [name, value] : named_args) {
                cta_entries.emplace_back(name, value);
            }
        });
    sort(cta_entries.begin(), cta_entries.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    // Array args: RTA/CRTA arrays carry their placement; CTA arrays are already in name order.
    const KernelArrayArgs& array_args = settings.get_array_args();

    // Metal 2.0 CTA-vararg prefix length in positional KERNEL_COMPILE_TIME_ARGS.
    // Values live in kernel_compile_time_args[0..N); TensorBinding payloads follow.
    const uint32_t cta_vararg_size = settings.get_compile_time_vararg_count();

    ostringstream content;
    content << "// AUTO-GENERATED — do not edit.\n\n"
               "#pragma once\n\n"
               "#include <array>\n"
               "#include \"experimental/kernel_args.h\"\n"
               "#include \"api/compile_time_args.h\"\n"
               "#include \"api/debug/assert.h\"\n\n";

    // Named args namespace: emit only when the kernel has at least one named arg or CTA.
    // A kernel with only varargs (and no named anything) still needs the vararg helpers below,
    // so we keep emitting those unconditionally.
    const bool has_named_args =
        !rta_names.empty() || !crta_names.empty() || !cta_entries.empty() || !array_args.empty();
    if (has_named_args) {
        content << "namespace args {\n";

        // Named RTAs
        // Here, rta_offset tracks the byte_offset of the RTA in the dispatch buffer.
        // (Only uint32_t arg types are currently supported, but we later want to extend this.)
        uint32_t rta_offset = 0;
        for (const auto& name : rta_names) {
            content << "constexpr experimental::RtaArg<uint32_t> " << name << "{" << rta_offset << "};\n";
            rta_offset += sizeof(uint32_t);
        }
        // RTA arrays follow the scalars; lowering placed them (see KernelArrayArgs).
        TT_ASSERT(
            array_args.runtime.empty() || array_args.runtime.front().word_offset * sizeof(uint32_t) == rta_offset);
        for (const auto& array : array_args.runtime) {
            content << "constexpr experimental::RtaArrayArg<uint32_t, " << array.size << "> " << array.name << "{"
                    << array.word_offset * sizeof(uint32_t) << "};\n";
        }
        // Named CRTAs
        // The TensorBinding address section follows immediately after the named CRTA slots (the scalars,
        // then the arrays) in the CRTA buffer (see vararg-offset computation below).
        uint32_t crta_offset = 0;
        for (const auto& name : crta_names) {
            content << "constexpr experimental::CrtaArg<uint32_t> " << name << "{" << crta_offset << "};\n";
            crta_offset += sizeof(uint32_t);
        }
        TT_ASSERT(
            array_args.common_runtime.empty() ||
            array_args.common_runtime.front().word_offset * sizeof(uint32_t) == crta_offset);
        for (const auto& array : array_args.common_runtime) {
            content << "constexpr experimental::CrtaArrayArg<uint32_t, " << array.size << "> " << array.name << "{"
                    << array.word_offset * sizeof(uint32_t) << "};\n";
        }
        // Named CTAs
        // No offsets to deal with here; CTA values are emitted directly into the generated header.
        for (const auto& [name, value] : cta_entries) {
            content << "constexpr experimental::CtaVal<uint32_t> " << name << "{" << value << "u};\n";
        }
        // CTA arrays: CtaVal<std::array<...>> takes three braces (CtaVal, std::array, its C array).
        for (const auto& [name, values] : array_args.compile_time) {
            content << "constexpr experimental::CtaVal<std::array<uint32_t, " << values.size() << ">> " << name << "{{{"
                    << fmt::format("{}u", fmt::join(values, "u, ")) << "}}};\n";
        }

        content << "}  // namespace args\n\n";
    }

    // Runtime / common-runtime vararg helpers — always emitted.
    // The starting offset (named_arg_count) is baked in so kernel code uses 0-based
    // indexing: get_vararg(0) is the first vararg, regardless of named-arg count. When
    // there are no named args, the offset is zero and these helpers are just thin wrappers
    // around get_arg_val / get_common_arg_val.
    // CRTA-side note: the vararg section starts at crta_layout.vararg_section_offset,
    // which already accounts for both the user-named CRTAs and the TensorBinding section.
    // RTA-side note: likewise, rta_layout.vararg_section_offset accounts for the user-named RTAs,
    // the per-node TensorBinding section, the fabric connection section and the fabric mux section.
    content << "FORCE_INLINE uint32_t get_vararg(uint32_t idx) { return get_arg_val<uint32_t>("
            << rta_layout.vararg_section_offset << " + idx); }\n"
            << "FORCE_INLINE uint32_t get_common_vararg(uint32_t idx) { return get_common_arg_val<uint32_t>("
            << crta_layout.vararg_section_offset << " + idx); }\n";

    // Compile-time vararg helpers — always emitted (separate from RTA/CRTA varargs).
    // Three accessors:
    //   1. get_num_compile_time_varargs() — baked prefix length
    //   2. get_compile_time_vararg<idx>() — template index (with bounds check)
    //   3. get_compile_time_vararg(idx) — function-parameter index
    content << fmt::format(
        R"(
FORCE_INLINE constexpr uint32_t get_num_compile_time_varargs() {{
    return {0}u;
}}
template <uint32_t idx>
FORCE_INLINE constexpr uint32_t get_compile_time_vararg() {{
    static_assert(idx < get_num_compile_time_varargs(), "Compile-time vararg index out of range");
    return kernel_compile_time_args[idx];
}}
// Called when an OOB access to vararg CTA is attempted. Meant to trigger the assertion
// failure as an indirection: the ASSERT macro may expand to inline asm, which cannot be
// present in a C++17 constexpr function. This is a workaround and can be inlined once we
// migrate to C++20.
inline void assert_compile_time_vararg_index_out_of_range() {{
    ASSERT(false);  // Attempt to access out of bound vararg CTA.
}}
FORCE_INLINE constexpr uint32_t get_compile_time_vararg(uint32_t idx) {{
    if (idx >= get_num_compile_time_varargs()) {{
        assert_compile_time_vararg_index_out_of_range();
    }}
    return kernel_compile_time_args[idx];
}}
)",
        cta_vararg_size);

    write_file(path, content.str());
}

// Scan a kernel source for a TT_KERNEL entry and, if present, return the generated kernel_main()
// shim text (validated against the host-registered arg schema). Returns "" when the source has no
// TT_KERNEL marker (a legacy / hand-written kernel_main() — fully backward compatible). Fail-fasts
// if a TT_KERNEL entry appears in a non-Metal 2.0 kernel: it would have no kernel_main() and fail
// to link with a confusing error (TT_KERNEL is defined only in the Metal 2.0 header
// experimental/kernel_args.h). Shared by the data-movement/eth path and the compute (TRISC) path
// so both author styles behave identically — the compute entry symbol is kernel_main() too
// (run_kernel() calls it), which is exactly what the shim defines.
std::string generate_tt_kernel_shim_if_present(
    const JitBuildSettings& settings, const KernelSource& kernel_src, bool is_metal2) {
    auto sig = parse_kernel_main_signature(kernel_src.get_content());
    if (!sig) {
        return {};
    }
    const std::string source_desc =
        kernel_src.source_type_ == KernelSource::FILE_PATH ? kernel_src.path_.string() : std::string("<inline>");
    log_debug(
        tt::LogBuildKernels,
        "TT_KERNEL entry '{}': CTAs=[{}] runtime=[{}] (source: {})",
        sig->name,
        fmt::join(sig->template_param_names, ", "),
        fmt::join(sig->fn_param_names, ", "),
        source_desc);
    if (!is_metal2) {
        TT_FATAL(
            false,
            "TT_KERNEL entry '{}' found in a non-Metal 2.0 kernel. Named kernel arguments (the TT_KERNEL "
            "marker with template/function parameters) require the Metal 2.0 host API.",
            sig->name);
    }
    TT_FATAL(
        settings.get_array_args().empty(),
        "TT_KERNEL entry '{}' (source: {}) belongs to a kernel that declares array arguments, which a TT_KERNEL "
        "signature cannot take. Read them with get_arg(args::<name>) from a kernel_main() instead.",
        sig->name,
        source_desc);
    // Cross-check the kernel's declared parameters against the host-registered schema before
    // generating the shim, so a name typo or schema drift fails here with a clear message rather
    // than as a compile error buried in generated code (kernel param the host never registered) or
    // a silently-unused arg (registered name the kernel never takes).
    std::vector<std::string> cta_names;
    settings.process_named_compile_time_args([&cta_names](const std::unordered_map<std::string, uint32_t>& named) {
        cta_names.reserve(cta_names.size() + named.size());
        for (const auto& entry : named) {
            cta_names.push_back(entry.first);
        }
    });
    validate_signature_against_schema(
        *sig, cta_names, settings.get_runtime_arg_names(), settings.get_common_runtime_arg_names());
    return generate_kernel_main_shim(*sig);
}

////////////////////////////////////////////////////////////
// Blaze-only experimental named args
// Removal is tracked by issue #50953
// Blaze EXPERIMENTAL named args (NOT Metal 2.0):
// Emits named_args_generated.h with a single blaze_ct_args:: namespace. Each prefix becomes a
// struct containing both CT values (uint32_t) and RT arg descriptors (blaze_rt_args::Arg /
// blaze_rt_args::ArrayArg). Gated on named-arg PRESENCE, NOT on is_metal2_kernel(): named_*_namespaces_
// are set via setters (program.cpp) independent of the Metal 2.0 fence.
// Returns true if a header was written (i.e. the kernel has named args), so callers can
// decide whether to add the #include.
bool write_named_args_generated_header(const string& out_dir, const JitBuildSettings& settings) {
    std::ostringstream header_ct;
    for (const auto& [ns, fields] : format_named_arg_structs(settings)) {
        if (ns.empty()) {
            header_ct << fields;
        } else {
            header_ct << "struct " << ns << " {\n" << fields << "};\n";
        }
    }

    auto ct_str = header_ct.str();
    if (ct_str.empty()) {
        return false;  // no named args, no header, no #include
    }
    std::ostringstream content;
    content << "#pragma once\n#include \"experimental/blaze_rt_arg.h\"\n\n";
    content << "namespace blaze_ct_args {\n" << ct_str << "}\n";
    write_file(out_dir + "named_args_generated.h", content.str());
    return true;
}
////////////////////////////////////////////////////////////

}  // namespace

////////////////////////////////////////////////////////////
// Blaze-only experimental named args
// Removal is tracked by issue #50953
std::map<std::string, std::string> format_named_arg_structs(const JitBuildSettings& settings) {
    // Accumulate RT entries per namespace.
    std::map<std::string, std::vector<NamedRuntimeArgEntry>> rt_by_ns;
    settings.process_named_runtime_args([&rt_by_ns](const NamedRuntimeArgNamespaces& namespaces) {
        for (const auto& [ns, entries] : namespaces) {
            rt_by_ns[ns].insert(rt_by_ns[ns].end(), entries.begin(), entries.end());
        }
    });

    // Accumulate CT entries per namespace.
    std::map<std::string, std::vector<std::pair<std::string, uint32_t>>> ct_by_ns;
    settings.process_named_ct_arg_namespaces([&ct_by_ns](const NamedCTArgNamespaces& namespaces) {
        for (const auto& [ns, entries] : namespaces) {
            ct_by_ns[ns].insert(ct_by_ns[ns].end(), entries.begin(), entries.end());
        }
    });

    // Collect all non-empty namespaces from both CT and RT maps.
    std::set<std::string> all_ns;
    for (const auto& [ns, _] : ct_by_ns) {
        all_ns.insert(ns);
    }
    for (const auto& [ns, _] : rt_by_ns) {
        if (!ns.empty()) {
            all_ns.insert(ns);
        }
    }

    // Each struct holds both CT fields and RT descriptors.
    std::map<std::string, std::string> structs;
    for (const auto& ns : all_ns) {
        std::ostringstream fields;
        // CT fields
        if (auto it = ct_by_ns.find(ns); it != ct_by_ns.end()) {
            for (const auto& [field, value] : it->second) {
                fields << "    static constexpr uint32_t " << field << " = " << value << ";\n";
            }
        }
        // RT descriptors
        if (auto it = rt_by_ns.find(ns); it != rt_by_ns.end()) {
            for (const auto& entry : it->second) {
                const char* dispatch_str = entry.dispatch == RuntimeArgDispatch::COMMON
                                               ? "blaze_rt_args::Dispatch::COMMON"
                                               : "blaze_rt_args::Dispatch::PER_CORE";
                if (entry.length > 1) {
                    fields << "    static constexpr blaze_rt_args::ArrayArg " << entry.field << " = {" << entry.index
                           << ", " << entry.length << ", " << dispatch_str << "};\n";
                } else {
                    fields << "    static constexpr blaze_rt_args::Arg " << entry.field << " = {" << entry.index << ", "
                           << dispatch_str << "};\n";
                }
            }
        }
        structs.emplace(ns, std::move(fields).str());
    }
    return structs;
}
////////////////////////////////////////////////////////////

void jit_build_genfiles_kernel_include(
    const JitBuildEnv& env, const JitBuildSettings& settings, const KernelSource& kernel_src) {
    // Note: assumes dirs (and descriptors) already created
    log_trace(tt::LogBuildKernels, "Generating defines for BRISC/NCRISC/ERISC user kernel");

    string out_dir = env.get_out_kernel_root_path() + settings.get_full_kernel_name() + "/";

    // Metal 2.0 generated headers and their includes are emitted only for Metal 2.0 kernels.
    // Legacy kernels created via the old host API are fenced out of this code path.
    const bool is_metal2 = settings.is_metal2_kernel();
    string kernel_header_content;
    if (is_metal2) {
        write_kernel_bindings_generated_header(out_dir, settings, env.get_arch());
        write_kernel_args_generated_header(out_dir, settings);
        kernel_header_content =
            string("#include \"kernel_bindings_generated.h\"\n#include \"kernel_args_generated.h\"\n");
    }
    // No #include line: this one is force-included by the compile recipe so the map is defined
    // before any header that reads it (api/compile_time_args.h) can be pulled in.
    write_named_ct_arg_map_header(out_dir, settings);
    ////////////////////////////////////////////////////////////
    // Blaze-only experimental named args
    // Removal is tracked by issue #50953
    // Blaze EXPERIMENTAL named args — presence-gated, independent of is_metal2.
    if (write_named_args_generated_header(out_dir, settings)) {
        kernel_header_content += "#include \"named_args_generated.h\"\n";
    }
    ////////////////////////////////////////////////////////////

    // Quasar DM firmware (dmk.cc) seeds and restores the pool rows of the kernel's cached
    // semaphores around kernel_main(), so every Quasar kernel gets the list, possibly empty.
    if (env.get_arch() == tt::ARCH::QUASAR) {
        kernel_header_content += generate_cached_semaphore_list(settings);
    }

    kernel_header_content += get_kernel_source_to_include(kernel_src);

    // For a TT_KERNEL-tagged entry, append the generated kernel_main() shim that fetches every arg
    // by name and calls the user entry. It must follow the user source (so the entry is declared)
    // and the args:: header (emitted above for Metal 2.0). Empty for legacy kernels.
    kernel_header_content += generate_tt_kernel_shim_if_present(settings, kernel_src, is_metal2);

    string kernel_header = out_dir + "kernel_includes.hpp";
    write_file(kernel_header, kernel_header_content);
}

void jit_build_genfiles_triscs_src(
    const JitBuildEnv& env, const JitBuildSettings& settings, const KernelSource& kernel_src) {
    // Note: assumes dirs (and descriptors) already created
    log_trace(tt::LogBuildKernels, "Generating defines for TRISCs");

    const string out_dir = env.get_out_kernel_root_path() + settings.get_full_kernel_name() + "/";

    // Metal 2.0 generated headers are emitted and referenced only for Metal 2.0 kernels.
    const bool is_metal2 = settings.is_metal2_kernel();
    if (is_metal2) {
        // The cached pool is DM-only
        write_kernel_bindings_generated_header(out_dir, settings, env.get_arch());
        write_kernel_args_generated_header(out_dir, settings);
    }
    // No prolog #include: force-included by the compile recipe instead, so the map is defined ahead
    // of any header that reads it (api/compile_time_args.h).
    write_named_ct_arg_map_header(out_dir, settings);
    ////////////////////////////////////////////////////////////
    // Blaze-only experimental named args
    // Removal is tracked by issue #50953
    // Blaze EXPERIMENTAL named args — emitted once per kernel here (was build.cpp per-source loop).
    const bool has_blaze_experimental_ct_args = write_named_args_generated_header(out_dir, settings);
    ////////////////////////////////////////////////////////////

    const string unpack_cpp = out_dir + "chlkc_unpack.cpp";
    const string math_cpp = out_dir + "chlkc_math.cpp";
    const string pack_cpp = out_dir + "chlkc_pack.cpp";
    const string isolate_sfpu_cpp = out_dir + "chlkc_isolate_sfpu.cpp";

    // Build prologs for each TRISC.
    // Blaze: the 3rd arg (has_blaze_experimental_ct_args) gates the experimental named_args_generated.h include.
    const string unpack_prolog = build_trisc_prolog("TRISC_UNPACK", is_metal2, has_blaze_experimental_ct_args);
    const string math_prolog = build_trisc_prolog("TRISC_MATH", is_metal2, has_blaze_experimental_ct_args);
    const string pack_prolog = build_trisc_prolog("TRISC_PACK", is_metal2, has_blaze_experimental_ct_args);
    const string isolate_sfpu_prolog =
        build_trisc_prolog("TRISC_ISOLATE_SFPU", is_metal2, has_blaze_experimental_ct_args);

    // All TRISCs get the same kernel source (differentiated by TRISC_* defines)
    const string kernel_src_to_include = get_kernel_source_to_include(kernel_src);

    // For a TT_KERNEL-tagged compute entry, append the generated kernel_main() shim after the user
    // source (same as the data-movement path). The compute entry symbol is kernel_main() —
    // run_kernel() calls it — so the generated shim is compiled into each TRISC just like a
    // hand-written kernel_main(). Computed once and reused for all TRISC variants; empty for legacy
    // kernels and for kernels that don't use the named-arg entry syntax.
    const string tt_kernel_shim = generate_tt_kernel_shim_if_present(settings, kernel_src, is_metal2);

    // Generate the four TRISC source files (fourth only used on Quasar)
    write_file(unpack_cpp, unpack_prolog + kernel_src_to_include + tt_kernel_shim);
    write_file(math_cpp, math_prolog + kernel_src_to_include + tt_kernel_shim);
    write_file(pack_cpp, pack_prolog + kernel_src_to_include + tt_kernel_shim);
    write_file(isolate_sfpu_cpp, isolate_sfpu_prolog + kernel_src_to_include + tt_kernel_shim);
    // Here we generate an auxiliary header with defines added via add_define() call
    // this header is then included from the kernel
    // We also append the include path to generated dir to hlkc cmldline.
    const string generated_defines_fname = out_dir + "defines_generated.h";
    jit_build::utils::FileRenamer tmp(generated_defines_fname);
    std::ofstream gen_defines_file(tmp.path());
    if (!gen_defines_file) {
        throw std::runtime_error("Cannot create file: " + generated_defines_fname);
    }
    // trisck.cc includes this ahead of the firmware headers, and chlkc_*.cpp include it again.
    gen_defines_file << "#pragma once\n";
    settings.process_defines([&gen_defines_file](const string& define, const string& value) {
        gen_defines_file << "#define " << define << " " << value << endl;
    });
    if (!gen_defines_file) {
        throw std::runtime_error("Failed to write file: " + generated_defines_fname);
    }
}

namespace {

// How a header gives a kernel its CB format tables.
enum class TableStyle : uint8_t {
    CONSTANTS,     // constexpr arrays
    DECLARATIONS,  // extern arrays: code compiled against them can be linked into kernels with other formats
    DEFINITIONS,   // the arrays that DECLARATIONS declares
};

template <std::ranges::range Range>
void emit_formats_array(
    std::ostream& out,
    TableStyle style,
    std::string_view element_type,
    std::string_view array_name,
    int array_size,
    const Range& arr) {
    auto it = std::ostreambuf_iterator<char>(out);
    fmt::format_to(
        it,
        "{} {} {}[{}]",
        style == TableStyle::CONSTANTS ? "constexpr" : "extern const",
        element_type,
        array_name,
        array_size);
    if (style == TableStyle::DECLARATIONS) {
        fmt::format_to(it, ";\n");
    } else {
        fmt::format_to(it, " = {{\n    {}\n}};\n", fmt::join(arr, ","));
    }
}

void emit_formats_array(
    std::ostream& out,
    TableStyle style,
    std::string_view element_type,
    std::string_view array_name,
    int array_size,
    const std::vector<DataFormat>& formats,
    tt::ARCH arch) {
    auto as_int = [arch](DataFormat f) -> hw_format_t { return host_data_format_to_hw(f, arch); };
    emit_formats_array(out, style, element_type, array_name, array_size, formats | std::views::transform(as_int));
}

std::pair<std::vector<DataFormat>, std::vector<DataFormat>> generate_unpack_data_formats(
    const tt_hlk_desc& desc,
    DataFormat unpack_conditional_dst_format,
    bool fp32_dest_acc_en,
    std::vector<UnpackToDestMode> unpack_to_dest_mode,
    uint32_t max_dfbs) {
    vector<DataFormat> src_formats = tt::get_unpack_src_formats(desc.buf_dataformat_arr);

    vector<DataFormat> dst_formats = tt::get_unpack_dst_formats(
        desc.buf_dataformat_arr,
        unpack_conditional_dst_format,
        fp32_dest_acc_en,
        std::move(unpack_to_dest_mode),
        /*int_fpu_en=*/false);

    TT_ASSERT(src_formats.size() == max_dfbs);
    TT_ASSERT(dst_formats.size() == max_dfbs);

    return std::make_pair(src_formats, dst_formats);
}

void emit_unpack_data_formats(
    std::ostream& out,
    TableStyle style,
    const std::vector<DataFormat>& src_formats_all_cbs,
    const std::vector<DataFormat>& dst_formats_all_cbs,
    uint32_t max_dfbs,
    tt::ARCH arch) {
    // DataFormat values fit in a byte (Invalid==255); emit as uint8_t to save 3B/entry of LDM (the
    // .data region shares the TRISC's 2KB local memory with the stack). Matches pack_src/dst_format
    // and the unpack tile-dim arrays, which are already uint8_t. All consumers read+promote to uint32.
    emit_formats_array(out, style, "uint8_t", "unpack_src_format", max_dfbs, src_formats_all_cbs, arch);
    emit_formats_array(out, style, "uint8_t", "unpack_dst_format", max_dfbs, dst_formats_all_cbs, arch);
}

std::pair<std::vector<DataFormat>, std::vector<DataFormat>> generate_pack_data_formats(
    const tt_hlk_desc& desc,
    DataFormat unpack_conditional_dst_format,
    bool fp32_dest_acc_en,
    bool bfp8_pack_precise,
    const tt::ARCH arch,
    uint32_t max_dfbs) {
    vector<DataFormat> src_formats = tt::get_pack_src_formats(
        desc.buf_dataformat_arr, unpack_conditional_dst_format, fp32_dest_acc_en, bfp8_pack_precise, false, arch);

    vector<DataFormat> dst_formats = tt::get_pack_dst_formats(desc.buf_dataformat_arr);

    // Fp8_e4m3 is always unpacked to Float16 (A-family) in source/dest registers.
    // Without fp32_dest_acc, the dest register holds Float16 (A-family) data when
    // the input is Fp8, so non-Fp8 output CBs need A-family pack_src to match.
    // With fp32_dest_acc, dest holds Float32 and pack_src semantics differ, so skip.
    // CBs that are themselves Fp8_e4m3 are already handled by get_single_pack_src_format.
    if (!fp32_dest_acc_en &&
        std::any_of(desc.buf_dataformat_arr.begin(), desc.buf_dataformat_arr.end(), [](DataFormat f) {
            return f == DataFormat::Fp8_e4m3;
        })) {
        for (size_t i = 0; i < src_formats.size(); i++) {
            if (desc.buf_dataformat_arr[i] == DataFormat::Fp8_e4m3) {
                continue;
            }
            switch (src_formats[i]) {
                case DataFormat::Float16_b: src_formats[i] = DataFormat::Float16; break;
                case DataFormat::Bfp8_b: src_formats[i] = DataFormat::Bfp8; break;
                case DataFormat::Bfp4_b: src_formats[i] = DataFormat::Bfp4; break;
                case DataFormat::Bfp2_b: src_formats[i] = DataFormat::Bfp2; break;
                default: break;
            }
        }
    }

    TT_ASSERT(src_formats.size() == max_dfbs);
    TT_ASSERT(dst_formats.size() == max_dfbs);

    return std::make_pair(src_formats, dst_formats);
}

void emit_pack_data_formats(
    std::ostream& out,
    TableStyle style,
    const std::vector<DataFormat>& src_formats_all_cbs,
    const std::vector<DataFormat>& dst_formats_all_cbs,
    uint32_t max_dfbs,
    tt::ARCH arch) {
    emit_formats_array(out, style, "unsigned char", "pack_src_format", max_dfbs, src_formats_all_cbs, arch);
    emit_formats_array(out, style, "unsigned char", "pack_dst_format", max_dfbs, dst_formats_all_cbs, arch);
}

void equalize_data_format_vectors(std::vector<DataFormat>& v1, std::vector<DataFormat>& v2) {
    // Check that the vectors have the same size
    if (v1.size() != v2.size()) {
        throw std::invalid_argument("vectors have different sizes");
    }

    for (size_t i = 0; i < v1.size(); ++i) {
        // Check if both values are the same
        if (v1[i] == v2[i]) {
            // Do nothing
            continue;
        }

        // values are not same:

        // 1) check if both values are non-DataFormat::Invalid -- not allowed
        if (v1[i] != DataFormat::Invalid && v2[i] != DataFormat::Invalid) {
            throw std::invalid_argument("vectors have different non-DataFormat::Invalid values");
        }

        // 2) if only one of the values is non-DataFormat::Invalid, assign the same value to the other vector
        if (v1[i] != DataFormat::Invalid) {
            v2[i] = v1[i];
        } else {
            v1[i] = v2[i];
        }
    }
}

struct ComputedDataFormats {
    std::vector<DataFormat> unpack_src, unpack_dst, pack_src, pack_dst;
};

ComputedDataFormats compute_data_formats(const JitBuildOptions& options, tt::ARCH arch, uint32_t max_dfbs) {
    // assuming all cores within a op have the same desc
    const tt_hlk_desc& desc = options.hlk_desc;

    // Determine dst format under ambiguous conditions (either or both l1 input & output formats are Float32)
    ExpPrecision exp_prec = tt::get_data_exp_precision(desc.buf_dataformat_arr);
    DataFormat unpack_conditional_dst_format =
        (exp_prec == ExpPrecision::A) ? DataFormat::Float16 : DataFormat::Float16_b;
    if (options.fp32_dest_acc_en &&
        (tt::is_all_fp32_formats(desc.buf_dataformat_arr) || (exp_prec == ExpPrecision::B))) {
        unpack_conditional_dst_format = DataFormat::Tf32;
    }

    if (std::any_of(desc.buf_dataformat_arr.begin(), desc.buf_dataformat_arr.end(), [](DataFormat f) {
            return tt::is_mx_format(f);
        })) {
        TT_FATAL(arch == tt::ARCH::QUASAR, "Mx formats are only supported on Quasar");
    }

    tt::check_valid_formats_in_out_data_formats(desc.buf_dataformat_arr);
    auto [unpack_src_formats_all_cbs, unpack_dst_formats_all_cbs] = generate_unpack_data_formats(
        desc, unpack_conditional_dst_format, options.fp32_dest_acc_en, options.unpack_to_dest_mode, max_dfbs);

    auto [pack_src_formats_all_cbs, pack_dst_formats_all_cbs] = generate_pack_data_formats(
        desc, unpack_conditional_dst_format, options.fp32_dest_acc_en, options.bfp8_pack_precise, arch, max_dfbs);

    // equalize "unpack src" and "pack dst" data format vectors
    // both "unpack src" and "pack dst" refer to data in L1, "unpack src" == L1, and "pack dst" == L1
    // in order to allow any CB to be read and written to/from L1, these formats should be the same (one cannot be
    // DataFromat::Invalid if the other is set) if both formats are DataFormat::Invalid then this CB is not used this
    // allows any CB to be used as both in & out in non-compute kernels (readers/writers)
    // TODO: for any CB to be used as both in & out of compute kernels (ie intermediate), additional work is required to
    // propagate formats to "unpack dst (SRCA/B REG)" / "pack src (DST REG)"
    equalize_data_format_vectors(unpack_src_formats_all_cbs, pack_dst_formats_all_cbs);

    return {
        std::move(unpack_src_formats_all_cbs),
        std::move(unpack_dst_formats_all_cbs),
        std::move(pack_src_formats_all_cbs),
        std::move(pack_dst_formats_all_cbs)};
}

// Decomposes logical faces into (num_faces_r_dim, num_faces_c_dim) per CB.
// Some kernels use a compact row geometry that does not evenly divide the
// default tile height, so derive the row-face count from total logical faces.
// Runs on host at JIT time so division is fine.
std::pair<std::vector<uint32_t>, std::vector<uint32_t>> compute_num_faces_rc_dims(
    const std::vector<uint32_t>& tile_r_dim_arr,
    const std::vector<uint32_t>& tile_c_dim_arr,
    const std::vector<uint32_t>& face_r_dim_arr,
    const std::vector<uint32_t>& num_faces_arr) {
    TT_FATAL(
        tile_r_dim_arr.size() == tile_c_dim_arr.size(),
        "tile_r_dim_arr size ({}) must match tile_c_dim_arr size ({})",
        tile_r_dim_arr.size(),
        tile_c_dim_arr.size());
    TT_FATAL(
        tile_r_dim_arr.size() == face_r_dim_arr.size(),
        "tile_r_dim_arr size ({}) must match face_r_dim_arr size ({})",
        tile_r_dim_arr.size(),
        face_r_dim_arr.size());
    TT_FATAL(
        tile_r_dim_arr.size() == num_faces_arr.size(),
        "tile_r_dim_arr size ({}) must match num_faces_arr size ({})",
        tile_r_dim_arr.size(),
        num_faces_arr.size());
    const size_t n = tile_r_dim_arr.size();
    std::vector<uint32_t> r_dims(n);
    std::vector<uint32_t> c_dims(n);
    for (size_t i = 0; i < n; ++i) {
        TT_FATAL(face_r_dim_arr[i] > 0, "face_r_dim must be > 0 at index {}", i);
        TT_FATAL(num_faces_arr[i] > 0, "num_faces must be > 0 at index {}", i);
        TT_FATAL(
            tile_c_dim_arr[i] % constants::FACE_WIDTH == 0,
            "tile_c_dim ({}) must be a multiple of FACE_WIDTH ({})",
            tile_c_dim_arr[i],
            constants::FACE_WIDTH);
        const uint32_t tile_c_faces = tile_c_dim_arr[i] / constants::FACE_WIDTH;
        TT_FATAL(tile_c_faces > 0, "tile_c_dim ({}) must include at least one face", tile_c_dim_arr[i]);
        c_dims[i] = std::min(tile_c_faces, num_faces_arr[i]);
        TT_FATAL(
            num_faces_arr[i] % c_dims[i] == 0,
            "num_faces ({}) must be divisible by num_faces_c_dim ({})",
            num_faces_arr[i],
            c_dims[i]);
        r_dims[i] = num_faces_arr[i] / c_dims[i];
        // Guard against bogus (face_r_dim, num_faces) combos: the logical face grid must fit
        // within the tile rows. e.g. (face_r_dim=9, num_faces=8) on a 32x32 tile would produce
        // r_dims=4 -> 36 rows, overflowing the tile and corrupting downstream face addressing.
        TT_FATAL(
            r_dims[i] * face_r_dim_arr[i] <= tile_r_dim_arr[i],
            "face grid (num_faces_r_dim={} * face_r_dim={} = {} rows) exceeds tile_r_dim ({}) at "
            "index {} (num_faces={}, num_faces_c_dim={}, tile_c_dim={})",
            r_dims[i],
            face_r_dim_arr[i],
            r_dims[i] * face_r_dim_arr[i],
            tile_r_dim_arr[i],
            i,
            num_faces_arr[i],
            c_dims[i],
            tile_c_dim_arr[i]);
    }
    return {r_dims, c_dims};
}

void emit_unpack_tile_dims(std::ostream& out, TableStyle style, const tt_hlk_desc& desc, uint32_t max_dfbs) {
    emit_formats_array(out, style, "uint8_t", "unpack_tile_num_faces", max_dfbs, desc.buf_num_faces_arr);
    emit_formats_array(out, style, "uint8_t", "unpack_partial_face", max_dfbs, desc.buf_partial_face_arr);
    emit_formats_array(out, style, "uint8_t", "unpack_tile_face_r_dim", max_dfbs, desc.buf_face_r_dim_arr);
    emit_formats_array(out, style, "uint8_t", "unpack_narrow_tile", max_dfbs, desc.buf_narrow_tile_arr);
    emit_formats_array(out, style, "uint8_t", "unpack_tile_r_dim", max_dfbs, desc.buf_tile_r_dim_arr);
    emit_formats_array(out, style, "uint8_t", "unpack_tile_c_dim", max_dfbs, desc.buf_tile_c_dim_arr);
    emit_formats_array(out, style, "uint16_t", "unpack_tile_size", max_dfbs, desc.buf_tile_size_arr);

    auto [r_dims, c_dims] = compute_num_faces_rc_dims(
        desc.buf_tile_r_dim_arr, desc.buf_tile_c_dim_arr, desc.buf_face_r_dim_arr, desc.buf_num_faces_arr);
    emit_formats_array(out, style, "uint8_t", "unpack_num_faces_r_dim", max_dfbs, r_dims);
    emit_formats_array(out, style, "uint8_t", "unpack_num_faces_c_dim", max_dfbs, c_dims);
}

void emit_pack_tile_dims(std::ostream& out, TableStyle style, const tt_hlk_desc& desc, uint32_t max_dfbs) {
    emit_formats_array(out, style, "uint8_t", "pack_tile_num_faces", max_dfbs, desc.buf_num_faces_arr);
    emit_formats_array(out, style, "uint8_t", "pack_partial_face", max_dfbs, desc.buf_partial_face_arr);
    emit_formats_array(out, style, "uint8_t", "pack_tile_face_r_dim", max_dfbs, desc.buf_face_r_dim_arr);
    emit_formats_array(out, style, "uint8_t", "pack_narrow_tile", max_dfbs, desc.buf_narrow_tile_arr);
    emit_formats_array(out, style, "uint8_t", "pack_tile_r_dim", max_dfbs, desc.buf_tile_r_dim_arr);
    emit_formats_array(out, style, "uint8_t", "pack_tile_c_dim", max_dfbs, desc.buf_tile_c_dim_arr);
    emit_formats_array(out, style, "uint16_t", "pack_tile_size", max_dfbs, desc.buf_tile_size_arr);

    auto [r_dims, c_dims] = compute_num_faces_rc_dims(
        desc.buf_tile_r_dim_arr, desc.buf_tile_c_dim_arr, desc.buf_face_r_dim_arr, desc.buf_num_faces_arr);
    emit_formats_array(out, style, "uint8_t", "pack_num_faces_r_dim", max_dfbs, r_dims);
    emit_formats_array(out, style, "uint8_t", "pack_num_faces_c_dim", max_dfbs, c_dims);
}

void emit_compute_scalar_descriptors(std::ostream& out, const JitBuildOptions& options, tt::ARCH arch) {
    fmt::format_to(
        std::ostreambuf_iterator<char>(out),
        "constexpr bool DST_ACCUM_MODE = {};\n"
        "#define DST_SYNC_MODE DstSync::Sync{}\n",
        options.fp32_dest_acc_en,
        options.dst_full_sync_en ? "Full" : "Half");
    // (Quasar only) Kernel-wide unpack-to-dest sync selector. Derived from the per-DFB
    // unpack_to_dest_mode vector: true iff any operand routes to Dest. Keeps unpack_modes the single source of truth.
    if (arch == tt::ARCH::QUASAR) {
        fmt::format_to(
            std::ostreambuf_iterator<char>(out),
            "constexpr bool UnpackToDestEn = {};\n",
            tt::any_unpack_to_dest(options.unpack_to_dest_mode));
    }
}

void emit_math_scalar_descriptors(std::ostream& out, const tt_hlk_desc& desc) {
    fmt::format_to(
        std::ostreambuf_iterator<char>(out),
        "constexpr ckernel::MathFidelity MATH_FIDELITY = static_cast<ckernel::MathFidelity>({});\n"
        "constexpr bool APPROX = {};\n",
        static_cast<std::uint32_t>(desc.get_hlk_math_fidelity()),
        desc.get_hlk_math_approx_mode());
}

void generate_all_descriptors(
    const JitBuildEnv& env, const JitBuildOptions& options, const string& file_name, TableStyle style) {
    const uint32_t max_dfbs = env.get_max_dfbs();
    const tt_hlk_desc& desc = options.hlk_desc;

    const string descriptors_path = options.path + file_name;
    jit_build::utils::FileRenamer tmp(descriptors_path);
    ofstream out(tmp.path());
    if (!out) {
        throw std::runtime_error("Cannot create file: " + descriptors_path);
    }

    auto fmts = compute_data_formats(options, env.get_arch(), max_dfbs);

    out << "#pragma once\n\n";
    // The definitions go into a file that has the scalars already or does not use them.
    const bool emit_scalars = style != TableStyle::DEFINITIONS;
    if (emit_scalars) {
        out << "#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_PACK) || defined(UCK_CHLKC_UNPACK) || "
               "defined(UCK_CHLKC_ISOLATE_SFPU)\n"
               "#include \"llk_defs.h\"\n";
        emit_math_scalar_descriptors(out, desc);
        out << "#endif\n\n";
    }

    out << "#if !defined(UCK_CHLKC_PACK)\n";
    emit_unpack_data_formats(out, style, fmts.unpack_src, fmts.unpack_dst, max_dfbs, env.get_arch());
    emit_unpack_tile_dims(out, style, desc, max_dfbs);
    out << "#endif\n\n";

    out << "#if !defined(UCK_CHLKC_MATH) && !defined(UCK_CHLKC_UNPACK)\n";
    emit_pack_data_formats(out, style, fmts.pack_src, fmts.pack_dst, max_dfbs, env.get_arch());
    emit_pack_tile_dims(out, style, desc, max_dfbs);
    // For Blackhole tilize workaround, PACK needs access to unpack_src_format to determine
    // if the original input format is 8-bit (Int8, UInt8, Fp8_e4m3, Lf8) since those formats
    out << "#if defined(UCK_CHLKC_PACK)\n";
    emit_formats_array(out, style, "uint8_t", "unpack_src_format", max_dfbs, fmts.unpack_src, env.get_arch());
    out << "#endif\n";    // if pack
    out << "#endif\n\n";  // if not math and not unpack

    if (emit_scalars) {
        out << "#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_PACK) || defined(UCK_CHLKC_UNPACK) || "
               "defined(UCK_CHLKC_ISOLATE_SFPU)\n";
        emit_compute_scalar_descriptors(out, options, env.get_arch());
        out << "#endif\n";
    }

    if (!out) {
        throw std::runtime_error("Failed to write file: " + descriptors_path);
    }
}

}  // namespace

// clang-format off
void jit_build_genfiles_descriptors(const JitBuildEnv& env, const JitBuildOptions& options) {
    TTZoneScopedDN(JIT, "generate_descriptors");
    TTZoneTextD(JIT, options.name.c_str(), options.name.length());
    fs::create_directories(options.path);
    generate_all_descriptors(env, options, "chlkc_descriptors.h", TableStyle::CONSTANTS);
    if (options.separate_format_tables) {
        generate_all_descriptors(env, options, "shared_ops_descriptors.h", TableStyle::DECLARATIONS);
        generate_all_descriptors(env, options, "shared_ops_tables.h", TableStyle::DEFINITIONS);
    }
}

// clang-format on

}  // namespace tt::tt_metal
