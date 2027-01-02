// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt_stl/assert.hpp>
#include "impl/metal2_host_api/llk_metadata.hpp"

// Host-side mirror of the device SemScope enum.
// Codegen spells the scope by name.
enum class SemScope : uint8_t {
    LOCAL_NONATOMIC = 0,
    DM_LOCAL_CACHED = 1,
    EXTERNAL = 2,
    // Blackhole compute scope: the Tensix hardware (Sync Unit) semaphore, so concurrent UNPACK
    // and PACK writers cannot lose an update. Produced by ResolveSemaphoreScope() for a Blackhole
    // semaphore bound only by compute kernels (metal2_host_api/program_spec/construction/resource/
    // semaphore.cpp). Keep this enum numerically in step with the device-side SemScope in
    // api/dataflow/semaphore_binding_token.h -- the two are unlinked mirrors.
    COMPUTE_ATOMIC = 3,
};

namespace tt::tt_metal {

// One resolved semaphore binding.
struct SemBindingEntry {
    std::string name;
    uint16_t id = 0;
    SemScope scope = SemScope::LOCAL_NONATOMIC;
    uint32_t total_binder_harts = 0;
    std::vector<NodeRange> watcher_node_ranges;
};

// Watcher: each binding's node ranges as a constexpr array named after its accessor in `watcher_node_ranges::<kind>`.
// Emitted outside the binding namespaces, since an accessor may take any name that would be declared next to it.
template <typename Entries>
inline void emit_watcher_node_ranges(std::ostream& os, std::string_view kind, const Entries& entries) {
    bool any = false;
    for (const auto& entry : entries) {
        if (entry.watcher_node_ranges.empty()) {
            continue;
        }
        if (!any) {
            os << "namespace watcher_node_ranges::" << kind << " {\n";
            any = true;
        }
        os << "constexpr DebugNodeRange " << entry.name << "[] = {";
        for (size_t i = 0; i < entry.watcher_node_ranges.size(); ++i) {
            const NodeRange& range = entry.watcher_node_ranges[i];
            os << (i == 0 ? "" : ", ") << "{{" << range.start_coord.x << ", " << range.start_coord.y << "}, {"
               << range.end_coord.x << ", " << range.end_coord.y << "}}";
        }
        os << "};\n";
    }
    if (any) {
        os << "}  // namespace watcher_node_ranges::" << kind << "\n";
    }
}

// A binding token's trailing constructor arguments for its node ranges, or "" without any.
inline std::string watcher_node_ranges_args(
    std::string_view kind, const std::string& name, const std::vector<NodeRange>& watcher_node_ranges) {
    if (watcher_node_ranges.empty()) {
        return "";
    }
    return ", ::watcher_node_ranges::" + std::string(kind) + "::" + name + ", " +
           std::to_string(watcher_node_ranges.size()) + "u";
}

// The enumerator name, as the kernel spells it.
inline std::string_view sem_scope_enumerator(SemScope scope) {
    switch (scope) {
        case SemScope::LOCAL_NONATOMIC: return "LOCAL_NONATOMIC";
        case SemScope::DM_LOCAL_CACHED: return "DM_LOCAL_CACHED";
        case SemScope::EXTERNAL: return "EXTERNAL";
        case SemScope::COMPUTE_ATOMIC: return "COMPUTE_ATOMIC";
    }
    TT_THROW("unhandled SemScope value {}", static_cast<int>(scope));
}

// The generated semaphore section: one constexpr binding token per bound semaphore, in
// `namespace sem`. The token carries the id and the mechanism the host picked.
inline void emit_semaphore_binding_tokens(std::ostream& os, const std::vector<SemBindingEntry>& entries) {
    emit_watcher_node_ranges(os, "sem", entries);
    os << "namespace sem {\n";
    for (const auto& entry : entries) {
        os << "constexpr ::SemaphoreBindingToken " << entry.name << "{" << entry.id
           << "u, ::SemScope::" << sem_scope_enumerator(entry.scope)
           << watcher_node_ranges_args("sem", entry.name, entry.watcher_node_ranges) << "};\n";
    }
    os << "}  // namespace sem\n";
}

// A tensor binding token's constructor arguments: the LLK metadata initializer, then the byte offset of the node's
// page check word in the per-node runtime args.
// The JIT's kernel bindings header and the emulator's both embed this string verbatim.
inline std::string tensor_binding_token_args(
    const LLKMetadata& llk_metadata, std::optional<uint32_t> page_check_rta_offset, tt::ARCH arch) {
    const std::string page_check = page_check_rta_offset.has_value()
                                       ? std::to_string(*page_check_rta_offset) + "u"
                                       : std::string("::tensor_accessor::kNoPageCheckRtaOffset");
    return serialize_llk_metadata(llk_metadata, arch) + ", " + page_check;
}

// Metal 2.0: precomputed layout of a kernel's common runtime args (CRTA) buffer.
//
// The CRTA buffer is laid out as six back-to-back sections:
//   [ user-named CRTAs | TensorBinding section | Scratchpad section | GlobalSemaphore section |
//     Socket section | vararg CRTAs ]
//
// Sections 1–5 are fixed-size at spec-resolution time. This struct records their sizes (and the
// resulting vararg section start offset) so consumers don't have to re-derive them by walking the
// binding handles.
//
// Section 2 (TensorBinding) is variable-size: each binding contributes
// (1 + num_runtime_field_crta_words) words — the always-present base-address word, plus
// any runtime accessor fields the TensorParameter opted into (currently: shape, for
// sharded TensorParameters with dynamic_tensor_shape=true).
//
// Section 3 (Scratchpad) holds one base-address word per scratchpad binding. The address is
// allocated by the framework at program-compile time (not user-supplied), and patched into the
// buffer then. It sits BEFORE varargs so each binding's absolute CRTA offset is fixed at codegen
// time (varargs are open-ended / runtime-counted, so a section after them would not be).
//
// Sections 4 (GlobalSemaphore) and 5 (Socket) hold one address word per binding, in binding order. The
// address comes from the run args (Program::set_program_run_args / Program::update_program_run_args).
struct KernelCrtaLayout {
    // Section 1 size, in words. The user-named CRTAs: one word per scalar, then the CRTA arrays
    // (see KernelArrayArgs), in declaration order.
    uint32_t num_named_words = 0;
    // Section 2 size, in words. Equals the sum-over-bindings of (1 + num_runtime_field_crta_words).
    uint32_t binding_section_words = 0;
    // Section 3 size, in words. Equals the number of scratchpad bindings (one address word each).
    uint32_t scratchpad_section_words = 0;
    // Section 4 size, in words. Equals the number of GlobalSemaphore bindings (one address word each).
    uint32_t global_semaphore_section_words = 0;
    // Section 5 size, in words. Equals the number of MeshSocket and host-device socket bindings (one config address
    // word each).
    uint32_t socket_section_words = 0;
    // Start offset of section 6 (varargs), in words.
    // Stored (not computed on demand) so it can be set from a known value at spec resolution
    // and asserted against the derived sum if a consumer wants belt-and-suspenders verification.
    uint32_t vararg_section_offset = 0;
};

// Metal 2.0: layout of each node's runtime-args (RTA) buffer, the per-node counterpart of KernelCrtaLayout:
//   [ user-named RTAs | per-node TensorBinding section | fabric connection section | fabric mux section | vararg RTAs ]
// Section 2 holds, in binding order, the base-address word of each per-node tensor binding and, in LLK debug mode,
// the page check word of each L1 tensor binding (after the address word when a binding has both).
// Section 3 holds the words of each fabric connection binding (see FabricConnectionBindingHandle).
// Section 4 holds the words of each fabric mux binding (see FabricMuxBindingHandle).
struct KernelRtaLayout {
    // Section 1 size, in words. The user-named RTAs: one word per scalar, then the RTA arrays
    // (see KernelArrayArgs), in declaration order.
    uint32_t num_named_words = 0;
    // Section 2 size, in words. Equals the number of per-node tensor bindings, plus, in LLK debug mode, the number
    // of L1 tensor bindings.
    uint32_t binding_section_words = 0;
    // Section 3 size, in words. Equals the sum over fabric connection bindings of their words.
    uint32_t fabric_connection_section_words = 0;
    // Section 4 size, in words. Equals the sum over fabric mux bindings of their words.
    uint32_t fabric_mux_section_words = 0;
    // Start offset of section 5 (varargs), in words.
    uint32_t vararg_section_offset = 0;
};

// Metal 2.0: one RTA or CRTA array, placed in section 1 of its dispatch buffer.
struct ArrayArgLayout {
    std::string name;
    uint32_t word_offset = 0;  // offset of element 0 in the buffer, in words
    uint32_t size = 0;         // number of elements (one word each)
};

// Metal 2.0: a kernel's array arguments, as emitted into kernel_args_generated.h.
//
// Terminology: section 1 of each layout (the "named section", num_named_words) holds the user's named
// args, the scalars and then the arrays. On its own, "named RTA" / "named CRTA" means a scalar.
struct KernelArrayArgs {
    // RTA / CRTA arrays, in declaration order. They follow the scalars in section 1 of the
    // KernelRtaLayout / KernelCrtaLayout.
    std::vector<ArrayArgLayout> runtime;
    std::vector<ArrayArgLayout> common_runtime;
    // CTA arrays: name -> values. (std::map: emitted and hashed in name order, so the generated
    // header is deterministic for the JIT build cache.)
    std::map<std::string, std::vector<uint32_t>> compile_time;

    bool empty() const { return runtime.empty() && common_runtime.empty() && compile_time.empty(); }
};

////////////////////////////////////////////////////////////
// Blaze-only experimental named args
// Removal is tracked by issue #50953
// Dispatch type for named runtime args — determines which device-side accessor to use.
enum class RuntimeArgDispatch : uint8_t {
    COMMON,   // get_common_arg_val (shared across all cores)
    PER_CORE  // get_arg_val (unique per core)
};

// Entry in the named runtime arg namespace map.
// length == 1: emits constexpr Arg (scalar).
// length > 1:  emits constexpr ArrayArg (array of contiguous slots).
struct NamedRuntimeArgEntry {
    std::string field;
    uint32_t index;
    uint32_t length = 1;
    RuntimeArgDispatch dispatch;
};

// Namespace → [entries] map for named runtime arg header generation.
using NamedRuntimeArgNamespaces = std::map<std::string, std::vector<NamedRuntimeArgEntry>>;

// Namespace → [(field, value)] map for named compile-time arg header generation.
using NamedCTArgNamespaces = std::map<std::string, std::vector<std::pair<std::string, uint32_t>>>;
////////////////////////////////////////////////////////////

// Abstract base class for kernel specialization
// Higher levels of the SW derive from this and fill in build details not known to the build system
// (eg, API specified settings)
class JitBuildSettings {
public:
    // Returns the full kernel name
    virtual const std::string& get_full_kernel_name() const = 0;

    // Zone tu-id registry key: identical across runs and across compile-time-arg variants of one source;
    // get_full_kernel_name() embeds a per-variant hash.
    virtual std::string get_observability_event_src_id() const { return this->get_full_kernel_name(); }
    // Returns the compiler optimization level
    virtual std::string_view get_compiler_opt_level() const = 0;
    // Returns the linker optimization level
    virtual std::string_view get_linker_opt_level() const = 0;
    // Returns true when this kernel opted into RISC-V Vector code generation. Which compute
    // processor gets the vector flags is decided by the HAL (rvv_compile_flags), not the kernel.
    // Default off: the build recipe is byte-identical to a build without this knob.
    virtual bool get_rvv_enabled() const { return false; }
    // Returns true when this compute kernel opted out of the SFPI compiler's replay optimization for its TRISC
    // compiles (internal::DISABLE_SFPU_REPLAY_OPTIMIZATION_DEFINE). Default off: the build recipe is unchanged.
    virtual bool get_sfpu_replay_optimization_disabled() const { return false; }
    // Returns whether this kernel is compiled in LLK debug mode (LLK asserts on), or nullopt to follow the LLK
    // asserts runtime option.
    virtual std::optional<bool> get_llk_debug_enabled() const { return std::nullopt; }

    // Called to process the user defines
    virtual void process_defines(std::function<void(const std::string& define, const std::string& value)>) const = 0;
    // Called to process the user compile time args
    virtual void process_compile_time_args(std::function<void(const std::vector<uint32_t>& values)>) const = 0;
    // Called to process the user named compile time args
    virtual void process_named_compile_time_args(
        std::function<void(const std::unordered_map<std::string, uint32_t>& named_args)>) const = 0;

    // Called to process the user kernel resource bindings (Metal 2.0 APIs)
    //  - DFB bindings
    //  - Semaphore bindings
    //  - Tensor bindings
    // prefetcher_pipe_id is 0xFF unless the binding is a PrefetcherPipe relay, in which case
    // it identifies the persistent slot the relay-token constructor aligns from on TRISC.
    virtual void process_dataflow_buffer_binding_handles(const std::function<void(
                                                             const std::string& accessor_name,
                                                             uint16_t logical_dfb_id,
                                                             bool is_relay,
                                                             uint8_t prefetcher_pipe_id,
                                                             const std::optional<LLKMetadata>&,
                                                             uint8_t pap,
                                                             uint8_t cap,
                                                             uint8_t trisc_roles)>&) const {}
    virtual void process_semaphore_binding_handles(
        std::function<
            // NOLINTNEXTLINE(performance-unnecessary-value-param)
            void(const std::string& accessor_name, uint16_t semaphore_id, SemScope scope, uint32_t total_binder_harts)>)
        const {}
    // Watcher: the nodes each DFB and semaphore binding exists on, as rectangles in NoC coordinates. Empty without
    // Watcher NoC sanitizing.
    virtual void process_watcher_node_ranges(
        const std::function<void(const std::string& accessor_name, const std::vector<NodeRange>& node_ranges)>&,
        const std::function<void(const std::string& accessor_name, const std::vector<NodeRange>& node_ranges)>&) const {
    }

    // TensorBinding callback emits the codegen-relevant fields only:
    //  - accessor_name: kernel-side identifier, used as the symbol name in the `tensor::` namespace
    //  - cta_offset: starting word index of this binding's CTA payload in the kernel's
    //    positional compile-time-args buffer
    //  - is_per_node: the base address lives in each node's runtime args instead of the CRTAs
    //  - addr_offset: byte offset of the implicit base-address slot: within the kernel's
    //    common-runtime-args section, or within each node's runtime-args section if is_per_node
    //  - num_runtime_field_crta_words: number of CRTA words that immediately follow the address
    //    slot for runtime accessor fields (currently: shape, for sharded TensorParameters with
    //    dynamic_tensor_shape=true). The binding occupies (1 + num_runtime_field_crta_words)
    //    CRTA words in total.
    //  - llk_metadata: the operand's host format and tile, baked onto the binding token.
    //  - page_check_rta_offset: byte offset of the node's page check word in the per-node runtime args, baked onto
    //    the binding token (std::nullopt when the kernel has no page check word for the binding).
    // (The tensor_parameter_name is also part of TensorBindingHandle, but we don't need it for codegen.)
    virtual void process_tensor_binding_handles(const std::function<void(
                                                    const std::string& accessor_name,
                                                    uint32_t cta_offset,
                                                    bool is_per_node,
                                                    uint32_t addr_offset,
                                                    uint32_t num_runtime_field_crta_words,
                                                    const LLKMetadata&,
                                                    std::optional<uint32_t> page_check_rta_offset)>&) const {}

    // Scratchpad binding callback emits the codegen-relevant fields:
    //  - accessor_name: kernel-side identifier, used as the symbol name in the `scratch::` namespace
    //  - size_bytes: the scratchpad's per-node size, emitted as the binding token's compile-time size
    //  - addr_crta_word: word index, within the kernel's CRTA buffer, of the word holding the
    //    scratchpad's (framework-allocated) L1 base address
    //  - llk_metadata: the operand's host format and tile, baked onto the binding token.
    virtual void process_scratchpad_binding_handles(const std::function<void(
                                                        const std::string& accessor_name,
                                                        uint32_t size_bytes,
                                                        uint32_t addr_crta_word,
                                                        const std::optional<LLKMetadata>&)>&) const {}

    // GlobalSemaphore binding callback (Metal 2.0):
    //  - accessor_name: kernel-side identifier, used as the symbol name in the `global_sem::` namespace
    //  - addr_crta_word: word index, within the kernel's CRTA buffer, of the word holding the
    //    bound GlobalSemaphore's address
    virtual void process_global_semaphore_binding_handles(
        // NOLINTNEXTLINE(performance-unnecessary-value-param)
        std::function<void(const std::string& accessor_name, uint32_t addr_crta_word)>) const {}

    // MeshSocket binding callback (Metal 2.0):
    //  - accessor_name: kernel-side identifier, used as the symbol name in the `mesh_socket::` namespace
    //  - addr_crta_word: word index, within the kernel's CRTA buffer, of the word holding the
    //    bound MeshSocket's config buffer address
    virtual void process_mesh_socket_binding_handles(
        // NOLINTNEXTLINE(performance-unnecessary-value-param)
        std::function<void(const std::string& accessor_name, uint32_t addr_crta_word)>) const {}

    // Host-device socket binding callback (Metal 2.0):
    //  - accessor_name: kernel-side identifier, used as the symbol name in the `host_device_socket::` namespace
    //  - addr_crta_word: word index, within the kernel's CRTA buffer, of the word holding the
    //    bound H2DSocket's or D2HSocket's config buffer address
    //  - is_h2d: true when the binding is for an H2DSocket, false when it is for a D2HSocket
    virtual void process_host_device_socket_binding_handles(
        // NOLINTNEXTLINE(performance-unnecessary-value-param)
        std::function<void(const std::string& accessor_name, uint32_t addr_crta_word, bool is_h2d)>) const {}

    // Fabric connection binding callback (Metal 2.0):
    //  - accessor_name: kernel-side identifier, used as the symbol name in the `fabric::` namespace
    //  - rta_word: word index, within each node's RTA buffer, of the binding's first word
    //  - num_targets: the number of targets (connection slots) of the bound FabricConnectionsSpec
    virtual void process_fabric_connection_binding_handles(
        // NOLINTNEXTLINE(performance-unnecessary-value-param)
        std::function<void(const std::string& accessor_name, uint32_t rta_word, uint32_t num_targets)>) const {}

    // Fabric mux binding callback (Metal 2.0):
    //  - accessor_name: kernel-side identifier, used as the symbol name in the `fabric_mux::v<version>::` namespace
    //  - version: the version of the bound FabricMuxSpec, 1 or 2
    //  - rta_word: word index, within each node's RTA buffer, of the binding's first word
    //  - num_buffers_per_client: the bound FabricMuxSpec's num_buffers_per_client
    virtual void process_fabric_mux_binding_handles(
        // NOLINTBEGIN(performance-unnecessary-value-param)
        std::function<void(
            const std::string& accessor_name, uint32_t version, uint32_t rta_word, uint32_t num_buffers_per_client)>)
        // NOLINTEND(performance-unnecessary-value-param)
        const {}

    // PrefetcherPipe binding callback (Metal 2.0):
    //  - accessor_name: kernel-side identifier, used as the symbol name in the `pipe::` namespace
    //  - prefetcher_pipe_id: the program PrefetcherPipe slot the accessor constructs its PrefetcherPipe with
    virtual void process_prefetcher_pipe_binding_handles(
        // NOLINTNEXTLINE(performance-unnecessary-value-param)
        std::function<void(const std::string& accessor_name, uint8_t prefetcher_pipe_id)>) const {}

    // Tensor binding sequence callback: sequence_name + ordered member TensorBinding accessor names.
    // Emitted as constexpr std::tuple tokens in the `tensor::` namespace (user order; no sort).
    virtual void process_tensor_binding_sequences(
        // NOLINTNEXTLINE(performance-unnecessary-value-param)
        std::function<void(const std::string& sequence_name, const std::vector<std::string>& members)>) const {}

    // Named RTA/CRTA schema (Metal 2.0 APIs).
    // The order of names determines the byte offset of each arg within the named-args
    // section of the dispatch buffer.
    // Returned by const-ref rather than via a process_* callback because the concrete storage
    // is already an ordered vector — the callback indirection would just force a copy.
    virtual const std::vector<std::string>& get_runtime_arg_names() const {
        static const std::vector<std::string> k_empty;
        return k_empty;
    }
    virtual const std::vector<std::string>& get_common_runtime_arg_names() const {
        static const std::vector<std::string> k_empty;
        return k_empty;
    }

    // Metal 2.0: array arguments (RTA, CRTA and CTA). Default: none.
    virtual const KernelArrayArgs& get_array_args() const {
        static const KernelArrayArgs k_empty;
        return k_empty;
    }

    // Metal 2.0: full CRTA buffer layout, precomputed at spec resolution time.
    // Default is the all-zero layout (no named CRTAs, no bindings, varargs start at offset 0),
    // which matches the legacy-kernel case where the buffer has only varargs.
    virtual KernelCrtaLayout get_crta_layout() const { return {}; }

    // Metal 2.0: per-node RTA buffer layout, precomputed at spec resolution time.
    virtual KernelRtaLayout get_rta_layout() const { return {}; }

    // Metal 2.0: length of the CTA-vararg prefix in positional compile_time_args.
    // Default 0 for non–Metal 2.0 kernels.
    virtual uint32_t get_compile_time_vararg_count() const { return 0; }

    ////////////////////////////////////////////////////////////
    // Blaze-only experimental named args
    // Removal is tracked by issue #50953
    // Called to process named runtime arg namespaces for generated header (blaze_rt_args:: namespace).
    // Default no-op so Kernel subclasses that don't use named args compile unchanged.
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    virtual void process_named_runtime_args(std::function<void(const NamedRuntimeArgNamespaces&)>) const {}
    // Called to process named compile-time arg namespaces for generated header (blaze_ct_args:: namespace).
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    virtual void process_named_ct_arg_namespaces(std::function<void(const NamedCTArgNamespaces&)>) const {}
    ////////////////////////////////////////////////////////////
    // Called to process additional include paths (e.g., kernel source directory for relative includes)
    virtual void process_include_paths(const std::function<void(const std::string& path)>&) const {}

    // Fence for Metal 2.0 kernel machinery. When false, the JIT build path must not emit or
    // reference any Metal 2.0 generated headers (kernel_bindings_generated.h, kernel_args_generated.h).
    // Legacy kernels created via the old host API default to false; kernels created via
    // the Program constructor set this to true. This flag exists to prevent cross-contamination
    // between the two API paths during the deprecation window of the legacy API.
    virtual bool is_metal2_kernel() const { return false; }

    virtual ~JitBuildSettings() = default;
};

}  // namespace tt::tt_metal
