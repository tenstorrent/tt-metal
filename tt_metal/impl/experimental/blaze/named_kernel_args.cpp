// SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// EXPERIMENTAL: Named kernel-args — temporary, Blaze-only.

#include <tt-metalium/experimental/blaze/named_kernel_args.hpp>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/reflection.hpp>  // ttsl::hash for hash_named_args_schema

#include "impl/context/metal_context.hpp"
#include "impl/experimental/blaze/named_kernel_args_impl.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/jit_build_settings.hpp"

namespace tt::tt_metal::experimental::blaze {

namespace {

// The merged runtime-arg layout shared by construction (process_named_args) and
// descriptor-cache-hit patching (apply_named_runtime_args).  Both MUST agree on
// where each named value lands, so the merge lives in exactly one place:
// positional values first, then named scalars, then named arrays, in declaration
// order.  Only the VALUES are merged; the indices baked into the generated header
// are computed separately in process_named_args.
std::map<CoreCoord, std::vector<uint32_t>> merge_per_core_runtime_args(const KernelDescriptor& kernel_descriptor) {
    const auto& named_args = kernel_descriptor.blaze_named_args;
    std::map<CoreCoord, std::vector<uint32_t>> core_to_args;
    for (const auto& [core, positional] : kernel_descriptor.runtime_args) {
        core_to_args[core] = positional;
    }
    for (const auto& arg : named_args.named_per_core_runtime_args) {
        for (const auto& [core, value] : arg.core_values) {
            core_to_args[core].push_back(value);
        }
    }
    for (const auto& arg : named_args.named_per_core_runtime_arg_arrays) {
        for (const auto& [core, values] : arg.core_values) {
            core_to_args[core].insert(core_to_args[core].end(), values.begin(), values.end());
        }
    }
    return core_to_args;
}

std::vector<uint32_t> merge_common_runtime_args(const KernelDescriptor& kernel_descriptor) {
    const auto& named_args = kernel_descriptor.blaze_named_args;
    std::vector<uint32_t> merged(
        kernel_descriptor.common_runtime_args.begin(), kernel_descriptor.common_runtime_args.end());
    for (const auto& arg : named_args.named_common_runtime_args) {
        merged.push_back(arg.value);
    }
    for (const auto& arg : named_args.named_common_runtime_arg_arrays) {
        merged.insert(merged.end(), arg.values.begin(), arg.values.end());
    }
    return merged;
}

// Lengths of the positional-then-named layout. Empty lists are skipped unless named per-core args are merged.
std::map<CoreCoord, std::size_t> merged_per_core_runtime_arg_counts(const KernelDescriptor& kernel_descriptor) {
    const auto& named_args = kernel_descriptor.blaze_named_args;
    std::map<CoreCoord, std::size_t> core_to_count;
    // SetRuntimeArgs skips an empty list, so it must not replace the last nonempty positional count.
    const bool merges_named_per_core_args =
        !named_args.named_per_core_runtime_args.empty() || !named_args.named_per_core_runtime_arg_arrays.empty();
    for (const auto& [core, positional] : kernel_descriptor.runtime_args) {
        if (!merges_named_per_core_args && positional.empty()) {
            core_to_count.try_emplace(core, 0);
        } else {
            core_to_count[core] = positional.size();
        }
    }
    for (const auto& arg : named_args.named_per_core_runtime_args) {
        for (const auto& core_value : arg.core_values) {
            core_to_count[core_value.first] += 1;
        }
    }
    for (const auto& arg : named_args.named_per_core_runtime_arg_arrays) {
        for (const auto& [core, values] : arg.core_values) {
            core_to_count[core] += values.size();
        }
    }
    return core_to_count;
}

std::size_t merged_common_runtime_arg_count(const KernelDescriptor& kernel_descriptor) {
    const auto& named_args = kernel_descriptor.blaze_named_args;
    std::size_t count = kernel_descriptor.common_runtime_args.size() + named_args.named_common_runtime_args.size();
    for (const auto& arg : named_args.named_common_runtime_arg_arrays) {
        count += arg.values.size();
    }
    return count;
}

// Names use "ns.field" convention -- split on '.' to produce namespace hierarchy.
void validate_identifier(const std::string& id, const std::string& context) {
    TT_FATAL(
        !id.empty() && (std::isalpha(id[0]) || id[0] == '_') &&
            std::all_of(id.begin(), id.end(), [](char c) { return std::isalnum(c) || c == '_'; }),
        "Named arg {}: '{}' is not a valid C++ identifier",
        context,
        id);
}

std::pair<std::string, std::string> split_name(const std::string& name) {
    auto dot = name.find('.');
    if (dot == std::string::npos) {
        validate_identifier(name, "field");
        return {"", name};
    }
    auto ns = name.substr(0, dot);
    auto field = name.substr(dot + 1);
    validate_identifier(ns, "namespace");
    validate_identifier(field, "field");
    return {ns, field};
}

bool has_named_runtime_args(const NamedKernelArgs& named_args) {
    return !named_args.named_common_runtime_args.empty() || !named_args.named_per_core_runtime_args.empty() ||
           !named_args.named_common_runtime_arg_arrays.empty() || !named_args.named_per_core_runtime_arg_arrays.empty();
}

uint32_t per_core_array_length(const NamedPerCoreRuntimeArgArray& arg) {
    return arg.core_values.empty() ? 0 : static_cast<uint32_t>(arg.core_values[0].second.size());
}

// RT namespace map: rt::get<rt::ns::field>()
NamedRuntimeArgNamespaces build_runtime_arg_namespaces(const KernelDescriptor& kernel_descriptor) {
    const auto& named_args = kernel_descriptor.blaze_named_args;
    NamedRuntimeArgNamespaces rt_ns_map;

    // Common scalars: one slot each
    uint32_t common_index = static_cast<uint32_t>(kernel_descriptor.common_runtime_args.size());
    for (const auto& arg : named_args.named_common_runtime_args) {
        auto [ns, field] = split_name(arg.name);
        rt_ns_map[ns].push_back({field, common_index, 1, RuntimeArgDispatch::COMMON});
        common_index += 1;
    }
    // Common arrays: N contiguous slots each
    for (const auto& arg : named_args.named_common_runtime_arg_arrays) {
        auto [ns, field] = split_name(arg.name);
        uint32_t len = static_cast<uint32_t>(arg.values.size());
        rt_ns_map[ns].push_back({field, common_index, len, RuntimeArgDispatch::COMMON});
        common_index += len;
    }

    // Per-core scalars: one slot each
    uint32_t per_core_index = 0;
    if (!kernel_descriptor.runtime_args.empty()) {
        per_core_index = static_cast<uint32_t>(kernel_descriptor.runtime_args[0].second.size());
    }
    for (const auto& arg : named_args.named_per_core_runtime_args) {
        auto [ns, field] = split_name(arg.name);
        rt_ns_map[ns].push_back({field, per_core_index, 1, RuntimeArgDispatch::PER_CORE});
        per_core_index += 1;
    }
    // Per-core arrays: N contiguous slots each
    for (const auto& arg : named_args.named_per_core_runtime_arg_arrays) {
        auto [ns, field] = split_name(arg.name);
        uint32_t len = per_core_array_length(arg);
        rt_ns_map[ns].push_back({field, per_core_index, len, RuntimeArgDispatch::PER_CORE});
        per_core_index += len;
    }
    return rt_ns_map;
}

// CT namespace map: blaze_ct_args::ns::field (plain constexpr values)
NamedCTArgNamespaces build_ct_arg_namespaces(const KernelDescriptor& kernel_descriptor) {
    const auto& named_args = kernel_descriptor.blaze_named_args;
    NamedCTArgNamespaces ct_ns_map;
    std::set<std::string> emitted_ct_args;
    // New names are unique; legacy entries may repeat with the same value. Names cannot span both fields.
    for (const auto* args : {&named_args.named_compile_time_args, &kernel_descriptor.named_compile_time_args}) {
        std::unordered_map<std::string, uint32_t> seen_ct_args;
        for (const auto& [name, value] : *args) {
            const auto [it, inserted] = seen_ct_args.emplace(name, value);
            TT_FATAL(
                args != &named_args.named_compile_time_args || inserted,
                "blaze_named_compile_time_args contains duplicate name '{}'.",
                name);
            TT_FATAL(
                inserted || it->second == value,
                "named_compile_time_arg '{}' is defined twice with conflicting values ({} vs {}).",
                name,
                it->second,
                value);
            if (!inserted) {
                continue;
            }
            TT_FATAL(
                emitted_ct_args.insert(name).second,
                "named_compile_time_arg '{}' is present in both named_compile_time_args and "
                "blaze_named_compile_time_args.",
                name);
            auto [ns, field] = split_name(name);
            ct_ns_map[ns].emplace_back(field, value);
        }
    }
    return ct_ns_map;
}

// Folds the runtime schema into `hash`: each named RT section's size, then its names (and each array's length), in
// declaration order. Values are not read. Shared by the program-cache schema hash and the RT namespace map memo.
void hash_runtime_arg_schema(std::size_t& hash, const NamedKernelArgs& named_args) {
    ttsl::hash::hash_combine(hash, named_args.named_common_runtime_args.size());
    for (const auto& arg : named_args.named_common_runtime_args) {
        ttsl::hash::hash_combine(hash, arg.name);
    }
    ttsl::hash::hash_combine(hash, named_args.named_common_runtime_arg_arrays.size());
    for (const auto& arg : named_args.named_common_runtime_arg_arrays) {
        ttsl::hash::hash_combine(hash, arg.name);
        ttsl::hash::hash_combine(hash, arg.values.size());
    }
    ttsl::hash::hash_combine(hash, named_args.named_per_core_runtime_args.size());
    for (const auto& arg : named_args.named_per_core_runtime_args) {
        ttsl::hash::hash_combine(hash, arg.name);
    }
    ttsl::hash::hash_combine(hash, named_args.named_per_core_runtime_arg_arrays.size());
    for (const auto& arg : named_args.named_per_core_runtime_arg_arrays) {
        ttsl::hash::hash_combine(hash, arg.name);
        // Per-core array width (uniform across cores); the values themselves are runtime data.
        ttsl::hash::hash_combine(hash, std::size_t{per_core_array_length(arg)});
    }
}

}  // namespace

// Not anonymous: NamedArgNamespaceCache::Memos holds these, and GCC rejects a field of a class with external linkage
// whose type has internal linkage (-Wsubobject-linkage) once this file is compiled inside a unity source.
namespace named_arg_memo_detail {

// The namespace maps are a pure function of a kernel's names (and CT values and RT slot layout), and a program built
// per device repeats the same kernels on every device: share one live map per distinct input, read-only, between the
// kernels of one MetalContext that need it (NamedArgNamespaceCache). An input is matched by full comparison, so equal
// inputs share a map that is equal to the one each would have built, and an input that fails validation is never
// recorded (it fails every time). The key and the map live in one entry that the kernels hold; the table holds it
// weakly, so both go with the last kernel using them. Two concurrent misses on one input may both build; the second
// lookup keeps the first one published.
template <typename Key, typename Map>
class NamespaceMemo {
public:
    template <typename Build>
    std::shared_ptr<const Map> get(
        const KernelDescriptor& kernel_descriptor, Build&& build, const std::function<void()>& after_build) {
        const std::size_t hash = Key::hash(kernel_descriptor);
        {
            std::lock_guard lock(mutex_);
            if (auto found = find(hash, kernel_descriptor)) {
                return found;
            }
        }
        Map map = build(kernel_descriptor);
        auto built = std::make_shared<const Entry>(Key(kernel_descriptor), std::move(map));
        if (after_build) {
            after_build();
        }
        std::lock_guard lock(mutex_);
        if (auto found = find(hash, kernel_descriptor)) {
            return found;
        }
        if (entries_.size() >= prune_at_) {
            std::erase_if(entries_, [](const auto& entry) { return entry.second.expired(); });
            prune_at_ = std::max<std::size_t>(2 * entries_.size(), kMinPruneAt);
        }
        entries_.emplace(hash, built);
        return std::shared_ptr<const Map>(built, &built->map);
    }

private:
    struct Entry {
        Entry(Key key, Map map) : key(std::move(key)), map(std::move(map)) {}
        Key key;
        Map map;
    };
    // Erasing expired entries is amortized over inserts: once the table has doubled since the last pass.
    static constexpr std::size_t kMinPruneAt = 1024;

    std::shared_ptr<const Map> find(std::size_t hash, const KernelDescriptor& kernel_descriptor) {
        auto [it, last] = entries_.equal_range(hash);
        while (it != last) {
            auto entry = it->second.lock();
            if (!entry) {
                it = entries_.erase(it);
                continue;
            }
            if (entry->key.matches(kernel_descriptor)) {
                return std::shared_ptr<const Map>(entry, &entry->map);
            }
            ++it;
        }
        return nullptr;
    }

    std::mutex mutex_;
    std::unordered_multimap<std::size_t, std::weak_ptr<const Entry>> entries_;
    std::size_t prune_at_ = kMinPruneAt;
};

// What build_ct_arg_namespaces reads: both named CT arg lists, in order.
struct CtNamespacesKey {
    NamedCompileTimeArgs blaze_args;
    NamedCompileTimeArgs legacy_args;

    explicit CtNamespacesKey(const KernelDescriptor& kernel_descriptor) :
        blaze_args(kernel_descriptor.blaze_named_args.named_compile_time_args),
        legacy_args(kernel_descriptor.named_compile_time_args) {}

    static std::size_t hash(const KernelDescriptor& kernel_descriptor) {
        std::size_t hash = 0;
        for (const auto* args :
             {&kernel_descriptor.blaze_named_args.named_compile_time_args,
              &kernel_descriptor.named_compile_time_args}) {
            ttsl::hash::hash_combine(hash, args->size());
            for (const auto& [name, value] : *args) {
                ttsl::hash::hash_combine(hash, name);
                ttsl::hash::hash_combine(hash, value);
            }
        }
        return hash;
    }

    bool matches(const KernelDescriptor& kernel_descriptor) const {
        return std::ranges::equal(blaze_args, kernel_descriptor.blaze_named_args.named_compile_time_args) &&
               std::ranges::equal(legacy_args, kernel_descriptor.named_compile_time_args);
    }
};

// What build_runtime_arg_namespaces reads: the positional counts the named slots start after, and each named RT arg's
// section, name and length, in order. Values are not read.
struct RtNamespacesKey {
    std::size_t common_base;
    std::size_t per_core_base;
    std::vector<std::string> common;
    std::vector<std::pair<std::string, std::size_t>> common_arrays;
    std::vector<std::string> per_core;
    std::vector<std::pair<std::string, std::size_t>> per_core_arrays;

    static std::size_t per_core_base_of(const KernelDescriptor& kernel_descriptor) {
        return kernel_descriptor.runtime_args.empty() ? 0 : kernel_descriptor.runtime_args[0].second.size();
    }

    explicit RtNamespacesKey(const KernelDescriptor& kernel_descriptor) :
        common_base(kernel_descriptor.common_runtime_args.size()), per_core_base(per_core_base_of(kernel_descriptor)) {
        const auto& named_args = kernel_descriptor.blaze_named_args;
        for (const auto& arg : named_args.named_common_runtime_args) {
            common.push_back(arg.name);
        }
        for (const auto& arg : named_args.named_common_runtime_arg_arrays) {
            common_arrays.emplace_back(arg.name, arg.values.size());
        }
        for (const auto& arg : named_args.named_per_core_runtime_args) {
            per_core.push_back(arg.name);
        }
        for (const auto& arg : named_args.named_per_core_runtime_arg_arrays) {
            per_core_arrays.emplace_back(arg.name, per_core_array_length(arg));
        }
    }

    static std::size_t hash(const KernelDescriptor& kernel_descriptor) {
        std::size_t hash = 0;
        ttsl::hash::hash_combine(hash, kernel_descriptor.common_runtime_args.size());
        ttsl::hash::hash_combine(hash, per_core_base_of(kernel_descriptor));
        hash_runtime_arg_schema(hash, kernel_descriptor.blaze_named_args);
        return hash;
    }

    bool matches(const KernelDescriptor& kernel_descriptor) const {
        const auto& named_args = kernel_descriptor.blaze_named_args;
        return common_base == kernel_descriptor.common_runtime_args.size() &&
               per_core_base == per_core_base_of(kernel_descriptor) &&
               std::ranges::equal(
                   common,
                   named_args.named_common_runtime_args,
                   [](const std::string& name, const NamedCommonRuntimeArg& arg) { return name == arg.name; }) &&
               std::ranges::equal(
                   common_arrays,
                   named_args.named_common_runtime_arg_arrays,
                   [](const auto& entry, const NamedCommonRuntimeArgArray& arg) {
                       return entry.first == arg.name && entry.second == arg.values.size();
                   }) &&
               std::ranges::equal(
                   per_core,
                   named_args.named_per_core_runtime_args,
                   [](const std::string& name, const NamedPerCoreRuntimeArg& arg) { return name == arg.name; }) &&
               std::ranges::equal(
                   per_core_arrays,
                   named_args.named_per_core_runtime_arg_arrays,
                   [](const auto& entry, const NamedPerCoreRuntimeArgArray& arg) {
                       return entry.first == arg.name && entry.second == per_core_array_length(arg);
                   });
    }
};

}  // namespace named_arg_memo_detail

struct NamedArgNamespaceCache::Memos {
    named_arg_memo_detail::NamespaceMemo<named_arg_memo_detail::RtNamespacesKey, NamedRuntimeArgNamespaces> runtime;
    named_arg_memo_detail::NamespaceMemo<named_arg_memo_detail::CtNamespacesKey, NamedCTArgNamespaces> compile_time;
};

NamedArgNamespaceCache::NamedArgNamespaceCache(std::function<void()> after_build) :
    memos_(std::make_unique<Memos>()), after_build_(std::move(after_build)) {}

NamedArgNamespaceCache::~NamedArgNamespaceCache() = default;

std::shared_ptr<const NamedRuntimeArgNamespaces> NamedArgNamespaceCache::runtime_arg_namespaces(
    const KernelDescriptor& kernel_descriptor) {
    return memos_->runtime.get(kernel_descriptor, build_runtime_arg_namespaces, after_build_);
}

std::shared_ptr<const NamedCTArgNamespaces> NamedArgNamespaceCache::ct_arg_namespaces(
    const KernelDescriptor& kernel_descriptor) {
    return memos_->compile_time.get(kernel_descriptor, build_ct_arg_namespaces, after_build_);
}

void process_named_args(Program& program, const KernelDescriptor& kernel_descriptor, uint32_t kernel_handle) {
    const auto& named_args = kernel_descriptor.blaze_named_args;

    // Set per-core runtime args: positional values followed by named values (see
    // merge_per_core_runtime_args for the exact layout).
    if (!named_args.named_per_core_runtime_args.empty() || !named_args.named_per_core_runtime_arg_arrays.empty()) {
        for (const auto& [core, merged] : merge_per_core_runtime_args(kernel_descriptor)) {
            SetRuntimeArgs(program, kernel_handle, core, merged);
        }
    } else {
        for (const auto& [core_coord, core_runtime_args] : kernel_descriptor.runtime_args) {
            SetRuntimeArgs(program, kernel_handle, core_coord, core_runtime_args);
        }
    }

    // Set common runtime args: positional values followed by named scalars, then named arrays.
    if (!named_args.named_common_runtime_args.empty() || !named_args.named_common_runtime_arg_arrays.empty()) {
        SetCommonRuntimeArgs(program, kernel_handle, merge_common_runtime_args(kernel_descriptor));
    } else {
        SetCommonRuntimeArgs(program, kernel_handle, kernel_descriptor.common_runtime_args);
    }

    auto kernel = program.impl().get_kernel(kernel_handle);
    auto& cache = MetalContext::instance(program.impl().get_context_id()).named_arg_namespace_cache();
    if (has_named_runtime_args(named_args)) {
        kernel->set_named_runtime_arg_namespaces(cache.runtime_arg_namespaces(kernel_descriptor));
    }
    if (!named_args.named_compile_time_args.empty() || !kernel_descriptor.named_compile_time_args.empty()) {
        kernel->set_named_ct_arg_namespaces(cache.ct_arg_namespaces(kernel_descriptor));
    }
}

void validate_cached_runtime_arg_counts(
    Program& program, const KernelDescriptor& kernel_descriptor, uint32_t kernel_index) {
    auto kernel = program.impl().get_kernel(kernel_index);
    // Apply writes every positional entry; the merged count keeps only the last one per core.
    for (const auto& [core, args] : kernel_descriptor.runtime_args) {
        const std::size_t cached = kernel->logical_runtime_arg_count(core);
        TT_FATAL(args.size() <= cached, "Runtime args size mismatch: cached {} vs new {}", cached, args.size());
    }
    const auto expected_per_core = merged_per_core_runtime_arg_counts(kernel_descriptor);
    for (const auto& [core, expected] : expected_per_core) {
        const std::size_t cached = kernel->logical_runtime_arg_count(core);
        TT_FATAL(cached == expected, "Runtime args size mismatch: cached {} vs new {}", cached, expected);
    }
    // A cached core missing from the new descriptor is the same as an empty list.
    for (const auto& core : kernel->cores_with_runtime_args()) {
        if (expected_per_core.contains(core)) {
            continue;
        }
        const std::size_t cached = kernel->logical_runtime_arg_count(core);
        TT_FATAL(cached == 0, "Runtime args size mismatch: cached {} vs new {}", cached, 0);
    }

    const std::size_t expected_common = merged_common_runtime_arg_count(kernel_descriptor);
    const std::size_t cached_common = kernel->logical_common_runtime_arg_count();
    TT_FATAL(
        cached_common == expected_common,
        "Common runtime args size mismatch: cached {} vs new {}",
        cached_common,
        expected_common);
}

void apply_named_runtime_args(Program& program, const KernelDescriptor& kernel_descriptor, uint32_t kernel_index) {
    const auto& named_args = kernel_descriptor.blaze_named_args;

    // Per-core runtime args: rewrite the full merged vector (positional + named values)
    // over the slots process_named_args populated at construction.  In-place element
    // writes via GetRuntimeArgs/GetCommonRuntimeArgs, re-fetched on every call so the
    // post-first-enqueue retargeting of RuntimeArgsData is observed — the same
    // constraint apply_descriptor_runtime_args works under for the positional args.
    if (!named_args.named_per_core_runtime_args.empty() || !named_args.named_per_core_runtime_arg_arrays.empty()) {
        for (const auto& [core, merged] : merge_per_core_runtime_args(kernel_descriptor)) {
            auto& prog_args = GetRuntimeArgs(program, kernel_index, core);
            for (uint32_t i = 0; i < static_cast<uint32_t>(merged.size()); ++i) {
                prog_args[i] = merged[i];
            }
        }
    }

    // Common runtime args: same in-place update over the merged vector.
    if (!named_args.named_common_runtime_args.empty() || !named_args.named_common_runtime_arg_arrays.empty()) {
        const auto merged = merge_common_runtime_args(kernel_descriptor);
        auto& common_args = GetCommonRuntimeArgs(program, kernel_index);
        for (uint32_t i = 0; i < static_cast<uint32_t>(merged.size()); ++i) {
            common_args[i] = merged[i];
        }
    }
}

ttsl::hash::hash_t hash_named_args_schema(const NamedKernelArgs& named_args) {
    // Hash compile-time names/values and the runtime SCHEMA baked into named_args_generated.h —
    // names, array lengths, dispatch kind (implied by section), and order. Runtime VALUES are excluded: they are
    // written per enqueue and never affect the generated header, so hashing them would cause
    // needless program-cache misses. Per-section sizes are hashed first so that (a) ["a","b"]
    // cannot collide with ["ab"] and (b) the section a name lands in — which encodes its
    // common-vs-per-core dispatch and scalar-vs-array kind — is unambiguous.
    // (std::size_t accumulator matches hash_combine's `std::size_t&` parameter; the return
    // value widens/reinterprets to hash_t == std::uint64_t, identical on 64-bit targets.)
    std::size_t hash = ttsl::hash::hash_objects_with_default_seed(named_args.named_compile_time_args);
    hash_runtime_arg_schema(hash, named_args);
    return hash;
}

// Emits named_args_generated.h into the given directory.
// Returns true if a header was written (i.e. the kernel has named args).
// Mirrors `write_named_args_generated_header()` in jit_build/genfiles.cpp
// for the emulated (non-silicon) JIT path.
bool emit_named_args_header(
    const std::string& dir,
    const NamedCTArgNamespaces& named_ct_arg_namespaces,
    const NamedRuntimeArgNamespaces& named_runtime_arg_namespaces) {
    std::set<std::string> all_ns;
    for (const auto& [ns, _] : named_ct_arg_namespaces) {
        all_ns.insert(ns);
    }
    for (const auto& [ns, _] : named_runtime_arg_namespaces) {
        if (!ns.empty()) {
            all_ns.insert(ns);
        }
    }
    std::ostringstream header_ct;
    for (const auto& ns : all_ns) {
        if (!ns.empty()) {
            header_ct << "struct " << ns << " {\n";
        }
        if (auto it = named_ct_arg_namespaces.find(ns); it != named_ct_arg_namespaces.end()) {
            for (const auto& [field, value] : it->second) {
                header_ct << "    static constexpr uint32_t " << field << " = " << value << ";\n";
            }
        }
        if (auto it = named_runtime_arg_namespaces.find(ns); it != named_runtime_arg_namespaces.end()) {
            for (const auto& entry : it->second) {
                const char* dispatch_str = entry.dispatch == RuntimeArgDispatch::COMMON
                                               ? "blaze_rt_args::Dispatch::COMMON"
                                               : "blaze_rt_args::Dispatch::PER_CORE";
                if (entry.length > 1) {
                    header_ct << "    static constexpr blaze_rt_args::ArrayArg " << entry.field << " = {" << entry.index
                              << ", " << entry.length << ", " << dispatch_str << "};\n";
                } else {
                    header_ct << "    static constexpr blaze_rt_args::Arg " << entry.field << " = {" << entry.index
                              << ", " << dispatch_str << "};\n";
                }
            }
        }
        if (!ns.empty()) {
            header_ct << "};\n";
        }
    }
    auto ct_str = header_ct.str();
    if (ct_str.empty()) {
        return false;
    }
    std::ofstream f(dir + "/named_args_generated.h");
    f << "#pragma once\n#include \"experimental/blaze_rt_arg.h\"\n\n";
    f << "namespace blaze_ct_args {\n" << ct_str << "}\n";
    return true;
}

}  // namespace tt::tt_metal::experimental::blaze
