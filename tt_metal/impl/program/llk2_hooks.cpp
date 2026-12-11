// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 switch helper, detection hook and trace hook. Everything here only observes: it never changes a kernel, its
// build options, a Program or a launch. With TT_LLK2 and TT_LLK2_TRACE_DIR unset every entry point returns at once.

#include "llk2_hooks.hpp"

#include <tt-metalium/experimental/llk2_switch.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <array>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include <unistd.h>

#include <enchantum/enchantum.hpp>
#include <fmt/format.h>

#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/program.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/jit_build_options.hpp"

namespace tt::tt_metal {

// Named (not anonymous) so that unity builds cannot collide with another file's helpers.
namespace llk2_hooks::detail {

// ------------------------------------------------------------------------------------------------ env and printing

const char* env(const char* name) {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? v : nullptr;
}

bool switch_env_on() {
    const char* v = env("TT_LLK2");
    return v != nullptr && std::strcmp(v, "0") != 0;
}

const char* trace_dir() { return env("TT_LLK2_TRACE_DIR"); }

// One whole line per write, on stderr (unbuffered), so lines from several threads never interleave.
void print_line(const std::string& line) {
    std::string s = line + "\n";
    std::fwrite(s.data(), 1, s.size(), stderr);
    std::fflush(stderr);
}

std::once_flag active_once;

void note_switch_active() {
    std::call_once(active_once, [] { print_line("LLK2_SWITCH_ACTIVE"); });
}

// ------------------------------------------------------------------------------------------------ ids

std::uint64_t fnv1a64(std::string_view s) {
    std::uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

std::string to_snake(std::string_view name) {
    std::string out;
    for (size_t i = 0; i < name.size(); ++i) {
        const char c = name[i];
        if (std::isupper(static_cast<unsigned char>(c)) != 0) {
            const bool prev_lower_or_digit = i > 0 && (std::islower(static_cast<unsigned char>(name[i - 1])) != 0 ||
                                                       std::isdigit(static_cast<unsigned char>(name[i - 1])) != 0);
            const bool next_lower = i + 1 < name.size() && std::islower(static_cast<unsigned char>(name[i + 1])) != 0;
            const bool prev_upper = i > 0 && std::isupper(static_cast<unsigned char>(name[i - 1])) != 0;
            if (!out.empty() && out.back() != '_' && (prev_lower_or_digit || (prev_upper && next_lower))) {
                out.push_back('_');
            }
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        } else if (std::isalnum(static_cast<unsigned char>(c)) != 0) {
            out.push_back(c);
        } else if (!out.empty() && out.back() != '_') {
            out.push_back('_');
        }
    }
    while (!out.empty() && out.back() == '_') {
        out.pop_back();
    }
    return out;
}

std::string strip_dot_slash(std::string s) {
    while (s.starts_with("./")) {
        s.erase(0, 2);
    }
    return s;
}

// The kernel source as the contract names it: the path relative to the tt-metal root, or inline:<hash>.
std::string source_rel(const KernelSource& src, const std::string& root_dir) {
    if (src.source_type_ == KernelSource::SOURCE_CODE) {
        return fmt::format("inline:{:016x}", fnv1a64(src.source_));
    }
    std::string s = src.source_.empty() ? src.path_.string() : src.source_;
    if (!s.empty() && s.front() == '/' && !root_dir.empty()) {
        std::string root = root_dir;
        if (root.back() != '/') {
            root.push_back('/');
        }
        if (s.starts_with(root)) {
            s.erase(0, root.size());
        }
    }
    return strip_dot_slash(s);
}

std::string source_stem(std::string_view source) {
    if (source.starts_with("inline:")) {
        return "inline";
    }
    return to_snake(std::filesystem::path(std::string(source)).stem().string());
}

// Canonical text of the parts of a ComputeConfig that make a kernel variant (formats are not part of it: they are
// listed per variant in kernels.json).
std::string canonical_variant(std::string_view source, const ComputeConfig& c) {
    std::string s = fmt::format("src:{}|d:", source);
    for (const auto& [k, v] : c.defines) {  // std::map: sorted
        s += fmt::format("{}={};", k, v);
    }
    s += "|c:";
    for (auto a : c.compile_args) {
        s += fmt::format("{},", a);
    }
    s += "|n:";
    std::vector<std::pair<std::string, uint32_t>> named(c.named_compile_args.begin(), c.named_compile_args.end());
    std::sort(named.begin(), named.end());
    for (const auto& [k, v] : named) {
        s += fmt::format("{}={};", k, v);
    }
    s += fmt::format(
        "|mf:{}|fp32:{}|dfs:{}|apx:{}|bfp8p:{}|u2d:",
        enchantum::to_string(c.math_fidelity),
        int(c.fp32_dest_acc_en),
        int(c.dst_full_sync_en),
        int(c.math_approx_mode),
        int(c.bfp8_pack_precise));
    bool any = false;
    for (size_t i = 0; i < c.unpack_to_dest_mode.size(); ++i) {
        if (c.unpack_to_dest_mode[i] != UnpackToDestMode::Default) {
            s += fmt::format("{}={};", i, enchantum::to_string(c.unpack_to_dest_mode[i]));
            any = true;
        }
    }
    if (!any) {
        s += "Default";
    }
    return s;
}

std::string kernel_id_for(std::string_view op_part, std::string_view source, const ComputeConfig& c) {
    return fmt::format(
        "{}_{}_{:08x}",
        op_part,
        source_stem(source),
        static_cast<uint32_t>(fnv1a64(canonical_variant(source, c)) & 0xffffffffULL));
}

// ------------------------------------------------------------------------------------------------ JSON

std::string jstr(std::string_view s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += fmt::format("\\u{:04x}", c);
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string jstr_or_null(const std::string& s) { return s.empty() ? std::string("null") : jstr(s); }

// ------------------------------------------------------------------------------------------------ launch context

// runtime id -> op name of the last launches. Programs compile inside EnqueueMeshWorkload, right after ttnn sets the
// runtime id, so a short ring is enough; heterogeneous workloads compile on pool threads, hence the map, not a
// thread_local.
struct LaunchContext {
    std::mutex mutex;
    static constexpr size_t kSize = 256;
    std::array<std::pair<std::uint64_t, std::string>, kSize> ring{};
    size_t next = 0;

    void set(std::uint64_t runtime_id, std::string_view op) {
        std::lock_guard lock(mutex);
        ring[next] = {runtime_id, std::string(op)};
        next = (next + 1) % kSize;
    }
    // The op of the launch with this runtime id. A Program that compiles before ttnn sets its runtime id (Metal 2.0
    // programs compile eagerly in the factory, where the id is still 0) gets the latest launch that started, and
    // runtime_id is set to that launch's id.
    std::string get(std::uint64_t& runtime_id) {
        std::lock_guard lock(mutex);
        if (runtime_id != 0) {
            for (size_t i = 0; i < kSize; ++i) {
                const auto& [id, op] = ring[(next + kSize - 1 - i) % kSize];
                if (id == runtime_id && !op.empty()) {
                    return op;
                }
            }
        }
        const auto& [id, op] = ring[(next + kSize - 1) % kSize];
        if (op.empty()) {
            return {};
        }
        runtime_id = id;
        return op;
    }
};

LaunchContext& launch_context() {
    static LaunchContext ctx;
    return ctx;
}

std::string no_spaces(std::string s) {
    s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c) != 0; }), s.end());
    return s;
}

// ------------------------------------------------------------------------------------------------ trace files

class TraceWriter {
public:
    static TraceWriter& instance() {
        static TraceWriter w;
        return w;
    }

    void kernel_line(const std::string& line) {
        std::lock_guard lock(mutex_);
        if (kernels_ == nullptr) {
            const char* dir = trace_dir();
            if (dir == nullptr) {
                return;
            }
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            dir_ = dir;
            kernels_ = std::fopen(fmt::format("{}/kernels-{}.jsonl", dir_, ::getpid()).c_str(), "a");
            if (kernels_ == nullptr) {
                return;
            }
        }
        std::fputs((line + "\n").c_str(), kernels_);
        std::fflush(kernels_);
    }

    void launch(const std::string& key, std::uint64_t runtime_id, const std::vector<int>& devices) {
        std::lock_guard lock(mutex_);
        if (dir_.empty()) {
            const char* dir = trace_dir();
            if (dir == nullptr) {
                return;
            }
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            dir_ = dir;
        }
        auto& agg = launches_[key];
        if (agg.calls == 0) {
            agg.first_runtime_id = runtime_id;
            order_.push_back(&launches_.find(key)->first);
        }
        agg.calls++;
        agg.last_runtime_id = runtime_id;
        agg.devices.insert(devices.begin(), devices.end());
        if (++since_flush_ >= kFlushEvery) {
            flush_locked();
        }
    }

    ~TraceWriter() {
        std::lock_guard lock(mutex_);
        flush_locked();
        if (kernels_ != nullptr) {
            std::fclose(kernels_);
        }
    }

    void flush() {
        std::lock_guard lock(mutex_);
        flush_locked();
    }

private:
    struct Agg {
        std::uint64_t calls = 0;
        std::uint64_t first_runtime_id = 0;
        std::uint64_t last_runtime_id = 0;
        std::set<int> devices;
    };
    static constexpr std::uint64_t kFlushEvery = 2000;

    // Rewrites the whole aggregate (small: one line per distinct op/kernels/shapes) through a rename.
    void flush_locked() {
        since_flush_ = 0;
        if (dir_.empty() || launches_.empty()) {
            return;
        }
        const std::string path = fmt::format("{}/launches-{}.jsonl", dir_, ::getpid());
        const std::string tmp = path + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "w");
        if (f == nullptr) {
            return;
        }
        for (const std::string* key : order_) {
            const Agg& a = launches_.at(*key);
            std::string devs;
            for (int d : a.devices) {
                devs += fmt::format("{}{}", devs.empty() ? "" : ",", d);
            }
            std::fputs(
                fmt::format(
                    "{{\"ev\":\"launch\",{},\"calls\":{},\"first_runtime_id\":{},\"last_runtime_id\":{},\"devices\":[{}"
                    "]"
                    "}}\n",
                    *key,
                    a.calls,
                    a.first_runtime_id,
                    a.last_runtime_id,
                    devs)
                    .c_str(),
                f);
        }
        std::fclose(f);
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
    }

    std::mutex mutex_;
    std::string dir_;
    FILE* kernels_ = nullptr;
    std::unordered_map<std::string, Agg> launches_;
    std::vector<const std::string*> order_;
    std::uint64_t since_flush_ = 0;
};

// Kernel hash dirs already reported, per hook.
std::mutex seen_mutex;
std::unordered_set<std::string> seen_miss;
std::unordered_set<std::string> seen_trace;

bool first_time(std::unordered_set<std::string>& seen, const std::string& key) {
    std::lock_guard lock(seen_mutex);
    return seen.insert(key).second;
}

}  // namespace llk2_hooks::detail

// ================================================================================================ public helpers

namespace experimental::llk2 {

using namespace ::tt::tt_metal::llk2_hooks::detail;

Switch Switch::at_launch() {
    Switch s;
    s.on = switch_env_on();
    if (s.on) {
        note_switch_active();
        if (const char* keep = env("TT_LLK2_KEEP_1_0")) {
            s.keep_1_0 = keep;
        }
    }
    return s;
}

bool Switch::kept_on_1_0(std::string_view kernel_id) const {
    std::string_view rest = keep_1_0;
    while (!rest.empty()) {
        const size_t comma = rest.find(',');
        std::string_view entry = rest.substr(0, comma);
        rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
        while (!entry.empty() && std::isspace(static_cast<unsigned char>(entry.front())) != 0) {
            entry.remove_prefix(1);
        }
        while (!entry.empty() && std::isspace(static_cast<unsigned char>(entry.back())) != 0) {
            entry.remove_suffix(1);
        }
        if (entry.empty()) {
            continue;
        }
        if (entry.back() == '*') {
            if (kernel_id.starts_with(entry.substr(0, entry.size() - 1))) {
                return true;
            }
        } else if (entry == kernel_id) {
            return true;
        }
    }
    return false;
}

bool Switch::use_llk2(std::string_view kernel_id) const { return on && !kept_on_1_0(kernel_id); }

std::string op_id_part(std::string_view op_type_name) {
    std::string_view n = op_type_name;
    if (const size_t lt = n.find('<'); lt != std::string_view::npos) {
        n = n.substr(0, lt);
    }
    if (const size_t colon = n.rfind("::"); colon != std::string_view::npos) {
        n = n.substr(colon + 2);
    }
    std::string s = to_snake(n);
    constexpr std::string_view suffix = "_device_operation";
    if (s.size() > suffix.size() && s.ends_with(suffix)) {
        s.erase(s.size() - suffix.size());
    }
    return s.empty() ? std::string("unknown") : s;
}

std::string kernel_id(std::string_view op_type_name, std::string_view source, const ComputeConfig& config) {
    return kernel_id_for(op_id_part(op_type_name), strip_dot_slash(std::string(source)), config);
}

std::string kernel_id(std::string_view op_type_name, const KernelDescriptor& k) {
    // The mapping of Program::populate_from_descriptor (program.cpp).
    const auto* cd = std::get_if<ComputeConfigDescriptor>(&k.config);
    ComputeConfig c;
    if (cd != nullptr) {
        c.math_fidelity = cd->math_fidelity;
        c.fp32_dest_acc_en = cd->fp32_dest_acc_en;
        c.dst_full_sync_en = cd->dst_full_sync_en;
        c.unpack_to_dest_mode = cd->unpack_to_dest_mode;
        c.bfp8_pack_precise = cd->bfp8_pack_precise;
        c.math_approx_mode = cd->math_approx_mode;
    }
    c.compile_args.assign(k.compile_time_args.begin(), k.compile_time_args.end());
    c.defines = std::map<std::string, std::string>(k.defines.begin(), k.defines.end());
    c.named_compile_args =
        std::unordered_map<std::string, uint32_t>(k.named_compile_time_args.begin(), k.named_compile_time_args.end());
    const std::string source = k.source_type == KernelDescriptor::SourceType::SOURCE_CODE
                                   ? fmt::format("inline:{:016x}", fnv1a64(k.kernel_source))
                                   : strip_dot_slash(k.kernel_source);
    return kernel_id_for(op_id_part(op_type_name), source, c);
}

bool is_llk2_kernel_source(std::string_view source) {
    return source.starts_with(kKernelDir) || source.find(fmt::format("/{}", kKernelDir)) != std::string_view::npos;
}

bool hooks_on() { return switch_env_on() || trace_dir() != nullptr; }

bool trace_on() { return trace_dir() != nullptr; }

void set_launch_context(std::uint64_t runtime_id, std::string_view op_type_name) {
    launch_context().set(runtime_id, op_type_name);
}

void record_launch(
    std::uint64_t runtime_id,
    std::string_view op_type_name,
    distributed::MeshDevice& mesh_device,
    distributed::MeshWorkload& workload,
    const std::vector<std::string>& inputs,
    const std::vector<std::string>& outputs) {
    if (trace_dir() == nullptr) {
        return;
    }
    std::set<std::string> kernels;
    std::vector<int> devices;
    size_t programs = 0;
    for (auto& [range, program] : workload.get_programs()) {
        programs++;
        for (auto* device : mesh_device.get_view().get_devices(range)) {
            devices.push_back(static_cast<int>(device->id()));
        }
        auto& impl = program.impl();
        const uint32_t core_types =
            MetalContext::instance(impl.get_context_id()).hal().get_programmable_core_type_count();
        for (uint32_t index = 0; index < core_types; ++index) {
            for (const auto& [handle, kernel] : impl.get_kernels(index)) {
                if (kernel->get_kernel_processor_class() == HalProcessorClassType::COMPUTE) {
                    kernels.insert(kernel->get_full_kernel_name());
                }
            }
        }
    }
    const char* part = env("TT_LLK2_PART");
    std::string key = fmt::format(
        "\"op\":{},\"part\":{},\"programs\":{},\"kernels\":[",
        jstr(no_spaces(std::string(op_type_name))),
        part ? jstr(part) : "null",
        programs);
    bool first = true;
    for (const auto& k : kernels) {
        key += fmt::format("{}{}", first ? "" : ",", jstr(k));
        first = false;
    }
    key += "],\"inputs\":[";
    first = true;
    for (const auto& t : inputs) {
        key += fmt::format("{}{}", first ? "" : ",", jstr(t));
        first = false;
    }
    key += "],\"outputs\":[";
    first = true;
    for (const auto& t : outputs) {
        key += fmt::format("{}{}", first ? "" : ",", jstr(t));
        first = false;
    }
    key += "]";
    TraceWriter::instance().launch(key, runtime_id, devices);
}

}  // namespace experimental::llk2

// ================================================================================================ compile hook

namespace llk2_hooks {

using namespace detail;

void on_kernel_prepared(
    const Kernel& kernel,
    const JitBuildOptions& build_options,
    const std::string& hash_dir,
    std::uint64_t runtime_id,
    std::uint64_t program_id,
    int device_id,
    std::uint64_t build_key,
    const std::string& root_dir) {
    if (kernel.get_kernel_processor_class() != HalProcessorClassType::COMPUTE) {
        return;
    }
    const bool switch_on = switch_env_on();
    const char* dir = trace_dir();
    if (!switch_on && dir == nullptr) {
        return;
    }
    const auto config_variant = kernel.config();
    const auto* config = std::get_if<ComputeConfig>(&config_variant);
    if (config == nullptr) {
        return;
    }
    const std::string src = source_rel(kernel.kernel_source(), root_dir);
    const bool llk2 = experimental::llk2::is_llk2_kernel_source(src);
    std::string op = no_spaces(launch_context().get(runtime_id));  // may set runtime_id (see LaunchContext::get)

    if (switch_on) {
        note_switch_active();
        // Runtime kernels under tt_metal/impl/ (the dispatch subordinate on the TRISCs) are not op kernels and use no
        // LLK compute API: they are not misses.
        const bool runtime_kernel = src.starts_with("tt_metal/impl/");
        if (!llk2 && !runtime_kernel && first_time(seen_miss, hash_dir)) {
            print_line(fmt::format(
                "LLK2_SWITCH_MISS op={} src={} hash={}", op.empty() ? "unknown" : op, no_spaces(src), hash_dir));
        }
    }

    if (dir == nullptr) {
        return;
    }
    const std::string id = kernel_id_for(op.empty() ? "unknown" : experimental::llk2::op_id_part(op), src, *config);
    const char* part = env("TT_LLK2_PART");
    if (!first_time(seen_trace, fmt::format("{}|{}|{}", hash_dir, runtime_id, device_id))) {
        return;
    }
    const bool full = first_time(seen_trace, hash_dir);

    std::string line = fmt::format(
        "{{\"ev\":\"kernel\",\"id\":{},\"op\":{},\"part\":{},\"hash\":{},\"source\":{},\"llk2\":{},\"runtime_id\":{},"
        "\"program_id\":{},\"device_id\":{},\"build_key\":{},\"pid\":{}",
        jstr(id),
        jstr_or_null(op),
        part ? jstr(part) : "null",
        jstr(hash_dir),
        jstr(src),
        llk2 ? "true" : "false",
        runtime_id,
        program_id,
        device_id,
        build_key,
        ::getpid());
    if (full) {
        line += ",\"defines\":{";
        bool first = true;
        for (const auto& [k, v] : config->defines) {
            line += fmt::format("{}{}:{}", first ? "" : ",", jstr(k), jstr(v));
            first = false;
        }
        line += "},\"all_defines\":{";
        first = true;
        for (const auto& [k, v] : kernel.defines()) {
            line += fmt::format("{}{}:{}", first ? "" : ",", jstr(k), jstr(v));
            first = false;
        }
        line += "},\"compile_args\":[";
        first = true;
        for (auto a : config->compile_args) {
            line += fmt::format("{}{}", first ? "" : ",", a);
            first = false;
        }
        line += "],\"named_compile_args\":{";
        std::vector<std::pair<std::string, uint32_t>> named(
            config->named_compile_args.begin(), config->named_compile_args.end());
        std::sort(named.begin(), named.end());
        first = true;
        for (const auto& [k, v] : named) {
            line += fmt::format("{}{}:{}", first ? "" : ",", jstr(k), v);
            first = false;
        }
        line += fmt::format(
            "}},\"math_fidelity\":{},\"fp32_dest_acc_en\":{},\"dst_full_sync_en\":{},\"math_approx_mode\":{},"
            "\"bfp8_pack_precise\":{},\"opt_level\":{},\"unpack_to_dest_mode\":",
            jstr(enchantum::to_string(config->math_fidelity)),
            config->fp32_dest_acc_en ? "true" : "false",
            config->dst_full_sync_en ? "true" : "false",
            config->math_approx_mode ? "true" : "false",
            config->bfp8_pack_precise ? "true" : "false",
            jstr(enchantum::to_string(config->opt_level)));
        std::string u2d;
        for (size_t i = 0; i < config->unpack_to_dest_mode.size(); ++i) {
            if (config->unpack_to_dest_mode[i] != UnpackToDestMode::Default) {
                u2d += fmt::format(
                    "{}{}:{}",
                    u2d.empty() ? "" : ",",
                    jstr(std::to_string(i)),
                    jstr(enchantum::to_string(config->unpack_to_dest_mode[i])));
            }
        }
        line += u2d.empty() ? std::string("\"Default\"") : "{" + u2d + "}";
        line += ",\"formats\":{";
        first = true;
        const auto& fmts = build_options.hlk_desc.buf_dataformat_arr;
        for (size_t i = 0; i < fmts.size(); ++i) {
            if (fmts[i] != DataFormat::Invalid) {
                line +=
                    fmt::format("{}{}:{}", first ? "" : ",", jstr(std::to_string(i)), jstr(fmt::format("{}", fmts[i])));
                first = false;
            }
        }
        line += fmt::format(
            "}},\"hlk_math_fidelity\":{},\"hlk_math_approx_mode\":{},\"cores\":{}",
            jstr(enchantum::to_string(build_options.hlk_desc.get_hlk_math_fidelity())),
            build_options.hlk_desc.get_hlk_math_approx_mode() ? "true" : "false",
            kernel.logical_cores().size());
    } else {
        line += ",\"ref\":true";
    }
    line += "}";
    TraceWriter::instance().kernel_line(line);
}

}  // namespace llk2_hooks

}  // namespace tt::tt_metal
