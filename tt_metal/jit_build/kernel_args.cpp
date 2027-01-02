// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_args.hpp"

#include <tt_stl/assert.hpp>
#include "jit_build_settings.hpp"
#include "jit_build_utils.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>
#include <hostdevcommon/tensor_accessor/arg_config.hpp>
#include <tt-logger/tt-logger.hpp>
#include <yaml-cpp/yaml.h>

using namespace std;

namespace tt::tt_metal {

// Maps full_kernel_name to defines used to compile it
map<string, string> kernel_defines_and_args_;  // Maps full_kernel_name to defines used to compile it
// Guards kernel_defines_and_args_ for multi-threaded access
std::mutex mutex_kernel_defines_and_args_;

// Replace all occurrences of 'from' in 'source' with 'to'
void str_replace_all(string& source, const string& from, const string& to) {
    for (size_t pos = 0; (pos = source.find(from, pos)) != string::npos; pos += to.length()) {
        source.replace(pos, from.length(), to);
    }
}

void log_kernel_defines_and_args(
    const string& out_dir, const string& full_kernel_name, const string& defines_and_args_str) {
    std::lock_guard<std::mutex> lock(mutex_kernel_defines_and_args_);
    string defines_as_csv(defines_and_args_str);

    str_replace_all(defines_as_csv, "KERNEL_COMPILE_TIME_", "");
    str_replace_all(defines_as_csv, "-D", ",");
    str_replace_all(defines_as_csv, " ", "");
    str_replace_all(defines_as_csv, ",", ", ");

    if (!kernel_defines_and_args_.contains(out_dir)) {
        kernel_defines_and_args_[out_dir] = defines_as_csv;
    } else {
        if (kernel_defines_and_args_[out_dir] != defines_as_csv) {
            log_error(
                tt::LogBuildKernels,
                "Multiple distinct kernel arguments found for: {}. Existing:\n{}, New:     \n{}",
                out_dir,
                kernel_defines_and_args_[full_kernel_name],
                defines_as_csv);
        }
    }
}

void dump_kernel_defines_and_args(const string& out_kernel_root_path) {
    // Make sure the directory exists
    tt::jit_build::utils::create_file(out_kernel_root_path);

    string kernel_args_csv = out_kernel_root_path + "kernel_args.csv";

    std::lock_guard<std::mutex> lock(mutex_kernel_defines_and_args_);
    ofstream file(kernel_args_csv, ios::trunc);
    if (file.is_open()) {
        for (auto const& [full_kernel_name, defines_and_args_str] : kernel_defines_and_args_) {
            file << full_kernel_name << defines_and_args_str << "\n";
        }
        file.close();
    } else {
        TT_THROW("Failed to open file: {}", kernel_args_csv);
    }
}

// Entry i of the lists of runtime arg names is the name of word i, empty if it has none. Words past the end, like
// varargs, have no name either.
string kernel_args_yaml(const JitBuildSettings& settings) {
    vector<uint32_t> compile_time_args;
    settings.process_compile_time_args([&](const vector<uint32_t>& values) { compile_time_args = values; });
    map<string, uint32_t> named_compile_time_args;
    settings.process_named_compile_time_args([&](const unordered_map<string, uint32_t>& named_args) {
        named_compile_time_args.insert(named_args.begin(), named_args.end());
    });

    // Metal 2.0 names words as the kernel does: by arg name, tensor::<accessor> or scratch::<accessor>.
    vector<string> cta_names(compile_time_args.size());
    vector<string> rta_names = settings.get_runtime_arg_names();
    vector<string> crta_names = settings.get_common_runtime_arg_names();
    const auto set_name = [](vector<string>& names, size_t word, const string& name) {
        names.resize(std::max(names.size(), word + 1));
        names[word] = name;
    };
    settings.process_tensor_binding_handles([&](const string& accessor_name,
                                                uint32_t cta_offset,
                                                bool is_per_node,
                                                uint32_t addr_offset,
                                                uint32_t num_runtime_field_crta_words,
                                                const LLKMetadata&) {
        const string name = "tensor::" + accessor_name;
        // Tensors come in the order of their words, so the next one overwrites the names from its first word on.
        for (size_t i = cta_offset; i < cta_names.size(); i++) {
            cta_names[i] = fmt::format("{}[{}]", name, i - cta_offset);
        }
        const size_t addr_word = addr_offset / sizeof(uint32_t);
        set_name(is_per_node ? rta_names : crta_names, addr_word, name);
        for (uint32_t i = 0; i < num_runtime_field_crta_words; i++) {
            // The first compile-time word of a tensor says what its runtime fields are.
            using tensor_accessor::ArgsConfig;
            const ArgsConfig config(static_cast<ArgsConfig::Underlying>(compile_time_args.at(cta_offset)));
            const bool is_page_size = config.test(tensor_accessor::ArgConfig::RuntimePageSize);
            set_name(
                crta_names,
                addr_word + 1 + i,
                is_page_size ? name + ".page_size" : fmt::format("{}.shape[{}]", name, i));
        }
    });
    settings.process_scratchpad_binding_handles(
        [&](const string& accessor_name,
            uint32_t /*size_bytes*/,
            uint32_t addr_crta_word,
            const optional<LLKMetadata>&) { set_name(crta_names, addr_crta_word, "scratch::" + accessor_name); });

    // Blaze-only experimental named args (removal tracked by issue #50953)
    settings.process_named_ct_arg_namespaces([&](const NamedCTArgNamespaces& namespaces) {
        for (const auto& [ns, fields] : namespaces) {
            for (const auto& [field, value] : fields) {
                named_compile_time_args[ns.empty() ? field : ns + "." + field] = value;
            }
        }
    });
    settings.process_named_runtime_args([&](const NamedRuntimeArgNamespaces& namespaces) {
        for (const auto& [ns, entries] : namespaces) {
            for (const auto& entry : entries) {
                const string name = ns.empty() ? entry.field : ns + "." + entry.field;
                for (uint32_t i = 0; i < entry.length; i++) {
                    set_name(
                        entry.dispatch == RuntimeArgDispatch::COMMON ? crta_names : rta_names,
                        entry.index + i,
                        entry.length == 1 ? name : fmt::format("{}[{}]", name, i));
                }
            }
        }
    });

    // Names are quoted, because YAML would read some of them as another type, such as "on" or "1".
    YAML::Emitter out;
    out << YAML::BeginMap;
    out << YAML::Key << "compile_time_args" << YAML::Value << YAML::BeginSeq;
    for (size_t i = 0; i < compile_time_args.size(); i++) {
        out << YAML::Flow << YAML::BeginMap;
        if (!cta_names[i].empty()) {
            out << YAML::Key << "name" << YAML::Value << YAML::DoubleQuoted << cta_names[i];
        }
        out << YAML::Key << "value" << YAML::Value << compile_time_args[i] << YAML::EndMap;
    }
    out << YAML::EndSeq;
    out << YAML::Key << "named_compile_time_args" << YAML::Value << YAML::BeginMap;
    for (const auto& [name, value] : named_compile_time_args) {
        out << YAML::Key << YAML::DoubleQuoted << name << YAML::Value << value;
    }
    out << YAML::EndMap;
    const auto emit_names = [&out](const char* key, const vector<string>& names) {
        out << YAML::Key << key << YAML::Value << YAML::BeginSeq;
        for (const auto& name : names) {
            out << YAML::DoubleQuoted << name;
        }
        out << YAML::EndSeq;
    };
    emit_names("runtime_arg_names", rta_names);
    emit_names("common_runtime_arg_names", crta_names);
    out << YAML::EndMap << YAML::Newline;
    return out.c_str();
}

}  // namespace tt::tt_metal
