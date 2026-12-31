// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <iosfwd>
#include <optional>
#include <reflect>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <fmt/base.h>

namespace ttnn {

namespace core {

struct Config {
    struct attributes_t {
        std::filesystem::path cache_path = std::filesystem::path{std::getenv("HOME")} / ".cache/ttnn";
        std::filesystem::path model_cache_path = std::filesystem::path{std::getenv("HOME")} / ".cache/ttnn/models";
        std::filesystem::path tmp_dir = "/tmp/ttnn";
        bool enable_model_cache = false;
        bool enable_fast_runtime_mode = true;
        // Re-validate Metal 2.0 program args on the cache-hit fast path (Program::update_tensor_args /
        // Program::update_program_run_args). The cache-miss build path always validates.
        // On by default when DEBUG is defined (Debug and RelWithDebInfo), off otherwise (Release).
#if defined(DEBUG)
        bool validate_program_args = true;
#else
        bool validate_program_args = false;
#endif
        bool throw_exception_on_fallback = false;
        bool enable_logging = false;
        bool enable_graph_report = false;
        bool enable_graph_python_stack_traces = false;
        bool enable_detailed_buffer_report = false;
        bool enable_detailed_tensor_report = false;
        bool enable_comparison_mode = false;
        bool comparison_mode_should_raise_exception = false;
        float comparison_mode_pcc = 0.9999;
        std::filesystem::path root_report_path = "generated/ttnn/reports";
        std::optional<std::filesystem::path> report_name = std::nullopt;
        // The CCL output-topology helpers (ttnn/operations/ccl/common/host/ccl_topology_utils.hpp) TT_FATAL on a
        // TensorTopology they cannot label honestly when this is true. When false, they log and return no label, and
        // the op's output keeps the input's label. false by default; intended to be set in CI (TTNN_CONFIG_OVERRIDES)
        // as a follow-up. Appended last: the positional constructor and the index accessors below embed the member
        // order, so a new member goes at the end.
        bool strict_ccl_topology = false;
        // dump_tensor writes shards that the tensor topology labels as replicas of each other once. Before folding
        // a shard into its group it compares the values (tile padding excluded) and fails if they differ, since a
        // wrong Replicate label would otherwise drop data silently. One memcmp per replica, plus one pass over the
        // logical region of both shards when a padded tensor's padding bytes differ; turn off only when replicas are
        // known to legitimately differ, in which case the first replica is the one written.
        bool verify_replicated_shards_on_dump = true;
        // Experimental, opt-in (#57884): when matmul chooses its own program config (no program_config, no
        // core_grid), let the learned matmul config model pick among enumerated candidates instead of the legacy
        // heuristics, for the inputs it covers (ttnn/cpp/ttnn/operations/matmul/device/config/model/README.md).
        // matmul_model_path names the model blob (ttnn's Python package sets a default); anything the model can't
        // handle keeps the legacy default.
        bool matmul_model_config = false;
        std::filesystem::path matmul_model_path;
        // With enable_logging, every top-level operation synchronizes its devices before and after it runs, so log
        // lines and the graph report's operation durations cover device execution, not only host dispatch. On a mesh
        // that spans hosts each synchronization is also a barrier across them: a multi-host run slows to a barrier
        // pair per operation, and hangs if its ranks run different operations or keep persistent kernels running.
        // Turn this off to log and capture graph reports without the synchronization; durations then cover host
        // dispatch only. Appended last, as the note on strict_ccl_topology explains.
        bool enable_logging_device_sync = true;
    };

private:
    attributes_t attributes;
    mutable std::optional<std::filesystem::path> cached_report_path;
    mutable std::optional<std::string> cached_report_name;

    // Implementation helper for the report_path getter (defined in config.cpp).
    std::optional<std::filesystem::path> get_report_path_impl() const;

public:
    Config(auto&&... args) : attributes{std::forward<decltype(args)>(args)...} {}

    template <reflect::fixed_string name>
        requires requires { reflect::get<name>(std::declval<attributes_t>()); }
    auto get() const {
        return reflect::get<name>(this->attributes);
    }

    template <std::size_t index>
    auto get() const {
        return reflect::get<index>(this->attributes);
    }

    template <reflect::fixed_string name>
        requires(name == reflect::fixed_string{"report_path"})
    std::optional<std::filesystem::path> get() const {
        return get_report_path_impl();
    }

    template <
        reflect::fixed_string name,
        typename T = std::decay_t<decltype(reflect::get<name>(std::declval<attributes_t>()))>>
    void set(const T& value) {
        reflect::get<name>(this->attributes) = value;
        this->validate(name);
    }

    template <std::size_t index, typename T = std::decay_t<decltype(reflect::get<index>(std::declval<attributes_t>()))>>
    void set(const T& value) {
        reflect::get<index>(this->attributes) = value;
        this->validate(reflect::member_name<index>(this->attributes));
    }

    // Defined in config.cpp (uses tt-logger).
    void validate(std::string_view name) const;

    // Applies a JSON object of attribute overrides (the TTNN_CONFIG_OVERRIDES format). Unknown keys and
    // bad values throw when strict (applying nothing) and are skipped with a warning otherwise.
    // `source` names the origin (env var, file path) in those messages. Defined in config.cpp.
    void apply_json_overrides(const std::string& json_text, bool strict = true, const std::string& source = {});

    // Names of the overridable attributes, so callers need not filter dir(CONFIG). Defined in config.cpp.
    static std::vector<std::string> keys();

    // Applies a config file written by save_to_file (the TTNN_CONFIG_PATH format). A stale or corrupt file
    // warns and leaves the parsed keys applied rather than failing the process. Defined in config.cpp.
    void load_from_file(const std::filesystem::path& path);

    // Writes the overridable attributes as JSON, in the format load_from_file reads. Defined in config.cpp.
    void save_to_file(const std::filesystem::path& path) const;

    // Returns all config attributes as key-value pairs for Inspector.
    // Defined in config.cpp (uses reflection for_each).
    std::vector<std::pair<std::string, std::string>> get_config_entries() const;

    // Defined in config.cpp (uses reflection for_each).
    friend std::ostream& operator<<(std::ostream& os, const Config& config);
};

extern Config CONFIG;

}  // namespace core

using core::CONFIG;
using core::Config;
}  // namespace ttnn

template <>
struct fmt::formatter<ttnn::Config> {
    constexpr auto parse(format_parse_context& ctx) { return ctx.end(); }

    // Defined in config.cpp.
    auto format(const ttnn::Config& config, format_context& ctx) const -> format_context::iterator;
};
