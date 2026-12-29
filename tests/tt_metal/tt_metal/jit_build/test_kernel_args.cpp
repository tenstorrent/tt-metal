// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <hostdevcommon/tensor_accessor/arg_config.hpp>

#include "impl/metal2_host_api/llk_metadata.hpp"
#include "jit_build/jit_build_settings.hpp"
#include "jit_build/kernel_args.hpp"

namespace tt::tt_metal {
namespace {

// Has each kind of arg that gets a name, and some that don't.
class AllKindsOfArgs : public JitBuildSettings {
public:
    const std::string& get_full_kernel_name() const override { return name_; }
    std::string_view get_compiler_opt_level() const override { return "O2"; }
    std::string_view get_linker_opt_level() const override { return "O2"; }
    void process_defines(std::function<void(const std::string&, const std::string&)>) const override {}

    void process_compile_time_args(std::function<void(const std::vector<uint32_t>&)> callback) const override {
        using tensor_accessor::ArgConfig;
        const uint32_t page_size_config = tensor_accessor::ArgsConfig(ArgConfig::RuntimePageSize).raw();
        const uint32_t shape_config = (ArgConfig::Sharded | ArgConfig::RuntimeTensorShape).raw();
        callback({5, page_size_config, shape_config, 2048, 0, 64});
    }
    void process_named_compile_time_args(
        std::function<void(const std::unordered_map<std::string, uint32_t>&)> callback) const override {
        callback({{"on", 1}, {"cb_in", 2}});
    }
    void process_tensor_binding_handles(
        const std::function<void(const std::string&, uint32_t, bool, uint32_t, uint32_t, const LLKMetadata&)>& callback)
        const override {
        callback("in", /*cta_offset=*/1, /*is_per_node=*/false, /*addr_offset=*/4, /*num_runtime_fields=*/1, {});
        callback("out", /*cta_offset=*/2, /*is_per_node=*/false, /*addr_offset=*/12, /*num_runtime_fields=*/2, {});
        callback("local", /*cta_offset=*/4, /*is_per_node=*/true, /*addr_offset=*/4, /*num_runtime_fields=*/0, {});
    }
    void process_scratchpad_binding_handles(
        const std::function<void(const std::string&, uint32_t, uint32_t, const std::optional<LLKMetadata>&)>& callback)
        const override {
        callback("pad", /*size_bytes=*/1024, /*addr_crta_word=*/6, std::nullopt);
    }
    const std::vector<std::string>& get_runtime_arg_names() const override { return runtime_arg_names_; }
    const std::vector<std::string>& get_common_runtime_arg_names() const override { return common_runtime_arg_names_; }
    void process_named_runtime_args(std::function<void(const NamedRuntimeArgNamespaces&)> callback) const override {
        callback({{"blaze", {{.field = "ids", .index = 8, .length = 2, .dispatch = RuntimeArgDispatch::COMMON}}}});
    }
    void process_named_ct_arg_namespaces(std::function<void(const NamedCTArgNamespaces&)> callback) const override {
        callback({{"blaze", {{"size", 3}}}});
    }

private:
    std::string name_ = "kernel/1/";
    std::vector<std::string> runtime_arg_names_ = {"start"};
    std::vector<std::string> common_runtime_arg_names_ = {"count"};
};

// tt-triage reads this format, in tools/triage/kernel_args_provider.py.
TEST(KernelArgsYaml, NamesAllKindsOfArgs) {
    EXPECT_EQ(kernel_args_yaml(AllKindsOfArgs{}), R"(compile_time_args:
  - {value: 5}
  - {name: "tensor::in[0]", value: 128}
  - {name: "tensor::out[0]", value: 17}
  - {name: "tensor::out[1]", value: 2048}
  - {name: "tensor::local[0]", value: 0}
  - {name: "tensor::local[1]", value: 64}
named_compile_time_args:
  "blaze.size": 3
  "cb_in": 2
  "on": 1
runtime_arg_names:
  - "start"
  - "tensor::local"
common_runtime_arg_names:
  - "count"
  - "tensor::in"
  - "tensor::in.page_size"
  - "tensor::out"
  - "tensor::out.shape[0]"
  - "tensor::out.shape[1]"
  - "scratch::pad"
  - ""
  - "blaze.ids[0]"
  - "blaze.ids[1]"
)");
}

}  // namespace
}  // namespace tt::tt_metal
