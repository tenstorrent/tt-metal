// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "optimizer_registry.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include "optimizers/adamw.hpp"
#include "optimizers/adamw_composite.hpp"
#include "optimizers/muon_composite.hpp"
#include "optimizers/no_op.hpp"
#include "optimizers/sgd.hpp"
#include "optimizers/sgd_composite.hpp"

namespace ttml::optimizers {

namespace {
bool name_has_segment_in(const std::string& name, const std::unordered_set<std::string>& segments) {
    std::istringstream parts(name);
    for (std::string part; std::getline(parts, part, '/');) {
        if (segments.contains(part)) {
            return true;
        }
    }
    return false;
}

template <typename T>
T read_option(const YAML::Node& config, const std::string& key, T default_val, const std::string& optimizer_name) {
    const auto node = config[key];
    if (!node || node.IsNull()) {
        return default_val;
    }
    if (!node.IsScalar()) {
        throw std::invalid_argument(
            fmt::format("Invalid {} optimizer option '{}': expected a scalar value", optimizer_name, key));
    }
    try {
        const auto value = node.as<T>();
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument(
                    fmt::format("Invalid {} optimizer option '{}': must be finite", optimizer_name, key));
            }
        }
        return value;
    } catch (const YAML::BadConversion&) {
        const char* expected = "number";
        if constexpr (std::is_same_v<T, bool>) {
            expected = "boolean";
        } else if constexpr (std::is_integral_v<T>) {
            expected = "integer";
        }
        throw std::invalid_argument(
            fmt::format("Invalid {} optimizer option '{}': expected {}", optimizer_name, key, expected));
    }
}

// Resolves the "param_groups" config list into param groups. Each entry lists "modules" plus the
// options it overrides (validated and completed from the defaults by the optimizer). A param joins the
// first group with a "/"-separated name segment in "modules", so both module names ("tok_emb") and leaf
// tensor names ("gamma", "bias") work. Unmatched params use the top-level config.
std::vector<ParamGroup> resolve_param_groups(const YAML::Node& config, const serialization::NamedParameters& params) {
    const auto optimizer_name = config["type"].as<std::string>("AdamW");
    const bool allow_empty = read_option<bool>(config, "allow_empty_param_groups", false, optimizer_name);
    const auto& groups_config = config["param_groups"];
    if (!groups_config || groups_config.IsNull()) {
        return {};
    }
    if (!groups_config.IsSequence()) {
        throw std::invalid_argument("Optimizer option 'param_groups' must be a list of param group mappings");
    }
    std::vector<ParamGroup> groups;
    std::vector<std::unordered_set<std::string>> group_modules;
    for (const auto& group_config : groups_config) {
        if (!group_config.IsMap()) {
            throw std::invalid_argument("Every entry in 'param_groups' must be a mapping");
        }
        const auto modules_node = group_config["modules"];
        if (!modules_node || modules_node.IsNull() || !modules_node.IsSequence()) {
            throw std::runtime_error("Every param group needs a \"modules\" list");
        }
        std::vector<std::string> modules;
        modules.reserve(modules_node.size());
        for (const auto& mod_node : modules_node) {
            if (!mod_node.IsScalar() || mod_node.IsNull()) {
                throw std::invalid_argument("Every entry in param group 'modules' must be a string");
            }
            modules.push_back(mod_node.as<std::string>());
        }
        group_modules.emplace_back(modules.begin(), modules.end());
        ParamGroup group;
        for (const auto& entry : group_config) {
            if (!entry.first.IsScalar() || entry.first.IsNull()) {
                throw std::invalid_argument("Param group option keys must be strings");
            }
            const auto key = entry.first.as<std::string>();
            if (key == "modules") {
                continue;
            }
            if (!entry.second.IsScalar() || entry.second.IsNull()) {
                throw std::runtime_error("Param group option '" + key + "' must be a number");
            }
            try {
                const float val = entry.second.as<float>();
                if (!std::isfinite(val)) {
                    throw std::runtime_error("Param group option '" + key + "' must be a finite number");
                }
                group.options[key] = val;
            } catch (const YAML::BadConversion&) {
                throw std::runtime_error("Param group option '" + key + "' must be a number");
            }
        }
        groups.push_back(std::move(group));
    }
    for (const auto& [name, tensor] : params) {
        for (size_t group_idx = 0; group_idx < groups.size(); ++group_idx) {
            if (name_has_segment_in(name, group_modules[group_idx])) {
                groups[group_idx].params.push_back(name);
                break;
            }
        }
    }
    // A group that matches nothing (a typo, or a name the model does not use) would silently leave its params on
    // the top-level settings. With no params at all there is nothing to match, so that case is allowed. Under
    // pipeline parallelism each rank's optimizer only sees its own stage's params (tok_emb only on the first stage,
    // fc only on the last), so a valid group can be empty on some ranks: their config sets allow_empty_param_groups.
    if (!params.empty() && !allow_empty) {
        for (size_t group_idx = 0; group_idx < groups.size(); ++group_idx) {
            if (groups[group_idx].params.empty()) {
                throw std::runtime_error(fmt::format(
                    "Param group {} (modules: {}) matches no parameters; check the module names, and that an earlier "
                    "group does not already claim all of them",
                    group_idx + 1,  // group 0 is the ungrouped one, so the listed groups start at 1
                    fmt::join(groups_config[group_idx]["modules"].as<std::vector<std::string>>(), ", ")));
            }
        }
    }
    return groups;
}

// Reject unknown top-level keys in built-in optimizer configs so typos like `learning_rate` fail instead of silently
// training with defaults.
void reject_unknown_keys(
    const YAML::Node& config, const std::unordered_set<std::string>& allowed, const std::string& optimizer_name) {
    if (!config.IsMap()) {
        return;
    }
    std::vector<std::string> unknown;
    for (const auto& entry : config) {
        if (!entry.first.IsScalar() || entry.first.IsNull()) {
            throw std::invalid_argument(fmt::format("Optimizer {} option keys must be strings", optimizer_name));
        }
        const auto key = entry.first.as<std::string>();
        if (!allowed.contains(key)) {
            unknown.push_back(key);
        }
    }
    if (!unknown.empty()) {
        std::ranges::sort(unknown);
        std::vector<std::string> sorted_allowed(allowed.begin(), allowed.end());
        std::ranges::sort(sorted_allowed);
        throw std::invalid_argument(fmt::format(
            "Unknown {} optimizer option(s): {}; allowed keys: {}",
            optimizer_name,
            fmt::join(unknown, ", "),
            fmt::join(sorted_allowed, ", ")));
    }
}

// The options every AdamW variant has. Keys missing from the YAML keep the config struct's own defaults.
template <typename Config>
Config parse_adamw_config(const YAML::Node& config) {
    static const std::unordered_set<std::string> allowed = [] {
        std::unordered_set<std::string> keys = {
            "type",
            "lr",
            "beta1",
            "beta2",
            "epsilon",
            "weight_decay",
            "amsgrad",
            "param_groups",
            "allow_empty_param_groups",
        };
        if constexpr (requires(Config c) { c.stochastic_rounding; }) {
            keys.insert("stochastic_rounding");
        }
        if constexpr (requires(Config c) { c.kahan_summation; }) {
            keys.insert("kahan_summation");
        }
        return keys;
    }();
    Config adamw_config;
    const auto optimizer_name = config["type"].as<std::string>("AdamW");
    reject_unknown_keys(config, allowed, optimizer_name);
    adamw_config.lr = read_option<float>(config, "lr", adamw_config.lr, optimizer_name);
    adamw_config.beta1 = read_option<float>(config, "beta1", adamw_config.beta1, optimizer_name);
    adamw_config.beta2 = read_option<float>(config, "beta2", adamw_config.beta2, optimizer_name);
    adamw_config.epsilon = read_option<float>(config, "epsilon", adamw_config.epsilon, optimizer_name);
    adamw_config.weight_decay = read_option<float>(config, "weight_decay", adamw_config.weight_decay, optimizer_name);
    adamw_config.amsgrad = read_option<bool>(config, "amsgrad", adamw_config.amsgrad, optimizer_name);
    if constexpr (requires { adamw_config.stochastic_rounding; }) {
        adamw_config.stochastic_rounding =
            read_option<bool>(config, "stochastic_rounding", adamw_config.stochastic_rounding, optimizer_name);
    }
    if constexpr (requires { adamw_config.kahan_summation; }) {
        adamw_config.kahan_summation =
            read_option<bool>(config, "kahan_summation", adamw_config.kahan_summation, optimizer_name);
    }
    return adamw_config;
}

// The options SGD and SGDComposite share. Keys missing from the YAML keep the config struct's own defaults.
template <typename Config>
Config parse_sgd_config(const YAML::Node& config) {
    static const std::unordered_set<std::string> allowed = {
        "type",
        "lr",
        "momentum",
        "dampening",
        "weight_decay",
        "nesterov",
        "param_groups",
        "allow_empty_param_groups",
    };
    const auto optimizer_name = config["type"].as<std::string>("SGD");
    reject_unknown_keys(config, allowed, optimizer_name);
    Config sgd_config;
    sgd_config.lr = read_option<float>(config, "lr", sgd_config.lr, optimizer_name);
    sgd_config.momentum = read_option<float>(config, "momentum", sgd_config.momentum, optimizer_name);
    sgd_config.dampening = read_option<float>(config, "dampening", sgd_config.dampening, optimizer_name);
    sgd_config.weight_decay = read_option<float>(config, "weight_decay", sgd_config.weight_decay, optimizer_name);
    sgd_config.nesterov = read_option<bool>(config, "nesterov", sgd_config.nesterov, optimizer_name);
    return sgd_config;
}

MuonConfig parse_muon_config(const YAML::Node& config) {
    static const std::unordered_set<std::string> allowed = {
        "type",
        "lr",
        "momentum",
        "ns_steps",
        "param_groups",
        "allow_empty_param_groups",
    };
    const auto optimizer_name = config["type"].as<std::string>("MuonComposite");
    reject_unknown_keys(config, allowed, optimizer_name);
    MuonConfig muon_config;
    muon_config.lr = read_option<float>(config, "lr", muon_config.lr, optimizer_name);
    muon_config.momentum = read_option<float>(config, "momentum", muon_config.momentum, optimizer_name);
    muon_config.ns_steps = read_option<int>(config, "ns_steps", muon_config.ns_steps, optimizer_name);
    return muon_config;
}

// Creator for an optimizer constructed from its params, the config parse_config reads from the YAML, and the param
// groups resolved from the YAML's param_groups.
template <typename Optimizer, typename ParseConfig>
OptimizerCreator param_groups_creator(ParseConfig parse_config) {
    return [parse_config](
               const YAML::Node& config, serialization::NamedParameters params) -> std::unique_ptr<OptimizerBase> {
        auto optimizer_config = parse_config(config);
        auto param_groups = resolve_param_groups(config, params);
        return std::make_unique<Optimizer>(std::move(params), optimizer_config, std::move(param_groups));
    };
}
}  // namespace

OptimizerRegistry& OptimizerRegistry::instance() {
    static OptimizerRegistry registry;
    return registry;
}

OptimizerRegistry::OptimizerRegistry() {
    register_optimizer("NoOp", [](const YAML::Node&, serialization::NamedParameters params) {
        return std::make_unique<NoOp>(std::move(params));
    });

    register_optimizer("AdamW", param_groups_creator<AdamW>(parse_adamw_config<AdamWConfig>));
    register_optimizer("MorehAdamW", param_groups_creator<MorehAdamW>(parse_adamw_config<AdamWCompositeConfig>));
    register_optimizer(
        "AdamWComposite", param_groups_creator<AdamWComposite>(parse_adamw_config<AdamWCompositeConfig>));
    register_optimizer("SGD", param_groups_creator<SGD>(parse_sgd_config<SGDConfig>));
    register_optimizer("MuonComposite", param_groups_creator<MuonComposite>(parse_muon_config));
    register_optimizer("SGDComposite", param_groups_creator<SGDComposite>(parse_sgd_config<SGDCompositeConfig>));
}

void OptimizerRegistry::register_optimizer(const std::string& type, OptimizerCreator creator) {
    m_creators[type] = std::move(creator);
}

std::vector<std::string> OptimizerRegistry::types() const {
    std::vector<std::string> types;
    types.reserve(m_creators.size());
    for (const auto& [type, creator] : m_creators) {
        types.push_back(type);
    }
    std::ranges::sort(types);
    return types;
}

std::unique_ptr<OptimizerBase> OptimizerRegistry::create(
    const YAML::Node& config, serialization::NamedParameters params) const {
    auto type = config["type"].as<std::string>("AdamW");
    auto it = m_creators.find(type);
    if (it == m_creators.end()) {
        throw std::runtime_error("Unknown optimizer type: " + type);
    }
    if (config["weight_decay_skip_1d"]) {
        throw std::runtime_error(
            "weight_decay_skip_1d was removed, use a param group with weight_decay: 0.0 instead "
            "(see tt-train/configs/README.md)");
    }

    return it->second(config, std::move(params));
}

std::unique_ptr<OptimizerBase> create_optimizer(const YAML::Node& config, serialization::NamedParameters params) {
    return OptimizerRegistry::instance().create(config, std::move(params));
}

}  // namespace ttml::optimizers
