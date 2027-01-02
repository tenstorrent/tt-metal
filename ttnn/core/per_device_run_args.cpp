// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/per_device_run_args.hpp"

#include <algorithm>
#include <functional>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>
#include <tt_stl/overloaded.hpp>
#include <tt_stl/reflection.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

namespace ttnn::device_operation::per_device_run_args {

using tt::tt_metal::ProgramRunArgs;
using KernelRunArgs = ProgramRunArgs::KernelRunArgs;

size_t KeyHash::operator()(const Key& key) const noexcept {
    size_t h = std::hash<std::string>{}(key.kernel) * 31 + std::hash<std::string>{}(key.arg);
    if (key.node.has_value()) {
        h ^= ((static_cast<size_t>(key.node->x) << 16) ^ key.node->y ^ (size_t{1} << 31)) * 0x9E3779B97F4A7C15ull;
    }
    return h;
}

namespace {

std::string describe(const Key& key) {
    return key.node.has_value() ? fmt::format("'{}' of kernel '{}' on node {}", key.arg, key.kernel, *key.node)
                                : fmt::format("common '{}' of kernel '{}'", key.arg, key.kernel);
}

const KernelRunArgs* kernel_args_of(const ProgramRunArgs& args, const std::string& kernel) {
    const auto it = std::find_if(args.kernel_run_args.begin(), args.kernel_run_args.end(), [&](const auto& k) {
        return k.kernel.get() == kernel;
    });
    return it == args.kernel_run_args.end() ? nullptr : &*it;
}

// Whether `kernel_args` lists the key's arg on the key's node (or as a common arg).
bool lists(const KernelRunArgs& kernel_args, const Key& key) {
    if (key.node.has_value()) {
        const auto scalar = kernel_args.runtime_arg_values.get(key.arg);
        if (scalar.has_value() && scalar->contains(*key.node)) {
            return true;
        }
        const auto array = kernel_args.runtime_array_arg_values.get(key.arg);
        return array.has_value() && array->contains(*key.node);
    }
    return kernel_args.common_runtime_arg_values.contains(key.arg) ||
           kernel_args.common_runtime_array_arg_values.contains(key.arg);
}

}  // namespace

ArgSchema arg_schema_of(const tt::tt_metal::ProgramSpec& spec) {
    ArgSchema schema;
    for (const auto& kernel : spec.kernels) {
        auto& args = schema[kernel.unique_id.get()];
        const auto& rta = kernel.runtime_arg_schema;
        args.runtime.insert(rta.runtime_arg_names.begin(), rta.runtime_arg_names.end());
        args.common.insert(rta.common_runtime_arg_names.begin(), rta.common_runtime_arg_names.end());
        for (const auto& array : rta.runtime_array_args) {
            args.runtime_arrays.emplace(array.name, array.size);
        }
        for (const auto& array : rta.common_runtime_array_args) {
            args.common_arrays.emplace(array.name, array.size);
        }
    }
    for (const auto& work_unit : spec.work_units) {
        const auto nodes = std::visit(
            [](const auto& target) -> tt::tt_metal::CoreRangeSet {
                using T = std::decay_t<decltype(target)>;
                if constexpr (std::is_same_v<T, tt::tt_metal::CoreRangeSet>) {
                    return target;
                } else if constexpr (std::is_same_v<T, tt::tt_metal::CoreRange>) {
                    return tt::tt_metal::CoreRangeSet(target);
                } else {
                    return tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange(target, target));
                }
            },
            work_unit.target_nodes);
        for (const auto& kernel : work_unit.kernels) {
            auto& args = schema[kernel.get()];
            args.nodes = args.nodes.merge(nodes);
        }
    }
    return schema;
}

KeySet validate_and_collect_keys(
    const ttnn::MeshCoordinateRange& range, std::span<const DeviceRunArgs> per_device, const ArgSchema& schema) {
    KeySet keys;
    for (size_t i = 0; i < per_device.size(); ++i) {
        const auto& [device, values] = per_device[i];
        TT_FATAL(range.contains(device), "Per-device run args: device {} is not in range {}", device, range);
        for (size_t j = 0; j < i; ++j) {
            TT_FATAL(per_device[j].device != device, "Per-device run args: device {} is listed twice", device);
        }
        TT_FATAL(
            values.tensor_args.empty() && values.dfb_run_overrides.empty() &&
                values.advanced_options.sram_arena_args.empty() && values.advanced_options.prefetcher_pipe_args.empty(),
            "Per-device run args of device {} hold named kernel run args only (no tensor args, DFB overrides or "
            "advanced program args)",
            device);
        for (size_t k = 0; k < values.kernel_run_args.size(); ++k) {
            const auto& kernel_args = values.kernel_run_args[k];
            const std::string& kernel = kernel_args.kernel.get();
            for (size_t l = 0; l < k; ++l) {
                TT_FATAL(
                    values.kernel_run_args[l].kernel != kernel_args.kernel,
                    "Per-device run args of device {}: kernel '{}' is listed twice",
                    device,
                    kernel);
            }
            const auto declared_it = schema.find(kernel);
            TT_FATAL(declared_it != schema.end(), "Per-device run args of device {}: no kernel '{}'", device, kernel);
            const auto& declared = declared_it->second;
            TT_FATAL(
                kernel_args.advanced_options.runtime_varargs.empty() &&
                    kernel_args.advanced_options.common_runtime_varargs.empty(),
                "Per-device run args of kernel '{}' on device {}: varargs cannot be set per device",
                kernel,
                device);
            auto check_node = [&](const std::string& arg, const tt::tt_metal::CoreCoord& node) {
                TT_FATAL(
                    declared.nodes.contains(node),
                    "Per-device run args of device {}: kernel '{}' does not run on node {} ('{}')",
                    device,
                    kernel,
                    node.str(),
                    arg);
            };
            auto check_length = [&](const auto& arrays, const std::string& arg, size_t length) {
                const auto it = arrays.find(arg);
                TT_FATAL(
                    it != arrays.end(),
                    "Per-device run args of device {}: kernel '{}' declares no array '{}'",
                    device,
                    kernel,
                    arg);
                TT_FATAL(
                    length == it->second,
                    "Per-device run args of device {}: array '{}' of kernel '{}' has {} values, not {}",
                    device,
                    arg,
                    kernel,
                    length,
                    it->second);
            };
            for (const auto& [arg, per_node] : kernel_args.runtime_arg_values) {
                TT_FATAL(
                    declared.runtime.contains(arg),
                    "Per-device run args of device {}: kernel '{}' declares no runtime arg '{}'",
                    device,
                    kernel,
                    arg);
                for (const auto& [node, value] : per_node) {
                    check_node(arg, node);
                    keys.insert({kernel, arg, node});
                }
            }
            for (const auto& [arg, per_node] : kernel_args.runtime_array_arg_values) {
                for (const auto& [node, value] : per_node) {
                    check_length(declared.runtime_arrays, arg, value.size());
                    check_node(arg, node);
                    keys.insert({kernel, arg, node});
                }
            }
            for (const auto& [arg, value] : kernel_args.common_runtime_arg_values) {
                TT_FATAL(
                    declared.common.contains(arg),
                    "Per-device run args of device {}: kernel '{}' declares no common runtime arg '{}'",
                    device,
                    kernel,
                    arg);
                keys.insert({kernel, arg, std::nullopt});
            }
            for (const auto& [arg, value] : kernel_args.common_runtime_array_arg_values) {
                check_length(declared.common_arrays, arg, value.size());
                keys.insert({kernel, arg, std::nullopt});
            }
        }
    }
    return keys;
}

void check_base_covers(
    const ProgramRunArgs& base, const KeySet& prev, const KeySet& current, const ttnn::MeshCoordinateRange& range) {
    auto check = [&](const Key& key, const char* when) {
        const auto* kernel_args = kernel_args_of(base, key.kernel);
        TT_FATAL(
            kernel_args != nullptr && lists(*kernel_args, key),
            "Per-device run args of range {}: the base run args must list {}, which {} (list every "
            "arg set per device in the base run args, on every call)",
            range,
            describe(key),
            when);
    };
    for (const auto& key : current) {
        check(key, "this call sets per device");
    }
    for (const auto& key : prev) {
        if (!current.contains(key)) {
            check(key, "the previous call set per device");
        }
    }
}

void check_base_leaves(const ProgramRunArgs& base, const KeySet& fixed, const ttnn::MeshCoordinateRange& range) {
    auto check = [&](const Key& key) {
        TT_FATAL(
            !fixed.contains(key),
            "Per-device run args of range {}: override_runtime_arguments lists {}, which the cache miss set per device "
            "for good (fixed_per_device_run_args)",
            range,
            describe(key));
    };
    for (const auto& kernel : base.kernel_run_args) {
        for (const auto& [arg, value] : kernel.common_runtime_arg_values) {
            check({kernel.kernel.get(), arg, std::nullopt});
        }
        for (const auto& [arg, value] : kernel.common_runtime_array_arg_values) {
            check({kernel.kernel.get(), arg, std::nullopt});
        }
        for (const auto& [arg, per_node] : kernel.runtime_arg_values) {
            for (const auto& [node, value] : per_node) {
                check({kernel.kernel.get(), arg, node});
            }
        }
        for (const auto& [arg, per_node] : kernel.runtime_array_arg_values) {
            for (const auto& [node, value] : per_node) {
                check({kernel.kernel.get(), arg, node});
            }
        }
    }
}

ProgramRunArgs overlay(const ProgramRunArgs& base, const ProgramRunArgs& values) {
    ProgramRunArgs out = base;
    for (const auto& kernel_values : values.kernel_run_args) {
        auto it = std::find_if(out.kernel_run_args.begin(), out.kernel_run_args.end(), [&](const auto& k) {
            return k.kernel == kernel_values.kernel;
        });
        if (it == out.kernel_run_args.end()) {
            out.kernel_run_args.push_back(KernelRunArgs{.kernel = kernel_values.kernel});
            it = std::prev(out.kernel_run_args.end());
        }
        for (const auto& [arg, per_node] : kernel_values.runtime_arg_values) {
            auto& target = it->runtime_arg_values[arg];
            for (const auto& [node, value] : per_node) {
                target[node] = value;
            }
        }
        for (const auto& [arg, per_node] : kernel_values.runtime_array_arg_values) {
            auto& target = it->runtime_array_arg_values[arg];
            for (const auto& [node, value] : per_node) {
                target[node] = value;
            }
        }
        for (const auto& [arg, value] : kernel_values.common_runtime_arg_values) {
            it->common_runtime_arg_values[arg] = value;
        }
        for (const auto& [arg, value] : kernel_values.common_runtime_array_arg_values) {
            it->common_runtime_array_arg_values[arg] = value;
        }
    }
    return out;
}

const ProgramRunArgs* values_of(std::span<const DeviceRunArgs> per_device, const ttnn::MeshCoordinate& device) {
    const auto it =
        std::find_if(per_device.begin(), per_device.end(), [&](const auto& entry) { return entry.device == device; });
    return it == per_device.end() ? nullptr : &it->values;
}

namespace {
thread_local bool force_split_flag = false;
}  // namespace

ScopedForceSplit::ScopedForceSplit(tt::tt_metal::distributed::MeshDevice& mesh_device) :
    mesh_device_(mesh_device), previous_(force_split_flag) {
    mesh_device_.clear_program_cache();
    force_split_flag = true;
}

ScopedForceSplit::~ScopedForceSplit() {
    force_split_flag = previous_;
    mesh_device_.clear_program_cache();
}

bool force_split() { return force_split_flag; }

}  // namespace ttnn::device_operation::per_device_run_args

namespace ttnn::device_operation {

namespace {

using PerCoordProgram = MeshWorkloadArtifacts::PerCoordProgram;
using tt::tt_metal::ArrayArgValue;
using tt::tt_metal::ProgramRunArgs;
using tt::tt_metal::ProgramSpec;
using ArrayArgDecls = tt::tt_metal::Group<tt::tt_metal::KernelSpec::RuntimeArgSchema::ArrayArgDecl>;

// The hash of what must be the same on every device: all of `spec` but array arg lengths and fabric targets.
ttsl::hash::hash_t structure_hash(ProgramSpec spec) {
    const auto clear_target = ttsl::overloaded{
        [](tt::tt_fabric::RoutingDirection& direction) { direction = tt::tt_fabric::RoutingDirection::N; },
        [](tt::tt_fabric::FabricNodeId& node) {
            node = tt::tt_fabric::FabricNodeId(tt::tt_fabric::MeshId{0}, /*chip_id=*/0);
        }};
    for (auto& kernel : spec.kernels) {
        for (auto* arrays :
             {&kernel.runtime_arg_schema.runtime_array_args, &kernel.runtime_arg_schema.common_runtime_array_args}) {
            for (auto& array : *arrays) {
                array.size = 0;
            }
        }
    }
    for (auto& connection : spec.advanced_options.fabric_connections) {
        std::visit([&](auto& targets) { std::ranges::for_each(targets, clear_target); }, connection.targets);
    }
    for (auto& mux : spec.advanced_options.fabric_muxes) {
        std::visit(clear_target, mux.target);
    }
    return ttsl::hash::hash_objects_with_default_seed(spec);
}

// Whether `a` and `b` bind the same tensors and GlobalSemaphores, and otherwise hold only named kernel run args.
bool same_program_args(const ProgramRunArgs& a, const ProgramRunArgs& b) {
    const auto named_kernel_args_only = [](const ProgramRunArgs& args) {
        return args.dfb_run_overrides.empty() && args.advanced_options.sram_arena_args.empty() &&
               args.advanced_options.prefetcher_pipe_args.empty() && args.advanced_options.mesh_socket_args.empty() &&
               std::ranges::all_of(args.kernel_run_args, [](const auto& kernel) {
                   return kernel.advanced_options.runtime_varargs.empty() &&
                          kernel.advanced_options.common_runtime_varargs.empty();
               });
    };
    return named_kernel_args_only(a) && named_kernel_args_only(b) && a.tensor_args.size() == b.tensor_args.size() &&
           a.global_semaphore_args.size() == b.global_semaphore_args.size() &&
           std::ranges::all_of(
               a.tensor_args,
               [&](const auto& arg) {
                   const auto other = b.tensor_args.get(arg.first);
                   return other.has_value() &&
                          &tt::tt_metal::mesh_tensor_of(arg.second) == &tt::tt_metal::mesh_tensor_of(*other);
               }) &&
           std::ranges::all_of(a.global_semaphore_args, [&](const auto& arg) {
               const auto other = b.global_semaphore_args.get(arg.first);
               return other.has_value() && &arg.second.get() == &other->get();
           });
}

ArrayArgValue padded(const ArrayArgValue& value, size_t size) {
    std::vector<uint32_t> words(size, 0);
    for (size_t i = 0; i < value.size(); ++i) {
        words[i] = value[i].to_uint32();
    }
    return words;
}

// The values of `args` that differ from `base`, which lists the same args.
template <typename Values>
Values differing(const Values& base, const Values& args) {
    Values out;
    for (const auto& [arg, value] : args) {
        if (const auto base_value = base.get(arg); !base_value.has_value() || !(*base_value == value)) {
            out.emplace(arg, value);
        }
    }
    return out;
}

// As `differing`, node by node.
template <typename Values>
Values differing_on_nodes(const Values& base, const Values& args) {
    Values out;
    for (const auto& [arg, per_node] : args) {
        const auto base_per_node = base.get(arg);
        auto values = base_per_node.has_value() ? differing(*base_per_node, per_node) : per_node;
        if (!values.empty()) {
            out.emplace(arg, std::move(values));
        }
    }
    return out;
}

// Gives every array arg of `programs` the length of its longest declaration among them.
void pad_array_args(const std::vector<PerCoordProgram*>& programs) {
    const size_t num_kernels = programs.front()->spec.kernels.size();
    for (size_t k = 0; k < num_kernels; ++k) {
        for (const bool common : {false, true}) {
            const auto arrays_of = [&](PerCoordProgram& program) -> ArrayArgDecls& {
                auto& schema = program.spec.kernels[k].runtime_arg_schema;
                return common ? schema.common_runtime_array_args : schema.runtime_array_args;
            };
            for (size_t i = 0; i < arrays_of(*programs.front()).size(); ++i) {
                uint32_t size = 0;
                for (auto* program : programs) {
                    size = std::max(size, arrays_of(*program)[i].size);
                }
                for (auto* program : programs) {
                    auto& array = arrays_of(*program)[i];
                    if (array.size == size) {
                        continue;
                    }
                    array.size = size;
                    for (auto& kernel_args : program->run_params.kernel_run_args) {
                        if (kernel_args.kernel != program->spec.kernels[k].unique_id) {
                            continue;
                        }
                        if (common) {
                            auto& value = kernel_args.common_runtime_array_arg_values[array.name];
                            value = padded(value, size);
                        } else {
                            for (auto& [node, value] : kernel_args.runtime_array_arg_values[array.name]) {
                                value = padded(value, size);
                            }
                        }
                    }
                }
            }
        }
    }
}

// `programs`, one per coordinate of `range` in its order which may merge, as one program.
PerCoordProgram merge_range(const std::vector<PerCoordProgram*>& programs, const ttnn::MeshCoordinateRange& range) {
    const auto& first = *programs.front();
    pad_array_args(programs);

    PerCoordProgram merged{.range = range, .spec = first.spec, .run_params = first.run_params};
    for (const auto* program : programs) {
        const auto& device = program->range.start_coord();
        auto& options = merged.spec.advanced_options;
        for (size_t i = 0; i < options.fabric_connections.size(); ++i) {
            const auto& targets = program->spec.advanced_options.fabric_connections[i].targets;
            if (targets != options.fabric_connections[i].targets) {
                options.fabric_connections[i].device_targets.emplace(device, targets);
            }
        }
        for (size_t i = 0; i < options.fabric_muxes.size(); ++i) {
            const auto& target = program->spec.advanced_options.fabric_muxes[i].target;
            if (target != options.fabric_muxes[i].target) {
                options.fabric_muxes[i].device_targets.emplace(device, target);
            }
        }
        ProgramRunArgs values;
        for (size_t k = 0; k < program->run_params.kernel_run_args.size(); ++k) {
            const auto& args = program->run_params.kernel_run_args[k];
            const auto& base = merged.run_params.kernel_run_args.at(k);
            TT_FATAL(
                args.kernel == base.kernel,
                "Per-device programs of range {} list their kernels' run args in different orders",
                range);
            ProgramRunArgs::KernelRunArgs own{
                .kernel = args.kernel,
                .runtime_arg_values = differing_on_nodes(base.runtime_arg_values, args.runtime_arg_values),
                .common_runtime_arg_values = differing(base.common_runtime_arg_values, args.common_runtime_arg_values),
                .runtime_array_arg_values =
                    differing_on_nodes(base.runtime_array_arg_values, args.runtime_array_arg_values),
                .common_runtime_array_arg_values =
                    differing(base.common_runtime_array_arg_values, args.common_runtime_array_arg_values)};
            if (!own.runtime_arg_values.empty() || !own.common_runtime_arg_values.empty() ||
                !own.runtime_array_arg_values.empty() || !own.common_runtime_array_arg_values.empty()) {
                values.kernel_run_args.push_back(std::move(own));
            }
        }
        if (!values.kernel_run_args.empty()) {
            merged.per_device_run_params.push_back({.device = device, .values = std::move(values)});
        }
    }
    return merged;
}

}  // namespace

std::vector<PerCoordProgram> merge_per_device_programs(
    std::vector<PerCoordProgram> programs, const ttnn::MeshCoordinateRangeSet& ranges) {
    std::unordered_map<ttnn::MeshCoordinate, size_t> index_of;
    for (size_t i = 0; i < programs.size(); ++i) {
        TT_FATAL(
            programs[i].range.shape().mesh_size() == 1 && index_of.emplace(programs[i].range.start_coord(), i).second,
            "merge_per_device_programs takes one program per coordinate, but got range {}",
            programs[i].range);
    }
    std::vector<ttsl::hash::hash_t> structures;
    structures.reserve(programs.size());
    for (const auto& program : programs) {
        structures.push_back(structure_hash(program.spec));
    }
    const auto can_merge = [&](size_t a, size_t b) {
        return structures[a] == structures[b] && programs[a].per_device_run_params.empty() &&
               programs[b].per_device_run_params.empty() &&
               same_program_args(programs[a].run_params, programs[b].run_params);
    };

    std::vector<PerCoordProgram> out;
    std::vector<bool> done(programs.size(), false);
    for (const auto& range : ranges.ranges()) {
        for (const auto& start : range) {
            const auto first = index_of.find(start);
            if (first == index_of.end() || done[first->second]) {
                continue;
            }
            // Grow a block from `start`, last dimension first, while its programs merge with that of `start`.
            ttnn::MeshCoordinate end = start;
            for (size_t dim = start.dims(); dim-- > 0;) {
                while (end[dim] < range.end_coord()[dim]) {
                    ttnn::MeshCoordinate next = end;
                    ++next[dim];
                    const ttnn::MeshCoordinateRange grown(start, next);
                    const bool merges = std::all_of(grown.begin(), grown.end(), [&](const auto& coord) {
                        const auto it = index_of.find(coord);
                        return it != index_of.end() && !done[it->second] && can_merge(first->second, it->second);
                    });
                    if (!merges) {
                        break;
                    }
                    end = next;
                }
            }
            const ttnn::MeshCoordinateRange block(start, end);
            std::vector<PerCoordProgram*> in_block;
            for (const auto& coord : block) {
                const size_t index = index_of.at(coord);
                done[index] = true;
                in_block.push_back(&programs[index]);
            }
            out.push_back(in_block.size() == 1 ? std::move(*in_block.front()) : merge_range(in_block, block));
        }
    }
    for (size_t i = 0; i < programs.size(); ++i) {
        TT_FATAL(done[i], "merge_per_device_programs: the program of {} is outside `ranges`", programs[i].range);
    }
    return out;
}

}  // namespace ttnn::device_operation
