// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/metal2_host_api/program_spec/collection/collect_metadata.hpp"

#include <unordered_set>
#include <utility>

#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>

#include "impl/metal2_host_api/helpers.hpp"

namespace tt::tt_metal {

namespace {

// Phase 1 -- "Name -> spec lookups". Builds every *_by_name map.
// Establishes: the *_by_name invariants (non-null values, key == unique_id). Name uniqueness falls
// out of try_emplace.
void CollectNameLookups(const ProgramSpec& spec, CollectedSpecData& collected) {
    for (const auto& kernel : spec.kernels) {
        auto [it, inserted] = collected.kernel_by_name.try_emplace(kernel.unique_id, &kernel);
        TT_FATAL(inserted, "Duplicate KernelSpec name '{}'", kernel.unique_id);
    }

    for (const auto& dfb : spec.dataflow_buffers) {
        auto [it, inserted] = collected.dfb_by_name.try_emplace(dfb.unique_id, &dfb);
        TT_FATAL(inserted, "Duplicate DataflowBufferSpec name '{}'", dfb.unique_id);
    }

    for (const auto& semaphore : spec.semaphores) {
        auto [it, inserted] = collected.semaphore_by_name.try_emplace(semaphore.unique_id, &semaphore);
        TT_FATAL(inserted, "Duplicate SemaphoreSpec name '{}'", semaphore.unique_id);
    }

    for (const auto& scratchpad : spec.scratchpads) {
        auto [it, inserted] = collected.scratchpad_by_name.try_emplace(scratchpad.unique_id, &scratchpad);
        TT_FATAL(inserted, "Duplicate ScratchpadSpec name '{}'", scratchpad.unique_id);
    }

    for (const auto& tensor_parameter : spec.tensor_parameters) {
        auto [it, inserted] =
            collected.tensor_parameter_by_name.try_emplace(tensor_parameter.unique_id, &tensor_parameter);
        TT_FATAL(inserted, "Duplicate TensorParameter name '{}'", tensor_parameter.unique_id);
    }

    for (const auto& parameter : spec.global_semaphore_parameters) {
        auto [it, inserted] = collected.global_semaphore_parameter_by_name.try_emplace(parameter.unique_id, &parameter);
        TT_FATAL(inserted, "Duplicate GlobalSemaphoreParameter name '{}'", parameter.unique_id);
    }

    for (const auto& connection : spec.advanced_options.fabric_connections) {
        auto [it, inserted] = collected.fabric_connection_by_name.try_emplace(connection.unique_id, &connection);
        TT_FATAL(inserted, "Duplicate FabricConnectionsSpec name '{}'", connection.unique_id);
    }

    for (const auto& mux : spec.advanced_options.fabric_muxes) {
        auto [it, inserted] = collected.fabric_mux_by_name.try_emplace(mux.unique_id, &mux);
        TT_FATAL(inserted, "FabricMuxSpec '{}' is defined more than once", mux.unique_id);
    }

    for (const auto& parameter : spec.advanced_options.sram_arena_parameters) {
        auto [it, inserted] = collected.sram_arena_parameter_by_name.try_emplace(parameter.unique_id, &parameter);
        TT_FATAL(inserted, "Duplicate SRAMArenaParameter name '{}'", parameter.unique_id);
    }

    for (const auto& pipe_parameter : spec.advanced_options.prefetcher_pipe_parameters) {
        auto [it, inserted] = collected.prefetcher_pipe_by_name.try_emplace(pipe_parameter.unique_id, &pipe_parameter);
        TT_FATAL(inserted, "Duplicate PrefetcherPipeParameter name '{}'", pipe_parameter.unique_id);
    }

    for (const SocketParameter& parameter : SocketParameters(spec)) {
        auto [it, inserted] = collected.socket_parameter_by_name.try_emplace(parameter.name, parameter);
        TT_FATAL(
            inserted,
            "Duplicate {}Parameter name '{}'",
            SocketTypeName(parameter.name),
            SocketParamString(parameter.name));
    }
}

// Phase 2 -- "Resource -> Users lookups". Needs phase 1 (every reference is resolved against a *_by_name map).
// Establishes: the invariants of dfb_endpoints, scratchpad_binders and prefetcher_pipe_relays.
// Bindings to resources that have no stored index (semaphores, tensor parameters, pipes) are only
// checked for dangling references here.
void CollectResourceUsers(const ProgramSpec& spec, CollectedSpecData& collected) {
    // dfb_endpoints: one record per kernel DFB binding.
    for (const auto& kernel : spec.kernels) {
        for (const auto& dfb_binding : kernel.dfb_bindings) {
            TT_FATAL(
                collected.dfb_by_name.contains(dfb_binding.dfb_spec_name),
                "Kernel '{}' references unknown DFB '{}'",
                kernel.unique_id,
                dfb_binding.dfb_spec_name);

            CollectedSpecData::DFBEndpointInfo& endpoint_info = collected.dfb_endpoints[dfb_binding.dfb_spec_name];

            if (dfb_binding.endpoint_type == DFBEndpointType::PRODUCER) {
                endpoint_info.producers.push_back({&kernel, &dfb_binding});
            } else if (dfb_binding.endpoint_type == DFBEndpointType::CONSUMER) {
                endpoint_info.consumers.push_back({&kernel, &dfb_binding});
            }
        }
    }

    // dfb_endpoints invariant: neither list is empty. (Cross-role coverage matching and within-role
    // binding-site uniformity are checked later, after kernel node coverage is computed.)
    for (const auto& [dfb_name, endpoint_info] : collected.dfb_endpoints) {
        TT_FATAL(!endpoint_info.producers.empty(), "DFB '{}' has no producer", dfb_name);
        TT_FATAL(!endpoint_info.consumers.empty(), "DFB '{}' has no consumer", dfb_name);
    }

    // dfb_endpoints invariant: every DFB has an entry.
    for (const auto& dfb : spec.dataflow_buffers) {
        TT_FATAL(
            collected.dfb_endpoints.contains(dfb.unique_id),
            "DFB '{}' is defined but not bound by any kernel",
            dfb.unique_id);
    }

    // scratchpad_binders: more than one kernel may bind the same ScratchpadSpec (the node-set
    // placement check is in ValidateProgramSpec), but a kernel binds a given scratchpad at most once,
    // which keeps each vector free of repeated kernels.
    for (const auto& kernel : spec.kernels) {
        std::unordered_set<ScratchpadSpecName> bound_specs;
        for (const auto& binding : kernel.scratchpad_bindings) {
            TT_FATAL(
                collected.scratchpad_by_name.contains(binding.scratchpad_spec_name),
                "Kernel '{}' references unknown scratchpad '{}'",
                kernel.unique_id,
                binding.scratchpad_spec_name);
            auto [sit, sinserted] = bound_specs.insert(binding.scratchpad_spec_name);
            TT_FATAL(
                sinserted,
                "Kernel '{}' binds scratchpad '{}' more than once (latest under accessor_name '{}'). A "
                "kernel may bind a given scratchpad at most once.",
                kernel.unique_id,
                binding.scratchpad_spec_name,
                binding.accessor_name);
            collected.scratchpad_binders[binding.scratchpad_spec_name].push_back(&kernel);
        }
    }

    // prefetcher_pipe_relays: each named pipe must exist and be named once per DFB. (Geometry checks
    // against the pipe are in ValidateProgramSpec.) Only local DFBs can relay: the ring lives in
    // receiver-node L1.
    for (const auto& dfb : spec.dataflow_buffers) {
        std::unordered_set<experimental::PrefetcherPipeParamName> relayed;
        for (const auto& pipe_name : dfb.advanced_options.prefetcher_pipe_relays) {
            TT_FATAL(
                collected.prefetcher_pipe_by_name.contains(pipe_name),
                "DFB '{}' relays unknown PrefetcherPipeParameter '{}'",
                dfb.unique_id,
                pipe_name);
            auto [it, inserted] = relayed.insert(pipe_name);
            TT_FATAL(
                inserted,
                "DFB '{}' lists PrefetcherPipeParameter '{}' more than once in prefetcher_pipe_relays",
                dfb.unique_id,
                pipe_name);
            collected.prefetcher_pipe_relays[pipe_name].push_back(&dfb);
        }
    }

    // Dangling-reference checks for bindings that are not indexed (nothing downstream reads a
    // reverse index for them).
    for (const auto& kernel : spec.kernels) {
        for (const auto& binding : kernel.semaphore_bindings) {
            TT_FATAL(
                collected.semaphore_by_name.contains(binding.semaphore_spec_name),
                "Kernel '{}' references unknown semaphore '{}'",
                kernel.unique_id,
                binding.semaphore_spec_name);
        }
        for (const auto& binding : kernel.tensor_bindings) {
            TT_FATAL(
                collected.tensor_parameter_by_name.contains(binding.tensor_parameter_name),
                "Kernel '{}' references unknown TensorParameter '{}'",
                kernel.unique_id,
                binding.tensor_parameter_name);
        }
        for (const auto& binding : kernel.global_semaphore_bindings) {
            TT_FATAL(
                collected.global_semaphore_parameter_by_name.contains(binding.global_semaphore_parameter_name),
                "Kernel '{}' references unknown GlobalSemaphoreParameter '{}'",
                kernel.unique_id,
                binding.global_semaphore_parameter_name);
        }
        for (const auto& binding : kernel.advanced_options.fabric_connection_bindings) {
            TT_FATAL(
                collected.fabric_connection_by_name.contains(binding.fabric_connections_spec_name),
                "Kernel '{}' references unknown FabricConnectionsSpec '{}'",
                kernel.unique_id,
                binding.fabric_connections_spec_name);
            collected.fabric_connection_binders[binding.fabric_connections_spec_name].push_back(&kernel);
        }
        for (const SocketBinding& binding : SocketBindings(kernel)) {
            TT_FATAL(
                collected.socket_parameter_by_name.contains(binding.parameter_name),
                "Kernel '{}' references unknown {}Parameter '{}'",
                kernel.unique_id,
                SocketTypeName(binding.parameter_name),
                SocketParamString(binding.parameter_name));
            std::vector<const KernelSpec*>& binders = collected.socket_binders[binding.parameter_name];
            if (binders.empty() || binders.back() != &kernel) {
                binders.push_back(&kernel);
            }
        }
        for (const auto& binding : kernel.advanced_options.fabric_mux_bindings) {
            TT_FATAL(
                collected.fabric_mux_by_name.contains(binding.fabric_mux_spec_name),
                "Kernel '{}' binds FabricMuxSpec '{}', which is not defined",
                kernel.unique_id,
                binding.fabric_mux_spec_name);
            collected.fabric_mux_binders[binding.fabric_mux_spec_name].push_back(&kernel);
        }
        for (const auto& binding : kernel.advanced_options.prefetcher_pipe_bindings) {
            for (const auto& pipe_name : binding.pipe_parameter_names) {
                TT_FATAL(
                    collected.prefetcher_pipe_by_name.contains(pipe_name),
                    "Kernel '{}' accessor '{}' references unknown PrefetcherPipeParameter '{}'",
                    kernel.unique_id,
                    binding.accessor_name,
                    pipe_name);
            }
        }
    }
}

NodeRangeSet InferDFBPlacement(
    const CollectedSpecData::DFBEndpointInfo& endpoints,
    const std::unordered_map<KernelSpecName, NodeRangeSet>& kernel_node_sets) {
    NodeRangeSet node_set;
    for (const auto& rec : endpoints.producers) {
        node_set = node_set.merge(kernel_node_sets.at(rec.kernel->unique_id));
    }
    for (const auto& rec : endpoints.consumers) {
        node_set = node_set.merge(kernel_node_sets.at(rec.kernel->unique_id));
    }
    return node_set;
}

// Phase 3 -- "Derived node sets". Needs phases 1 and 2.
// Establishes: the invariants of kernel_node_set and dfb_placements.
void DeriveNodeSets(const ProgramSpec& spec, CollectedSpecData& collected) {
    // kernel_node_set: union of the target_nodes of every WorkUnitSpec containing the kernel (a kernel
    // may belong to multiple WorkUnitSpecs). (WorkUnitSpec.name is debug-only; no uniqueness invariant.)
    for (const auto& work_unit : spec.work_units) {
        for (const auto& kernel_name : work_unit.kernels) {
            TT_FATAL(
                collected.kernel_by_name.contains(kernel_name),
                "WorkUnitSpec '{}' references unknown kernel '{}'",
                work_unit.name,
                kernel_name);
            NodeRangeSet& node_set = collected.kernel_node_set[kernel_name];
            node_set = node_set.merge(to_node_range_set(work_unit.target_nodes));
        }
    }

    // kernel_node_set invariant: exactly the kernels in kernel_by_name have an entry (a kernel in no
    // WorkUnitSpec would have no node placement and never run).
    for (const auto& kernel : spec.kernels) {
        TT_FATAL(
            collected.kernel_node_set.contains(kernel.unique_id),
            "Kernel '{}' is not referenced by any WorkUnitSpec",
            kernel.unique_id);
    }

    // dfb_placements: configuration follows endpoint kernels; allocation uses explicit placement when set.
    // Collected, but unvalidated. Semantic integrity checks for DFB take place in ValidateProgramSpec.
    for (const auto& dfb : spec.dataflow_buffers) {
        NodeRangeSet configuration =
            InferDFBPlacement(collected.dfb_endpoints.at(dfb.unique_id), collected.kernel_node_set);
        NodeRangeSet allocation = dfb.advanced_options.override_placement
                                      ? dfb.advanced_options.override_placement->merge_ranges()
                                      : configuration;
        collected.dfb_placements[dfb.unique_id] = {
            .configuration = std::move(configuration), .allocation = std::move(allocation)};
    }
}

// Phase 4 -- "Semaphore binder census". Needs phase 3 (kernel_node_set turns a list of binding
// kernels into an instance count and a node set).
// Establishes: the invariants of semaphore_binders.
void CollectSemaphoreBinders(const ProgramSpec& spec, CollectedSpecData& collected) {
    CollectedSpecData::SemaphoreBinderCensus& census = collected.semaphore_binders;

    for (const auto& kernel : spec.kernels) {
        for (const auto& binding : kernel.semaphore_bindings) {
            CollectedSpecData::SemaphoreBinderInfo& sem_info = census[binding.semaphore_spec_name];
            // A kernel may bind a given semaphore only once. A second binding would be the same
            // harts reaching the same L1 word under a second name: the derivation below would
            // count those harts twice (over-sizing the cached pool's seed), and the generated
            // kCachedSemaphores list would carry two entries for the single row they share.
            for (const auto& rec : sem_info.binders) {
                TT_FATAL(
                    rec.kernel != &kernel,
                    "Kernel '{}' binds semaphore '{}' more than once (accessor names '{}' and '{}'). A "
                    "kernel may bind a given semaphore at most once; to refer to it by another name in "
                    "kernel code, alias the handle (constexpr auto x = sem::y) instead.",
                    kernel.unique_id,
                    binding.semaphore_spec_name,
                    rec.binding->accessor_name,
                    binding.accessor_name);
            }
            sem_info.binders.push_back({&kernel, &binding});
        }
    }

    // Derive each semaphore's binder instance count and binder node set: union of binding-kernels' node sets.
    for (auto& [sem_name, sem_info] : census) {
        for (const auto& rec : sem_info.binders) {
            const NodeRangeSet& binder_nodes = collected.kernel_node_set.at(rec.kernel->unique_id);
            // Not a hart count for compute: one compute kernel is several TRISC binaries with two
            // semaphore writers (UNPACK and PACK). Compute binders are routed to COMPUTE_ATOMIC
            // without consulting this count.
            sem_info.binder_instance_count += binder_nodes.num_cores() * rec.kernel->num_threads;
            sem_info.binder_node_set = sem_info.binder_node_set.merge(binder_nodes);
        }
    }
}

}  // namespace

CollectedSpecData CollectSpecData(const ProgramSpec& spec) {
    CollectedSpecData collected;

    // Phases follow the section order of CollectedSpecData; each one establishes that section's invariants.
    CollectNameLookups(spec, collected);
    CollectResourceUsers(spec, collected);
    DeriveNodeSets(spec, collected);
    CollectSemaphoreBinders(spec, collected);

    return collected;
}

}  // namespace tt::tt_metal
