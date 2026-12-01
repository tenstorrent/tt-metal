// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/experimental/metal2_host_api/advanced_options.hpp>
#include <tt-metalium/workload/run_args/validation_mode.hpp>
#include <tt-metalium/workload/utils/arg_value.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/dataflow_buffer_spec.hpp>
#include <tt-metalium/workload/specification/global_semaphore_parameter.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/workload/utils/group.hpp>
#include <tt-metalium/workload/utils/table.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>

namespace tt::tt_metal {

// ============================================================================
//  ProgramRunArgs API
// ============================================================================
//
// A ProgramRunArgs object is a descriptor for the mutable properties of a
// Metalium Program, which can be specified anew with each Program execution
// (enqueue).
//
// ProgramRunArgs is the partner object to ProgramSpec, which describes the
// immutable properties of a Program. A ProgramRunArgs object can only be
// understood in the context of its corresponding ProgramSpec (program_spec.hpp).
// The ProgramSpec provides the schema for the mutable Program properties; the
// ProgramRunArgs provides the values.
//
// ============================================================================

//------------------------------------------------
// ProgramRunArgs
//------------------------------------------------

struct ProgramRunArgs {
    ////////////////////////////////////////////////////////////////////////
    // Kernel runtime arguments
    ////////////////////////////////////////////////////////////////////////
    struct KernelRunArgs {
        KernelSpecName kernel;

        // Per-node runtime argument values.
        // Arguments are keyed by argument name and then by node:
        //   runtime_arg_values[name][node] = value.
        //
        // When calling Program::set_program_run_args:
        //  Every argument in this kernel's RuntimeArgSchema::runtime_arg_names must be
        //  set, for every node the kernel runs on.
        //  Missing arguments or superfluous arguments will trigger validation errors.
        //
        // When calling Program::update_program_run_args (arbitrary partial args update):
        //  Any subset of Program arguments may be supplied; any omitted ones retain their prior value.
        //  A supplied runtime argument may target any subset of the kernel's nodes.
        //
        // NOTE: If a kernel runtime argument always has the same value for all nodes,
        // passing a common runtime argument would provide better dispatch efficiency.
        //
        using RuntimeArgValues = Table<std::string, Table<NodeCoord, ArgValue>>;
        RuntimeArgValues runtime_arg_values;

        // Common runtime argument values (broadcast to every node).
        //
        // When calling Program::set_program_run_args:
        //  Every argument in this kernel's RuntimeArgSchema::common_runtime_arg_names
        //  must be set.
        //
        // When calling Program::update_program_run_args (arbitrary partial update):
        //  Any subset of common runtime arguments may be supplied; omitted ones retain their prior value.
        //
        using CommonRuntimeArgValues = Table<std::string, ArgValue>;
        CommonRuntimeArgValues common_runtime_arg_values;

        // Per-node runtime array argument values.
        // Keyed like runtime_arg_values:
        //   runtime_array_arg_values[name][node] = {v0, v1, ...};
        // Each value must have exactly the length declared in the array's ArrayArgDecl.
        //
        // When calling Program::set_program_run_args:
        //  Every array in this kernel's RuntimeArgSchema::runtime_array_args must be set,
        //  for every node the kernel runs on.
        //
        // When calling Program::update_program_run_args (arbitrary partial args update):
        //  Any subset of arrays may be supplied, for any subset of the kernel's nodes.
        //  A supplied value replaces the whole array on that node (there is no per-element update).
        using RuntimeArrayArgValues = Table<std::string, Table<NodeCoord, ArrayArgValue>>;
        RuntimeArrayArgValues runtime_array_arg_values;

        // Common runtime array argument values (broadcast to every node).
        // Each value must have exactly the length declared in the array's ArrayArgDecl.
        //
        // When calling Program::set_program_run_args:
        //  Every array in this kernel's RuntimeArgSchema::common_runtime_array_args must be set.
        //
        // When calling Program::update_program_run_args (arbitrary partial update):
        //  Any subset of common runtime arrays may be supplied; a supplied value replaces the whole array.
        using CommonRuntimeArrayArgValues = Table<std::string, ArrayArgValue>;
        CommonRuntimeArrayArgValues common_runtime_array_arg_values;

        // Advanced options (see advanced_options.hpp).
        // Companion to KernelAdvancedOptions on the schema side; holds
        // positional vararg values.
        experimental::AdvancedKernelRunArgs advanced_options;

        //------------------------------------------------
        // Flat runtime arguments (PROTOTYPE)
        //------------------------------------------------
        // An alternative to the name-keyed tables above that costs no lookups to apply: values are laid
        // out exactly as the kernel's argument buffers hold them, so they are copied in by offset.
        //
        // A kernel's named section is its scalar args in schema order, then its array args at their slots
        // (one word per element), as kernel_args_generated.h lays it out.
        // See ArgSchema (arg_schema.hpp) for a compile-time checked way to fill these.
        //
        // Per-node: flat_rta_nodes[i] receives row i of flat_rta_values, which holds the kernel's whole
        // named RTA section (W words, so flat_rta_values.size() == flat_rta_nodes.size() * W).
        // Common: flat_crta_values holds the kernel's whole named CRTA section.
        //
        // Per section, a kernel uses EITHER the flat form OR the name-keyed form (runtime_arg_values +
        // runtime_array_arg_values for RTAs, common_runtime_arg_values + common_runtime_array_arg_values
        // for CRTAs), never both. Each supplied row is written whole.
        //
        // When calling Program::set_program_run_args: a flat RTA row must be given for every node the kernel
        // runs on. When calling Program::update_program_run_args: rows may be given for any subset of nodes.
        //
        // Not yet supported by per-device run args, MergeProgramRunArgs, or command lists.
        std::vector<NodeCoord> flat_rta_nodes;
        std::vector<uint32_t> flat_rta_values;
        std::vector<uint32_t> flat_crta_values;
    };
    // For Program::set_program_run_args, a KernelRunArgs must be specified for ALL kernels in the ProgramSpec
    //  (except for kernels that have no runtime or common runtime arguments, scalar or array).
    // For Program::update_program_run_args, any kernel may be omitted (its arguments retain their prior values).
    Group<KernelRunArgs> kernel_run_args;

    ////////////////////////////////////////////////////////////////////////
    // Tensor arguments
    ////////////////////////////////////////////////////////////////////////

    // The actual MeshTensor argument (see tensor_parameter.hpp)
    using TensorArgument = tt::tt_metal::TensorArgument;

    // A TensorArgument must be specified:
    //  For EVERY TensorParameter in the ProgramSpec, when calling Program::set_program_run_args.
    //  For any SUBSET of TensorParameters, when calling Program::update_program_run_args. (For advanced users only.)
    //
    // CAUTION: MeshTensor is an RAII object. The user is responsible for ensuring that the MeshTensor
    //          object remains alive until the last Program execution that uses it has completed on the
    //          device. Use extreme caution if you use Program::update_program_run_args with an incomplete set of
    //          TensorArguments. A stale binding to a destroyed MeshTensor will produce undefined behavior.
    //
    // The argument's TensorSpec MUST match the TensorParameter's TensorSpec (shape, layout, data type).
    // (Any declared TensorParameter relaxations will modify the matching rules; see tensor_spec_relaxations.hpp.)
    Table<TensorParamName, TensorArgument> tensor_args;

    ////////////////////////////////////////////////////////////////////////
    // GlobalSemaphore arguments
    ////////////////////////////////////////////////////////////////////////

    // The actual GlobalSemaphore argument (non-owning reference)
    using GlobalSemaphoreArgument = std::reference_wrapper<const GlobalSemaphore>;

    // A GlobalSemaphoreArgument must be specified:
    //  For EVERY GlobalSemaphoreParameter in the ProgramSpec, when calling Program::set_program_run_args.
    //  For any SUBSET of GlobalSemaphoreParameters, when calling Program::update_program_run_args.
    //
    // The supplied GlobalSemaphore MUST live on the MeshDevice the Program was built for.
    //
    // CAUTION: GlobalSemaphore is an RAII object; copies share the same L1 allocation. The user is
    //          responsible for keeping it (or a copy of it) alive until the last Program execution that
    //          uses it has completed on the device. A stale binding to a destroyed GlobalSemaphore
    //          (e.g. one retained by a Program::update_program_run_args call that omits it) will produce undefined
    //          behavior.
    Table<GlobalSemaphoreParamName, GlobalSemaphoreArgument> global_semaphore_args;

    ////////////////////////////////////////////////////////////////////////
    // DFB parameters (optional, advanced use cases)
    ////////////////////////////////////////////////////////////////////////
    struct DFBRunOverrides {
        DFBSpecName dfb;

        // DFB size overrides
        // DFB sizes specified in the ProgramSpec may be overridden per Program execution.
        // These overrides are stateful across executions: if unset, the DFB keeps its current size
        // (initially the ProgramSpec value; a prior override persists until changed).
        std::optional<uint32_t> entry_size = std::nullopt;
        std::optional<uint32_t> num_entries = std::nullopt;

        // NOTE: Certain DFBs take their backing SRAM address from the user-managed object
        // in the following cases:
        //  - Borrowed from a TensorParameter: if you update the DFB's size from an
        //    Program::update_program_run_args call (i.e. partial args update; advanced users only),
        //    you must ALSO supply its backing tensor_arg.
        //  - Custom allocation from an SRAMArenaParameter: the DFB may be resized without re-supplying
        //    its SRAMArena. The allocation offset plus the resized DFB's storage must still fit
        //    within the SRAMArena
        //    (checked against the SRAMArenaParameter's declared size). There are NO checks
        //    for overlap with other DFBs or scratchpads placed in the same SRAMArena
        //    (see DFBAdvancedOptions::allocation_override->offset).
    };
    // DFBRunOverrides is optional. Provide entries only when overriding DFB sizes.
    Group<DFBRunOverrides> dfb_run_overrides;

    ////////////////////////////////////////////////////////////////////////
    // Advanced options (see advanced_options.hpp)
    ////////////////////////////////////////////////////////////////////////
    // Companion to ProgramAdvancedOptions on the schema side; holds the
    // experimental SRAMArena and PrefetcherPipe arguments.
    experimental::AdvancedProgramRunArgs advanced_options;
};

//-----------------------------------------------------
// Convenience aliases
//-----------------------------------------------------

using KernelRunArgs = ProgramRunArgs::KernelRunArgs;
using DFBRunOverrides = ProgramRunArgs::DFBRunOverrides;
using GlobalSemaphoreArgument = ProgramRunArgs::GlobalSemaphoreArgument;

//-----------------------------------------------------
// Helper functions
//-----------------------------------------------------

// Resolve a TensorArgument to its MeshTensor.
// (Switch to std::visit once MeshTensorView is added as a second variant alternative.)
inline const MeshTensor& mesh_tensor_of(const TensorArgument& arg) {
    return std::get<std::reference_wrapper<const MeshTensor>>(arg).get();
}

// Helper function to merge two or more ProgramRunArgs objects into one.
// Validates that the provided ProgramRunArgs objects specify mutually disjoint arguments.
ProgramRunArgs MergeProgramRunArgs(
    ProgramRunArgs base, std::span<const ProgramRunArgs> rest, ValidationMode validation = ValidationMode::FULL);
// Invocation: auto full = MergeProgramRunArgs(std::move(base_run_args), {appended_run_args});

// Helper function to merge two or more ProgramRunArgs objects into one.
// Same as the ValidationMode overload, with skip_validation == true meaning ValidationMode::SKIP.
[[deprecated(
    "Use the MergeProgramRunArgs overload that takes a ValidationMode instead. This overload will be removed after "
    "2026-12-17.")]]
ProgramRunArgs MergeProgramRunArgs(ProgramRunArgs base, std::span<const ProgramRunArgs> rest, bool skip_validation);

//-----------------------------------------------------
// Helper function for per-node runtime argument values
//-----------------------------------------------------

// Runtime argument (RTA) values must be provided for every node the kernel runs on.
// In ProgramRunArgs, runtime arguments (RTAs) are expressed first by name, then by
// node (name -> node -> value). However, legacy use sites usually produce RTA values
// in a node-first style (node -> name -> value).
//
// These helper functions bridge the gap between the legacy style and ProgramRunArgs.
// It is much better to refactor legacy code to express RTA values in name-first style.
// But, these helpers are provided for convenience and backward compatibility.

// Two shapes for the two call patterns:
//
//   Multi-node kernel — accumulate across the core loop:
//     KernelRunArgs kra{.kernel = ...};
//     for (const auto& core : cores) {
//         AddRuntimeArgsForNode(kra.runtime_arg_values, core, {{"num_tiles", num_tiles[core]}, ...});
//     }
//
//   Special case for a single-node kernel — build the table inline:
//     KernelRunArgs{
//         .kernel = ...,
//         .runtime_arg_values = MakeRuntimeArgsForSingleNode(
//              node, {{"var", a}, {"num_tiles", n}}),
//     };

// Append RTAs for a single node to an existing RuntimeArgValues table.
inline void AddRuntimeArgsForNode(
    KernelRunArgs::RuntimeArgValues& runtime_arg_values,                  // existing RTA table
    const NodeCoord& node,                                                // node
    std::initializer_list<std::pair<std::string, ArgValue>> named_values  // name -> value list
) {
    for (const auto& [name, value] : named_values) {
        runtime_arg_values[name][node] = value;
    }
}

// Build a fresh table for a single node
inline KernelRunArgs::RuntimeArgValues MakeRuntimeArgsForSingleNode(
    const NodeCoord& node, std::initializer_list<std::pair<std::string, ArgValue>> named_values) {
    KernelRunArgs::RuntimeArgValues runtime_arg_values;
    AddRuntimeArgsForNode(runtime_arg_values, node, named_values);
    return runtime_arg_values;
}

}  // namespace tt::tt_metal
