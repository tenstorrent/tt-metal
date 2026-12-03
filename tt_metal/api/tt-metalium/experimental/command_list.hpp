// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Experimental extensions of the command list API (tt-metalium/execution/command_list.hpp).

#pragma once

#include <functional>
#include <string>
#include <vector>

#include <tt-metalium/experimental/metal2_host_api/advanced_options.hpp>
#include <tt-metalium/experimental/metal2_host_api/prefetcher_pipe_parameter.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/utils/table.hpp>
#include <tt_stl/strong_type.hpp>

namespace tt::tt_metal::experimental {

using CmdListPrefetcherPipeArgName = ttsl::StrongType<std::string, struct CmdListPrefetcherPipeArgNameTag>;

/**
 * @brief Links a command list PrefetcherPipe parameter to a PrefetcherPipeParameter of a recorded program.
 * The parameter must be bound by Program::set_program_run_args() before the workload is recorded.
 */
struct CmdListPrefetcherPipeArgInfo {
    // Program in the workload passed to CommandListBuilder::add(). Only needs to outlive that call.
    std::reference_wrapper<const Program> program;
    // PrefetcherPipeParameter of program whose pipe addresses are patched.
    PrefetcherPipeParamName param_name;
};

/**
 * @brief Experimental fields of CmdListParameters.
 */
struct CmdListAdvancedParameters {
    Table<CmdListPrefetcherPipeArgName, std::vector<CmdListPrefetcherPipeArgInfo>> prefetcher_pipe_parameters;
};

/**
 * @brief Experimental fields of CmdListArgPatch.
 *
 * CommandList::update_args() moves a PrefetcherPipe parameter, and the recorded Tensor prefetcher requests on its
 * pipe, to a new pipe:
 * - It must have the bound pipe's geometry.
 * - Pipes sharing addresses (one space or relay DFB) must all be parameters, patched together.
 */
struct CmdListAdvancedArgPatch {
    Table<CmdListPrefetcherPipeArgName, PrefetcherPipeArgument> prefetcher_pipe_args;
};

}  // namespace tt::tt_metal::experimental
