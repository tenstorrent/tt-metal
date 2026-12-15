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
 * CommandList::update_args() moves each named PrefetcherPipe parameter to the given pipe. A rejected call throws and
 * leaves the list on its pipes.
 *
 * What moves:
 * - Only the named parameters. Every other recorded program stays on its pipe, by design.
 * - The recorded Tensor prefetcher requests on a moved parameter's pipe. They have no parameter of their own.
 *
 * Checks, all in update_args():
 * 1. The new pipe has the recorded pipe's sender, receivers, ring size, entry size and credit lanes.
 * 2. Pipes that share an address in a recorded program (one space or relay DFB) are all command-list parameters and
 *    move in the same call, to pipes that share that address too.
 * 3. The call takes no pipe's other side away. A recorded sender (a program or a Tensor prefetcher request) or
 *    receiver that shares its pipe with the other side in this list before the call must share one after it, or the
 *    replay would hang. This covers every recorded program, command-list parameter or not.
 *
 * Allowed:
 * - Rerouting: senders and receivers may be paired differently than recorded, if check 3 holds after the call.
 * - A list that holds one side of a pipe, with the other side run outside it. Check 3 does not apply to that side:
 *   the list cannot see the other one, so the caller keeps the two on the same pipe.
 */
struct CmdListAdvancedArgPatch {
    Table<CmdListPrefetcherPipeArgName, PrefetcherPipeArgument> prefetcher_pipe_args;
};

}  // namespace tt::tt_metal::experimental
