// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The TTNN side of the seam's list handle. It needs TTNN, so it is built with the record halves, not into the replay
// library: the replay half sees only the ReplayList it returns.

#include <memory>

#include "ttnn/command_list.hpp"

#include "seam.hpp"

namespace command_list_ladder {

// A list built by ttnn::command_list::CommandListBuilder. Replays with the DRAM overlap check on.
// update_tensor(name, tensor) is TTNN update_args on the TTNN command-list parameter `name`.
std::unique_ptr<ReplayList> make_ttnn_list(ttnn::command_list::CommandList list);

}  // namespace command_list_ladder
