// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Recordings built with ttnn::command_list::CommandListBuilder from TTNN ops run inside a record scope.
//
// Each recording has three cases and the slots "input" and "output". Neither is patchable: the ops recorded here
// name no command-list parameters.

#include <tt-metalium/mesh/mesh_device.hpp>

#include "replay_side.hpp"

namespace command_list_symptoms {

// ttnn::abs.
Recording record_abs(tt::tt_metal::distributed::MeshDevice& device);

// ttnn::scale_mask_softmax with a mask uploaded from the host inside the record scope. With list_mask the mask is
// the slot "mask" of manifest.external; without, the manifest says nothing of it.
Recording record_masked_softmax(tt::tt_metal::distributed::MeshDevice& device, bool list_mask);

// neg, then relu, with the input deallocated in between, the way a model frees an activation it has consumed. The
// relu's output takes the address the input had, so "output" is at the address of "input".
Recording record_consumes_input(tt::tt_metal::distributed::MeshDevice& device);

}  // namespace command_list_symptoms
