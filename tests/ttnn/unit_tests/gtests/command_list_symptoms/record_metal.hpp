// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Recordings built with tt::tt_metal::CommandListBuilder from hand-written programs (metal_programs.hpp). They use
// tt-metalium and the Metal test helpers only, and are compiled without the TTNN precompiled header.
//
// Each recording has three cases and the slots "input" and "output", both patchable by those names. The tensors are
// DRAM interleaved bfloat16 tiles.

#include <tt-metalium/mesh/mesh_device.hpp>

#include "replay_side.hpp"

namespace command_list_symptoms {

// One program: output = input + weights. The weights are a tensor written once, here. With list_weights they are
// the slot "weights" of manifest.external; without, the manifest says nothing of them.
Recording record_add_weights(tt::tt_metal::distributed::MeshDevice& device, bool list_weights);

// Two programs, the second reading what the first wrote to an intermediate tensor. The intermediate is freed before
// this returns, and is manifest.scratch[0]. It is the first tensor allocated, so the lowest in DRAM.
Recording record_chain(tt::tt_metal::distributed::MeshDevice& device);

}  // namespace command_list_symptoms
