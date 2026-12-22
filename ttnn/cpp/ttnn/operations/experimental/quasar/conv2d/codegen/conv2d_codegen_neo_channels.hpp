// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Regime NEO_CHANNELS of the codegen conv2d: the wave decision of a NeoChannelsPlan's program on the device. Its
// clusters go where the base placement puts them (plan_cores: shard-local where the input's shards allow it; each N
// group on grid rows of its own where the plan has several), its output and host input as the base plan's
// (output_memory_config, host_input_memory_config: the shards on N group 0's clusters). The program itself is
// Conv2dCodegenNeoChannelsProgramFactory (conv2d_codegen_program_factory.hpp).

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_plan.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

// Whether the NeoChannelsPlan's weight wave is the streamed head-first one on the device: its group, with the idle
// cores that close it into its box, is one rectangle and the slice fits the wave's packed words (Plan::head_wave).
bool neo_channels_head_wave(const Plan& plan, tt::tt_metal::distributed::MeshDevice& device);

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
