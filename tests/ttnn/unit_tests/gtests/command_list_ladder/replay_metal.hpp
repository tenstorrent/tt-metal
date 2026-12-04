// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The replay halves of the Metal rungs. Built into the replay library, which does not link TTNN.

#include "seam.hpp"

namespace command_list_ladder {

void replay_M1(ReplaySession& session);

// M2 to M7 replay two cases at the recorded addresses, then patch the slots named here to fresh tensors and replay a
// third. Before every replay the outputs and the scratch hold a sentinel.
void replay_M2(ReplaySession& session);           // patches "input" and "output"
void replay_M3(ReplaySession& session);           // patches "input" and "output"
void replay_M4(ReplaySession& session);           // patches "input" and "output", never "weights"
void replay_M5(ReplaySession& session);           // patches "input1" and "output1" only
void replay_M6(ReplaySession& session);           // patches "input" and "output"
void replay_M6_borrowed(ReplaySession& session);  // patches nothing
void replay_M7(ReplaySession& session);           // patches "input" and "output"

// M3's hazard: a tensor allocated after the seam lands on the freed intermediate. The replay is correct, the checked
// replay accepts it, and the tensor is overwritten. Fails if the tensor lands elsewhere.
void replay_M3_bystander(ReplaySession& session);

// M4's control, for a recording whose manifest leaves the weights out: the replay must not match.
void replay_M4_unlisted(ReplaySession& session);

// M8: "input" is patched to a tensor allocated after recording. The allocator would put it on the freed intermediate;
// allocate_like() must not. Fails, after the replay, if the allocator did not show that. What this checks is the
// suite's own helper, allocate_like(), which every patching Metal rung relies on: the command list has no part in
// keeping the tensor off the intermediate. replay_M8_aliased shows what the list does without the helper.
void replay_M8(ReplaySession& session);

// M8 without the guard: "input" is patched to a tensor that is on the freed intermediate, so the first program reads
// what it is overwriting. Passes if the checked replay refuses, or if the output is right all the same. Today neither
// happens, so its test is disabled.
void replay_M8_aliased(ReplaySession& session);

}  // namespace command_list_ladder
