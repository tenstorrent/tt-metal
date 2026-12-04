// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The replay halves of the TTNN rungs. Built into the replay library, which does not link TTNN: nothing here can
// tell which layer built the list.

#include "seam.hpp"

namespace command_list_ladder {

// For rungs that patch nothing. Replays once per case at the recorded addresses: writes the case's inputs, fills
// every output with a sentinel, replays and compares every output.
void replay_refill(ReplaySession& session);

// The control of a rung under ScrubRestore, for a recording whose manifest leaves out a tensor the list reads: one
// replay of case 0 at the recorded addresses, which must write its outputs and must not match.
void replay_unlisted(ReplaySession& session);

// T1 probe: one replay at the recorded addresses, then patches "input", which throws if the list has no such
// parameter.
void replay_T1_native_bind(ReplaySession& session);

// T2, and any recording with patchable "input" and "output" and the slots "input_spare" and "output_spare": two
// replays at the recorded addresses, then one with both patched to the spares.
void replay_T2(ReplaySession& session);

}  // namespace command_list_ladder
