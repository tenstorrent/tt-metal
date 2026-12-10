// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The first TTNN rungs of the command-list ladder: lists recorded from TTNN ops by
// ttnn::command_list::CommandListBuilder. The suite is instantiated once, in test_ladder.cpp, and every rung runs once
// per transport.

#include <gtest/gtest.h>

#include <cstddef>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/mesh/allocator.hpp>

#include "ladder_fixture.hpp"
#include "record_ttnn.hpp"
#include "replay_ttnn.hpp"
#include "seam.hpp"

namespace command_list_ladder {
namespace {

TEST_P(CommandListLadder, T1_Abs) {
    ReplaySession session = cross_seam(record_T1(*mesh_device_), GetParam(), allocation_log());
    replay_refill(session);
}

// ttnn::abs maps no command-list parameters, so binding its input reaches no program: the bind only logs a warning,
// and the list it leaves has no parameter to patch.
TEST_P(CommandListLadder, T1_AbsOwnInputIsNotPatchable) {
    expect_known_gap("Unknown TTNN command-list parameter 'input'", [&] {
        ReplaySession session = cross_seam(record_T1_native_bind(*mesh_device_), GetParam(), allocation_log());
        replay_T1_native_bind(session);
    });
}

TEST_P(CommandListLadder, T2_IngressAbsEgress) {
    ReplaySession session = cross_seam(record_T2(*mesh_device_), GetParam(), allocation_log());
    replay_T2(session);
}

TEST_P(CommandListLadder, T3_CacheHitCold) {
    ReplaySession session = cross_seam(record_T3(*mesh_device_, Cache::Cold), GetParam(), allocation_log());
    replay_refill(session);
}

TEST_P(CommandListLadder, T3_CacheHitWarm) {
    ReplaySession session = cross_seam(record_T3(*mesh_device_, Cache::Warm), GetParam(), allocation_log());
    replay_refill(session);
}

TEST_P(CommandListLadder, T4_ChainWithFreedIntermediates) {
    ReplaySession session = cross_seam(record_T4(*mesh_device_), GetParam(), allocation_log());
    replay_refill(session);
}

// Under ScrubRestore the mask's memory is overwritten and only the manifest brings it back.
TEST_P(CommandListLadder, T5a_HostUploadWhileRecording) {
    ReplaySession session = cross_seam(record_T5a(*mesh_device_), GetParam(), allocation_log());
    ASSERT_EQ(session.manifest.persistent.size(), 1u);
    replay_refill(session);
}

// The control for T5a under ScrubRestore: without the mask in manifest.persistent, the replay must go wrong.
TEST_P(CommandListLadder, T5a_UnlistedMaskIsScrubbed) {
    if (GetParam() != Transport::ScrubRestore) {
        GTEST_SKIP() << "Only ScrubRestore overwrites what the manifest does not list";
    }
    ReplaySession session = cross_seam(record_T5a(*mesh_device_, Mask::Unlisted), GetParam(), allocation_log());
    ASSERT_TRUE(session.manifest.persistent.empty());
    replay_unlisted(session);
}

// The control for the sweep of ScrubRestore: the mask is freed inside the record scope, so no owner holds it, and the
// replay must still go wrong. Under Teardown the same recording replays right, off the stale bytes.
TEST_P(CommandListLadder, T5a_FreedMaskIsSwept) {
    if (GetParam() == Transport::InProcess) {
        GTEST_SKIP() << "Teardown and ScrubRestore are the two sides of this control";
    }
    ReplaySession session = cross_seam(record_T5a(*mesh_device_, Mask::Freed), GetParam(), allocation_log());
    ASSERT_TRUE(session.manifest.persistent.empty());
    if (GetParam() == Transport::Teardown) {
        replay_refill(session);
    } else {
        replay_unlisted(session);
    }
}

// This passes under ScrubRestore only because the list keeps the pad-value tensor allocated, so the transport never
// overwrites it. See the disabled test below.
TEST_P(CommandListLadder, T5b_OpOwnedState) {
    ReplaySession session = cross_seam(record_T5b(*mesh_device_), GetParam(), allocation_log());
    replay_refill(session);
}

// Disabled because it states an API that does not exist rather than probing an error. A list holds the tensors its
// ops' factories allocated as ttnn::command_list::detail::CmdListOpOwnedResources, a vector of
// std::shared_ptr<const void>, and has no accessor for them. A serialised list needs their specs, addresses and
// bytes, so the manifest's persistent state should be able to list them: something like
//     std::vector<std::reference_wrapper<const tt::tt_metal::MeshTensor>> CommandList::op_owned_tensors() const
// Until then, the L1 a list still holds after a teardown is state that no manifest accounts for.
TEST_P(CommandListLadder, DISABLED_T5b_OpOwnedStateIsListedInTheManifest) {
    ReplaySession session = cross_seam(record_T5b(*mesh_device_), Transport::Teardown, allocation_log());
    size_t listed_l1_bytes = 0;
    for (const Slot& slot : session.manifest.persistent) {
        if (slot.spec.memory_config().buffer_type() == tt::tt_metal::BufferType::L1) {
            listed_l1_bytes += slot.spec.compute_packed_buffer_size_bytes();
        }
    }
    const size_t held_l1_bytes =
        mesh_device_->allocator()->get_statistics(tt::tt_metal::BufferType::L1).total_allocated_bytes;
    EXPECT_GT(held_l1_bytes, 0u) << "ttnn::pad was expected to own an L1 tensor that the list keeps allocated";
    EXPECT_GE(listed_l1_bytes, held_l1_bytes)
        << "the list holds " << held_l1_bytes << " bytes of L1 that it reads on replay, and the manifest lists "
        << listed_l1_bytes << " of them: there is no API to enumerate a list's op-owned tensors";
}

TEST_P(CommandListLadder, T6_TilizeAbsUntilize) {
    ReplaySession session = cross_seam(record_T6_tilize_untilize(*mesh_device_), GetParam(), allocation_log());
    replay_refill(session);
}

// ttnn::untilize sends an interleaved bfloat16 tensor to its codegen program, which is built from a ProgramDescriptor.
// Recording takes ProgramSpec programs only.
// TODO: needs an n150 log. The substring names no op, so any op of this chain that failed to record would read as
// this gap. Put the op's name in front, copied from the skip message of a run.
TEST_P(CommandListLadder, T6_UntilizeDefaultRouteIsNotRecordable) {
    expect_known_gap("cannot be recorded into a command list", [&] {
        ReplaySession session =
            cross_seam(record_T6_untilize_default_route(*mesh_device_), GetParam(), allocation_log());
        replay_refill(session);
    });
}

TEST_P(CommandListLadder, T6_ShardReluReshardUnshard) {
    ReplaySession session = cross_seam(record_T6_sharding(*mesh_device_), GetParam(), allocation_log());
    replay_refill(session);
}

TEST_P(CommandListLadder, T6_ReshapeView) {
    ReplaySession session = cross_seam(record_T6_reshape_view(*mesh_device_), GetParam(), allocation_log());
    replay_refill(session);
}

}  // namespace
}  // namespace command_list_ladder
