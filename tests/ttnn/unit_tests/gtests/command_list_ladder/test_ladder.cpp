// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The command-list ladder: rungs from one Metal program up to ResNet50 recorded through TTNN ops. Test names start
// with the rung id, so --gtest_filter selects a rung. The names do not order the run: gtest runs tests in the order
// they are registered, which within a source file is the order they are written in, and across the source files of
// this binary is the order their static initialisers run.

#include <gtest/gtest.h>

#include <string>
#include <utility>

#include "ladder_fixture.hpp"
#include "record_metal.hpp"
#include "replay_metal.hpp"
#include "seam.hpp"

namespace command_list_ladder {
namespace {

// The one instantiation of the suite: every rung runs once per transport.
INSTANTIATE_TEST_SUITE_P(
    Transports,
    CommandListLadder,
    ::testing::Values(Transport::InProcess, Transport::Teardown, Transport::ScrubRestore, Transport::Disk),
    [](const ::testing::TestParamInfo<Transport>& info) { return std::string(to_string(info.param)); });

TEST_P(CommandListLadder, M1_ReaderAbsWriter) {
    ReplaySession session = cross_seam(record_M1(*mesh_device_), GetParam(), allocation_log());
    replay_M1(session);
}

TEST_P(CommandListLadder, M2_MultiNodePerNodeArgs) {
    ReplaySession session = cross_seam(record_M2(*mesh_device_), GetParam(), allocation_log());
    replay_M2(session);
}

TEST_P(CommandListLadder, M3_ChainThroughFreedIntermediate) {
    ReplaySession session = cross_seam(record_M3(*mesh_device_), GetParam(), allocation_log());
    replay_M3(session);
}

// Hazard: asserts what happens today to a tensor allocated onto the list's freed intermediate.
TEST_P(CommandListLadder, M3_BystanderOnFreedIntermediate) {
    ReplaySession session = cross_seam(record_M3(*mesh_device_), GetParam(), allocation_log());
    replay_M3_bystander(session);
}

TEST_P(CommandListLadder, M4_ConstantOperand) {
    ReplaySession session = cross_seam(record_M4(*mesh_device_), GetParam(), allocation_log());
    replay_M4(session);
}

// The control for M4 under ScrubRestore: without the weights in manifest.persistent, the replay must go wrong.
TEST_P(CommandListLadder, M4_UnlistedConstantIsScrubbed) {
    if (GetParam() != Transport::ScrubRestore) {
        GTEST_SKIP() << "Only ScrubRestore overwrites what the manifest does not list";
    }
    ReplaySession session = cross_seam(record_M4(*mesh_device_, /*list_weights=*/false), GetParam(), allocation_log());
    replay_M4_unlisted(session);
}

TEST_P(CommandListLadder, M5_SameProgramAddedTwice) {
    ReplaySession session = cross_seam(record_M5(*mesh_device_), GetParam(), allocation_log());
    replay_M5(session);
}

TEST_P(CommandListLadder, M6_L1ShardedTensorAccessor) {
    ReplaySession session = cross_seam(record_M6(*mesh_device_), GetParam(), allocation_log());
    replay_M6(session);
}

TEST_P(CommandListLadder, M6_L1ShardedBorrowedDfb) {
    ReplaySession session = cross_seam(record_M6_borrowed(*mesh_device_), GetParam(), allocation_log());
    replay_M6_borrowed(session);
}

TEST_P(CommandListLadder, M6_L1ShardedBorrowedDfbPatched) {
    expect_known_gap("backs borrowed-memory DFB", [&] {
        ReplaySession session =
            cross_seam(record_M6_borrowed(*mesh_device_, /*patchable=*/true), GetParam(), allocation_log());
        replay_M6(session);
    });
}

TEST_P(CommandListLadder, M7_DistinctPrograms_04) {
    ReplaySession session = cross_seam(record_M7(*mesh_device_, 4), GetParam(), allocation_log());
    replay_M7(session);
}

TEST_P(CommandListLadder, M7_DistinctPrograms_16) {
    ReplaySession session = cross_seam(record_M7(*mesh_device_, 16), GetParam(), allocation_log());
    replay_M7(session);
}

TEST_P(CommandListLadder, M7_DistinctPrograms_80) {
    ReplaySession session = cross_seam(record_M7(*mesh_device_, 80), GetParam(), allocation_log());
    replay_M7(session);
}

// Checks the suite's own allocate_like(), not the command list: see replay_metal.hpp.
TEST_P(CommandListLadder, M8_PatchedTensorKeepsOffFreedIntermediate) {
    ReplaySession session = cross_seam(record_M8(*mesh_device_), GetParam(), allocation_log());
    replay_M8(session);
}

// Disabled: today the checked replay accepts the aliased input with a warning, and the output is silently wrong.
// TODO: needs a hardware run. Nothing reports this hazard closing while the test is disabled. Enable it as a pin of
// today's behaviour, as M3_BystanderOnFreedIntermediate is: expect enqueue() not to throw and the output to differ
// from the expected one, and fail with "hazard closed" otherwise; make its landing precondition a failure too. Not
// done unrun, because it rests on the wrong output being wrong on every run.
TEST_P(CommandListLadder, DISABLED_M8_PatchedTensorOnFreedIntermediate) {
    ReplaySession session = cross_seam(record_M8(*mesh_device_), GetParam(), allocation_log());
    replay_M8_aliased(session);
}

}  // namespace
}  // namespace command_list_ladder
