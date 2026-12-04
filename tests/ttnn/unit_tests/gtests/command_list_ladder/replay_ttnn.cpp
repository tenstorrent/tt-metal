// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "replay_ttnn.hpp"

#include <gtest/gtest.h>

#include <cstddef>

namespace command_list_ladder {

namespace {

// Writes a sentinel over the case's outputs and then its inputs, replays, and compares the outputs.
//
// The inputs go last because an output may share memory with an input: an op that works in place returns its input's
// address, and a recorded chain that frees its input can put its output where the input was.
void replay_case(ReplaySession& session, size_t index) {
    const Case& test_case = session.cases.at(index);
    for (const auto& [name, expected] : test_case.expected) {
        const Bytes sentinel(expected.size(), kSentinel);
        ASSERT_TRUE(expected != sentinel) << "case " << index << " expects the sentinel in '" << name << "'";
        session.write(session.slot(name), sentinel);
    }
    for (const auto& [name, bytes] : test_case.inputs) {
        session.write(session.slot(name), bytes);
    }
    session.enqueue();
    for (const auto& [name, expected] : test_case.expected) {
        EXPECT_TRUE(bit_exact(expected, session.read(session.slot(name))))
            << "replay of case " << index << " at the recorded addresses, output '" << name << "'";
    }
}

}  // namespace

void replay_refill(ReplaySession& session) {
    ASSERT_GE(session.cases.size(), 2u);
    for (const Case& test_case : session.cases) {
        ASSERT_FALSE(test_case.expected.empty());
    }
    ASSERT_TRUE(session.cases[0].expected != session.cases[1].expected) << "the cases cannot tell replays apart";
    for (size_t i = 0; i < session.cases.size(); ++i) {
        replay_case(session, i);
        if (::testing::Test::HasFatalFailure()) {
            return;
        }
    }
}

void replay_unlisted(ReplaySession& session) {
    ASSERT_GE(session.cases.size(), 1u);
    const Case& test_case = session.cases[0];
    ASSERT_FALSE(test_case.expected.empty());
    for (const auto& [name, expected] : test_case.expected) {
        session.write(session.slot(name), Bytes(expected.size(), kSentinel));
    }
    for (const auto& [name, bytes] : test_case.inputs) {
        session.write(session.slot(name), bytes);
    }
    session.enqueue();
    for (const auto& [name, expected] : test_case.expected) {
        const Bytes actual = session.read(session.slot(name));
        EXPECT_FALSE(bit_exact(expected, actual))
            << "output '" << name << "' is right although nothing restored the unlisted tensor the list reads";
        // A replay that did not run would also leave something other than the expected output.
        EXPECT_FALSE(bit_exact(Bytes(expected.size(), kSentinel), actual))
            << "the replay did not write output '" << name << "'";
    }
}

void replay_T1_native_bind(ReplaySession& session) {
    ASSERT_GE(session.cases.size(), 1u);
    replay_case(session, 0);
    session.patch("input", session.slot("input"));
}

void replay_T2(ReplaySession& session) {
    ASSERT_EQ(session.cases.size(), 3u);
    const Slot input = session.slot("input");
    const Slot output = session.slot("output");
    const Slot input_spare = session.slot("input_spare");
    const Slot output_spare = session.slot("output_spare");
    const Bytes sentinel(session.cases[0].expected.at("output").size(), kSentinel);

    // Replay twice at the recorded addresses, with different data each time.
    for (size_t i = 0; i < 2; ++i) {
        const Case& test_case = session.cases[i];
        ASSERT_TRUE(test_case.expected.at("output") != test_case.inputs.at("input"))
            << "case " << i << " cannot tell the chain from a copy";
        ASSERT_TRUE(test_case.expected.at("output") != sentinel) << "case " << i << " expects the sentinel";
        session.write(input, test_case.inputs.at("input"));
        session.write(output, sentinel);
        session.enqueue();
        EXPECT_TRUE(bit_exact(test_case.expected.at("output"), session.read(output)))
            << "replay " << i << " at the recorded addresses";
    }

    // Patch both ends to the spares. The old input holds other data and the old output a sentinel, so a replay that
    // still uses either address shows.
    session.patch("input", input_spare);
    session.patch("output", output_spare);

    const Case& test_case = session.cases[2];
    ASSERT_TRUE(test_case.expected.at("output") != sentinel) << "case 2 expects the sentinel";
    session.write(input, session.cases[0].inputs.at("input"));
    session.write(input_spare, test_case.inputs.at("input"));
    session.write(output, sentinel);
    session.write(output_spare, sentinel);
    session.enqueue();
    EXPECT_TRUE(bit_exact(test_case.expected.at("output"), session.read(output_spare)))
        << "replay after patching input and output";
    EXPECT_TRUE(bit_exact(sentinel, session.read(output))) << "the old output after patching it away";
}

}  // namespace command_list_ladder
