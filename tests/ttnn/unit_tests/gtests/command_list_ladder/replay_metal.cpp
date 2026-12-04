// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "replay_metal.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <string>
#include <vector>

#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

namespace command_list_ladder {

using tt::tt_metal::MeshTensor;

namespace {

Bytes sentinel_for(const Slot& slot) { return Bytes(slot.spec.compute_packed_buffer_size_bytes(), kSentinel); }

// One replay, with the list's inputs, outputs and scratch at `where`. Writes the case's inputs, and a sentinel to the
// outputs and the scratch, so that a program that did not run leaves the sentinel for the next one. Then replays and
// compares every output.
//
// The sentinels go last, so this is only for recordings whose inputs share no memory with an output or the scratch.
// That holds for every Metal rung: each allocates its inputs apart. The TTNN replay_case() (replay_ttnn.cpp) writes
// in the other order because its outputs can lie on its inputs; a Metal rung that works in place needs that order.
// TODO: the two helpers, and the patch sequences of replay_M1, replay_then_patch and replay_T2, should become one of
// each, with the TTNN write order. Left alone because it reorders device writes and has not been run since.
void replay_case(ReplaySession& session, const Manifest& where, const Case& test_case, const std::string& what) {
    for (const Slot& slot : where.outputs) {
        ASSERT_TRUE(test_case.expected.at(slot.name) != sentinel_for(slot))
            << what << ": the case expects the sentinel in slot " << slot.name;
    }
    for (const Slot& slot : where.inputs) {
        session.write(slot, test_case.inputs.at(slot.name));
    }
    for (const auto* slots : {&where.outputs, &where.scratch}) {
        for (const Slot& slot : *slots) {
            session.write(slot, sentinel_for(slot));
        }
    }
    session.enqueue();
    for (const Slot& slot : where.outputs) {
        EXPECT_TRUE(bit_exact(test_case.expected.at(slot.name), session.read(slot))) << what << ": slot " << slot.name;
    }
}

// Replays the first two cases at the recorded addresses. Then patches the input and output slots named in `patched`
// to fresh tensors and replays the third.
void replay_then_patch(ReplaySession& session, const std::vector<std::string>& patched) {
    ASSERT_EQ(session.cases.size(), 3u);
    for (size_t i = 0; i < 2; ++i) {
        replay_case(
            session, session.manifest, session.cases[i], "replay " + std::to_string(i) + " at the recorded addresses");
    }
    if (patched.empty()) {
        return;
    }

    // An input that is patched away keeps the second case's data, and an output that is patched away gets a
    // sentinel, so a replay that still uses either address shows.
    Manifest current = session.manifest;
    std::vector<Slot> old_outputs;
    size_t num_patched = 0;
    for (auto* slots : {&current.inputs, &current.outputs}) {
        for (Slot& slot : *slots) {
            if (std::find(patched.begin(), patched.end(), slot.name) == patched.end()) {
                continue;
            }
            if (slots == &current.outputs) {
                old_outputs.push_back(slot);
            }
            slot = session.allocate_like(slot);
            session.patch(slot.name, slot);
            ++num_patched;
        }
    }
    ASSERT_EQ(num_patched, patched.size()) << "a slot to patch is not an input or output of the manifest";
    for (const Slot& slot : old_outputs) {
        session.write(slot, sentinel_for(slot));
    }
    replay_case(session, current, session.cases[2], "replay after patching");
    for (const Slot& slot : old_outputs) {
        EXPECT_TRUE(bit_exact(sentinel_for(slot), session.read(slot)))
            << "the old " << slot.name << " after patching it away";
    }
}

}  // namespace

void replay_M1(ReplaySession& session) {
    ASSERT_EQ(session.cases.size(), 3u);
    const Slot input = session.slot("input");
    const Slot output = session.slot("output");
    const Bytes sentinel(session.cases[0].expected.at("output").size(), kSentinel);

    // Replay twice at the recorded addresses, with different data each time.
    for (size_t i = 0; i < 2; ++i) {
        const Case& test_case = session.cases[i];
        ASSERT_TRUE(test_case.expected.at("output") != test_case.inputs.at("input"))
            << "case " << i << " cannot tell abs from a copy";
        session.write(input, test_case.inputs.at("input"));
        session.write(output, sentinel);
        session.enqueue();
        EXPECT_TRUE(bit_exact(test_case.expected.at("output"), session.read(output)))
            << "replay " << i << " at the recorded addresses";
    }

    // Patch both tensors to fresh ones. The old input holds other data and the old output a sentinel, so a replay
    // that still uses either address shows.
    const Slot new_input = session.allocate_like(input);
    const Slot new_output = session.allocate_like(output);
    session.patch("input", new_input);
    session.patch("output", new_output);

    const Case& test_case = session.cases[2];
    session.write(input, session.cases[0].inputs.at("input"));
    session.write(new_input, test_case.inputs.at("input"));
    session.write(output, sentinel);
    session.write(new_output, sentinel);
    session.enqueue();
    EXPECT_TRUE(bit_exact(test_case.expected.at("output"), session.read(new_output)))
        << "replay after patching input and output";
    EXPECT_TRUE(bit_exact(sentinel, session.read(output))) << "the old output after patching it away";
}

void replay_M2(ReplaySession& session) { replay_then_patch(session, {"input", "output"}); }

void replay_M3(ReplaySession& session) { replay_then_patch(session, {"input", "output"}); }

void replay_M3_bystander(ReplaySession& session) {
    ASSERT_EQ(session.cases.size(), 3u);
    ASSERT_EQ(session.manifest.scratch.size(), 1u);
    const Slot intermediate = session.manifest.scratch[0];
    replay_case(session, session.manifest, session.cases[0], "replay before the bystander is allocated");

    const MeshTensor bystander =
        MeshTensor::allocate_on_device(*session.list->command_queue().device(), intermediate.spec);
    // Not a skip: a skip here would read as one more known gap while the rung had stopped testing anything. Every
    // test opens a fresh device, so where this lands is fixed for a given allocator.
    if (bystander.address() != intermediate.address) {
        FAIL() << "The bystander did not land on the freed intermediate, so this rung tests nothing: the allocator "
                  "no longer hands out the lowest free block first";
    }

    // The scratch is now the bystander, and replay_case() fills it with the sentinel. Today the checked replay only
    // warns about a live allocation that fills a recorded range exactly, the first program overwrites the bystander,
    // and the output is still right because the list writes the intermediate before it reads it.
    replay_case(session, session.manifest, session.cases[1], "replay over the bystander");
    EXPECT_FALSE(bit_exact(sentinel_for(intermediate), session.read(slot_of("bystander", bystander))))
        << "the replay no longer overwrites a tensor that sits on its freed intermediate";
}

void replay_M4(ReplaySession& session) {
    ASSERT_EQ(session.manifest.persistent.size(), 1u);
    replay_then_patch(session, {"input", "output"});
}

void replay_M4_unlisted(ReplaySession& session) {
    ASSERT_TRUE(session.manifest.persistent.empty());
    ASSERT_EQ(session.cases.size(), 3u);
    const Case& test_case = session.cases[0];
    const Slot input = session.slot("input");
    const Slot output = session.slot("output");
    session.write(input, test_case.inputs.at("input"));
    session.write(output, sentinel_for(output));
    session.enqueue();
    const Bytes actual = session.read(output);
    EXPECT_FALSE(bit_exact(test_case.expected.at("output"), actual))
        << "the replay is right although nothing restored the weights it reads";
    // A replay that did not run would also leave something other than the expected output.
    EXPECT_FALSE(bit_exact(sentinel_for(output), actual)) << "the replay did not write its output";
}

void replay_M5(ReplaySession& session) { replay_then_patch(session, {"input1", "output1"}); }

void replay_M6(ReplaySession& session) { replay_then_patch(session, {"input", "output"}); }

void replay_M6_borrowed(ReplaySession& session) { replay_then_patch(session, {}); }

void replay_M7(ReplaySession& session) { replay_then_patch(session, {"input", "output"}); }

void replay_M8(ReplaySession& session) {
    ASSERT_EQ(session.cases.size(), 3u);
    ASSERT_EQ(session.manifest.scratch.size(), 1u);
    const Slot intermediate = session.manifest.scratch[0];
    replay_case(session, session.manifest, session.cases[0], "replay at the recorded addresses");

    // Where the allocator puts the next tensor of the input's spec, if nothing stops it.
    bool lands_on_intermediate = false;
    {
        const MeshTensor probe =
            MeshTensor::allocate_on_device(*session.list->command_queue().device(), intermediate.spec);
        lands_on_intermediate = probe.address() == intermediate.address;
    }

    Manifest current = session.manifest;
    current.inputs[0] = session.allocate_like(current.inputs[0]);
    EXPECT_NE(current.inputs[0].address, intermediate.address) << "allocate_like() handed out the list's scratch";
    session.patch("input", current.inputs[0]);
    replay_case(session, current, session.cases[2], "replay after patching input");

    // Not a skip, for the reason given in replay_M3_bystander().
    if (!lands_on_intermediate) {
        FAIL() << "The allocator did not hand out the freed intermediate: allocate_like() had nothing to avoid, so "
                  "this rung tests nothing";
    }
}

void replay_M8_aliased(ReplaySession& session) {
    ASSERT_EQ(session.cases.size(), 3u);
    ASSERT_EQ(session.manifest.scratch.size(), 1u);
    const Slot intermediate = session.manifest.scratch[0];
    const Slot output = session.slot("output");
    replay_case(session, session.manifest, session.cases[0], "replay at the recorded addresses");

    const MeshTensor aliased =
        MeshTensor::allocate_on_device(*session.list->command_queue().device(), intermediate.spec);
    if (aliased.address() != intermediate.address) {
        GTEST_SKIP() << "The new input did not land on the freed intermediate";
    }
    const Slot aliased_input = slot_of("input", aliased);
    session.patch("input", aliased_input);

    const Case& test_case = session.cases[2];
    session.write(output, sentinel_for(output));
    session.write(aliased_input, test_case.inputs.at("input"));
    try {
        session.enqueue();
    } catch (const std::exception&) {
        // The checked replay refused the list.
        return;
    }
    EXPECT_TRUE(bit_exact(test_case.expected.at("output"), session.read(output)))
        << "the checked replay accepted an input that is on the list's own intermediate";
}

}  // namespace command_list_ladder
