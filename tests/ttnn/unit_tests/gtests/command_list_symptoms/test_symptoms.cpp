// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// What goes wrong today when a command list is replayed by someone who has only the command list.
//
// Every test runs twice:
//
//   AsIntended  The replay side uses the command list the way a saved one is meant to be used. It allocates tensors
//               with the normal API, patches the command list by name, replays it and reads the result. It knows
//               nothing about the recording but the names and specs of the inputs and outputs. These tests FAIL
//               today. Each failure is a symptom of something a command list cannot yet do or report.
//   Workaround  The same replay, made to pass with knowledge taken from the recording: raw device addresses, the
//               bytes of tensors the command list reads, the memory it uses for intermediates. A saved command list
//               carries none of that today. These tests pass.
//
// The device. A saved command list is replayed on a device that holds nothing of the recording, and which the replay
// side has to itself. One process cannot close the device and keep the command list, so the tests stand in for that:
// after recording, every tensor of the record side is freed and its memory overwritten (on_fresh_device(),
// replay_side.hpp). What the command list itself keeps allocated is not overwritten, so a symptom that needs that
// cannot be shown here: a tensor an op allocated for its own use, such as the pad value of ttnn::pad.
//
// Where an AsIntended test is handed a recorded address all the same, its comment says so and why.
//
// Run one mode with --gtest_filter='*AsIntended' or '*Workaround'. Each test reports the addresses involved as
// properties in --gtest_output=xml.

#include <gtest/gtest.h>

#include <cstdio>
#include <exception>
#include <optional>
#include <string>
#include <utility>

#include "tests/tt_metal/tt_metal/common/multi_device_fixture.hpp"

#include "record_metal.hpp"
#include "record_ttnn.hpp"
#include "replay_side.hpp"

namespace command_list_symptoms {
namespace {

enum class Use { AsIntended, Workaround };

class CommandListSymptoms : public tt::tt_metal::MeshDeviceFixtureBase, public ::testing::WithParamInterface<Use> {
protected:
    // Each test opens its own single device, so each starts from the same allocator state. A trace region keeps the
    // command lists' command buffers out of the DRAM the tensors are allocated from.
    CommandListSymptoms() :
        MeshDeviceFixtureBase(Config{.mesh_shape = MeshShape{1, 1}, .num_cqs = 1, .trace_region_size = (64 << 20)}) {}

    void SetUp() override {
        MeshDeviceFixtureBase::SetUp();
        if (!IsSkipped()) {
            allocation_log_.emplace();
        }
    }

    void TearDown() override {
        allocation_log_.reset();
        MeshDeviceFixtureBase::TearDown();
    }

    bool as_intended() const { return GetParam() == Use::AsIntended; }

    ReplaySession on_fresh_device(Recording recording) {
        return command_list_symptoms::on_fresh_device(std::move(recording), *allocation_log_);
    }

    // A tensor for the replay side, with the spec of `like`.
    //   AsIntended: allocated the normal way.
    //   Workaround: kept clear of every address the recording used, which the manifest gives away.
    Slot allocate(ReplaySession& session, const Slot& like) {
        return as_intended() ? session.allocate(like) : session.allocate_clear_of_recording(like);
    }

private:
    std::optional<AllocationLog> allocation_log_;
};

INSTANTIATE_TEST_SUITE_P(
    Use, CommandListSymptoms, ::testing::Values(Use::AsIntended, Use::Workaround), [](const auto& info) {
        return std::string(info.param == Use::AsIntended ? "AsIntended" : "Workaround");
    });

Bytes sentinel_for(const Slot& slot) { return Bytes(slot.spec.compute_packed_buffer_size_bytes(), kSentinel); }

std::string hex(tt::tt_metal::DeviceAddr address) {
    char text[32];
    std::snprintf(text, sizeof(text), "0x%llx", static_cast<unsigned long long>(address));
    return text;
}

// Replays once and fails, without throwing, if the replay is refused.
void replay(ReplaySession& session) {
    try {
        session.replay();
    } catch (const std::exception& e) {
        FAIL() << "the replay was refused: " << e.what();
    }
}

// The Workaround of the TTNN tests: every case is replayed with its input written to the raw address the recording
// had, which nothing owns, and its output read from the recorded address. The output gets a sentinel first, and the
// input goes last because an output can lie on an input.
void replay_at_recorded_addresses(ReplaySession& session) {
    const Slot input = session.slot("input");
    const Slot output = session.slot("output");
    for (size_t i = 0; i < session.cases.size(); ++i) {
        const Case& test_case = session.cases[i];
        session.write(output, sentinel_for(output));
        session.write(input, test_case.inputs.at("input"));
        replay(session);
        EXPECT_TRUE(bit_exact(test_case.expected.at("output"), session.read(output))) << "case " << i;
    }
}

// Symptom: an external tensor the command list does not report gives a wrong replay.
//
// The command list adds weights to its input. The weights were written while recording. They are not part of the
// command list, and the command list cannot say that it reads them.
//   AsIntended: wrong output, no error.
//   Workaround: the weights' recorded address and bytes are kept beside the command list and written back to that
//               raw address, and the replay side keeps its own tensors off it.
TEST_P(CommandListSymptoms, WeightsAreNotInTheCommandList) {
    ReplaySession session = on_fresh_device(record_add_weights(*mesh_device_, /*list_weights=*/!as_intended()));
    const Slot input = allocate(session, session.slot("input"));
    const Slot output = allocate(session, session.slot("output"));
    session.patch("input", input);
    session.patch("output", output);

    const Case& test_case = session.cases.at(0);
    session.write(output, sentinel_for(output));
    session.write(input, test_case.inputs.at("input"));
    replay(session);
    EXPECT_TRUE(bit_exact(test_case.expected.at("output"), session.read(output)))
        << "the command list reads weights that nothing put on this device";
}

// Symptom: a host upload is not in the command list.
//
// An op uploads a mask from the host while recording. The copy is not a command of the command list.
//   AsIntended: wrong output, no error.
//   Workaround: as above, the mask's recorded address and bytes are written back first.
// Both modes use the recorded addresses of the input and output, so that this is not the symptom of NoNameToPatch.
TEST_P(CommandListSymptoms, HostUploadIsNotInTheCommandList) {
    ReplaySession session = on_fresh_device(record_masked_softmax(*mesh_device_, /*list_mask=*/!as_intended()));
    replay_at_recorded_addresses(session);
}

// Symptom: a patched input lands on a freed intermediate.
//
// The command list is two programs with an intermediate between them, which was freed after recording. The replay
// side allocates an input and an output and patches them in.
//   AsIntended: the allocator hands out the memory the command list uses for its intermediate. The replay goes
//               ahead, the command list overwrites the input while reading it, and the output is wrong.
//   Workaround: the replay side is told where the intermediate was and keeps its tensors off it.
TEST_P(CommandListSymptoms, NewInputLandsOnTheIntermediate) {
    ReplaySession session = on_fresh_device(record_chain(*mesh_device_));
    const Slot intermediate = session.manifest.scratch.at(0);
    const Slot input = allocate(session, session.slot("input"));
    const Slot output = allocate(session, session.slot("output"));
    RecordProperty("intermediate_address", hex(intermediate.address));
    RecordProperty("input_address", hex(input.address));
    RecordProperty("output_address", hex(output.address));
    session.patch("input", input);
    session.patch("output", output);

    const Case& test_case = session.cases.at(0);
    session.write(output, sentinel_for(output));
    session.write(input, test_case.inputs.at("input"));
    replay(session);
    EXPECT_TRUE(bit_exact(test_case.expected.at("output"), session.read(output)))
        << "input at " << hex(input.address) << ", output at " << hex(output.address)
        << ", the command list's intermediate at " << hex(intermediate.address);
}

// Symptom: a new tensor lands on a freed intermediate.
//
// Between two replays the replay side allocates a tensor of its own and fills it.
//   AsIntended: the tensor lands on the command list's intermediate and the second replay overwrites it. The replay
//               itself is right.
//   Workaround: as above, the replay side is told where the intermediate was.
// Both modes use the recorded addresses of the input and output, so that this is not the symptom above.
TEST_P(CommandListSymptoms, OwnTensorIsOverwritten) {
    ReplaySession session = on_fresh_device(record_chain(*mesh_device_));
    const Slot intermediate = session.manifest.scratch.at(0);
    const Slot input = session.slot("input");
    const Slot output = session.slot("output");

    session.write(output, sentinel_for(output));
    session.write(input, session.cases.at(0).inputs.at("input"));
    replay(session);
    ASSERT_TRUE(bit_exact(session.cases.at(0).expected.at("output"), session.read(output))) << "the first replay";

    const Slot mine = allocate(session, Slot{"mine", intermediate.spec, 0});
    RecordProperty("intermediate_address", hex(intermediate.address));
    RecordProperty("own_tensor_address", hex(mine.address));
    const Bytes contents = random_bfloat16_bytes(mine.spec.compute_packed_buffer_size_bytes(), 77);
    session.write(mine, contents);

    session.write(output, sentinel_for(output));
    session.write(input, session.cases.at(1).inputs.at("input"));
    replay(session);
    EXPECT_TRUE(bit_exact(session.cases.at(1).expected.at("output"), session.read(output))) << "the second replay";
    EXPECT_TRUE(bit_exact(contents, session.read(mine)))
        << "the replay overwrote a tensor the replay side allocated, at " << hex(mine.address)
        << "; the command list's intermediate is at " << hex(intermediate.address);
}

// Symptom: a command list replays only at its recorded addresses.
//
// ttnn::abs, recorded as it is. TTNN ops name no command-list parameters.
//   AsIntended: the replay side allocates an input and an output and has no way to point the command list at them.
//   Workaround: the input is written to the raw address the recording had, which is free memory by now.
TEST_P(CommandListSymptoms, NoNameToPatch) {
    ReplaySession session = on_fresh_device(record_abs(*mesh_device_));
    if (!as_intended()) {
        replay_at_recorded_addresses(session);
        return;
    }
    const Slot input = allocate(session, session.slot("input"));
    const Slot output = allocate(session, session.slot("output"));
    try {
        session.patch("input", input);
        session.patch("output", output);
    } catch (const std::exception& e) {
        FAIL() << "there is no way to give the command list an input: " << e.what();
    }
    const Case& test_case = session.cases.at(0);
    session.write(output, sentinel_for(output));
    session.write(input, test_case.inputs.at("input"));
    replay(session);
    EXPECT_TRUE(bit_exact(test_case.expected.at("output"), session.read(output)));
}

// Symptom: the command list frees or overwrites its input.
//
// The recorded ops free their input once they have read it, and a later op's output takes that address. So the
// command list treats the input's address as memory it may write.
//   AsIntended: the replay side allocates the input the normal way and keeps it, as it would any tensor of its own.
//               With the device to itself the tensor lands where the recording had it, which is the only reason the
//               command list finds it: the test stops if it does not. The replay then writes its output over the
//               input tensor, which the replay side still holds.
//   Workaround: the input is written to the raw recorded address and nothing owns it.
TEST_P(CommandListSymptoms, InputIsOverwrittenByTheCommandList) {
    ReplaySession session = on_fresh_device(record_consumes_input(*mesh_device_));
    if (!as_intended()) {
        replay_at_recorded_addresses(session);
        return;
    }
    const Slot recorded = session.slot("input");
    const Slot output = session.slot("output");
    const Slot input = allocate(session, recorded);
    RecordProperty("recorded_input_address", hex(recorded.address));
    RecordProperty("input_address", hex(input.address));
    RecordProperty("output_address", hex(output.address));
    ASSERT_EQ(input.address, recorded.address)
        << "the input landed at " << hex(input.address) << ", the command list reads " << hex(recorded.address)
        << ", and it has no parameter to patch";

    const Case& test_case = session.cases.at(0);
    session.write(input, test_case.inputs.at("input"));
    replay(session);
    // The output is read at its recorded address: there is no name to patch it by either.
    EXPECT_TRUE(bit_exact(test_case.expected.at("output"), session.read(output))) << "the output";
    EXPECT_TRUE(bit_exact(test_case.inputs.at("input"), session.read(input)))
        << "the replay wrote over the input tensor, which the replay side still holds, at " << hex(input.address)
        << "; the command list's output is at " << hex(output.address);
}

}  // namespace
}  // namespace command_list_symptoms
