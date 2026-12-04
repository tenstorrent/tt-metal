// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The ResNet50 rungs of the command-list ladder, T7 to T18: pieces of the C++ ResNet50 of resnet50_cpp.hpp recorded
// by ttnn::command_list::CommandListBuilder and replayed across the seam. record_resnet.hpp says how.
//
// Names. A test is Transports/CommandListLadderResnet.<rung>_<piece>_<op set>/<transport>, so a filter such as
//     --gtest_filter='*T14_BottleneckIdentity_Quasar/Teardown'
// selects one rung on one op set under one transport. Every test opens its own device and records once, so each can
// run in a process of its own.
//
// Op sets. The Stable op set records up to its first program that is not built from a ProgramSpec, so from T10 on a
// Stable test is a probe of that gap. A Quasar test expects the piece to record and to replay bit-exactly, with one
// exception: the global average pool of the head. So the head and the whole model are probes on Quasar too, and the
// rungs "HeadAfterPool" and "Resnet50Body" record what lies on either side of the pool. A probe runs under InProcess
// only, because the gap is in the record half and the transports do not reach it. Its skip message starts with the
// op that could not be recorded.
//
// What a pass means. Bit-exact replay under each transport. Not that the manifest is enough to replay the list from
// disk: the lists keep op-owned device state that no manifest lists, and ScrubRestore overwrites only what the record
// half allocated and no longer holds (seam.hpp, Transport).
//
// Hangs. Each test sets an operation timeout unless one is already set. The timeout is a runtime option of the
// MetalEnv, not of the device, so it stays set for later tests for as long as they share that MetalEnv; the tests in
// front of the first ResNet test in a whole-binary run (M1 to M8, T1 to T6) run without one unless
// TT_METAL_OPERATION_TIMEOUT_SECONDS is set.
// TODO: needs a hardware run. Set it in CommandListLadder::SetUp instead, so the Metal rungs' hand-written kernels are
// covered too.
//
// Quasar convolutions. The Quasar conv2d reads TT_METAL_QSR_CONV_SPLIT_PROGRAM from the environment: unset, a
// convolution is one fused program; set, it is split into two. These tests leave it as they find it, so with it set
// the Quasar rungs from T13 up record a different set of programs. The n150 results reported for this suite did not
// note the variable and are taken to be the unset case. Each test now records which it saw as the property
// "qsr_conv_split_program".
//
// Cost on an n150 with the kernels already compiled: T7 to T16 (layer 1) were measured at 1 to 5 s a test. The
// later layers and the model body ran and passed, but were not timed; they prepare more weights on the host first.
// ScrubRestore adds a read and a write of the weights the piece reads, about 100 MB for the model body, and an
// overwrite of every distinct buffer the rung allocated and freed. That cost has not been timed per test.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <functional>
#include <string>
#include <string_view>

#include <tt-metalium/experimental/operation_timeout.hpp>

#include "ladder_fixture.hpp"
#include "record_resnet.hpp"
#include "replay_ttnn.hpp"
#include "resnet50_cpp.hpp"
#include "seam.hpp"

namespace command_list_ladder {
namespace {

using resnet50::BlockId;
using resnet50::OpSet;

// A program that makes no dispatch progress for this long is taken to have hung.
constexpr std::chrono::seconds kHangTimeout{300};

// The first op of a piece that cannot be recorded, as the error names it. The error is "<op> cannot be recorded into
// a command list: <cause>", and these match up to the colon.
// TODO: needs an n150 log. Match the cause too, so that an op that starts failing for another reason is not read as
// the same gap. The causes have to be copied from the skip messages of a run, not guessed.
constexpr std::string_view kAddGap = "BinaryNgDeviceOperation cannot be recorded into a command list";
// Stable: every convolution that is not a 1x1 stride-1 matmul, the max pool and the average pool start with a halo.
constexpr std::string_view kHaloGap = "HaloDeviceOperation cannot be recorded into a command list";
// Quasar: avg_pool2d sums each image's 49 rows into a tiled [16, 1, 1, 2048] and reshapes that to [1, 1, 16, 2048]
// (experimental/quasar/pool_generic/generic_pools.cpp, "For batch>1 we reshape"). Neither second-to-last dimension
// is a whole tile, so the reshape is not a view and launches ReshapeViewDeviceOperation, whose ProgramSpec factories
// are selected on ARCH::QUASAR only (experimental/quasar/reshape_view/device/reshape_device_operation.cpp,
// select_program_factory). The Python Quasar model calls the same avg_pool2d.
constexpr std::string_view kReshapeGap = "ReshapeViewDeviceOperation cannot be recorded into a command list";

class CommandListLadderResnet : public CommandListLadder {
protected:
    // l1_small_size is the device_params of the Python tests of both models; the trace region is the ladder's.
    CommandListLadderResnet() :
        CommandListLadder(
            Config{
                .mesh_shape = MeshShape{1, 1}, .num_cqs = 1, .l1_small_size = 24576, .trace_region_size = (64 << 20)}) {
    }

    void SetUp() override {
        CommandListLadder::SetUp();
        if (IsSkipped()) {
            return;
        }
        const auto grid = mesh_device_->compute_with_storage_grid_size();
        if (mesh_device_->arch() != tt::ARCH::WORMHOLE_B0 || grid.x != 8 || grid.y != 8) {
            GTEST_SKIP() << "The ResNet50 port needs the 8x8 worker grid of a Wormhole n150, got " << grid.x << "x"
                         << grid.y;
        }
        RecordProperty(
            "qsr_conv_split_program",
            std::string(std::getenv("TT_METAL_QSR_CONV_SPLIT_PROGRAM") != nullptr ? "set" : "unset"));
        if (tt::tt_metal::experimental::GetOperationTimeout(*mesh_device_).count() == 0.0f) {
            tt::tt_metal::experimental::SetOperationTimeout(*mesh_device_, kHangTimeout);
        }
    }

    // Records, crosses the seam and replays every case at the recorded addresses.
    void refill(const std::function<Recording()>& record) {
        ReplaySession session = cross_seam(record(), GetParam());
        replay_refill(session);
    }

    // T8's control: the fully connected layer recorded with its bias left out of the manifest.
    void unlisted_bias(OpSet ops) {
        if (GetParam() != Transport::ScrubRestore) {
            GTEST_SKIP() << "Only ScrubRestore overwrites what the manifest does not list";
        }
        ReplaySession session = cross_seam(record_T8_linear(*mesh_device_, ops, /*list_bias=*/false), GetParam());
        ASSERT_EQ(session.manifest.persistent.size(), 1u);
        replay_unlisted(session);
    }

    // T18: records the model between an ingress and an egress, crosses the seam, replays and patches.
    std::function<void()> patched_io(OpSet ops, Extent extent) {
        return [this, ops, extent] {
            ReplaySession session = cross_seam(record_T18_resnet50_patchable(*mesh_device_, ops, extent), GetParam());
            replay_T2(session);
        };
    }

    // A rung whose recording is expected to stop at `gap`, which names the op that cannot be recorded.
    void known_gap(std::string_view gap, const std::function<void()>& rung) {
        if (GetParam() != Transport::InProcess) {
            GTEST_SKIP() << "Known gap [" << gap << "]: probed once, under InProcess";
        }
        expect_known_gap(gap, rung);
    }
    void refill_gap(std::string_view gap, const std::function<Recording()>& record) {
        known_gap(gap, [&] { refill(record); });
    }
};

INSTANTIATE_TEST_SUITE_P(
    Transports,
    CommandListLadderResnet,
    ::testing::Values(Transport::InProcess, Transport::Teardown, Transport::ScrubRestore, Transport::Disk),
    [](const ::testing::TestParamInfo<Transport>& info) { return std::string(to_string(info.param)); });

// ---- Single pieces. The Stable ones are expected to record. ----

TEST_P(CommandListLadderResnet, T7_Fold_Stable) {
    refill([&] { return record_T7_fold(*mesh_device_, OpSet::Stable); });
}
TEST_P(CommandListLadderResnet, T7_Fold_Quasar) {
    refill([&] { return record_T7_fold(*mesh_device_, OpSet::Quasar); });
}

TEST_P(CommandListLadderResnet, T8_Linear_Stable) {
    refill([&] { return record_T8_linear(*mesh_device_, OpSet::Stable); });
}
TEST_P(CommandListLadderResnet, T8_Linear_Quasar) {
    refill([&] { return record_T8_linear(*mesh_device_, OpSet::Quasar); });
}

// The control for T8 under ScrubRestore: without the bias in manifest.persistent, the replay must go wrong.
TEST_P(CommandListLadderResnet, T8_LinearUnlistedBiasIsScrubbed_Stable) { unlisted_bias(OpSet::Stable); }
TEST_P(CommandListLadderResnet, T8_LinearUnlistedBiasIsScrubbed_Quasar) { unlisted_bias(OpSet::Quasar); }

TEST_P(CommandListLadderResnet, T9_Conv1x1Stride1_Stable) {
    refill([&] { return record_T9_conv_1x1(*mesh_device_, OpSet::Stable); });
}
TEST_P(CommandListLadderResnet, T9_Conv1x1Stride1_Quasar) {
    refill([&] { return record_T9_conv_1x1(*mesh_device_, OpSet::Quasar); });
}

// The global average pool is the gap on both op sets.
TEST_P(CommandListLadderResnet, T10_Head_Stable) {
    refill_gap(kHaloGap, [&] { return record_T10_head(*mesh_device_, OpSet::Stable); });
}
TEST_P(CommandListLadderResnet, T10_Head_Quasar) {
    refill_gap(kReshapeGap, [&] { return record_T10_head(*mesh_device_, OpSet::Quasar); });
}

// The head behind the pool: reshard, fully connected layer, untilize, reshape.
TEST_P(CommandListLadderResnet, T10_HeadAfterPool_Stable) {
    refill([&] { return record_T10_head_after_pool(*mesh_device_, OpSet::Stable); });
}
TEST_P(CommandListLadderResnet, T10_HeadAfterPool_Quasar) {
    refill([&] { return record_T10_head_after_pool(*mesh_device_, OpSet::Quasar); });
}

// ---- Pieces the Stable op set cannot record ----

TEST_P(CommandListLadderResnet, T11_AddRelu_Stable) {
    refill_gap(kAddGap, [&] { return record_T11_add_relu(*mesh_device_, OpSet::Stable); });
}
TEST_P(CommandListLadderResnet, T11_AddRelu_Quasar) {
    refill([&] { return record_T11_add_relu(*mesh_device_, OpSet::Quasar); });
}

TEST_P(CommandListLadderResnet, T12_MaxPool_Stable) {
    refill_gap(kHaloGap, [&] { return record_T12_max_pool(*mesh_device_, OpSet::Stable); });
}
TEST_P(CommandListLadderResnet, T12_MaxPool_Quasar) {
    refill([&] { return record_T12_max_pool(*mesh_device_, OpSet::Quasar); });
}

TEST_P(CommandListLadderResnet, T13_Conv3x3Stride1_Stable) {
    refill_gap(kHaloGap, [&] { return record_T13_conv(*mesh_device_, OpSet::Stable, ConvRung::Conv3x3Stride1); });
}
TEST_P(CommandListLadderResnet, T13_Conv3x3Stride1_Quasar) {
    refill([&] { return record_T13_conv(*mesh_device_, OpSet::Quasar, ConvRung::Conv3x3Stride1); });
}

TEST_P(CommandListLadderResnet, T13_Conv3x3Stride2_Stable) {
    refill_gap(kHaloGap, [&] { return record_T13_conv(*mesh_device_, OpSet::Stable, ConvRung::Conv3x3Stride2); });
}
TEST_P(CommandListLadderResnet, T13_Conv3x3Stride2_Quasar) {
    refill([&] { return record_T13_conv(*mesh_device_, OpSet::Quasar, ConvRung::Conv3x3Stride2); });
}

TEST_P(CommandListLadderResnet, T13_Conv1x1Stride2Downsample_Stable) {
    refill_gap(kHaloGap, [&] { return record_T13_conv(*mesh_device_, OpSet::Stable, ConvRung::Downsample1x1Stride2); });
}
TEST_P(CommandListLadderResnet, T13_Conv1x1Stride2Downsample_Quasar) {
    refill([&] { return record_T13_conv(*mesh_device_, OpSet::Quasar, ConvRung::Downsample1x1Stride2); });
}

TEST_P(CommandListLadderResnet, T13_StemConv_Stable) {
    refill_gap(kHaloGap, [&] { return record_T13_conv(*mesh_device_, OpSet::Stable, ConvRung::Stem); });
}
TEST_P(CommandListLadderResnet, T13_StemConv_Quasar) {
    refill([&] { return record_T13_conv(*mesh_device_, OpSet::Quasar, ConvRung::Stem); });
}

// layer1_module2: the residual is the module's input. Its conv1 records; its conv2 is the gap.
TEST_P(CommandListLadderResnet, T14_BottleneckIdentity_Stable) {
    refill_gap(kHaloGap, [&] { return record_T14_bottleneck(*mesh_device_, OpSet::Stable, BlockId{1, 2}); });
}
TEST_P(CommandListLadderResnet, T14_BottleneckIdentity_Quasar) {
    refill([&] { return record_T14_bottleneck(*mesh_device_, OpSet::Quasar, BlockId{1, 2}); });
}

// layer1_module1: the residual is a downsample convolution of the module's input.
TEST_P(CommandListLadderResnet, T14_BottleneckDownsample_Stable) {
    refill_gap(kHaloGap, [&] { return record_T14_bottleneck(*mesh_device_, OpSet::Stable, BlockId{1, 1}); });
}
TEST_P(CommandListLadderResnet, T14_BottleneckDownsample_Quasar) {
    refill([&] { return record_T14_bottleneck(*mesh_device_, OpSet::Quasar, BlockId{1, 1}); });
}

// Each layer is recorded over the output of the layers in front of it.
TEST_P(CommandListLadderResnet, T15_Stage1_Stable) {
    refill_gap(kHaloGap, [&] { return record_T15_stage(*mesh_device_, OpSet::Stable, 1); });
}
TEST_P(CommandListLadderResnet, T15_Stage1_Quasar) {
    refill([&] { return record_T15_stage(*mesh_device_, OpSet::Quasar, 1); });
}

TEST_P(CommandListLadderResnet, T15_Stage2_Stable) {
    refill_gap(kHaloGap, [&] { return record_T15_stage(*mesh_device_, OpSet::Stable, 2); });
}
TEST_P(CommandListLadderResnet, T15_Stage2_Quasar) {
    refill([&] { return record_T15_stage(*mesh_device_, OpSet::Quasar, 2); });
}

TEST_P(CommandListLadderResnet, T15_Stage3_Stable) {
    refill_gap(kHaloGap, [&] { return record_T15_stage(*mesh_device_, OpSet::Stable, 3); });
}
TEST_P(CommandListLadderResnet, T15_Stage3_Quasar) {
    refill([&] { return record_T15_stage(*mesh_device_, OpSet::Quasar, 3); });
}

TEST_P(CommandListLadderResnet, T15_Stage4_Stable) {
    refill_gap(kHaloGap, [&] { return record_T15_stage(*mesh_device_, OpSet::Stable, 4); });
}
TEST_P(CommandListLadderResnet, T15_Stage4_Quasar) {
    refill([&] { return record_T15_stage(*mesh_device_, OpSet::Quasar, 4); });
}

// The fold records (T7); the first convolution's halo is the gap.
TEST_P(CommandListLadderResnet, T16_Stem_Stable) {
    refill_gap(kHaloGap, [&] { return record_T16_stem(*mesh_device_, OpSet::Stable); });
}
TEST_P(CommandListLadderResnet, T16_Stem_Quasar) {
    refill([&] { return record_T16_stem(*mesh_device_, OpSet::Quasar); });
}

// The stem and the four layers, with new images written where the recorded image was.
TEST_P(CommandListLadderResnet, T17_Resnet50BodyRefill_Stable) {
    refill_gap(kHaloGap, [&] { return record_T17_resnet50(*mesh_device_, OpSet::Stable, Extent::Body); });
}
TEST_P(CommandListLadderResnet, T17_Resnet50BodyRefill_Quasar) {
    refill([&] { return record_T17_resnet50(*mesh_device_, OpSet::Quasar, Extent::Body); });
}

// The whole model. On Quasar everything records but the head's pool.
TEST_P(CommandListLadderResnet, T17_Resnet50Refill_Stable) {
    refill_gap(kHaloGap, [&] { return record_T17_resnet50(*mesh_device_, OpSet::Stable, Extent::Full); });
}
TEST_P(CommandListLadderResnet, T17_Resnet50Refill_Quasar) {
    refill_gap(kReshapeGap, [&] { return record_T17_resnet50(*mesh_device_, OpSet::Quasar, Extent::Full); });
}

// The model between an ingress and an egress copy: two replays at the recorded addresses, then one with "input" and
// "output" patched to fresh tensors.
TEST_P(CommandListLadderResnet, T18_Resnet50BodyPatchedIo_Stable) {
    known_gap(kHaloGap, patched_io(OpSet::Stable, Extent::Body));
}
TEST_P(CommandListLadderResnet, T18_Resnet50BodyPatchedIo_Quasar) { patched_io(OpSet::Quasar, Extent::Body)(); }

TEST_P(CommandListLadderResnet, T18_Resnet50PatchedIo_Stable) {
    known_gap(kHaloGap, patched_io(OpSet::Stable, Extent::Full));
}
TEST_P(CommandListLadderResnet, T18_Resnet50PatchedIo_Quasar) {
    known_gap(kReshapeGap, patched_io(OpSet::Quasar, Extent::Full));
}

}  // namespace
}  // namespace command_list_ladder
