// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The record halves of the ResNet50 rungs, T7 to T18: pieces of resnet50_cpp.hpp recorded through the TTNN seam.
//
// Every rung follows one discipline, because a list replays raw addresses and the pieces free and reallocate their
// activations as they run:
//
//  1. Weights are prepared first, by running the piece once with host weights (prepare_*). They are the manifest's
//     persistent state.
//  2. The reference runs next: for each case the piece is run normally on a freshly uploaded input, whose bytes are
//     read back as the case's input, and its output is read back as the expected output. So the program cache is
//     warm when recording starts, and what the factories allocated for themselves (the halo's config tensors, say)
//     is already in place. The list keeps that state allocated and no manifest lists it: there is no API to
//     enumerate it (test_ladder_ttnn.cpp, T5b). Which rungs hold such state, and how much, has not been measured.
//  3. The input of the recorded run is uploaded, and anything in front of the piece is run normally to make it. Only
//     then does the record scope open, around the piece and nothing else. A piece run with prepared weights is
//     meant to launch device programs and do no other device work, so that the recording misses nothing. Only
//     ScrubRestore checks that, and only in part: a tensor that an op uploaded from the host inside the record scope
//     and freed is overwritten there unless its address range meets a buffer the list still holds (seam.cpp,
//     scrub_and_restore). InProcess and Teardown still find its stale bytes.
//
//     Every prepared weight the rung still holds at this point goes into the recording's owners, whether or not the
//     piece is believed to read it: the weights of the layers run in front of the piece, the rest of a module, the
//     head's weights under Extent::Body. ScrubRestore overwrites them all and restores only the listed ones, so a
//     piece that read one of the others would fail there. The T8 control shows that for one weight.
//  4. The record scope closes and nothing is allocated afterwards: a tensor allocated then could land on memory the
//     list writes, or be written over an input the list still has to read.
//
// T7 to T17 write new data at the address the recorded input had. The pieces consume their input, so by the time the
// record scope closes that address is free memory which later ops of the piece may have reused, and the piece's output
// can even lie on top of it. That is sound: the list reads the input before it writes anything there. The replay half
// therefore writes its sentinel to the output first and the input last.
//
// T18 wraps the model in an ingress and an egress copy, so its "input" and "output" are tensors of the test's own,
// allocated before recording with the spares they are patched to.

#include <cstdint>

#include <tt-metalium/mesh/mesh_device.hpp>

#include "resnet50_cpp.hpp"
#include "seam.hpp"

namespace command_list_ladder {

// Each returns a recording with two cases (T18: three), the input slot "input" (T11: "lhs" and "rhs"), the output
// slot "output", and the weights the piece reads as persistent slots.

// T7: the fold of the image and the reshape behind it.
Recording record_T7_fold(tt::tt_metal::distributed::MeshDevice& device, resnet50::OpSet ops);
// T8: the fully connected layer, with its weight and bias on the device. With list_bias false the manifest leaves the
// bias out and only the owners hold it, which a replay after ScrubRestore must show.
Recording record_T8_linear(tt::tt_metal::distributed::MeshDevice& device, resnet50::OpSet ops, bool list_bias = true);
// T9: conv1 of layer1_module1, a 1x1 stride-1 convolution, which runs as a matmul.
Recording record_T9_conv_1x1(tt::tt_metal::distributed::MeshDevice& device, resnet50::OpSet ops);
// T10: the classifier head. On both op sets its global average pool launches a program that is not built from a
// ProgramSpec, so the tests record this as a probe.
Recording record_T10_head(tt::tt_metal::distributed::MeshDevice& device, resnet50::OpSet ops);
// T10: the head behind the global average pool (reshard, fully connected layer, untilize, reshape), over the pooled
// features the pool gives when run normally. This is the largest part of the head that records.
Recording record_T10_head_after_pool(tt::tt_metal::distributed::MeshDevice& device, resnet50::OpSet ops);

// T11: the residual add and ReLU, in place: "output" is at the address of "lhs".
Recording record_T11_add_relu(tt::tt_metal::distributed::MeshDevice& device, resnet50::OpSet ops);
// T12: the stem's max pool, over the first convolution's output.
Recording record_T12_max_pool(tt::tt_metal::distributed::MeshDevice& device, resnet50::OpSet ops);

// T13: one convolution that does not run as a matmul.
enum class ConvRung {
    // conv2 of layer1_module1, over its conv1's output.
    Conv3x3Stride1,
    // conv2 of layer2_module1, over its conv1's output.
    Conv3x3Stride2,
    // The downsample convolution of layer2_module1, over stage 1's output.
    Downsample1x1Stride2,
    // The first convolution, over the folded image.
    Stem,
};
Recording record_T13_conv(tt::tt_metal::distributed::MeshDevice& device, resnet50::OpSet ops, ConvRung conv);

// T14: one module. layer1_module1 has a downsample convolution; layer1_module2 adds its own input, and is recorded
// over layer1_module1's output.
Recording record_T14_bottleneck(
    tt::tt_metal::distributed::MeshDevice& device, resnet50::OpSet ops, resnet50::BlockId block);
// T15: one layer, over the output of the layers in front of it run normally on a random stand-in for the stem's
// output.
Recording record_T15_stage(tt::tt_metal::distributed::MeshDevice& device, resnet50::OpSet ops, uint32_t stage_number);
// T16: the stem.
Recording record_T16_stem(tt::tt_metal::distributed::MeshDevice& device, resnet50::OpSet ops);

// How much of the model T17 and T18 record.
enum class Extent {
    // The stem and the four layers: forward() up to the head. "output" is layer 4's output.
    Body,
    // forward(). "output" is the logits.
    Full,
};
// T17: the model. "input" is the image where the model takes it, height sharded in L1.
Recording record_T17_resnet50(tt::tt_metal::distributed::MeshDevice& device, resnet50::OpSet ops, Extent extent);
// T18: ingress -> the model -> egress. "input" (the image, row-major) and "output" are interleaved DRAM tensors,
// patchable by those names; "input_spare" and "output_spare" are tensors to patch them to.
Recording record_T18_resnet50_patchable(
    tt::tt_metal::distributed::MeshDevice& device, resnet50::OpSet ops, Extent extent);

}  // namespace command_list_ladder
