// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The form of an op: one modifier struct per op, passed to the Compute API as a template argument. The base holds
// the shared vocabulary and pack's modifiers; each op item adds its own struct.

#include <cstdint>

namespace llk
{

// A feature that is off, on, or decided per call at run time (accepts treats Runtime as possibly on).
enum class Toggle : std::uint8_t
{
    Off,
    On,
    Runtime
};

enum class Broadcast : std::uint8_t
{
    None,
    Row,
    Col,
    Scalar
};

// The packer's ReLU, as 1.0's ReluType: zero below 0, zero below a threshold, clamp above a threshold.
enum class Relu : std::uint8_t
{
    None         = 0,
    Zero         = 1,
    MinThreshold = 2,
    MaxThreshold = 3
};

struct pack_modifiers
{
    Relu relu                    = Relu::None;
    std::uint32_t relu_threshold = 0; // the threshold's bits in the Dest format (16 bits), for the threshold forms
    Toggle l1_acc                = Toggle::Off;
    bool untilize                = false; // not ported
    bool sum_tiles               = false; // add every Dest tile into the one L1 tile of dst
};

// add, sub and mul: one family, one modifier struct (compute_api/eltwise_binary.h).
struct eltwise_binary_modifiers
{
    Broadcast bcast = Broadcast::None; // how in1 spreads over in0: Row (its row 0), Col (its column 0), Scalar ([0, 0])
    bool accumulate = false;           // mul only: acc += in0 * in1 (acc keeps what an earlier op wrote there)
};

using add_modifiers = eltwise_binary_modifiers;
using sub_modifiers = eltwise_binary_modifiers;
using mul_modifiers = eltwise_binary_modifiers;

// The minimal Dest copy the base's identity tests use (llk_lib/datacopy.h); the full copy op is its own item.
struct datacopy_modifiers
{
    // Go straight to Dest when the spec's rule allows (32-bit format, 32-bit Dest). false keeps 1.0's Default
    // path through SrcA, where a Float32 input is Tf32 in SrcA.
    bool straight = true;
};

} // namespace llk
