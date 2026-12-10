// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// vec_modifiers::accuracy (ext.vec_accuracy_modifier, llk-regen U14): which calls the Resolver takes VecAccuracy::Bf16
// on, and that a refusal is the modifiers part's alone. Every check is a static_assert: compiling this file is the test
// (tests/hardware_free/kernels/test_llk2_vec_accuracy.py), once with a 32-bit Dest (LLK2_DEST_FP32=1) and once with a
// 16-bit Dest (LLK2_DEST_FP32=0).

#include <cstdint>

#include "resolver/vec.h"

using namespace llk;

namespace
{

inline constexpr const auto& d24 = dst_spec<64, 128, kernel_dest_format>; // [2, 4] tiles in the kernel's Dest format

/// Whether `part` is the one part of a that is false.
constexpr bool only(Accepts a, bool Accepts::* part)
{
    const bool refused = !(a.*part);
    a.*part            = true;
    return refused && a.all();
}

#define ACCEPTED(...) static_assert(accepted<vec_op, d24, d24, __VA_ARGS__>, "accepted: " #__VA_ARGS__)
#define REFUSED(...)                                                                \
    static_assert(!accepted<vec_op, d24, d24, __VA_ARGS__>, "refused: " #__VA_ARGS__); \
    static_assert(only(accepted_parts<vec_op, d24, d24, __VA_ARGS__>, &Accepts::modifiers), "refused by modifiers alone: " #__VA_ARGS__)

constexpr VecAccuracy Bf16 = VecAccuracy::Bf16;

// The default accuracy is every function's, whatever the Dest.
ACCEPTED(vec_call {VecFunction::Exp, vec_modifiers {}});
ACCEPTED(vec_call {VecFunction::Silu, vec_modifiers {.accuracy = VecAccuracy::DestFormat}});

#if LLK2_DEST_FP32
static_assert(d24.format == DataFormat::Float32, "a 32-bit Dest holds Float32");
// Bf16 on a 32-bit Dest: exp and silu, Exact, on a per-face region; exp with its scale.
ACCEPTED(vec_call {VecFunction::Exp, vec_modifiers {.accuracy = Bf16}});
ACCEPTED(vec_call {VecFunction::Exp, vec_modifiers {.input_scale = 0x40000000u, .accuracy = Bf16}});
ACCEPTED(vec_call {VecFunction::Exp, vec_modifiers {.region = VecRegion::LeftFaces, .accuracy = Bf16}});
ACCEPTED(vec_call {VecFunction::Exp, vec_modifiers {.thread = Thread::Pack, .accuracy = Bf16}});
ACCEPTED(vec_call {VecFunction::Silu, vec_modifiers {.accuracy = Bf16}});
ACCEPTED(vec_call {VecFunction::Silu, vec_modifiers {.region = VecRegion::LeftFaces, .accuracy = Bf16}});
// U14b (P2-EX3a): softplus, Exact, every per-face region, either thread.
ACCEPTED(vec_call {VecFunction::Softplus, vec_modifiers {.accuracy = Bf16}});
ACCEPTED(vec_call {VecFunction::Softplus, vec_modifiers {.region = VecRegion::LeftFaces, .accuracy = Bf16}});
ACCEPTED(vec_call {VecFunction::Softplus, vec_modifiers {.region = VecRegion::TopFaces, .accuracy = Bf16}});
ACCEPTED(vec_call {VecFunction::Softplus, vec_modifiers {.thread = Thread::Pack, .accuracy = Bf16}});
REFUSED(vec_call {VecFunction::Softplus, vec_modifiers {.region = VecRegion::LeftFacesEvenColumns, .accuracy = Bf16}});
// Not exp's half-face body, not another form, not another function.
REFUSED(vec_call {VecFunction::Exp, vec_modifiers {.region = VecRegion::LeftFacesEvenColumns, .accuracy = Bf16}});
REFUSED(vec_call {VecFunction::Exp, vec_modifiers {.form = VecForm::Polynomial, .region = VecRegion::LeftFacesEvenColumns, .accuracy = Bf16}});
REFUSED(vec_call {VecFunction::Exp, vec_modifiers {.form = VecForm::Fast, .clamp_input = false, .accuracy = Bf16}});
REFUSED(vec_call {VecFunction::Sigmoid, vec_modifiers {.accuracy = Bf16}});
REFUSED(vec_call {VecFunction::Tanh, vec_modifiers {.accuracy = Bf16}});
REFUSED(vec_call {VecFunction::Reciprocal, vec_modifiers {.accuracy = Bf16}});
#else
static_assert(d24.format == DataFormat::Float16_b, "a 16-bit Dest holds Float16_b");
// A 16-bit Dest already runs the bf16 arithmetic: Bf16 is refused there, as it would name nothing.
REFUSED(vec_call {VecFunction::Exp, vec_modifiers {.accuracy = Bf16}});
REFUSED(vec_call {VecFunction::Silu, vec_modifiers {.accuracy = Bf16}});
REFUSED(vec_call {VecFunction::Softplus, vec_modifiers {.accuracy = Bf16}});
#endif

#if EXPECT_FAIL
// Negative control: a refused call listed as accepted stops the build here.
ACCEPTED(vec_call {VecFunction::Sigmoid, vec_modifiers {.accuracy = Bf16}});
#endif

} // namespace
