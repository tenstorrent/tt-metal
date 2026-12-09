// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// vec_triangle_solve's accepts (resolver/vec_triangle_solve.h): which named part refuses each call outside the usage
// contract (sfpu.triangle_solve: FP32 L at a buffer's front, FP32 rhs Dest tile, 32-bit Dest, math thread). Every
// check is a static_assert: compiling this file is the test (tests/hardware_free/kernels/test_llk2_vec_triangle_solve.py).
// Built twice: LLK2_DEST_FP32=1 (the contract) and LLK2_DEST_FP32=0 (refused by dest_mode alone).

#include <cstdint>

#include "resolver/vec_triangle_solve.h"

using namespace llk;

namespace
{

inline constexpr const auto& l_plain = l1_spec<32, 32, DataFormat::Float32>;
inline constexpr const auto& l_front = owned_by<l_plain, Thread::Unpack, Exu::Unpacker>; // what wait_front returns
inline constexpr const auto& l_back  = owned_by<l_plain, Thread::Pack, Exu::Packer>;     // what reserve_back returns
inline constexpr const auto& l_bf16  = owned_by<l1_spec<32, 32, DataFormat::Float16_b>, Thread::Unpack, Exu::Unpacker>;
inline constexpr const auto& l_two   = owned_by<l1_spec<64, 32, DataFormat::Float32>, Thread::Unpack, Exu::Unpacker>;
inline constexpr const auto& rhs     = dst_spec<32, 32, DataFormat::Float32>;
inline constexpr const auto& rhs_two = dst_spec<64, 32, DataFormat::Float32>;
inline constexpr const auto& rhs_b16 = dst_spec<32, 32, DataFormat::Float16_b>;

/// Whether `part` is the one part of a that is false.
constexpr bool only(Accepts a, bool Accepts::* part)
{
    const bool refused = !(a.*part);
    a.*part            = true;
    return refused && a.all();
}

#define ACCEPTED(in0, in1, ...) static_assert(accepted<vec_triangle_solve_op, in0, in1, __VA_ARGS__>, "accepted: (" #in0 ", " #in1 ")")
#define REFUSED(part, in0, in1, ...)                                                                                   \
    static_assert(!accepted<vec_triangle_solve_op, in0, in1, __VA_ARGS__>, "refused: (" #in0 ", " #in1 ")");          \
    static_assert(                                                                                                     \
        only(accepted_parts<vec_triangle_solve_op, in0, in1, __VA_ARGS__>, &Accepts::part), "refused by " #part " alone: (" #in0 ", " #in1 ")")

using M = vec_triangle_solve_modifiers;

#if LLK2_DEST_FP32
ACCEPTED(l_front, rhs, M {});
ACCEPTED(l_front, rhs, M {.l_negated = true});
REFUSED(storage, l_plain, rhs, M {}); // L not from wait_front (no owner)
REFUSED(storage, l_back, rhs, M {});  // L from reserve_back: the packers'
REFUSED(storage, l_front, l_front, M {});
REFUSED(formats, l_bf16, rhs, M {});  // Float16_b L: not ported
REFUSED(formats, l_front, rhs_b16, M {});
REFUSED(shapes, l_two, rhs, M {});     // one tile per call
REFUSED(shapes, l_front, rhs_two, M {});
REFUSED(modifiers, l_front, rhs, M {.thread = Thread::Pack});
REFUSED(runtime, l_front, runtime_rows<rhs>, M {}); // a run-time size (bound one tile)

// The plan: nothing unpacked, a 32-bit Dest, the result is rhs's spec.
inline constexpr Resolved r = resolved<vec_triangle_solve_op, l_front, rhs, M {}>;
static_assert(r.plan.in0.to == Where::None && r.plan.in1.to == Where::None, "nothing is unpacked");
static_assert(r.plan.math.dest_fp32, "a 32-bit Dest");
static_assert(r.config.result.format == DataFormat::Float32 && equal(r.config.result.shape.sizes, rhs.shape.sizes), "the result has rhs's spec");
#else
REFUSED(dest_mode, l_front, rhs, M {}); // a 16-bit Dest
#endif

} // namespace
