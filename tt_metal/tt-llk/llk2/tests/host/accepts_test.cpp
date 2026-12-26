// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-INFRA-RESOLVER and every op's accepts (CONTRACT.md §2, §3): which named part of accepts refuses a call. G-8: the
// Compute API prints the sentence of the FIRST false part (storage, tiles, shapes, layout, formats, modifiers,
// dest_mode, runtime), so REFUSED checks that the named part is the first false one. Compiling is the test
// (python_tests/test_llk2_host.py, device compiler, -fsyntax-only), once per Dest mode (LLK2_DEST_FP32 = 0 / 1).
// EXPECT_FAIL=1 names the wrong part for one case: that build must fail (negative control of this driver).

#include <cstdint>

#include "compute_api/copy.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"
#include "compute_api/vec.h"
#include "resolver/read_value.h"

using namespace llk;

namespace
{

#define L1(name, height, width, format) inline constexpr const auto& name = l1_spec<height, width, DataFormat::format>
L1(a24, 64, 128, Float16_b);   // [2, 4] tiles
L1(b43, 128, 96, Float16_b);   // [4, 3]
L1(a24_f16, 64, 128, Float16); // 5-bit exponent
L1(a24_f32, 64, 128, Float32);
L1(a24_b8, 64, 128, Bfp8_b);
L1(a24_i32, 64, 128, Int32);
L1(a24_u32, 64, 128, UInt32);
L1(a24_u16, 64, 128, UInt16);
L1(s44_i32, 128, 128, Int32); // [4, 4]
L1(t11, 32, 32, Float16_b);   // one tile
L1(r14, 32, 128, Float16_b);  // one tile row of a24's width
L1(c21, 64, 32, Float16_b);   // one tile column of a24's height
L1(b24, 64, 64, Float16_b);   // [2, 2] (wrong shape for a24)
L1(wide, 96, 512, Float16_b); // [3, 16]
#undef L1
inline constexpr const auto& window   = narrowed_spec<wide, Cols, 4>; // [3, 4] of wide: not contiguous
inline constexpr const auto& rows_a24 = runtime_rows<a24>;
inline constexpr const auto& cols_r14 = runtime_cols<r14>;
inline constexpr const auto& cols_b43 = runtime_cols<b43>;
inline constexpr const auto& d24      = dst_spec<64, 128, kernel_dest_format>;
inline constexpr const auto& d22      = dst_spec<64, 64, kernel_dest_format>;
inline constexpr const auto& cols_d24 = runtime_cols<d24>;
inline constexpr const auto& d34      = dst_spec<96, 128, kernel_dest_format>;
inline constexpr const auto& d14      = dst_spec<32, 128, kernel_dest_format>;
inline constexpr const auto& d24_i32  = dst_spec<64, 128, DataFormat::Int32>;
inline constexpr const auto& d24_u32  = dst_spec<64, 128, DataFormat::UInt32>;
inline constexpr const auto& d24_u16  = dst_spec<64, 128, DataFormat::UInt16>;
inline constexpr const auto& rm24     = l1_row_major_spec<64, 128, DataFormat::Float16_b>; // D-01 / D-02
inline constexpr const auto& rm24_f32 = l1_row_major_spec<64, 128, DataFormat::Float32>;

/// Index of the first false part in G-8 order, or 8 when every part is true.
constexpr int first_false(const Accepts& a)
{
    const bool parts[] = {a.storage, a.tiles, a.shapes, a.layout, a.formats, a.modifiers, a.dest_mode, a.runtime};
    for (int i = 0; i < 8; ++i)
    {
        if (!parts[i])
        {
            return i;
        }
    }
    return 8;
}

enum Part : int
{
    storage,
    tiles,
    shapes,
    layout,
    formats,
    modifiers,
    dest_mode,
    runtime
};

#define ACCEPTED(op, in0, in1, ...) static_assert(accepted<op, in0, in1, __VA_ARGS__>, "accepted: " #op "(" #in0 ", " #in1 ")")
#define REFUSED(part, op, in0, in1, ...)                                                         \
    static_assert(!accepted<op, in0, in1, __VA_ARGS__>, "refused: " #op "(" #in0 ", " #in1 ")"); \
    static_assert(first_false(accepted_parts<op, in0, in1, __VA_ARGS__>) == part, "refused first by " #part ": " #op "(" #in0 ", " #in1 ")")

using E = eltwise_binary_modifiers;

// ---- matmul (OP-MATH-MATMUL)
ACCEPTED(matmul_op, a24, b43, matmul_modifiers {});
ACCEPTED(matmul_op, a24, b43, matmul_modifiers {.transpose_in1 = true});
REFUSED(modifiers, matmul_op, a24, b43, matmul_modifiers {.accumulate = false});
REFUSED(storage, matmul_op, d24, b43, matmul_modifiers {});
#if defined(EXPECT_FAIL) && EXPECT_FAIL == 1
REFUSED(layout, matmul_op, a24, t11, matmul_modifiers {}); // the wrong part, on purpose: this must not compile
#else
REFUSED(shapes, matmul_op, a24, t11, matmul_modifiers {});
#endif
REFUSED(runtime, matmul_op, a24, cols_b43, matmul_modifiers {}); // a run-time N needs in0 to be one tile row
#if LLK2_DEST_FP32
ACCEPTED(matmul_op, s44_i32, s44_i32, matmul_modifiers {});
#else
static_assert(!accepted<matmul_op, s44_i32, s44_i32, matmul_modifiers {}>, "integer matmul needs a 32-bit Dest");
#endif

// ---- add, sub, mul (OP-MATH-ELTWISE-BINARY)
ACCEPTED(add_op, a24, a24, E {});
ACCEPTED(sub_op, a24, a24, E {});
ACCEPTED(mul_op, a24, a24, E {.accumulate = true});
ACCEPTED(add_op, a24_b8, a24, E {});
ACCEPTED(add_op, a24, r14, E {.bcast = Broadcast::Row});
ACCEPTED(sub_op, a24, c21, E {.bcast = Broadcast::Col});
ACCEPTED(mul_op, a24, t11, E {.bcast = Broadcast::Scalar});
ACCEPTED(add_op, window, window, E {});
REFUSED(shapes, add_op, a24, t11, E {});
REFUSED(shapes, add_op, a24, c21, E {.bcast = Broadcast::Row});
REFUSED(formats, add_op, a24_f16, a24, E {});
REFUSED(formats, add_op, a24_i32, a24_i32, E {});
REFUSED(modifiers, add_op, a24, a24, E {.accumulate = true});
REFUSED(runtime, sub_op, a24, rows_a24, E {});

// ---- dest reuse (OP-MATH-ELTWISE-BINARY-DEST-REUSE, D-11): one Dest operand, either slot
ACCEPTED(add_op, d24, a24, E {});
ACCEPTED(mul_op, a24, d24, E {});
ACCEPTED(sub_op, d24, a24, E {});
REFUSED(storage, add_op, d24, d24, E {});
REFUSED(modifiers, mul_op, d24, t11, E {.bcast = Broadcast::Scalar});
REFUSED(modifiers, mul_op, d24, a24, E {.accumulate = true});

// ---- reduce (OP-MATH-REDUCE)
ACCEPTED(reduce_op, a24, t11, reduce_modifiers {});
ACCEPTED(reduce_op, a24, t11, reduce_modifiers {.kind = ReduceKind::Sum});
REFUSED(shapes, reduce_op, a24, r14, reduce_modifiers {});
REFUSED(formats, reduce_op, a24_f16, t11, reduce_modifiers {});
REFUSED(modifiers, reduce_op, a24, t11, reduce_modifiers {.dim = ReduceDim::Col});
REFUSED(modifiers, reduce_op, a24, t11, reduce_modifiers {.dim = ReduceDim::Scalar});
REFUSED(runtime, reduce_op, rows_a24, t11, reduce_modifiers {});

// ---- copy (OP-COPY) -- slots (src, acc)
ACCEPTED(copy_op, a24, d24, copy_modifiers {});
ACCEPTED(copy_op, a24_b8, d24, copy_modifiers {});
ACCEPTED(copy_op, a24, d24, copy_modifiers {.transpose = true});
REFUSED(storage, copy_op, d24, d24, copy_modifiers {}); // a Dest src only with .transpose
REFUSED(layout, copy_op, window, d34, copy_modifiers {});
REFUSED(runtime, copy_op, cols_r14, d14, copy_modifiers {});
#if LLK2_DEST_FP32 // D-03: integer copy
ACCEPTED(copy_op, a24_i32, d24_i32, copy_modifiers {});
ACCEPTED(copy_op, a24_u32, d24_u32, copy_modifiers {});
REFUSED(formats, copy_op, a24_u16, d24_u16, copy_modifiers {});
ACCEPTED(copy_op, a24_f32, d24, copy_modifiers {.transpose = true}); // D-06: exact
#else
ACCEPTED(copy_op, a24_u16, d24_u16, copy_modifiers {});
REFUSED(formats, copy_op, a24_i32, d24_i32, copy_modifiers {});
#endif

// ---- tilize: copy of a row-major src (OP-UNPACK-TILIZE, D-01)
ACCEPTED(copy_op, rm24, d24, copy_modifiers {});
REFUSED(modifiers, copy_op, rm24, d24, copy_modifiers {.transpose = true});
#if LLK2_DEST_FP32
ACCEPTED(copy_op, rm24_f32, d24, copy_modifiers {});
#endif

// ---- copy broadcast (OP-COPY-BCAST, D-07): src the broadcast operand, acc the full shape
ACCEPTED(copy_op, r14, d24, copy_modifiers {.bcast = Broadcast::Row});
ACCEPTED(copy_op, c21, d24, copy_modifiers {.bcast = Broadcast::Col});
ACCEPTED(copy_op, t11, d24, copy_modifiers {.bcast = Broadcast::Scalar});
REFUSED(shapes, copy_op, c21, d24, copy_modifiers {.bcast = Broadcast::Row});
REFUSED(modifiers, copy_op, r14, d24, copy_modifiers {.transpose = true, .bcast = Broadcast::Row});

// ---- Dest transpose (OP-COPY-DEST-TRANSPOSE, D-11)
ACCEPTED(copy_op, d24, d24, copy_modifiers {.transpose = true});

// ---- the SFPU functions (OP-VEC-CORE, -FORMATS, -BINARY-CORE)
ACCEPTED(vec_op, d24, d24, (vec_call {VecFunction::Exp, vec_modifiers {}}));
ACCEPTED(vec_op, d24, d24, (vec_call {VecFunction::Exp, vec_modifiers {.region = VecRegion::TopFaces}}));
ACCEPTED(vec_op, d24, d24, (vec_call {VecFunction::Exp, vec_modifiers {.region = VecRegion::LeftFaces}}));
ACCEPTED(vec_op, d24, d24, (vec_call {VecFunction::Exp, vec_modifiers {.region = VecRegion::LeftFacesEvenColumns}}));
ACCEPTED(vec_op, d24, d24, (vec_call {VecFunction::Exp, vec_modifiers {.thread = Thread::Pack}}));
ACCEPTED(vec_op, d24, d24, (vec_call {VecFunction::Exp, vec_modifiers {.input_scale = 0x40000000u}}));
ACCEPTED(vec_op, d24, d24, (vec_call {VecFunction::Add, vec_modifiers {}})); // two Dest operands (D-09)
REFUSED(storage, vec_op, a24, a24, (vec_call {VecFunction::Exp, vec_modifiers {}}));
REFUSED(modifiers, vec_op, d24, d24, (vec_call {VecFunction::None, vec_modifiers {}}));
REFUSED(modifiers, vec_op, d24, d24, (vec_call {VecFunction::Add, vec_modifiers {.input_scale = 0x40000000u}}));
REFUSED(modifiers, vec_op, d24, d24, (vec_call {VecFunction::Exp, vec_modifiers {.thread = Thread::Unpack}}));
REFUSED(shapes, vec_op, d24, d22, (vec_call {VecFunction::Add, vec_modifiers {}}));
REFUSED(runtime, vec_op, cols_d24, cols_d24, (vec_call {VecFunction::Exp, vec_modifiers {}})); // two tile rows
#if LLK2_DEST_FP32                                                                             // OP-VEC-FORMATS
ACCEPTED(vec_op, d24_i32, d24_i32, (vec_call {VecFunction::Add, vec_modifiers {}}));
ACCEPTED(vec_op, d24_u32, d24_u32, (vec_call {VecFunction::Add, vec_modifiers {}}));
ACCEPTED(vec_op, d24_i32, d24_i32, (vec_call {VecFunction::Where, vec_modifiers {}}));
REFUSED(formats, vec_op, d24_i32, d24_i32, (vec_call {VecFunction::Exp, vec_modifiers {}})); // exp has no integer body
#else
ACCEPTED(vec_op, d24_u16, d24_u16, (vec_call {VecFunction::Add, vec_modifiers {}}));
#endif

// ---- pack (OP-PACK), untilize (OP-PACK-UNTILIZE, D-02)
ACCEPTED(pack_op, d24, a24, pack_modifiers {});
ACCEPTED(pack_op, d24, a24_b8, pack_modifiers {});
ACCEPTED(pack_op, d24, a24, pack_modifiers {.relu = true});
ACCEPTED(pack_op, d24, a24, pack_modifiers {.l1_acc = Toggle::On});
ACCEPTED(pack_op, d24, a24, pack_modifiers {.l1_acc = Toggle::Runtime});
ACCEPTED(pack_op, d24, t11, pack_modifiers {.sum_tiles = true});
ACCEPTED(pack_op, d24, rm24, pack_modifiers {.untilize = true});
REFUSED(storage, pack_op, a24, a24, pack_modifiers {});
REFUSED(shapes, pack_op, d24, r14, pack_modifiers {});
REFUSED(modifiers, pack_op, d24, a24, pack_modifiers {.untilize = true}); // tiled dst
REFUSED(modifiers, pack_op, d24, rm24, pack_modifiers {});                // row-major dst without .untilize
REFUSED(modifiers, pack_op, d24, a24_b8, pack_modifiers {.l1_acc = Toggle::On});
REFUSED(modifiers, pack_op, d24, rm24, pack_modifiers {.l1_acc = Toggle::On, .untilize = true});
#if LLK2_DEST_FP32 // D-03
ACCEPTED(pack_op, d24_i32, a24_i32, pack_modifiers {});
ACCEPTED(pack_op, d24, rm24_f32, pack_modifiers {.untilize = true});
REFUSED(modifiers, pack_op, d24_i32, a24_i32, pack_modifiers {.relu = true});
#endif

// ---- read_value (OP-READ-VALUE): an accepts without an OpApi
inline constexpr const auto& front = owned_by<t11, Thread::Unpack, Exu::Unpacker>; // a tensor at a buffer's front
static_assert(read_value_accepts<std::uint32_t>(front).all());
static_assert(read_value_accepts<std::uint16_t>(front).all());
static_assert(read_value_accepts<std::uint8_t>(front).all());
static_assert(first_false(read_value_accepts<std::uint32_t>(t11)) == storage);  // nobody's: not from a buffer
static_assert(first_false(read_value_accepts<std::uint32_t>(d24)) == storage);  // Dest
static_assert(first_false(read_value_accepts<std::int32_t>(front)) == formats); // signed
static_assert(first_false(read_value_accepts<std::uint64_t>(front)) == formats);

} // namespace
