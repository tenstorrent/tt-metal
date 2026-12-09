// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Which named part of an op's accepts (resolver/resolver.h, Accepts) refuses a call. The Compute API prints one
// sentence per part, so the part is what decides the message a kernel author reads. Every check is a static_assert:
// compiling this file is the test (tests/hardware_free/kernels/test_llk2_accepts.py, device compiler, no card).
// Built with a 16-bit Dest and LoFi (LLK2_DEST_FP32=0, LLK2_MATH_FIDELITY=0).

#include <cstdint>

#include "resolver/copy.h"
#include "resolver/eltwise_binary.h"
#include "resolver/matmul.h"
#include "resolver/pack.h"
#include "resolver/read_value.h"
#include "resolver/reduce.h"
#include "resolver/vec.h"

using namespace llk;

namespace
{

#define L1(name, height, width, format) inline constexpr const auto& name = l1_spec<height, width, DataFormat::format>
L1(a24, 64, 128, Float16_b);   // [2, 4] tiles
L1(b43, 128, 96, Float16_b);   // [4, 3]
L1(a24_f16, 64, 128, Float16); // 5-bit exponent
L1(a24_i32, 64, 128, Int32);
L1(s44_i32, 128, 128, Int32); // [4, 4]
L1(t11, 32, 32, Float16_b);   // one tile
L1(r14, 32, 128, Float16_b);  // one tile row
L1(wide, 96, 512, Float16_b); // [3, 16]
#undef L1
inline constexpr const auto& window   = narrowed_spec<wide, Cols, 4>; // [3, 4] of wide: not contiguous
inline constexpr const auto& rows_a24 = runtime_rows<a24>;
inline constexpr const auto& cols_r14 = runtime_cols<r14>;
inline constexpr const auto& cols_b43 = runtime_cols<b43>;
inline constexpr const auto& d24      = dst_spec<64, 128, kernel_dest_format>;
inline constexpr const auto& cols_d24 = runtime_cols<d24>;

/// Whether `part` is the one part of a that is false.
constexpr bool only(Accepts a, bool Accepts::* part)
{
    const bool refused = !(a.*part);
    a.*part            = true;
    return refused && a.all();
}

#define ACCEPTED(op, in0, in1, ...) static_assert(accepted<op, in0, in1, __VA_ARGS__>, "accepted: " #op "(" #in0 ", " #in1 ")")
#define REFUSED(part, op, in0, in1, ...)                                                         \
    static_assert(!accepted<op, in0, in1, __VA_ARGS__>, "refused: " #op "(" #in0 ", " #in1 ")"); \
    static_assert(only(accepted_parts<op, in0, in1, __VA_ARGS__>, &Accepts::part), "refused by " #part " alone: " #op "(" #in0 ", " #in1 ")")

using E = eltwise_binary_modifiers;

// matmul
ACCEPTED(matmul_op, a24, b43, matmul_modifiers {});
REFUSED(modifiers, matmul_op, a24, b43, matmul_modifiers {.accumulate = false}); // a matmul that overwrites acc: not ported
REFUSED(storage, matmul_op, d24, b43, matmul_modifiers {});
#if defined(EXPECT_FAIL) && EXPECT_FAIL == 1
REFUSED(layout, matmul_op, a24, t11, matmul_modifiers {}); // the wrong part, on purpose: this must not compile
#else
REFUSED(shapes, matmul_op, a24, t11, matmul_modifiers {});
#endif
// Integers in a 16-bit Dest: two parts say so (no Src format for them there, and they accumulate in a 32-bit Dest).
static_assert(
    !accepted_parts<matmul_op, s44_i32, s44_i32, matmul_modifiers {}>.dest_mode && !accepted_parts<matmul_op, s44_i32, s44_i32, matmul_modifiers {}>.formats);
static_assert(accepted_parts<matmul_op, s44_i32, s44_i32, matmul_modifiers {}>.shapes);
REFUSED(runtime, matmul_op, a24, cols_b43, matmul_modifiers {}); // a run-time N needs in0 to be one tile row

// add, sub, mul
ACCEPTED(add_op, a24, a24, E {});
ACCEPTED(mul_op, a24, a24, E {.accumulate = true});
// in0 in Dest (llk2.ext.dest_operand, 1.0's reuse_dest DEST_TO_SRCA): acc itself, no broadcast, no .accumulate
ACCEPTED(add_op, d24, a24, E {});
ACCEPTED(mul_op, d24, a24, E {});
REFUSED(storage, add_op, a24, d24, E {});                          // in1 in Dest (DEST_TO_SRCB): not ported
REFUSED(storage, add_op, d24, r14, E {.bcast = Broadcast::Row});   // a Dest in0 with a broadcast: not ported
REFUSED(storage, mul_op, d24, a24, E {.accumulate = true});        // a Dest in0 is updated in place: no .accumulate
REFUSED(shapes, add_op, a24, t11, E {});
REFUSED(formats, add_op, a24_f16, a24, E {});
REFUSED(formats, add_op, a24_i32, a24_i32, E {});
REFUSED(modifiers, add_op, a24, a24, E {.accumulate = true});
REFUSED(runtime, sub_op, a24, rows_a24, E {});

// reduce
ACCEPTED(reduce_op, a24, t11, reduce_modifiers {});
REFUSED(shapes, reduce_op, a24, r14, reduce_modifiers {});
REFUSED(formats, reduce_op, a24_f16, t11, reduce_modifiers {});
REFUSED(runtime, reduce_op, rows_a24, t11, reduce_modifiers {});

// copy
ACCEPTED(copy_op, a24, a24, copy_modifiers {});
REFUSED(layout, copy_op, window, window, copy_modifiers {});
REFUSED(formats, copy_op, a24_i32, a24_i32, copy_modifiers {});
REFUSED(runtime, copy_op, cols_r14, cols_r14, copy_modifiers {});

// copy<.tilize> and row-major windows (row_major_cols, tensor/tensor.h). The window's spec carries its block's width as
// the row pitch: copy reads it from there, and .row_pitch_tiles is only a check of it. No other op, and no copy
// without .tilize, takes a row-major window.
inline constexpr const auto& blk     = l1_spec<32, 16 * 32, DataFormat::Float16_b>; // a [32 x 512] row-major block
inline constexpr const auto& blk_win = spec_object<row_major_window(blk, 4)>;          // row_major_cols<4>(blk, c0)
inline constexpr copy_modifiers tz {.tilize = true};
static_assert(blk_win.row_major_pitch == 16 && blk_win.shape.sizes[TileX] == 4);
ACCEPTED(copy_op, blk, blk, tz);                                                     // the whole block: its own width
ACCEPTED(copy_op, blk_win, blk_win, tz);                                             // a window: the block's width
ACCEPTED(copy_op, blk_win, blk_win, copy_modifiers {.tilize = true, .row_pitch_tiles = 16});
static_assert(resolved<copy_op, blk_win, blk_win, tz>.plan.in0.row_pitch_bytes == 16 * 64);
static_assert(resolved<copy_op, blk, blk, tz>.plan.in0.row_pitch_bytes == 16 * 64);
REFUSED(layout, copy_op, blk_win, blk_win, copy_modifiers {.tilize = true, .row_pitch_tiles = 4}); // the window's width is not the pitch
REFUSED(layout, copy_op, blk, blk, copy_modifiers {.tilize = true, .row_pitch_tiles = 32});    // nor anything but the block's
REFUSED(layout, copy_op, blk_win, blk_win, copy_modifiers {});                                 // a window read as tiles
REFUSED(layout, copy_op, blk, blk, copy_modifiers {.row_pitch_tiles = 16});                    // a pitch without tilize
REFUSED(layout, copy_op, a24, a24, tz);                                                        // two tile rows
REFUSED(layout, copy_op, r14, r14, copy_modifiers {.transpose = true, .tilize = true});
inline constexpr const auto& blk_f16 = l1_spec<32, 4 * 32, DataFormat::Float16>;
REFUSED(layout, copy_op, blk_f16, blk_f16, tz); // Float16_b only (copy_tilize_accepts)
REFUSED(layout, add_op, blk_win, blk_win, E {});
inline constexpr const auto& b41 = l1_spec<128, 32, DataFormat::Float16_b>; // [4, 1]: K = the window's width
REFUSED(layout, matmul_op, blk_win, b41, matmul_modifiers {});
REFUSED(layout, reduce_op, blk_win, t11, reduce_modifiers {});
inline constexpr const auto& d14 = dst_spec<32, 4 * 32, kernel_dest_format>;
REFUSED(layout, pack_op, d14, blk_win, pack_modifiers {}); // packing into a row-major window

// the SFPU functions
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::Silu, vec_modifiers {}});
REFUSED(storage, vec_op, a24, a24, vec_call {VecFunction::Silu, vec_modifiers {}});
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::None, vec_modifiers {}});
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::Tanh, vec_modifiers {.form = VecForm::Fast}});
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::Silu, vec_modifiers {.form = VecForm::Fast}}); // silu has one form
// A region: the left faces for any function whose body is one face; their even columns for exp's half-face bodies.
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::Silu, vec_modifiers {.region = VecRegion::LeftFaces}});
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::Reciprocal, vec_modifiers {.form = VecForm::Fast, .region = VecRegion::LeftFaces}});
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::Exp, vec_modifiers {.region = VecRegion::LeftFacesEvenColumns}});
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::Exp, vec_modifiers {.form = VecForm::Polynomial, .region = VecRegion::LeftFacesEvenColumns}});
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::Exp, vec_modifiers {.form = VecForm::Polynomial}}); // no whole-face polynomial
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::Tanh, vec_modifiers {.form = VecForm::Polynomial, .region = VecRegion::LeftFacesEvenColumns}});
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::Reciprocal, vec_modifiers {.region = VecRegion::LeftFacesEvenColumns}});
// The fast exp: the whole tile, and only without input clamping; no other form is unclamped.
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::Exp, vec_modifiers {.form = VecForm::Fast, .clamp_input = false}});
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::Exp, vec_modifiers {.form = VecForm::Fast}});
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::Exp, vec_modifiers {.form = VecForm::Fast, .region = VecRegion::LeftFaces, .clamp_input = false}});
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::Exp, vec_modifiers {.clamp_input = false}});
// An input scale is exp's.
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::Exp, vec_modifiers {.input_scale = 0x40000000u}});
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::Silu, vec_modifiers {.input_scale = 0x40000000u}});
REFUSED(runtime, vec_op, cols_d24, cols_d24, vec_call {VecFunction::Silu, vec_modifiers {}}); // two tile rows
// ext.vec_new_unary_functions (llk-regen U08): one Exact form, every region of a face walk
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::Rsqrt, vec_modifiers {}});
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::Square, vec_modifiers {}});
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::MulScalar, vec_modifiers {}});
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::AddScalar, vec_modifiers {.region = VecRegion::LeftFaces}});
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::Rsqrt, vec_modifiers {.form = VecForm::Fast}}); // no fast rsqrt
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::MulScalar, vec_modifiers {.input_scale = 0x40000000u}});
// VecFunction::Relu (llk-regen U09 TI-3): one Exact form, every face-walk region
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::Relu, vec_modifiers {}});
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::Relu, vec_modifiers {.form = VecForm::Fast}});
// ext.vec_region_top_faces (llk-regen U09): faces 0 and 1 (1.0's VectorMode::R), for the Exact forms only
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::Square, vec_modifiers {.region = VecRegion::TopFaces}});
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::Exp, vec_modifiers {.region = VecRegion::TopFaces}});
ACCEPTED(vec_op, d24, d24, vec_call {VecFunction::Reciprocal, vec_modifiers {.region = VecRegion::TopFaces}});
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::Reciprocal, vec_modifiers {.form = VecForm::Fast, .region = VecRegion::TopFaces}});
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::Exp, vec_modifiers {.form = VecForm::Fast, .region = VecRegion::TopFaces, .clamp_input = false}});
REFUSED(modifiers, vec_op, d24, d24, vec_call {VecFunction::Exp, vec_modifiers {.form = VecForm::Polynomial, .region = VecRegion::TopFaces}});

// pack
ACCEPTED(pack_op, d24, a24, pack_modifiers {});
REFUSED(storage, pack_op, a24, a24, pack_modifiers {});
REFUSED(shapes, pack_op, d24, r14, pack_modifiers {});
REFUSED(modifiers, pack_op, d24, a24, pack_modifiers {.untilize = true});

// tiny tiles (llk2.ext.tiny_tiles, unit U15): matmul of one row of 1x32 in0 tiles by 32x32 in1, into 32x32 Dest tiles;
// pack of 32x32 Dest tiles to 1x32 L1 tiles (row 0)
inline constexpr const auto& v14     = l1_spec<1, 128, DataFormat::Float16_b, 1, 32>; // [1, 4] tiles of 1x32
inline constexpr const auto& v24     = l1_spec<2, 128, DataFormat::Float16_b, 1, 32>; // [2, 4]: two tile rows
inline constexpr const auto& v14_4r  = l1_spec<4, 128, DataFormat::Float16_b, 4, 32>; // [1, 4] tiles of 4x32
inline constexpr const auto& w43t    = l1_spec<4, 96, DataFormat::Float16_b, 1, 32>;  // [4, 3] tiles of 1x32
inline constexpr const auto& o13t    = l1_spec<1, 96, DataFormat::Float16_b, 1, 32>;  // [1, 3] tiles of 1x32
inline constexpr const auto& o12t    = l1_spec<1, 64, DataFormat::Float16_b, 1, 32>;  // [1, 2]
inline constexpr const auto& v14_b8  = l1_spec<1, 128, DataFormat::Bfp8_b, 1, 32>;    // block-float 1x32
inline constexpr const auto& v14_b4  = l1_spec<1, 128, DataFormat::Bfp4_b, 1, 32>;
inline constexpr const auto& o13t_b8 = l1_spec<1, 96, DataFormat::Bfp8_b, 1, 32>;
inline constexpr const auto& d13     = dst_spec<32, 96, kernel_dest_format>;            // [1, 3] Dest tiles
inline constexpr const auto& d13t    = dst_spec<1, 96, kernel_dest_format, 1, 32>;      // [1, 3] tiny Dest tiles
inline constexpr const auto& cols_v14 = runtime_cols<v14>;
inline constexpr const auto& rows_b43 = runtime_rows<b43>;
ACCEPTED(matmul_op, v14, b43, matmul_modifiers {});
ACCEPTED(matmul_op, cols_v14, rows_b43, matmul_modifiers {}); // a run-time K
static_assert(equal(resolved<matmul_op, v14, b43, matmul_modifiers {}>.config.result.shape.sizes, d13.shape.sizes), "a tiny in0 gives 32x32 Dest tiles");
REFUSED(tiles, matmul_op, v14, b43, matmul_modifiers {.transpose_in1 = true});
REFUSED(tiles, matmul_op, v24, b43, matmul_modifiers {});    // tiny in0 of two tile rows
REFUSED(tiles, matmul_op, v14_4r, b43, matmul_modifiers {}); // 4x32 tiles
REFUSED(tiles, matmul_op, a24, w43t, matmul_modifiers {});   // tiny in1
REFUSED(tiles, matmul_op, v14_b8, b43, matmul_modifiers {}); // block-float tiny in0 (verification F1)
REFUSED(tiles, matmul_op, v14_b4, b43, matmul_modifiers {});
ACCEPTED(pack_op, d13, o13t, pack_modifiers {});
ACCEPTED(pack_op, d13, o13t, pack_modifiers {.relu = true});
REFUSED(modifiers, pack_op, d13, o13t, pack_modifiers {.l1_acc = Toggle::On});
REFUSED(tiles, pack_op, d13, o13t_b8, pack_modifiers {}); // block float 1x32
REFUSED(tiles, pack_op, d13t, o13t, pack_modifiers {});   // tiny Dest tiles
REFUSED(shapes, pack_op, d13, o12t, pack_modifiers {});   // another tile grid

// read_value: its rule is an accepts without an OpApi (no unit runs, so no OpConfig, Work or Plan).
inline constexpr const auto& front = owned_by<t11, Thread::Unpack, Exu::Unpacker>; // a tensor at a buffer's front
static_assert(read_value_accepts<std::uint32_t>(front).all());
static_assert(read_value_accepts<std::uint16_t>(front).all());
static_assert(only(read_value_accepts<std::uint32_t>(t11), &Accepts::storage)); // nobody's: not from a buffer
static_assert(only(read_value_accepts<std::uint32_t>(d24), &Accepts::storage)); // Dest
static_assert(only(read_value_accepts<std::int32_t>(front), &Accepts::formats));
static_assert(only(read_value_accepts<std::uint64_t>(front), &Accepts::formats));

} // namespace
