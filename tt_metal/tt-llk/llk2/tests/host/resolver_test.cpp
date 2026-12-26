// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-INFRA-RESOLVER / OP-UNPACK (CONTRACT.md §2, R-025, R-026, R#formats): the Resolver's normative numbers. Compiling
// is the test (python_tests/test_llk2_host.py), once per Dest mode. EXPECT_FAIL=2 flips one walk number: that build
// must fail (negative control).

#include <cstdint>
#include <type_traits>

#include "compute_api/copy.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"
#include "compute_api/vec.h"

using namespace llk;
using F = DataFormat;

namespace
{

// ---- OpApi shape (R-020): four function pointers, constexpr objects
static_assert(std::is_same_v<std::remove_cv_t<decltype(matmul_op)>, OpApi<matmul_modifiers>>);
static_assert(std::is_same_v<std::remove_cv_t<decltype(add_op)>, OpApi<eltwise_binary_modifiers>>);
static_assert(std::is_same_v<std::remove_cv_t<decltype(copy_op)>, OpApi<copy_modifiers>>);
static_assert(std::is_same_v<std::remove_cv_t<decltype(pack_op)>, OpApi<pack_modifiers>>);
static_assert(std::is_same_v<std::remove_cv_t<decltype(reduce_op)>, OpApi<reduce_modifiers>>);
static_assert(std::is_same_v<std::remove_cv_t<decltype(vec_op)>, OpApi<vec_call>>);
static_assert(Accepts {true, true, true, true, true, true, true, true}.all());
static_assert(!Accepts {true, true, true, true, true, true, true, false}.all());

// ---- R#formats: the register format the unpacker writes
static_assert(src_register_format(F::Float32, true) == F::Tf32);
static_assert(src_register_format(F::Float32, false) == F::Float16_b);
static_assert(src_register_format(F::Float16_b, false) == F::Float16_b);
static_assert(src_register_format(F::Float16_b, true) == F::Float16_b);
static_assert(src_register_format(F::Bfp8_b, false) == F::Bfp8_b);
static_assert(src_register_format(F::Bfp4_b, true) == F::Bfp4_b);
static_assert(src_register_format(F::Float16, false) == F::Float16);
static_assert(src_register_format(F::UInt16, false) == F::UInt16);
static_assert(src_register_format(F::Int8, true) == F::Int8);
static_assert(src_register_format(F::Int32, true) == F::Invalid, "32-bit integers never go to Src");
static_assert(src_register_format(F::UInt32, true) == F::Invalid);

// ---- R#formats: the packer's input format, in rule order
static_assert(pack_in_format(F::Float16_b, F::Bfp4_b, false) == F::Float16_b);
static_assert(pack_in_format(F::Float32, F::Bfp4_b, true) == F::Float32);
static_assert(pack_in_format(F::Float32, F::Float16_b, true) == F::Float16_b, "32-bit Dest: the output format");
static_assert(pack_in_format(F::Float32, F::Bfp8_b, true) == F::Bfp8_b);
static_assert(pack_in_format(F::Int32, F::Int32, true) == F::Int32);
static_assert(pack_in_format(F::Float16, F::Bfp8_b, false) == F::Bfp8);
static_assert(pack_in_format(F::Float16_b, F::Float16, false) == F::Float16);
static_assert(pack_in_format(F::Float16_b, F::Float16_b, false) == F::Float16_b);
static_assert(pack_in_format(F::Float16_b, F::Bfp8_b, false) == F::Float16_b, "16-bit Dest: the Dest format");
static_assert(pack_in_format(F::Float16_b, F::Float32, false) == F::Float16_b);

inline constexpr const auto& a23 = l1_spec<64, 96, F::Float16_b>;  // in0 [2, 3]
inline constexpr const auto& b34 = l1_spec<96, 128, F::Float16_b>; // in1 [3, 4]
inline constexpr const auto& a42 = l1_spec<128, 64, F::Float16_b>; // in0 [4, 2]
inline constexpr const auto& b21 = l1_spec<64, 32, F::Float16_b>;  // in1 [2, 1]

// ---- R-025: matmul, cols >= rows (tile_rows=2, tile_cols=4, k_tiles=3): in0 held in SrcB
inline constexpr const Plan& mm = resolved<matmul_op, a23, b34, matmul_modifiers {}>.plan;
static_assert(mm.work.tile_rows == 2 && mm.work.tile_cols == 4 && mm.work.k_tiles == 3);
static_assert(mm.walk.steps == 3 && mm.walk.runs == 2 && mm.walk.tiles_per_run == 4);
#if defined(EXPECT_FAIL) && EXPECT_FAIL == 2
static_assert(mm.walk.held == Where::SrcA, "resolver_test negative control: this must not compile");
#else
static_assert(mm.walk.held == Where::SrcB);
#endif
static_assert(mm.in0.to == Where::SrcB && mm.in0.per_tile == 0 && mm.in0.per_run == 3 && mm.in0.per_step == 1, "in0 -> SrcB (0, row step, 1)");
static_assert(mm.in1.to == Where::SrcA && mm.in1.per_tile == 1 && mm.in1.per_run == 0 && mm.in1.per_step == 4, "in1 -> SrcA (1, 0, row step)");

// ---- R-025: matmul, cols < rows (tile_rows=4, tile_cols=1, k_tiles=2): in1 held in SrcA
inline constexpr const Plan& mm2 = resolved<matmul_op, a42, b21, matmul_modifiers {}>.plan;
static_assert(mm2.walk.steps == 2 && mm2.walk.runs == 1 && mm2.walk.tiles_per_run == 4 && mm2.walk.held == Where::SrcA);
static_assert(mm2.in0.to == Where::SrcB && mm2.in0.per_tile == 2 && mm2.in0.per_run == 0 && mm2.in0.per_step == 1);
static_assert(mm2.in1.to == Where::SrcA && mm2.in1.per_tile == 0 && mm2.in1.per_run == 1 && mm2.in1.per_step == 1);
static_assert(resolved<matmul_op, a23, b34, matmul_modifiers {.transpose_in1 = true}>.plan.in1.transpose_faces);
static_assert(mm.math.math_fidelity == kernel_settings.math_fidelity, "matmul runs at the kernel's fidelity");

// ---- R-025: add / sub / mul, each broadcast's in1 strides
inline constexpr const auto& c24 = l1_spec<64, 128, F::Float16_b>;
inline constexpr const auto& r14 = l1_spec<32, 128, F::Float16_b>;
inline constexpr const auto& c21 = l1_spec<64, 32, F::Float16_b>;
inline constexpr const auto& t11 = l1_spec<32, 32, F::Float16_b>;
using E                          = eltwise_binary_modifiers;
inline constexpr const Plan& en  = resolved<add_op, c24, c24, E {}>.plan;
static_assert(en.walk.steps == 1 && en.walk.runs == 2 && en.walk.tiles_per_run == 4 && en.walk.held == Where::None);
static_assert(en.in0.to == Where::SrcA && en.in0.per_tile == 1 && en.in0.per_run == 4 && en.in0.per_step == 0);
static_assert(en.in1.to == Where::SrcB && en.in1.per_tile == 1 && en.in1.per_run == 4 && en.in1.per_step == 0);
static_assert(en.math.binary == BinaryFunction::Add && en.math.math_fidelity == math_fidelity_lofi, "add/sub: LoFi");
inline constexpr const Plan& er = resolved<add_op, c24, r14, E {.bcast = Broadcast::Row}>.plan;
static_assert(er.in1.per_tile == 1 && er.in1.per_run == 0 && er.in1.per_step == 0 && er.in1.broadcast == Broadcast::Row);
inline constexpr const Plan& ec = resolved<sub_op, c24, c21, E {.bcast = Broadcast::Col}>.plan;
static_assert(
    ec.in1.per_tile == 0 && ec.in1.per_run == 1 && ec.in1.per_step == 0 && ec.in1.broadcast == Broadcast::Col && ec.math.binary == BinaryFunction::Sub);
inline constexpr const Plan& es = resolved<mul_op, c24, t11, E {.bcast = Broadcast::Scalar}>.plan;
static_assert(es.in1.per_tile == 0 && es.in1.per_run == 0 && es.in1.per_step == 0 && es.math.binary == BinaryFunction::Mul);
static_assert(es.math.math_fidelity == kernel_settings.math_fidelity, "mul: the kernel's fidelity");
// a window of a wider grid: the row step is the parent's width
inline constexpr const auto& wide = l1_spec<64, 512, F::Float16_b>;
inline constexpr const auto& win  = narrowed_spec<wide, Cols, 4>;
static_assert(resolved<add_op, win, win, E {}>.plan.in0.per_run == 16);

// ---- R-025: reduce (rows, Max): scaler held in SrcB
inline constexpr const Plan& rd = resolved<reduce_op, c24, t11, reduce_modifiers {}>.plan;
static_assert(rd.walk.steps == 1 && rd.walk.runs == 2 && rd.walk.tiles_per_run == 4 && rd.walk.held == Where::SrcB);
static_assert(rd.in0.to == Where::SrcA && rd.in0.per_tile == 1 && rd.in0.per_run == 4);
static_assert(rd.in1.to == Where::SrcB && rd.in1.per_tile == 0 && rd.in1.per_run == 0 && rd.in1.per_step == 0);
static_assert(rd.math.reduce == ReduceKind::Max);
static_assert(resolved<reduce_op, c24, t11, reduce_modifiers {.kind = ReduceKind::Sum}>.config.result.shape.sizes[TileX] == 1, "one tile per tile row");

// ---- R-025: copy: rows*cols tiles in one run; Dest routing for 32-bit data in a 32-bit Dest (R-026)
inline constexpr const auto& d24 = dst_spec<64, 128, kernel_dest_format>;
inline constexpr const Plan& cp  = resolved<copy_op, c24, d24, copy_modifiers {}>.plan;
static_assert(cp.walk.steps == 1 && cp.walk.runs == 1 && cp.walk.tiles_per_run == 8 && cp.in0.per_tile == 1);
static_assert(cp.in0.to == Where::SrcA && cp.in1.to == Where::None);
static_assert(cp.in0.reads == F::Float16_b && cp.in0.writes == F::Float16_b && cp.in0.tile_bytes == 2048 && cp.in0.num_faces == 4 && cp.in0.face_r_dim == 16);
static_assert(cp.in0.layout == Layout::Tilized);
static_assert(resolved<copy_op, c24, d24, copy_modifiers {.transpose = true}>.plan.in0.transpose_faces);
inline constexpr const auto& rm24 = l1_row_major_spec<64, 128, F::Float16_b>;
static_assert(resolved<copy_op, rm24, d24, copy_modifiers {}>.plan.in0.layout == Layout::RowMajor, "D-01: tilize is a row-major stream");
#if LLK2_DEST_FP32
inline constexpr const auto& c24_f32 = l1_spec<64, 128, F::Float32>;
static_assert(resolved<copy_op, c24_f32, d24, copy_modifiers {}>.plan.in0.to == Where::Dest, "32-bit data, 32-bit Dest: straight to Dest");
static_assert(resolved<copy_op, c24_f32, d24, copy_modifiers {.transpose = true}>.plan.in0.to == Where::Dest, "D-06: exact transpose");
inline constexpr const auto& c24_i32 = l1_spec<64, 128, F::Int32>;
inline constexpr const auto& d24_i32 = dst_spec<64, 128, F::Int32>;
static_assert(resolved<copy_op, c24_i32, d24_i32, copy_modifiers {}>.plan.in0.to == Where::Dest, "D-03");
static_assert(resolved<copy_op, c24_i32, d24_i32, copy_modifiers {}>.config.result.format == F::Int32);
#else
static_assert(resolved<copy_op, c24, d24, copy_modifiers {}>.config.result.format == F::Float16_b);
#endif

// ---- pack: the plan the packer runs
inline constexpr const Plan& pk = resolved<pack_op, d24, c24, pack_modifiers {}>.plan;
static_assert(pk.walk.steps == 0 || pk.walk.tiles_per_run == 0, "pack: no unpack walk");
static_assert(pk.pack.writes == F::Float16_b && pk.pack.tile_bytes == 2048 && !pk.pack.untilize && pk.pack.l1_acc == Toggle::Off);
static_assert(pk.pack.in_format == pack_in_format(kernel_dest_format, F::Float16_b, kernel_settings.dest_fp32));
static_assert(resolved<pack_op, d24, rm24, pack_modifiers {.untilize = true}>.plan.pack.untilize, "D-02");
static_assert(resolved<pack_op, d24, c24, pack_modifiers {.relu = true, .l1_acc = Toggle::Runtime}>.plan.pack.l1_acc == Toggle::Runtime);

// ---- vec: the function, region and scale travel in MathPlan; no unpack
inline constexpr const Plan& vx =
    resolved<vec_op, d24, d24, (vec_call {VecFunction::Exp, vec_modifiers {.region = VecRegion::TopFaces, .input_scale = 0x40000000u}})>.plan;
static_assert(
    vx.math.vec == VecFunction::Exp && vx.math.vec_region == VecRegion::TopFaces && vx.math.scale == 0x40000000u && vx.math.vec_form == VecForm::Exact);
static_assert(vx.in0.to == Where::None && vx.in1.to == Where::None);

} // namespace
