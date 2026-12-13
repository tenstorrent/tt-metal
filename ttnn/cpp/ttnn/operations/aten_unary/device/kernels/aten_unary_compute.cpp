// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_unary — compute kernel (TRISC0-2): apply_f_block.
//
// One helper call spans every block of the core: an eltwise chain streams core_tiles work units
// (CopyTile -> SfpuOp -> PackTile), one DEST window per unit, with ONE SFPU element, so the chain hoists its init to
// boot. A unit is a tile, or (Perf 1) half / a quarter of a tile at the front of its CB page; the element then runs on
// the unit's faces only (CT arg 2, a VectorMode). compute_kernel_hw_startup is paid once per kernel launch; there is no
// data-format reconfig inside the call (one input/output format pair). The reader's block quanta are invisible here:
// compute waits/pops 1 input unit and reserves/pushes 1 output unit per DEST window.
//
// Precision: fp32 DEST (fp32_dest_acc_en), exact SFPU functions (math_approx_mode off).
// bfloat16 output: torch rounds the float32 result ONCE to nearest, ties to even. The packer's fp32 -> bf16
// conversion is not that (measured: square(17) = 289 packs to 290, torch gives 288), so an op whose float32 result
// can carry more than bf16's 8 significant bits rounds IN DEST with the SFPU fp32 -> bf16 round-to-nearest-even (bits +
// 0x7FFF + lsb, low 16 bits cleared, stored as fp32). The packer's conversion of that value is then exact: one rounding
// in total. Ops whose result is exactly representable in x's format (neg, abs, relu) skip it. The decision reads the
// output CB's L1 format, so it follows the tensor dtype. (op_design.md, Key Risks row 1.) Since Perf 1 the RNE is
// inside the op's own SFPU element (Bf16Op below; aten_unary_sfpu.hpp): in the op's row loop, or as a second pass in
// the same element. The bf16 output is bit for bit the RNE of the op's float32 result (test_aten_unary_r7_debug.py).
//
// One compute variant per (op, dtype class): the host passes exactly one ATEN_UNARY_OP_<NAME> define, which selects
// the op's float element (FloatOp) and, for the four ops torch defines on int32, its integer element (Int32Op). The
// dtype class is read at compile time from the output CB's L1 format (Int32 -> Int32Op), so it follows the tensor
// dtype with no second host switch. Adding an op or a dtype class adds a branch; it never touches another variant
// (the bf16/f32 instruction streams are unchanged by the int32 elements).
//
// int32 (two's-complement wraparound, torch's results): the input CB is UnpackToDestFp32-tagged on the host, so the
// 32-bit integers land in DEST untouched (no srcA path), are operated on by the integer SFPU instructions, and are
// packed as Int32 (no rounding step: round_to_bf16_in_dest is false for an Int32 output).
// - neg / abs / relu: thin chain structs over negative_tile_int32 / abs_tile_int32 / relu_tile_int32 (kernel_lib has
//   no int32 unary structs; same UnaryOp CRTP as ckl::Negative / ckl::Abs / ckl::Relu).
// - square: ckl::MulIntBinary<Int32, D0, D0, D0> -> mul_int_tile<Int32> (exact low 32 bits of the product), with both
//   operands the same DEST tile. Deviation from op_design.md's `CopyDest<D0, D1, Int32> -> MulIntBinary<Int32>`:
//   BinaryOp documents In0 == In1 as legal for squaring (the SFPU reads both operands of a row before it stores that
//   row), so the copy pass is redundant; and a chain with ONE SFPU element type gets its SFPU init hoisted out of the
//   per-tile loop (two distinct SFPU elements re-issue both inits every tile, mul_int32_init reloads its
//   SFPLOADMACRO templates). Same exact 32-bit wraparound product, never a float32 product.
//
// R4 float-only ops (rsqrt, sqrt, reciprocal, exp, sigmoid, silu): the exact variants (rsqrt / sqrt / exp exact,
// recip_tile with approximation off, sigmoid_tile<fast_and_approx = false>, silu_tile), all in fp32 DEST with
// math_approx_mode off; their bf16 results take the same RNE step as square. They have no int32 element (torch has no
// int32 rsqrt/...; validate() refuses it, and a static_assert keeps an int32 build of these variants from compiling).
//
// R5 float-only ops (cos, sin, tanh, gelu, gelu_tanh, erf, log), same pattern as R4:
// - cos / sin: ckl::Cos<> / ckl::Sin<>. The LLK reduces the argument with a four-stage Cody-Waite split of pi
//   (cos: pi/2) whose first three parts carry <= 9 significant bits, so j * P_k is exact for every quadrant index
//   j < 2^15 (|x| < 51471 rad for cos, 102943 for sin) and only the last stage rounds; the fp32-DEST polynomial
//   (degree 9 on [0, pi/2]) follows. That reduction runs ahead of the polynomial inside the same SFPU pass, so no
//   second reduction pass is added (it would only add a rounding): measured on device at <= 0.27x the golden
//   tolerance (2^-22 rel + 2^-22 abs; max abs error 1.19e-7) for |x| up to 1e5 rad, on Qwen3's rotary angles up to
//   position 40959 and on consecutive floats around k pi/2 (test_aten_unary_trig_range.py).
// - tanh: tanh_tile<fast_and_approx = false> (_sfpu_tanh_fp32_accurate_ in fp32 DEST).
// - gelu: the exact erf form, gelu_tile<fast_and_approx = false> (fp32 DEST: x * (0.5 + 0.5 erf(x / sqrt 2)) with
//   the LLK's n15/d16 rational erf); ckl::Gelu<> calls gelu_tile() whose default is FastLut. Since Perf 2 evaluated
//   by aten_unary_gelu_erf (the same arithmetic bit for bit, rescheduled; GeluErfBody).
// - gelu_tanh: torch's tanh form in fp32 DEST, 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), tanh by the accurate
//   expm1 form (gelu_tanh_tile<fp32, fast = false>'s; since Perf 1 aten_unary_gelu_tanh, the same math rescheduled).
//   Never the FastLut gelu, never gelu_tanh_tile's `fast` (exp_21f) variant.
// - erf: the fp32 n15/d16 rational of calculate_erf<fast = false> under INP_FLOAT32 (never the bf16-grade n8/d8), for
//   both dtypes; since Perf 1 evaluated by aten_unary_erf_impl (same coefficients, cheaper division).
// - log: log_tile<fast_and_approx = false> (fp32 DEST: -inf at 0, NaN below 0).
//
// R6 sfpu_tile_scope / Perf 1 sub-tile units (CT arg 2, a llk VectorMode): the faces every unit's SFPU pass visits. RC
// on whole tiles; R (faces 0-1) / C (faces 0, 2) / None (face 0) when every tile of a non_aligned shape holds logical
// data only there (the writer never writes the other faces from the computed page), and R / None for half / quarter
// units, whose data sits at the front of the CB page. Every op except the exact family (neg, abs, relu, square f32 /
// int32) runs a scoped element, so the scope applies to all of them; the exact family's kernel_lib structs ignore it.
//
// Perf 1 (changelog.md): one SFPU element per (op, dtype), all scoped:
// - FloatOp (float32): the op's own LLK SFPU call with Mode as its vector mode (ATEN_UNARY_SCOPED_ELEMENT: same init,
//   same calculate_* template arguments as its *_tile(), which hardcodes RC), or the rewritten body for gelu_tanh,
//   exp and erf (aten_unary_sfpu.hpp).
// - Bf16Op (bfloat16, the op's float32 result rounded to nearest even in DEST): InLoopRne (the RNE in the op's own row
//   loop: sqrt, rsqrt, log, tanh, square), WithRne (the op's call, then the RNE pass, in one element: reciprocal, sin,
//   cos), the rewritten body with its RNE flag (gelu_tanh, exp, erf; Perf 2: silu, sigmoid, gelu).
// Perf 2 (changelog.md): raw-TTI silu, sigmoid and gelu bodies (one per op for both dtypes), and row_scope: every
// element's rows per face come from CT arg 3 (RI), 8 except on decode geometries (see RI below).
// Raw LLK justification: aten_unary_sfpu.hpp's header (kernel_lib structs hardcode RC and ITERATIONS = 8;
// ckl::Typecast cannot be folded into the op's element; the rewritten bodies' measured gains).
//
// Runtime args: core_tiles (this core's share of the folded unit axis).
// Compile-time args: cb_input_tiles, cb_output_tiles, sfpu_vector_mode, sfpu_row_iterations (RI).

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/dfb_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"  // Negative, Abs, Square
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

#if defined(ATEN_UNARY_OP_RELU) || defined(ATEN_UNARY_OP_SIGMOID) || defined(ATEN_UNARY_OP_SILU) || \
    defined(ATEN_UNARY_OP_TANH) || defined(ATEN_UNARY_OP_GELU) || defined(ATEN_UNARY_OP_GELU_TANH)
// relu, sigmoid, tanh (+ silu via compute_kernel_api.h, gelu / gelu_tanh via gelu.h)
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/activations.hpp"
#endif
#if defined(ATEN_UNARY_OP_RSQRT) || defined(ATEN_UNARY_OP_SQRT) || defined(ATEN_UNARY_OP_RECIPROCAL) || \
    defined(ATEN_UNARY_OP_EXP) || defined(ATEN_UNARY_OP_LOG) || defined(ATEN_UNARY_OP_ERF)
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"  // rsqrt, sqrt, recip, exp, log (+ the SFPU init entry)
#endif
#if defined(ATEN_UNARY_OP_COS) || defined(ATEN_UNARY_OP_SIN)
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/trig.hpp"  // cos, sin
#endif
#if defined(ATEN_UNARY_OP_SQUARE)
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/int.hpp"  // MulIntBinary (int32 square)
#endif

#include <type_traits>

#include "aten_unary_args.hpp"
#include "aten_unary_sfpu.hpp"

namespace ckl = compute_kernel_lib;

constexpr VectorMode sfpu_vector_mode =
    static_cast<VectorMode>(get_compile_time_arg_val(aten_unary::compute_ct::SFPU_VECTOR_MODE));
// Perf 2 row_scope: SFPU row iterations per visited face (CT arg 3). 8 = the whole face; on a decode geometry (one
// tile-row per image with r <= 16 valid rows, VectorMode R / None, tile units) the host passes RI = 2 ceil(r / 4), the
// iterations covering face rows 0..r-1: one iteration is one SFPU vector op over 4 DEST face rows x 8 columns of one
// parity, walked [rows 0-3 even, rows 0-3 odd, rows 4-7 even, ...] (measured, perf_experiments/row_scope
// test_iteration_map), and the face advance is a SETRWC carriage return, independent of how many steps a face ran.
// Rows past r are padding the writer never writes from the computed page. The exact family's kernel_lib structs ignore
// RI as they ignore the vector mode (scoping them measured flat, perf_experiments/row_scope).
constexpr int RI = static_cast<int>(get_compile_time_arg_val(aten_unary::compute_ct::SFPU_ROW_ITERATIONS));
static_assert(RI >= 2 && RI <= 8 && RI % 2 == 0, "row_scope: 2, 4, 6 or 8 SFPU iterations per face");

// int32 DEST elements (two's-complement): thin structs over the integer SFPU LLKs, same CRTP as the float structs.
template <ckl::Dst Slot = ckl::Dst::D0>
struct NegativeInt32 : ckl::UnaryOp<NegativeInt32<Slot>, Slot> {
    static ALWI void init() { negative_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) { negative_tile_int32(ckl::to_u32(Slot) + slot_offset); }
};
template <ckl::Dst Slot = ckl::Dst::D0>
struct AbsInt32 : ckl::UnaryOp<AbsInt32<Slot>, Slot> {
    static ALWI void init() { abs_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) { abs_tile_int32(ckl::to_u32(Slot) + slot_offset); }
};
#if defined(ATEN_UNARY_OP_RELU)
template <ckl::Dst Slot = ckl::Dst::D0>
struct ReluInt32 : ckl::UnaryOp<ReluInt32<Slot>, Slot> {
    static ALWI void init() { relu_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) { relu_tile_int32(ckl::to_u32(Slot) + slot_offset); }
};
#endif

// The op's LLK SFPU call scoped to Mode's faces: its *_tile()'s init and calculate_* call with the template arguments
// it passes, and Mode in place of the VectorMode::RC it hardcodes. At RC it is the *_tile() call itself.
#define ATEN_UNARY_SCOPED_ELEMENT(NAME, INIT_CALL, FN, TEMPLATES, ...)                                                \
    template <VectorMode Mode, ckl::Dst Slot = ckl::Dst::D0>                                                          \
    struct NAME : ckl::UnaryOp<NAME<Mode, Slot>, Slot> {                                                              \
        static ALWI void init() { INIT_CALL; }                                                                        \
        static ALWI void exec_impl(uint32_t slot_offset) {                                                            \
            MATH(SFPU_UNARY_CALL(                                                                                     \
                DST_SYNC_MODE, DST_ACCUM_MODE, FN, TEMPLATES, ckl::to_u32(Slot) + slot_offset, Mode, ##__VA_ARGS__)); \
        }                                                                                                             \
    };

// bf16: the op's element, then the RNE pass over the same faces, as ONE element (init = the op's alone: the pass keeps
// its constants in ordinary LREGs, so the chain runs the init once instead of two clashing inits every unit).
template <class Op, VectorMode Mode, ckl::Dst Slot = ckl::Dst::D0>
struct WithRne : ckl::UnaryOp<WithRne<Op, Mode, Slot>, Slot> {
    static ALWI void init() { Op::init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        Op::exec_impl(slot_offset);
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, aten_unary_rne_bf16_pass, (RI), ckl::to_u32(Slot) + slot_offset, Mode));
    }
};

#if defined(ATEN_UNARY_OP_SQRT) || defined(ATEN_UNARY_OP_RSQRT) || defined(ATEN_UNARY_OP_LOG) || \
    defined(ATEN_UNARY_OP_TANH) || defined(ATEN_UNARY_OP_SQUARE)
// bf16: the op LLK's own per-row body with the RNE before the store (aten_unary_row_rne); init = the op's, plus the RNE
// constants in Prgm1 / Prgm2 for the ops whose init leaves them free (aten_unary_rne_consts == 1).
template <class Op, VectorMode Mode, ckl::Dst Slot = ckl::Dst::D0>
struct InLoopRne : ckl::UnaryOp<InLoopRne<Op, Mode, Slot>, Slot> {
    static ALWI void init() {
        Op::init();
        if constexpr (aten_unary_rne_consts == 1) {
            MATH((::ckernel::sfpu::aten_unary_round_bf16_init()));
        }
    }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            aten_unary_row_rne,
            (::ckernel::sfpu::AtenUnaryRowBody, aten_unary_rne_consts, aten_unary_rne_unroll8, RI),
            ckl::to_u32(Slot) + slot_offset,
            Mode));
    }
};
#endif

// A rewritten body of aten_unary_sfpu.hpp (gelu_tanh, exp, erf; Perf 2: silu, sigmoid): Rne = bf16 output (RNE
// in-register), else float32.
#define ATEN_UNARY_BODY_ELEMENT(NAME, SFPU_TYPE, INIT_FN, FN, ...)                                                    \
    template <bool Rne, VectorMode Mode, ckl::Dst Slot = ckl::Dst::D0>                                                \
    struct NAME : ckl::UnaryOp<NAME<Rne, Mode, Slot>, Slot> {                                                         \
        static ALWI void init() {                                                                                     \
            MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<SFPU_TYPE>(::ckernel::sfpu::INIT_FN)));                 \
        }                                                                                                             \
        static ALWI void exec_impl(uint32_t slot_offset) {                                                            \
            MATH(SFPU_UNARY_CALL(                                                                                     \
                DST_SYNC_MODE, DST_ACCUM_MODE, FN, (Rne, RI, ##__VA_ARGS__), ckl::to_u32(Slot) + slot_offset, Mode)); \
        }                                                                                                             \
    };

#if defined(ATEN_UNARY_OP_RSQRT)
// rsqrt_tile<RsqrtMode::Default>'s call: NaN for x < 0, inf at 0, 0 at inf (FAST_APPROX = false).
ATEN_UNARY_SCOPED_ELEMENT(RsqrtScoped, rsqrt_tile_init(), calculate_rsqrt, (APPROX, RI, DST_ACCUM_MODE, false))
#elif defined(ATEN_UNARY_OP_SQRT)
ATEN_UNARY_SCOPED_ELEMENT(SqrtScoped, sqrt_tile_init(), calculate_sqrt, (APPROX, RI, DST_ACCUM_MODE, false))
#elif defined(ATEN_UNARY_OP_RECIPROCAL)
// recip_tile's call (calculate_reciprocal<APPROX = off, fp32 DEST>: the fp32 SFPLOADMACRO pipeline, which handles any
// iteration count) with ITERATIONS = RI: recip_tile hardcodes 8.
template <VectorMode Mode, ckl::Dst Slot = ckl::Dst::D0>
struct RecipScoped : ckl::UnaryOp<RecipScoped<Mode, Slot>, Slot> {
    static ALWI void init() { recip_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_reciprocal,
            (APPROX, DST_ACCUM_MODE, RI),
            ckl::to_u32(Slot) + slot_offset,
            Mode));
    }
};
#elif defined(ATEN_UNARY_OP_EXP)
ATEN_UNARY_BODY_ELEMENT(ExpBody, ::SfpuType::exponential, aten_unary_exp_init, aten_unary_exp_impl, false, true)
#elif defined(ATEN_UNARY_OP_SIGMOID)
// Perf 2: the raw-TTI exp(-|x|) body (aten_unary_sfpu.hpp), both dtypes.
ATEN_UNARY_BODY_ELEMENT(SigmoidBody, ::SfpuType::sigmoid, aten_unary_silu_init, aten_unary_sigmoid)
#elif defined(ATEN_UNARY_OP_SILU)
// Perf 2: the raw-TTI exp(-|x|) body (aten_unary_sfpu.hpp), both dtypes (replaces R7's SiluRoundBf16 and the LLK call).
ATEN_UNARY_BODY_ELEMENT(SiluBody, ::SfpuType::silu, aten_unary_silu_init, aten_unary_silu)
#elif defined(ATEN_UNARY_OP_COS)
// four-stage Cody-Waite reduction by pi/2 + fp32 polynomial (see the file header)
ATEN_UNARY_SCOPED_ELEMENT(CosScoped, cos_tile_init(), calculate_cosine, (APPROX, DST_ACCUM_MODE, RI))
#elif defined(ATEN_UNARY_OP_SIN)
ATEN_UNARY_SCOPED_ELEMENT(SinScoped, sin_tile_init(), calculate_sine, (APPROX, DST_ACCUM_MODE, RI))
#elif defined(ATEN_UNARY_OP_TANH)
ATEN_UNARY_SCOPED_ELEMENT(TanhScoped, tanh_tile_init(), calculate_tanh, (false, DST_ACCUM_MODE, RI))
#elif defined(ATEN_UNARY_OP_GELU)
// Perf 2: the exact erf form, calculate_gelu<false, fp32> bit for bit (never the FastLut default), as the raw-TTI body
// of aten_unary_sfpu.hpp. Its coefficients live in a DEST table in slots 1-3 of the unit's DEST section, written per
// unit between the SFPU start and the face loop (the pack clears the section after every unit): one unit per DEST
// window, in slot 0 (this kernel's chain).
template <bool Rne, VectorMode Mode, ckl::Dst Slot = ckl::Dst::D0>
struct GeluErfBody : ckl::UnaryOp<GeluErfBody<Rne, Mode, Slot>, Slot> {
    static_assert(Slot == ckl::Dst::D0, "gelu: the DEST table needs the unit in slot 0 with slots 1-3 free");
    static ALWI void init() {
        MATH(
            (::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::gelu>(::ckernel::sfpu::aten_unary_gelu_erf_init)));
    }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH((_llk_math_eltwise_sfpu_start_(ckl::to_u32(Slot) + slot_offset)));
        MATH((::ckernel::sfpu::aten_unary_gelu_erf_table<static_cast<int>(Mode)>()));
        MATH((_llk_math_eltwise_sfpu_apply_vector_mode_(::ckernel::sfpu::aten_unary_gelu_erf<Rne, RI>, Mode)));
        MATH((_llk_math_eltwise_sfpu_done_()));
    }
};
// gelu-bf16: the bfloat16 path's own body (aten_unary_sfpu.hpp, aten_unary_gelu_bf16): no DEST table.
ATEN_UNARY_BODY_ELEMENT(GeluBf16Body, ::SfpuType::gelu, aten_unary_gelu_bf16_init, aten_unary_gelu_bf16)
#elif defined(ATEN_UNARY_OP_GELU_TANH)
ATEN_UNARY_BODY_ELEMENT(GeluTanhBody, ::SfpuType::gelu_tanh, aten_unary_gelu_tanh_init, aten_unary_gelu_tanh)
#elif defined(ATEN_UNARY_OP_ERF)
ATEN_UNARY_BODY_ELEMENT(ErfBody, ::SfpuType::erf, aten_unary_erf_init, aten_unary_erf_impl, 3, true)
#elif defined(ATEN_UNARY_OP_LOG)
ATEN_UNARY_SCOPED_ELEMENT(
    LogScoped, log_tile_init<false>(), calculate_log, (APPROX, false, false, DST_ACCUM_MODE, RI), 0)
#endif

// Per op: FloatOp (float32), Bf16Op (bfloat16 output: f rounded once to nearest even; = FloatOp when f is exact in
// x's format) and Int32Op (only the four ops torch defines on int32; validate() refuses int32 with any other op).
constexpr VectorMode M = sfpu_vector_mode;
#if defined(ATEN_UNARY_OP_NEG)
using FloatOp = ckl::Negative<>;  // sign flip
using Bf16Op = FloatOp;
using Int32Op = NegativeInt32<>;  // 0 - x, wraps: neg(-2^31) = -2^31
#elif defined(ATEN_UNARY_OP_ABS)
using FloatOp = ckl::Abs<>;  // sign clear
using Bf16Op = FloatOp;
using Int32Op = AbsInt32<>;  // SFPABS on the integer, wraps: abs(-2^31) = -2^31
#elif defined(ATEN_UNARY_OP_RELU)
using FloatOp = ckl::Relu<>;  // max(x, 0)
using Bf16Op = FloatOp;
using Int32Op = ReluInt32<>;  // integer compare against 0
#elif defined(ATEN_UNARY_OP_SQUARE)
// SFPU x * x in fp32 DEST: one IEEE rounding (SFPMAD); NOT the FPU square<> convenience (19-bit srcA/srcB operands).
using FloatOp = ckl::Square<>;
using Bf16Op = InLoopRne<ckl::Square<>, M>;
// x * x as the exact low 32 bits of the integer product (46341^2 = -2147479015, 65536^2 = 0); see the file header.
using Int32Op = ckl::MulIntBinary<DataFormat::Int32, ckl::Dst::D0, ckl::Dst::D0, ckl::Dst::D0>;
#elif defined(ATEN_UNARY_OP_RSQRT)
using FloatOp = RsqrtScoped<M>;
using Bf16Op = InLoopRne<FloatOp, M>;
#elif defined(ATEN_UNARY_OP_SQRT)
using FloatOp = SqrtScoped<M>;
using Bf16Op = InLoopRne<FloatOp, M>;
#elif defined(ATEN_UNARY_OP_RECIPROCAL)
using FloatOp = RecipScoped<M>;
using Bf16Op = WithRne<FloatOp, M>;  // recip_tile is an SFPLOADMACRO pipeline: no per-row body to fuse into
#elif defined(ATEN_UNARY_OP_EXP)
using FloatOp = ExpBody<false, M>;
using Bf16Op = ExpBody<true, M>;
#elif defined(ATEN_UNARY_OP_SIGMOID)
using FloatOp = SigmoidBody<false, M>;
using Bf16Op = SigmoidBody<true, M>;
#elif defined(ATEN_UNARY_OP_SILU)
using FloatOp = SiluBody<false, M>;
using Bf16Op = SiluBody<true, M>;
#elif defined(ATEN_UNARY_OP_COS)
using FloatOp = CosScoped<M>;
using Bf16Op = WithRne<FloatOp, M>;  // no inline per-row body exposed by the LLK
#elif defined(ATEN_UNARY_OP_SIN)
using FloatOp = SinScoped<M>;
using Bf16Op = WithRne<FloatOp, M>;
#elif defined(ATEN_UNARY_OP_TANH)
using FloatOp = TanhScoped<M>;
using Bf16Op = InLoopRne<FloatOp, M>;
#elif defined(ATEN_UNARY_OP_GELU)
using FloatOp = GeluErfBody<false, M>;
using Bf16Op = GeluBf16Body<true, M>;  // gelu-bf16: within 1 bf16 ULP over x > -4.4, half the instructions
#elif defined(ATEN_UNARY_OP_GELU_TANH)
using FloatOp = GeluTanhBody<false, M>;
using Bf16Op = GeluTanhBody<true, M>;
#elif defined(ATEN_UNARY_OP_ERF)
using FloatOp = ErfBody<false, M>;
using Bf16Op = ErfBody<true, M>;
#elif defined(ATEN_UNARY_OP_LOG)
using FloatOp = LogScoped<M>;
using Bf16Op = InLoopRne<FloatOp, M>;
#else
#error "aten_unary compute: exactly one ATEN_UNARY_OP_<NAME> define is required"
#endif
#if defined(ATEN_UNARY_OP_NEG) || defined(ATEN_UNARY_OP_ABS) || defined(ATEN_UNARY_OP_RELU)
constexpr bool result_exact_in_input_format = true;  // no rounding step exists
constexpr bool has_int32_variant = true;
#elif defined(ATEN_UNARY_OP_SQUARE)
constexpr bool result_exact_in_input_format = false;
constexpr bool has_int32_variant = true;
#else
using Int32Op = FloatOp;  // never selected: static_assert below (validate() row 3 refuses int32 for these ops)
constexpr bool result_exact_in_input_format = false;
constexpr bool has_int32_variant = false;
#endif

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(aten_unary::compute_ct::CB_INPUT_TILES);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(aten_unary::compute_ct::CB_OUTPUT_TILES);

    // Dtype class from the output CB's L1 format (= x.dtype): it picks the int32 element and the bf16 rounding.
    constexpr uint32_t output_format = ckl::dfb_l1_format<cb_output_tiles>();
    constexpr bool int32_class = output_format == static_cast<uint32_t>(DataFormat::Int32);
    static_assert(!int32_class || has_int32_variant, "aten_unary compute: this op has no int32 variant");
    constexpr bool round_to_bf16_in_dest =
#ifdef ATEN_UNARY_ABLATE_RNE  // perf ablation only (wrong bf16 rounding by design): the float32 element on bf16
        false &&
#endif
        !result_exact_in_input_format && output_format == static_cast<uint32_t>(DataFormat::Float16_b);
    using SfpuOp = std::conditional_t<int32_class, Int32Op, std::conditional_t<round_to_bf16_in_dest, Bf16Op, FloatOp>>;

    const uint32_t core_tiles = get_arg_val<uint32_t>(aten_unary::compute_rt::CORE_TILES);

    // Caller-owned engine init (chain contract): first statement before any chain call.
    {
        MaybeDeviceZoneScope("compute_startup");
        compute_kernel_hw_startup(cb_input_tiles, cb_output_tiles);
    }

    DataflowBuffer input_tiles(cb_input_tiles);
    DataflowBuffer output_tiles(cb_output_tiles);

    if (core_tiles == 0) {
        return;  // zero-volume tensor: the single dispatched core has no work
    }

    // apply_f_block over every block of this core: per-unit streaming (wait/pop 1 input, reserve/push 1 output).
    constexpr auto input_spec = ckl::input(cb_input_tiles);
    constexpr auto output_spec = ckl::output(cb_output_tiles);
    const auto shape = ckl::IterationShape::tiles(core_tiles);
    // compute_chain: the whole per-core chain (OCCUPANCY on each TRISC: unpack's number includes its per-unit
    // cb_wait_front on the reader, pack's its cb_reserve_back on the writer, math's the hardware stalls between them;
    // the chain owns its CB lifecycle per unit, so the waits cannot be hoisted out of this zone). Its payload cost
    // comes from ablation (CKL_ELTWISE_CHAIN_SKIP_COMPUTE), not from this number.
    MaybeDeviceZoneScope("compute_chain");
    // The unary<SfpuOp> convenience body, spelled out so SfpuOp may also be a DEST-binary element (int32 square).
    ckl::eltwise_chain(
        shape, ckl::CopyTile<input_spec>{input_tiles}, SfpuOp{}, ckl::PackTile<output_spec>{output_tiles});
}
