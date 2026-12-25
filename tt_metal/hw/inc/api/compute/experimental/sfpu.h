// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Quasar SFPU compute API: SfpuOp<OP, REG, TILES...> names one op, the route it runs on and the tiles it works on; its
// functions run it, all on the SFPU thread (TRISC3). The tile formats come from TILES at compile time. Call init()
// before the per-tile calls, and again after any other SFPU init.

#pragma once

#ifndef ARCH_QUASAR
#error "api/compute/experimental/sfpu.h is Quasar-only"
#endif

#include <type_traits>

#include "api/compute/common_globals.h"
#include "api/compute/compute_kernel_api.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_ops.h"
#include "llk_compute_api_claim.h"
#include "sfpi.h"  // sfpi::DataLayout in Dest<> is named on every thread
#include "sfpu_reg.h"

// Every op with a tag, on the thread that runs them. Each op header brings the math of its tags (math_for).
#ifdef TRISC_ISOLATE_SFPU
#include "ckernel_sfpu_abs.h"
#include "ckernel_sfpu_activations.h"
#include "ckernel_sfpu_add.h"
#include "ckernel_sfpu_add1.h"
#include "ckernel_sfpu_atan2.h"
#include "ckernel_sfpu_binary.h"
#include "ckernel_sfpu_binary_bitwise.h"
#include "ckernel_sfpu_binary_comp.h"
#include "ckernel_sfpu_binary_fmod.h"
#include "ckernel_sfpu_binary_max_min.h"
#include "ckernel_sfpu_binary_pow.h"
#include "ckernel_sfpu_binary_remainder.h"
#include "ckernel_sfpu_binop_with_unary.h"
#include "ckernel_sfpu_bitwise.h"
#include "ckernel_sfpu_bitwise_not.h"
#include "ckernel_sfpu_cast_fp32_to_fp16a.h"
#include "ckernel_sfpu_cbrt.h"
#include "ckernel_sfpu_celu.h"
#include "ckernel_sfpu_clamp.h"
#include "ckernel_sfpu_clamped_silu_glu.h"
#include "ckernel_sfpu_comp.h"
#include "ckernel_sfpu_copy_dest_values.h"
#include "ckernel_sfpu_digamma.h"
#include "ckernel_sfpu_div_int32.h"
#include "ckernel_sfpu_div_int32_floor.h"
#include "ckernel_sfpu_elu.h"
#include "ckernel_sfpu_erf.h"
#include "ckernel_sfpu_erfc.h"
#include "ckernel_sfpu_erfinv.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_exp2.h"
#include "ckernel_sfpu_expm1.h"
#include "ckernel_sfpu_fill.h"
#include "ckernel_sfpu_fmod.h"
#include "ckernel_sfpu_gcd.h"
#include "ckernel_sfpu_gelu.h"
#include "ckernel_sfpu_hardmish.h"
#include "ckernel_sfpu_hardshrink.h"
#include "ckernel_sfpu_heaviside.h"
#include "ckernel_sfpu_i0.h"
#include "ckernel_sfpu_i1.h"
#include "ckernel_sfpu_identity.h"
#include "ckernel_sfpu_isclose.h"
#include "ckernel_sfpu_isinf_isnan.h"
#include "ckernel_sfpu_lcm.h"
#include "ckernel_sfpu_lgamma.h"
#include "ckernel_sfpu_log.h"
#include "ckernel_sfpu_log1p.h"
#include "ckernel_sfpu_logaddexp.h"
#include "ckernel_sfpu_logaddexp2.h"
#include "ckernel_sfpu_logical_not.h"
#include "ckernel_sfpu_logsigmoid.h"
#include "ckernel_sfpu_mask.h"
#include "ckernel_sfpu_mish.h"
#include "ckernel_sfpu_mul_int32.h"
#include "ckernel_sfpu_negative.h"
#include "ckernel_sfpu_polygamma.h"
#include "ckernel_sfpu_prelu.h"
#include "ckernel_sfpu_quant.h"
#include "ckernel_sfpu_rdiv.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_relu.h"
#include "ckernel_sfpu_remainder.h"
#include "ckernel_sfpu_rounding_ops.h"
#include "ckernel_sfpu_rpow.h"
#include "ckernel_sfpu_rsqrt.h"
#include "ckernel_sfpu_rsub_int32.h"
#include "ckernel_sfpu_selu.h"
#include "ckernel_sfpu_shift.h"
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_sfpu_sigmoid_appx.h"
#include "ckernel_sfpu_sign.h"
#include "ckernel_sfpu_signbit.h"
#include "ckernel_sfpu_silu.h"
#include "ckernel_sfpu_situ_glu.h"
#include "ckernel_sfpu_softcap.h"
#include "ckernel_sfpu_softplus.h"
#include "ckernel_sfpu_softshrink.h"
#include "ckernel_sfpu_softsign.h"
#include "ckernel_sfpu_sqrt.h"
#include "ckernel_sfpu_square.h"
#include "ckernel_sfpu_tanh.h"
#include "ckernel_sfpu_tanh_derivative.h"
#include "ckernel_sfpu_tanhshrink.h"
#include "ckernel_sfpu_threshold.h"
#include "ckernel_sfpu_trigonometry.h"
#include "ckernel_sfpu_typecast.h"
#include "ckernel_sfpu_typecast_int32_fp32.h"
#include "ckernel_sfpu_unary_comp.h"
#include "ckernel_sfpu_unary_max_min.h"
#include "ckernel_sfpu_unary_power.h"
#include "ckernel_sfpu_unary_shift.h"
#include "ckernel_sfpu_xielu.h"
#include "cpack_common.h"
#include "llk_sfpu_srcs_api.h"
#endif

namespace ckernel {

using sfpu::SfpuReg;

// The op tags are in ckernel_sfpu_ops.h; op::Exp<> defaults to the kernel's APPROX constant.
namespace op {

template <bool APPROXIMATION_MODE = APPROX>
struct Exp;

}  // namespace op

// clang-format off
/**
 * The tiles of an SfpuOp, named in its alias. DFB ids are compile-time (constexpr uint32_t id = dfb::in;).
 *
 * | Tag                      | The tiles                                                                          |
 * |--------------------------|------------------------------------------------------------------------------------|
 * | Dest<DFB_IDS...>         | Float tiles in Dest that came from these DFBs: copied (copy_tile) or left by an    |
 * |                          | FPU op that read them. Every DFB named must give the same Dest layout.             |
 * | Dest<sfpi::DataLayout>   | Tiles in Dest in this layout, stated outright. Integer tiles are always stated:    |
 * |                          | I32 is two's-complement Int32, SM32 is sign-magnitude Int32 (what the FPU leaves). |
 * | Unpack<DFB_IDS...>       | The L1 inputs of a SrcS op, one DFB per input, in the order unpack() takes them.   |
 * | Pack<DFB_ID>             | The L1 output of a SrcS op: the DFB pack() takes.                                  |
 */
// clang-format on
template <auto... TILES>
struct Dest {};
// TODO: Unpack<> and Pack<> will also take an LLKOperand type, so a tile from any source (not only a DFB) can be used.
template <auto... DFB_IDS>
struct Unpack {};
template <auto DFB_ID>
struct Pack {};

namespace detail {

#ifdef TRISC_ISOLATE_SFPU
// True when every one of these DFBs holds 32x32 tiles: the only tile size an op addresses in Dest, and what the SrcS
// pipeline moves (a smaller DFB entry would be overrun).
template <auto... DFB_IDS>
inline constexpr bool sfpu_tiles_32x32 =
    ((unpack_tile_r_dim[DFB_IDS] == TILE_R_DIM && unpack_tile_c_dim[DFB_IDS] == TILE_C_DIM) && ...);

// Layout of float Dest tiles that came from one DFB. An integer DFB does not say how Dest encodes its values.
template <auto DFB_ID>
constexpr sfpi::DataLayout sfpu_dest_layout_of() {
    static_assert(std::is_integral_v<decltype(DFB_ID)>, "Dest<> takes DFB ids or one sfpi::DataLayout");
    constexpr DataFormat format = static_cast<DataFormat>(unpack_dst_format[DFB_ID]);
    static_assert(
        !sfpu::detail::format_in(kInt32DestCompatibleMask, format),
        "integer Dest tiles: state the layout, Dest<sfpi::DataLayout::I32> (two's complement) or "
        "Dest<sfpi::DataLayout::SM32> (sign-magnitude)");
    return sfpu::dest_layout<format, DST_ACCUM_MODE>();
}

// Layout of the Dest tiles a Dest<> tag names.
template <typename DEST>
struct sfpu_dest_tiles {
    static_assert(sizeof(DEST) == 0, "Dest tiles are named Dest<dfb ids...> or Dest<sfpi::DataLayout>");
};
template <auto FIRST, auto... MORE>
struct sfpu_dest_tiles<Dest<FIRST, MORE...>> {
    static constexpr sfpi::DataLayout layout = [] {
        if constexpr (std::is_same_v<decltype(FIRST), sfpi::DataLayout>) {
            static_assert(sizeof...(MORE) == 0, "Dest<> takes one sfpi::DataLayout");
            static_assert(
                FIRST != sfpi::DataLayout::U32,
                "Dest<sfpi::DataLayout::U32>: the SFPU model has no U32 layout; Int32 tiles are I32 or SM32");
            constexpr bool is_32bit =
                FIRST == sfpi::DataLayout::F32 || FIRST == sfpi::DataLayout::I32 || FIRST == sfpi::DataLayout::SM32;
            static_assert(is_32bit == DST_ACCUM_MODE, "this layout does not match the Dest width of the kernel");
            return FIRST;
        } else {
            static_assert(sfpu_tiles_32x32<FIRST, MORE...>, "SfpuOp takes 32x32 Dest tiles");
            static_assert(
                ((sfpu_dest_layout_of<FIRST>() == sfpu_dest_layout_of<MORE>()) && ...),
                "the DFBs of Dest<> must give the same Dest layout");
            return sfpu_dest_layout_of<FIRST>();
        }
    }();
};

// The scale of these ops is a second Dest tile loaded as F32; SrcS has one input layout.
template <typename OP>
inline constexpr bool sfpu_op_dest_only = std::is_same_v<OP, op::Requant> || std::is_same_v<OP, op::Dequant>;

// MATH::init(values...), the value init of a math that has one; the init() of the op type runs first.
template <typename MATH, typename... VALUES>
ALWI void sfpu_op_init_program(const VALUES... values) {
    static_assert(
        sizeof...(VALUES) == sfpu::detail::init_values<MATH>,
        "SfpuOp::init(): wrong number of values for this op tag (its doc states the init values)");
    static_assert(
        ((std::is_integral_v<VALUES> && !std::is_same_v<VALUES, bool> && sizeof(VALUES) <= sizeof(std::uint32_t)) &&
         ...),
        "SfpuOp::init(): the values are uint32_t (a float as its fp32 bits)");
    if constexpr (sizeof...(VALUES) != 0 && sizeof...(VALUES) == sfpu::detail::init_values<MATH>) {
        MATH::init(static_cast<std::uint32_t>(values)...);
    }
}

// True when the setup() of MATH takes exactly these values, a float only where it takes a float; a math without
// setup() takes none.
template <typename MATH, typename... VALUES>
inline constexpr bool sfpu_math_takes_values = [] {
    if constexpr (sfpu::detail::has_setup<MATH>) {
        return std::is_invocable_v<decltype(&MATH::setup), VALUES...> && sfpu::detail::setup_takes<MATH, VALUES...>();
    } else {
        return sizeof...(VALUES) == 0;
    }
}();

// L1 format of a DFB unpack() reads, and of a DFB pack() writes.
template <auto DFB_ID>
inline constexpr DataFormat sfpu_l1_in_format = static_cast<DataFormat>(unpack_src_format[DFB_ID]);
template <auto DFB_ID>
inline constexpr DataFormat sfpu_l1_out_format = static_cast<DataFormat>(pack_dst_format[DFB_ID]);

template <auto DFB_ID>
inline constexpr bool sfpu_l1_out_tiles_32x32 =
    pack_tile_r_dim[DFB_ID] == TILE_R_DIM && pack_tile_c_dim[DFB_ID] == TILE_C_DIM;

// L1 format of the first input, and whether every input has it: unpack() of a SrcS op takes one L1 format for all
// its inputs.
template <auto DFB_ID, auto... MORE>
inline constexpr DataFormat sfpu_l1_first_format = sfpu_l1_in_format<DFB_ID>;
template <auto DFB_ID, auto... MORE>
inline constexpr bool sfpu_l1_same_format = ((sfpu_l1_in_format<DFB_ID> == sfpu_l1_in_format<MORE>) && ...);

// True when the packer converts SrcS tiles of LAYOUT to the L1 format of this DFB (the packer conversion table).
template <sfpi::DataLayout LAYOUT, auto DFB_ID>
inline constexpr bool sfpu_l1_out_packs_from = pack::is_quasar_pack_reconfig_pair_supported(
    static_cast<std::uint32_t>(sfpu::SrcsLayout<LAYOUT>::format), static_cast<std::uint32_t>(pack_dst_format[DFB_ID]));

// Debug check of "call init() again after any other SFPU init": the op type whose SfpuOp::init() or reinit() ran last
// on this thread. Only LLK_ASSERT_BLOCK writes it and LLK_ASSERT reads it, like quant_assert_body_key, so without
// ENABLE_LLK_ASSERT it is declared, never defined, and no code is made for it.
#ifdef ENABLE_LLK_ASSERT
inline const void* sfpu_op_assert_last_init = nullptr;
#else
extern const void* sfpu_op_assert_last_init;
#endif
template <typename OP_TYPE>
inline char sfpu_op_assert_key = 0;  // one address per op type

template <typename OP_TYPE>
ALWI void sfpu_op_note_init() {
    LLK_COMPUTE_API_CLAIM(legacy, 2_0);  // every SfpuOp init on the SFPU thread passes here; emits no code
    LLK_ASSERT_BLOCK(sfpu_op_assert_last_init = &sfpu_op_assert_key<OP_TYPE>);
}
template <typename OP_TYPE>
ALWI void sfpu_op_check_init() {
    LLK_ASSERT(
        sfpu_op_assert_last_init == &sfpu_op_assert_key<OP_TYPE>,
        "SfpuOp: init() or reinit() of this op must be the last SfpuOp init before its tile()");
}

// Debug check: the DFB passed to unpack() or pack() is the one the alias names.
template <typename DFB>
ALWI void sfpu_srcs_check_dfb(const DFB& dfb, const std::uint32_t dfb_id) {
    LLK_ASSERT(dfb.get_id() == dfb_id, "SfpuOp: unpack() and pack() take the DFBs of Unpack<> and Pack<>, in order");
}
#endif

}  // namespace detail

// clang-format off
/**
 * One SFPU op on one route, on 32x32 tiles. Name it once with a using-alias and call its functions; every function
 * expands to nothing on the threads that do not run the op.
 *
 * | Template Parameter | Description                                             | Type          | Valid Range                  | Required |
 * |--------------------|---------------------------------------------------------|---------------|------------------------------|----------|
 * | OP                 | The op tag (namespace op)                               | struct        | op::*                        | True     |
 * | REG                | Dest: tiles in Dest. SrcS: the SrcS pipeline, L1 to L1  | SfpuReg       | SfpuReg::Dest, SfpuReg::SrcS | True     |
 * | TILES              | Dest<>, Unpack<>, Pack<>: the tiles the op works on     | struct        | see each specialization      | True     |
 */
// clang-format on
template <typename OP, SfpuReg REG, typename... TILES>
struct SfpuOp {
    static_assert(
        sizeof(OP) == 0,
        "SfpuOp<OP, SfpuReg::Dest, Dest<...>> or SfpuOp<OP, SfpuReg::SrcS, [Dest<...>,] Unpack<input dfb ids...>, "
        "Pack<output dfb id>>");
};

// clang-format off
/**
 * OP on Dest, on the SFPU thread (TRISC3). Call init() before the first tile(), and again after any other SFPU init.
 * Every tile() sits between tile_regs_borrow<FROM, DstClient::SFPU>() and tile_regs_return, FROM = DstClient::MATH
 * before tile_regs_commit or DstClient::PACK after tile_regs_wait.
 *
 * | Template Parameter | Description                                                    | Type | Valid Range                               | Required |
 * |--------------------|----------------------------------------------------------------|------|-------------------------------------------|----------|
 * | DEST               | The Dest tiles: every input and the output are in this layout  | Dest | Dest<dfb ids...>, Dest<sfpi::DataLayout>  | True     |
 */
// clang-format on
template <typename OP, typename DEST>
struct SfpuOp<OP, SfpuReg::Dest, DEST> {
    // Set up the SFPU for this op. values: those the init of the op takes (Fmod, Remainder, Quant, Requant, Dequant).
    template <typename... VALUES>
    ALWI static void init([[maybe_unused]] VALUES... values) {
        SFPU((Op::init()));
        SFPU((detail::sfpu_op_note_init<Op>()));
        SFPU((detail::sfpu_op_init_program<sfpu::math_for_t<OP, layout>>(values...)));
    }

    // clang-format off
    /**
     * Run a one-input op on one Dest tile, in place, or a fill into it. DST must be acquired via *acquire_dst*
     * and the SFPU thread must hold the Dest loan: tile_regs_borrow.
     * An op that takes values needs vector_mode written before them: tile(idst, VectorMode::RC, value).
     * The kernel packs from the result layout of the tag, which can differ from the loaded one (a typecast).
     *
     * Return value: None
     *
     * | Argument    | Description                                     | Type       | Valid Range                                    | Required |
     * |-------------|-------------------------------------------------|------------|------------------------------------------------|----------|
     * | idst        | The index of the tile in DST                    | uint32_t   | Must be less than the acquired size of DST REG | True     |
     * | vector_mode | The faces to compute                            | VectorMode | R, C, RC, None, RC_custom                      | False    |
     * | values      | The run-time values of the op, in the order the | per op tag | See the op tag (namespace op)                  | Per op   |
     * |             | op tag lists them                               |            |                                                |          |
     */
    // clang-format on
    template <typename... VALUES>
    ALWI static void tile(uint32_t idst, VectorMode vector_mode = VectorMode::RC, [[maybe_unused]] VALUES... values) {
#ifdef TRISC_ISOLATE_SFPU
        static_assert(inputs <= 1, "this op takes two Dest tiles: tile(idst0, idst1, odst)");
        static_assert(takes_values<VALUES...>, "SfpuOp::tile(): wrong run-time values for this op tag");
#endif
        SFPU((detail::sfpu_op_check_init<Op>()));
        SFPU((Op::template run<DST_SYNC_MODE, DST_ACCUM_MODE>(idst, vector_mode, values...)));
    }

    // clang-format off
    /**
     * Run a two-input op on two Dest tiles, writing a third (odst may equal idst0 or idst1; Mask and MaskPosinf
     * are cheaper with odst == idst0). DST must be acquired via *acquire_dst* and the SFPU thread must hold the Dest
     * loan: tile_regs_borrow. An op that takes values needs vector_mode written before them:
     * tile(idst0, idst1, odst, VectorMode::RC, value).
     * The kernel packs from the result layout of the tag, which can differ from the loaded one (Quant, Dequant).
     *
     * Return value: None
     *
     * | Argument    | Description                                     | Type       | Valid Range                                    | Required |
     * |-------------|-------------------------------------------------|------------|------------------------------------------------|----------|
     * | idst0       | The index of the first operand in DST           | uint32_t   | Must be less than the acquired size of DST REG | True     |
     * | idst1       | The index of the second operand in DST          | uint32_t   | Must be less than the acquired size of DST REG | True     |
     * | odst        | The index of the output tile in DST             | uint32_t   | Must be less than the acquired size of DST REG | True     |
     * | vector_mode | The faces to compute                            | VectorMode | R, C, RC, None, RC_custom                      | False    |
     * | values      | The run-time values of the op, in the order the | per op tag | See the op tag (namespace op)                  | Per op   |
     * |             | op tag lists them                               |            |                                                |          |
     */
    // clang-format on
    template <typename... VALUES>
    ALWI static void tile(
        uint32_t idst0,
        uint32_t idst1,
        uint32_t odst,
        VectorMode vector_mode = VectorMode::RC,
        [[maybe_unused]] VALUES... values) {
#ifdef TRISC_ISOLATE_SFPU
        static_assert(inputs == 2, "this op takes one Dest tile: tile(idst)");
        static_assert(takes_values<VALUES...>, "SfpuOp::tile(): wrong run-time values for this op tag");
#endif
        SFPU((detail::sfpu_op_check_init<Op>()));
        SFPU((Op::template run<DST_SYNC_MODE, DST_ACCUM_MODE>(idst0, idst1, odst, vector_mode, values...)));
    }

    // The layout the op leaves its result in. The next op of a chain names its tiles Dest<ThisOp::out_layout>. A bf16
    // result in a 32-bit Dest is stored as fp32 and reported as F32. Exception: a Typecast to a layout of the other
    // Dest width (F16a, U16, SM16 in a 32-bit Dest; F32, I32, SM32 in a 16-bit one) reports the layout it stores,
    // which Dest<> does not take in that kernel.
#ifdef TRISC_ISOLATE_SFPU
    static constexpr sfpi::DataLayout out_layout =
        DST_ACCUM_MODE && sfpu::op_out_layout<OP, detail::sfpu_dest_tiles<DEST>::layout> == sfpi::DataLayout::F16b
            ? sfpi::DataLayout::F32
            : sfpu::op_out_layout<OP, detail::sfpu_dest_tiles<DEST>::layout>;
#else
    static constexpr sfpi::DataLayout out_layout = sfpi::DataLayout::None;  // the math is on the SFPU thread only
#endif

#ifdef TRISC_ISOLATE_SFPU

private:
    static constexpr sfpi::DataLayout layout = detail::sfpu_dest_tiles<DEST>::layout;
    static_assert(sfpu::op_takes_layout<OP, layout>, "this op does not take tiles of this format");
    static constexpr int inputs = sfpu::math_arity<sfpu::math_for_t<OP, layout>>;
    template <typename... VALUES>
    static constexpr bool takes_values = detail::sfpu_math_takes_values<sfpu::math_for_t<OP, layout>, VALUES...>;
    using Op = sfpu::dest_op_t<OP, layout>;
#endif
};

// clang-format off
/**
 * OP on the SrcS pipeline, on the SFPU thread (TRISC3), every input from L1. Call init() first. Per tile: unpack() and
 * pack() take the L1 tiles, then tile() runs the op on them. Int32 tiles are two's complement in SrcS, as in the DFB.
 *
 * | Template Parameter | Description                                                         | Type   | Valid Range                                     | Required |
 * |--------------------|---------------------------------------------------------------------|--------|-------------------------------------------------|----------|
 * | Unpack<IN_DFB_IDS> | One DFB per input of the op; their L1 format gives the SrcS format  | Unpack | DFBs of one format: Float16, Float16_b, Float32, Int32 or MX | True |
 * | Pack<OUT_DFB_ID>   | The DFB of the result                                               | Pack   | A format the packer converts the SrcS format to | True     |
 */
// clang-format on
template <typename OP, auto... IN_DFB_IDS, auto OUT_DFB_ID>
struct SfpuOp<OP, SfpuReg::SrcS, Unpack<IN_DFB_IDS...>, Pack<OUT_DFB_ID>> {
    // Set up unpacker 2, packer 1 and the SFPU for this op. values: those the init of the op takes.
    // The macro state is shared with other SFPU macro inits (other SrcS ops, Dest-side signbit): call init() again
    // after any of them.
    template <typename... VALUES>
    ALWI static void init([[maybe_unused]] VALUES... values) {
        SFPU((Op::init()));
        SFPU((detail::sfpu_op_note_init<Op>()));
        SFPU((detail::sfpu_op_init_program<sfpu::math_for_t<OP, layout>>(values...)));
    }

    // The tiles unpacker 2 unpacks into SrcS: the front entry of each DFB of Unpack<>, in that order.
    template <typename... DFBS>
    ALWI static void unpack([[maybe_unused]] const DFBS&... in) {
        static_assert(sizeof...(DFBS) == sizeof...(IN_DFB_IDS), "unpack() takes the DFBs of Unpack<>, in that order");
        SFPU(((detail::sfpu_srcs_check_dfb(in, IN_DFB_IDS), ...)));
        SFPU((Op::unpack(in.get_read_ptr()..., l1_in_format)));
    }

    // The tile packer 1 packs the result to: the back entry of the DFB of Pack<>.
    template <typename DFB>
    ALWI static void pack([[maybe_unused]] const DFB& out) {
        SFPU((detail::sfpu_srcs_check_dfb(out, OUT_DFB_ID)));
        SFPU((Op::pack(out.get_write_ptr(), detail::sfpu_l1_out_format<OUT_DFB_ID>)));
    }

    // clang-format off
    /**
     * Run the op on the tiles unpack() and pack() took: unpack, compute and pack, slice by slice.
     *
     * Return value: None
     *
     * | Argument | Description                                               | Type       | Valid Range                   | Required |
     * |----------|-----------------------------------------------------------|------------|-------------------------------|----------|
     * | values   | The run-time values of the op, in the order the op tag    | per op tag | See the op tag (namespace op) | Per op   |
     * |          | lists them                                                |            |                               |          |
     */
    // clang-format on
    template <typename... VALUES>
    ALWI static void tile([[maybe_unused]] VALUES... values) {
#ifdef TRISC_ISOLATE_SFPU
        static_assert(takes_values<VALUES...>, "SfpuOp::tile(): wrong run-time values for this op tag");
#endif
        SFPU((detail::sfpu_op_check_init<Op>()));
        SFPU((Op::run(1 /*num_tiles*/, values...)));
    }

#ifdef TRISC_ISOLATE_SFPU

private:
    static_assert(sizeof...(IN_DFB_IDS) >= 1, "Unpack<> names at least one DFB");
    static_assert(!detail::sfpu_op_dest_only<OP>, "op::Requant and op::Dequant are Dest only");
    static_assert(detail::sfpu_l1_same_format<IN_DFB_IDS...>, "the DFBs of Unpack<> must have the same L1 format");
    static constexpr DataFormat l1_in_format = detail::sfpu_l1_first_format<IN_DFB_IDS...>;
    static constexpr sfpi::DataLayout layout = sfpu::srcs_layout<l1_in_format>();
    static_assert(sfpu::op_takes_layout<OP, layout>, "this op does not take tiles of this format");
    static_assert(
        sizeof...(IN_DFB_IDS) == sfpu::math_arity<sfpu::math_for_t<OP, layout>>,
        "Unpack<> names one DFB per input of the op");
    // SrcS layout of the result: the input layout unless the op changes it (a typecast).
    static constexpr sfpi::DataLayout out_layout = sfpu::srcs_out_layout<OP, layout>;
    static_assert(
        detail::sfpu_l1_out_packs_from<out_layout, OUT_DFB_ID>,
        "the packer does not convert the SrcS format of this op to the L1 format of the DFB of Pack<>");
    // The packer narrows an Int32 word to Int8 from its MSB and its 7 LSBs: a sign-magnitude word. An I32 result is
    // two's complement, unless the op stores that word itself (op::Typecast to SM8, out_is_word).
    static_assert(
        detail::sfpu_l1_out_format<OUT_DFB_ID> != DataFormat::Int8 || out_layout != sfpi::DataLayout::I32 ||
            sfpu::detail::out_is_word_of<sfpu::math_for<OP, layout>>,
        "an I32 result is two's complement, and the packer narrows a sign-magnitude word to Int8");
    static_assert(
        detail::sfpu_tiles_32x32<IN_DFB_IDS...> && detail::sfpu_l1_out_tiles_32x32<OUT_DFB_ID>,
        "SfpuOp: SrcS takes DFBs of 32x32 tiles");
    template <typename... VALUES>
    static constexpr bool takes_values = detail::sfpu_math_takes_values<sfpu::math_for_t<OP, layout>, VALUES...>;
    using Op = sfpu::srcs_op_t<OP, layout>;
#endif
};

// clang-format off
/**
 * A two-input float OP on the SrcS pipeline with a Dest tile as input 0 and an L1 tile as input 1. Call init() first.
 * Per tile: unpack() and pack() take the L1 tiles, then tile(idst) runs the op.
 *
 * | Template Parameter | Description                                                      | Type   | Valid Range                                     | Required |
 * |--------------------|------------------------------------------------------------------|--------|-------------------------------------------------|----------|
 * | DEST               | Input 0, the Dest tile                                           | Dest   | Dest<dfb ids...>, Dest<sfpi::DataLayout>        | True     |
 * | Unpack<IN_DFB_ID>  | Input 1, from L1; its L1 format gives the SrcS format            | Unpack | DFB of Float16, Float16_b, Float32 or MX        | True     |
 * | Pack<OUT_DFB_ID>   | The DFB of the result                                            | Pack   | A format the packer converts the SrcS format to | True     |
 */
// clang-format on
template <typename OP, typename DEST, auto IN_DFB_ID, auto OUT_DFB_ID>
struct SfpuOp<OP, SfpuReg::SrcS, DEST, Unpack<IN_DFB_ID>, Pack<OUT_DFB_ID>> {
    // Set up unpacker 2, packer 1 and the SFPU for this op. values: those the init of the op takes.
    // The macro state is shared with other SFPU macro inits (other SrcS ops, Dest-side signbit): call init() again
    // after any of them.
    template <typename... VALUES>
    ALWI static void init([[maybe_unused]] VALUES... values) {
        SFPU((Op::init()));
        SFPU((detail::sfpu_op_note_init<Op>()));
        SFPU((detail::sfpu_op_init_program<sfpu::math_for_t<OP, layout>>(values...)));
    }

    // The SFPU part of init(): the SFPU setup and the init of the op, without unpacker 2 and packer 1. Once init() has
    // run, call it in place of init() after an SFPU init that leaves those two as init() set them: that of an op on
    // Dest, or a *_tile_init.
    template <typename... VALUES>
    ALWI static void reinit([[maybe_unused]] VALUES... values) {
        SFPU((_llk_math_eltwise_sfpu_init_()));
        SFPU((Op::init_op()));
        SFPU((detail::sfpu_op_note_init<Op>()));
        SFPU((detail::sfpu_op_init_program<sfpu::math_for_t<OP, layout>>(values...)));
    }

    // The tile unpacker 2 unpacks into SrcS: the front entry of the DFB of Unpack<>.
    template <typename DFB>
    ALWI static void unpack([[maybe_unused]] const DFB& in) {
        SFPU((detail::sfpu_srcs_check_dfb(in, IN_DFB_ID)));
        SFPU((Op::unpack(in.get_read_ptr(), detail::sfpu_l1_in_format<IN_DFB_ID>)));
    }

    // The tile packer 1 packs the result to: the back entry of the DFB of Pack<>.
    template <typename DFB>
    ALWI static void pack([[maybe_unused]] const DFB& out) {
        SFPU((detail::sfpu_srcs_check_dfb(out, OUT_DFB_ID)));
        SFPU((Op::pack(out.get_write_ptr(), detail::sfpu_l1_out_format<OUT_DFB_ID>)));
    }

    // clang-format off
    /**
     * Run the op with Dest tile idst as input 0. The SFPU thread must hold the Dest loan: tile_regs_borrow.
     *
     * Return value: None
     *
     * | Argument | Description                                            | Type       | Valid Range                                    | Required |
     * |----------|--------------------------------------------------------|------------|------------------------------------------------|----------|
     * | idst     | The index of the input 0 tile in DST                   | uint32_t   | Must be less than the acquired size of DST REG | True     |
     * | values   | The run-time values of the op, in the order the op tag | per op tag | See the op tag (namespace op)                  | Per op   |
     * |          | lists them                                             |            |                                                |          |
     */
    // clang-format on
    template <typename... VALUES>
    ALWI static void tile([[maybe_unused]] uint32_t idst, [[maybe_unused]] VALUES... values) {
#ifdef TRISC_ISOLATE_SFPU
        static_assert(takes_values<VALUES...>, "SfpuOp::tile(): wrong run-time values for this op tag");
#endif
        SFPU((detail::sfpu_op_check_init<Op>()));
        SFPU((Op::template run<DST_SYNC_MODE, DST_ACCUM_MODE>(idst, values...)));
    }

#ifdef TRISC_ISOLATE_SFPU

private:
    static_assert(!detail::sfpu_op_dest_only<OP>, "op::Requant and op::Dequant are Dest only");
    static constexpr sfpi::DataLayout layout = sfpu::srcs_layout<detail::sfpu_l1_in_format<IN_DFB_ID>>();
    static_assert(sfpu::op_takes_layout<OP, layout>, "this op does not take tiles of this format");
    static_assert(
        std::is_same_v<sfpu::layout_value_t<layout>, sfpi::vFloat> &&
            std::is_same_v<typename sfpu::math_for_t<OP, layout>::value_type, sfpi::vFloat>,
        "a Dest input takes float ops: an Int32 Dest tile can be sign-magnitude, SrcS is two's complement");
    static_assert(
        sfpu::math_arity<sfpu::math_for_t<OP, layout>> == 2,
        "a Dest tile and an L1 tile are the two inputs of a two-input op");
    static_assert(
        detail::sfpu_l1_out_packs_from<sfpu::srcs_out_layout<OP, layout>, OUT_DFB_ID>,
        "the packer does not convert the SrcS format of this op to the L1 format of the DFB of Pack<>");
    // As on the L1-only form: the packer narrows a sign-magnitude word to Int8, and an I32 result is two's complement.
    static_assert(
        detail::sfpu_l1_out_format<OUT_DFB_ID> != DataFormat::Int8 ||
            sfpu::srcs_out_layout<OP, layout> != sfpi::DataLayout::I32 ||
            sfpu::detail::out_is_word_of<sfpu::math_for<OP, layout>>,
        "an I32 result is two's complement, and the packer narrows a sign-magnitude word to Int8");
    static_assert(
        detail::sfpu_tiles_32x32<IN_DFB_ID> && detail::sfpu_l1_out_tiles_32x32<OUT_DFB_ID>,
        "SfpuOp: SrcS takes DFBs of 32x32 tiles");
    template <typename... VALUES>
    static constexpr bool takes_values = detail::sfpu_math_takes_values<sfpu::math_for_t<OP, layout>, VALUES...>;
    using Op = sfpu::srcs_dest_op_t<OP, layout, detail::sfpu_dest_tiles<DEST>::layout>;
#endif
};

}  // namespace ckernel
