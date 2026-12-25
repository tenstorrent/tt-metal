// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 LLK SFPU: the op model of llk_sfpu/ (op tag -> math -> Dest / SrcS op type) behind id-free calls. An op
// is named by its tag (ckernel::op, on every thread); its tiles by a TensorShape (Dest) or by operand descriptors (L1).
// Every function here runs on the SFPU thread. Three routes:
//   Dest:  the op on Dest tiles, in place or two tiles into a third. The SFPU thread must hold the Dest loan.
//   SrcS:  L1 -> unpacker 2 -> SrcS -> op -> packer 1 -> L1. No Dest.
//   mixed: input 0 is a Dest tile (loan), input 1 comes from L1, the result goes to L1.
// Values: an op tag lists the values it takes. Init values go to the init, run-time values to every tile call.
// Init functions program all SFPU-thread state their op reads; re-init after any other SFPU init (debug builds check
// it). The SrcS pipeline's buffer descriptors have fixed ids and its walk starts at tile 0 of the descriptor, so the
// per-tile calls program them at the tile's own L1 address.

#include <cstdint>
#include <type_traits>

#include "api/compute/experimental/2_0/internal/llk_descriptor.h"
#include "ckernel_sfpu_ops.h"

namespace ckernel {
namespace experimental {
// The 2.0 SFPU ops exist on this arch (Blackhole's llk_sfpu.h says no). What an op takes is checked per route below.
template <typename OP>
constexpr bool llk_sfpu_supported() {
    return true;
}
}  // namespace experimental
}  // namespace ckernel

#ifdef TRISC_ISOLATE_SFPU
// Every op with a tag; each op header brings the math of its tags. The list of api/compute/experimental/sfpu.h (the
// DFB-id SfpuOp API, which a 2.0 kernel does not include): an op header added there is added here.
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
#include "llk_assert.h"
#include "llk_compute_api_claim.h"
#include "llk_sfpu_common.h"
#include "llk_sfpu_srcs_api.h"

namespace ckernel {
namespace experimental {
namespace llk_detail {

// SFPLOAD/SFPSTORE layout of a float tile in Dest. 2.0 has one 16-bit float format, so the Dest width decides.
template <bool EN_32BIT_DEST>
inline constexpr sfpi::DataLayout sfpu_dest_layout = sfpu::dest_layout<DataFormat::Float16_b, EN_32BIT_DEST>();

// How the op walks a Dest tile of a shape: `iterations` SFPI steps per call, and the faces to call it on. The steps
// come in pairs, one pair per 4 rows (a 16-row face is SFPU_ITERATIONS = 8 steps).
// A tile of shape S holds S.total_num_faces() * S.face_r_dim rows at the start of its Dest slot, faces back to back.
// Full 16-row faces: 4 faces = RC, 2 faces = R (faces 0 and 1), 1 face = None. Shorter faces: one run over the rows,
// rounded up to 4.
struct SfpuDestWalk {
    int iterations;
    VectorMode mode;
};
constexpr SfpuDestWalk sfpu_dest_walk(const TensorShape shape) {
    const int faces = shape.total_num_faces();
    if (shape.face_r_dim == MAX_FACE_R_DIM) {
        return {
            static_cast<int>(SFPU_ITERATIONS),
            faces == 4 ? VectorMode::RC : (faces == 2 ? VectorMode::R : VectorMode::None)};
    }
    return {2 * ((faces * shape.face_r_dim + 3) / 4), VectorMode::None};
}

// An op tag on float Dest tiles of SHAPE: its math, its Dest op type and the checks every Dest call shares.
template <typename OP, TensorShape SHAPE, bool EN_32BIT_DEST>
struct sfpu_dest {
    static constexpr sfpi::DataLayout layout = sfpu_dest_layout<EN_32BIT_DEST>;
    static_assert(
        sfpu::op_takes_layout<OP, layout>, "SFPU Dest route: this op does not take float tiles of this Dest width.");
    // A bf16 result in a 32-bit Dest is stored as fp32.
    static constexpr sfpi::DataLayout out_layout =
        EN_32BIT_DEST && sfpu::op_out_layout<OP, layout> == sfpi::DataLayout::F16b ? sfpi::DataLayout::F32
                                                                                   : sfpu::op_out_layout<OP, layout>;
    static_assert(
        out_layout == layout,
        "SFPU Dest route: the result of this op is not a float tile of this Dest width (a cast or a quantization); "
        "2.0 operands have no format to pack it as.");
    using Math = sfpu::math_for_t<OP, layout>;
    static constexpr int inputs = sfpu::math_arity<Math>;
    using Op = sfpu::dest_op_t<OP, layout, sfpu_dest_walk(SHAPE).iterations>;
    using Init = sfpu::dest_op_t<OP, layout>;  // what the init sets up does not depend on the shape
};

// The op type whose init ran last on the SFPU thread, kept in its local memory (debug only): one address per op type.
#if defined(ENABLE_LLK_ASSERT_ONLY) || defined(ENABLE_LLK_ASSERT)
inline thread_local const void* sfpu_last_init = nullptr;
template <typename OP_TYPE>
inline char sfpu_init_key = 0;
#endif

/**
 * @brief Record that the init of OP_TYPE set up the SFPU thread (debug only). Every 2.0 SFPU init passes here, so it
 * also claims the SFPU thread for the 2.0 API (llk_compute_api_claim.h; emits no code).
 */
template <typename OP_TYPE>
inline void sfpu_note_init() {
    LLK_COMPUTE_API_CLAIM(2_0, legacy);
#if defined(ENABLE_LLK_ASSERT_ONLY) || defined(ENABLE_LLK_ASSERT)
    sfpu_last_init = &sfpu_init_key<OP_TYPE>;
#endif
}

/**
 * @brief Check that the init of OP_TYPE was the last SFPU init (debug only). The inits share the SFPU state, so an op
 * run after another op's init would silently compute with that op's constants.
 */
template <typename OP_TYPE>
inline void sfpu_check_init() {
#if defined(ENABLE_LLK_ASSERT_ONLY) || defined(ENABLE_LLK_ASSERT)
    LLK_ASSERT(
        sfpu_last_init == &sfpu_init_key<OP_TYPE>, "SFPU op: its init must be the last SFPU init before its tile call");
#endif
}

/** @brief MATH::init(values...): program the constants an op's math takes on init (the op tag lists the values). */
template <typename MATH, typename... VALUES>
inline void sfpu_init_values(const VALUES... values) {
    static_assert(
        sizeof...(VALUES) == sfpu::detail::init_values<MATH>,
        "SFPU init: wrong number of values for this op tag (its doc lists the init values).");
    static_assert(
        ((std::is_integral_v<VALUES> && !std::is_same_v<VALUES, bool> && sizeof(VALUES) <= sizeof(std::uint32_t)) &&
         ...),
        "SFPU init: the values are uint32_t (a float as its fp32 bits).");
    if constexpr (sizeof...(VALUES) != 0 && sizeof...(VALUES) == sfpu::detail::init_values<MATH>) {
        MATH::init(static_cast<std::uint32_t>(values)...);
    }
}

// True when a tile call of MATH takes exactly these run-time values; a math without run-time values takes none.
template <typename MATH, typename... VALUES>
inline constexpr bool sfpu_takes_values = [] {
    if constexpr (sfpu::detail::has_setup<MATH>) {
        return std::is_invocable_v<decltype(&MATH::setup), VALUES...> && sfpu::detail::setup_takes<MATH, VALUES...>();
    } else {
        return sizeof...(VALUES) == 0;
    }
}();

// True when packer 1 packs the SrcS result of OP on tiles of LAYOUT to the L1 format of OUT. The packer narrows an
// Int32 word to Int8 as a sign-magnitude word, and an I32 result is two's complement unless the op stores that word.
template <typename OP, sfpi::DataLayout LAYOUT, LLKMemDescriptor OUT>
inline constexpr bool sfpu_srcs_packs_to =
    pack::is_quasar_pack_reconfig_pair_supported(
        static_cast<std::uint32_t>(sfpu::SrcsLayout<sfpu::srcs_out_layout<OP, LAYOUT>>::format),
        static_cast<std::uint32_t>(OUT.format)) &&
    (OUT.format != DataFormat::Int8 || sfpu::srcs_out_layout<OP, LAYOUT> != sfpi::DataLayout::I32 ||
     sfpu::detail::out_is_word_of<sfpu::math_for<OP, LAYOUT>>);

// The scale of these ops is a second Dest tile in another layout; SrcS has one input layout.
template <typename OP>
inline constexpr bool sfpu_dest_only = std::is_same_v<OP, op::Requant> || std::is_same_v<OP, op::Dequant>;

// An op tag with every input from L1 (IN, one descriptor per input) and the result to OUT: its math and SrcS op type.
template <typename OP, LLKMemDescriptor OUT, LLKMemDescriptor IN0, LLKMemDescriptor... MORE>
struct sfpu_srcs {
    static_assert(!sfpu_dest_only<OP>, "SFPU SrcS route: op::Requant and op::Dequant run on Dest only.");
    static_assert(
        is_32x32(OUT.shape) && is_32x32(IN0.shape) && (is_32x32(MORE.shape) && ...),
        "SFPU SrcS route: 32x32 tiles only (the pipeline moves a 32x32 tile in fixed slices).");
    static_assert(
        ((MORE.format == IN0.format) && ...),
        "SFPU SrcS route: the inputs must have the same L1 format (unpacker 2 takes one per tile).");
    static constexpr sfpi::DataLayout layout = sfpu::srcs_layout<IN0.format>();
    static_assert(sfpu::op_takes_layout<OP, layout>, "SFPU SrcS route: this op does not take tiles of this format.");
    using Math = sfpu::math_for_t<OP, layout>;
    static_assert(
        1 + sizeof...(MORE) == sfpu::math_arity<Math>,
        "SFPU SrcS route: one L1 input per input of the op (sfpu_srcs_tile: one, sfpu_srcs_tiles: two).");
    static_assert(
        sfpu_srcs_packs_to<OP, layout, OUT>,
        "SFPU SrcS route: the packer does not convert the op's SrcS result to the output's L1 format.");
    using Op = sfpu::srcs_op_t<OP, layout>;
};

// A two-input float op tag with a Dest tile as input 0, IN as input 1 and the result to OUT.
template <typename OP, LLKMemDescriptor IN, LLKMemDescriptor OUT, bool EN_32BIT_DEST>
struct sfpu_dest_srcs {
    static_assert(!sfpu_dest_only<OP>, "SFPU mixed route: op::Requant and op::Dequant run on Dest only.");
    static_assert(
        is_32x32(IN.shape) && is_32x32(OUT.shape),
        "SFPU mixed route: 32x32 tiles only (the pipeline moves a 32x32 tile in fixed slices).");
    static constexpr sfpi::DataLayout layout = sfpu::srcs_layout<IN.format>();
    static_assert(sfpu::op_takes_layout<OP, layout>, "SFPU mixed route: this op does not take tiles of this format.");
    using Math = sfpu::math_for_t<OP, layout>;
    static_assert(
        sfpu::math_arity<Math> == 2,
        "SFPU mixed route: a Dest tile and an L1 tile are the two inputs of a two-input op.");
    static_assert(
        sfpu_srcs_packs_to<OP, layout, OUT>,
        "SFPU mixed route: the packer does not convert the op's SrcS result to the output's L1 format.");
    using Op = sfpu::srcs_dest_op_t<OP, layout, sfpu_dest_layout<EN_32BIT_DEST>>;
};

}  // namespace llk_detail
}  // namespace experimental
}  // namespace ckernel

/**
 * @brief Init of a Dest op: the SFPU's Dest width, the SFPU state, the op's own setup and its init values.
 * @tparam OP: Op tag (ckernel::op).
 * @tparam SHAPE: Shape of the tiles in Dest.
 * @param values: The init values of the op, as its tag lists them (uint32_t, a float as its fp32 bits).
 */
template <typename OP, ckernel::TensorShape SHAPE, bool is_fp32_dest_acc_en, typename... VALUES>
inline void llk_sfpu_dest_init(const VALUES... values) {
    using Dest = ckernel::experimental::llk_detail::sfpu_dest<OP, SHAPE, is_fp32_dest_acc_en>;
    _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();
    Dest::Init::init();
    ckernel::experimental::llk_detail::sfpu_note_init<typename Dest::Init>();
    ckernel::experimental::llk_detail::sfpu_init_values<typename Dest::Math>(values...);
}

/**
 * @brief Run a one-input op on Dest tile `dst_index`, in place (or a fill into it), over the rows a tile of SHAPE
 * holds.
 * @param values: The run-time values of the op, as its tag lists them.
 */
template <typename OP, ckernel::TensorShape SHAPE, bool is_fp32_dest_acc_en, typename... VALUES>
inline void llk_sfpu_dest_tile(const std::uint32_t dst_index, const VALUES... values) {
    namespace detail = ckernel::experimental::llk_detail;
    using Dest = detail::sfpu_dest<OP, SHAPE, is_fp32_dest_acc_en>;
    static_assert(Dest::inputs <= 1, "SFPU Dest route: this op takes two Dest tiles (sfpu_dest_tiles).");
    static_assert(
        detail::sfpu_takes_values<typename Dest::Math, VALUES...>,
        "SFPU Dest route: wrong run-time values for this op tag (its doc lists them).");
    detail::sfpu_check_init<typename Dest::Init>();
    Dest::Op::template run<DST_SYNC_MODE, is_fp32_dest_acc_en>(
        dst_index, detail::sfpu_dest_walk(SHAPE).mode, values...);
}

/** @brief Run a two-input op on Dest tiles `dst_index_in0` and `dst_index_in1` into `dst_index_out`. */
template <typename OP, ckernel::TensorShape SHAPE, bool is_fp32_dest_acc_en, typename... VALUES>
inline void llk_sfpu_dest_tiles(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    const VALUES... values) {
    namespace detail = ckernel::experimental::llk_detail;
    using Dest = detail::sfpu_dest<OP, SHAPE, is_fp32_dest_acc_en>;
    static_assert(Dest::inputs == 2, "SFPU Dest route: this op takes one Dest tile (sfpu_dest_tile).");
    static_assert(
        detail::sfpu_takes_values<typename Dest::Math, VALUES...>,
        "SFPU Dest route: wrong run-time values for this op tag (its doc lists them).");
    detail::sfpu_check_init<typename Dest::Init>();
    Dest::Op::template run<DST_SYNC_MODE, is_fp32_dest_acc_en>(
        dst_index_in0, dst_index_in1, dst_index_out, detail::sfpu_dest_walk(SHAPE).mode, values...);
}

/**
 * @brief Init of a SrcS op: unpacker 2 and packer 1 register formats, the SFPU state, the op's own setup and its
 * init values.
 * @tparam OP: Op tag (ckernel::op).
 * @tparam OUT: Descriptor of the L1 output.
 * @tparam IN: Descriptor of each L1 input, one per input of the op.
 */
template <
    typename OP,
    ckernel::experimental::LLKMemDescriptor OUT,
    ckernel::experimental::LLKMemDescriptor... IN,
    typename... VALUES>
inline void llk_sfpu_srcs_init(const VALUES... values) {
    using Srcs = ckernel::experimental::llk_detail::sfpu_srcs<OP, OUT, IN...>;
    Srcs::Op::init();
    ckernel::experimental::llk_detail::sfpu_note_init<typename Srcs::Op>();
    ckernel::experimental::llk_detail::sfpu_init_values<typename Srcs::Math>(values...);
}

/** @brief Run a one-input SrcS op on the L1 tile at `l1_in` into the L1 tile at `l1_out` (16B units). */
template <
    typename OP,
    ckernel::experimental::LLKMemDescriptor OUT,
    ckernel::experimental::LLKMemDescriptor IN,
    typename... VALUES>
inline void llk_sfpu_srcs_tile(const std::uint32_t l1_in, const std::uint32_t l1_out, const VALUES... values) {
    namespace detail = ckernel::experimental::llk_detail;
    using Srcs = detail::sfpu_srcs<OP, OUT, IN>;
    static_assert(
        detail::sfpu_takes_values<typename Srcs::Math, VALUES...>,
        "SFPU SrcS route: wrong run-time values for this op tag (its doc lists them).");
    detail::sfpu_check_init<typename Srcs::Op>();
    Srcs::Op::unpack(l1_in, IN.format);
    Srcs::Op::pack(l1_out, OUT.format);
    Srcs::Op::run(1 /*num_tiles*/, values...);
}

/** @brief Run a two-input SrcS op on the L1 tiles at `l1_in0` and `l1_in1` into the L1 tile at `l1_out` (16B units). */
template <
    typename OP,
    ckernel::experimental::LLKMemDescriptor OUT,
    ckernel::experimental::LLKMemDescriptor IN0,
    ckernel::experimental::LLKMemDescriptor IN1,
    typename... VALUES>
inline void llk_sfpu_srcs_tiles(
    const std::uint32_t l1_in0, const std::uint32_t l1_in1, const std::uint32_t l1_out, const VALUES... values) {
    namespace detail = ckernel::experimental::llk_detail;
    using Srcs = detail::sfpu_srcs<OP, OUT, IN0, IN1>;
    static_assert(
        detail::sfpu_takes_values<typename Srcs::Math, VALUES...>,
        "SFPU SrcS route: wrong run-time values for this op tag (its doc lists them).");
    detail::sfpu_check_init<typename Srcs::Op>();
    Srcs::Op::unpack(l1_in0, l1_in1, IN0.format);
    Srcs::Op::pack(l1_out, OUT.format);
    Srcs::Op::run(1 /*num_tiles*/, values...);
}

/** @brief Init of a mixed op (Dest tile + L1 tile -> L1): as @ref llk_sfpu_srcs_init, plus the SFPU's Dest width. */
template <
    typename OP,
    ckernel::experimental::LLKMemDescriptor IN,
    ckernel::experimental::LLKMemDescriptor OUT,
    bool is_fp32_dest_acc_en,
    typename... VALUES>
inline void llk_sfpu_dest_srcs_init(const VALUES... values) {
    using Mixed = ckernel::experimental::llk_detail::sfpu_dest_srcs<OP, IN, OUT, is_fp32_dest_acc_en>;
    _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();
    Mixed::Op::init();
    ckernel::experimental::llk_detail::sfpu_note_init<typename Mixed::Op>();
    ckernel::experimental::llk_detail::sfpu_init_values<typename Mixed::Math>(values...);
}

/**
 * @brief The SFPU part of @ref llk_sfpu_dest_srcs_init: the SFPU state, the op's own setup and its init values,
 * without unpacker 2 and packer 1. Enough after a Dest op's init, which leaves those two as the init set them.
 */
template <
    typename OP,
    ckernel::experimental::LLKMemDescriptor IN,
    ckernel::experimental::LLKMemDescriptor OUT,
    bool is_fp32_dest_acc_en,
    typename... VALUES>
inline void llk_sfpu_dest_srcs_reinit(const VALUES... values) {
    using Mixed = ckernel::experimental::llk_detail::sfpu_dest_srcs<OP, IN, OUT, is_fp32_dest_acc_en>;
    _llk_math_eltwise_sfpu_init_();
    Mixed::Op::init_op();
    ckernel::experimental::llk_detail::sfpu_note_init<typename Mixed::Op>();
    ckernel::experimental::llk_detail::sfpu_init_values<typename Mixed::Math>(values...);
}

/**
 * @brief Run a mixed op: Dest tile `dst_index` and the L1 tile at `l1_in` into the L1 tile at `l1_out` (16B units).
 */
template <
    typename OP,
    ckernel::experimental::LLKMemDescriptor IN,
    ckernel::experimental::LLKMemDescriptor OUT,
    bool is_fp32_dest_acc_en,
    typename... VALUES>
inline void llk_sfpu_dest_srcs_tile(
    const std::uint32_t dst_index, const std::uint32_t l1_in, const std::uint32_t l1_out, const VALUES... values) {
    namespace detail = ckernel::experimental::llk_detail;
    using Mixed = detail::sfpu_dest_srcs<OP, IN, OUT, is_fp32_dest_acc_en>;
    static_assert(
        detail::sfpu_takes_values<typename Mixed::Math, VALUES...>,
        "SFPU mixed route: wrong run-time values for this op tag (its doc lists them).");
    detail::sfpu_check_init<typename Mixed::Op>();
    Mixed::Op::unpack(l1_in, IN.format);
    Mixed::Op::pack(l1_out, OUT.format);
    Mixed::Op::template run<DST_SYNC_MODE, is_fp32_dest_acc_en>(dst_index, values...);
}
#endif  // TRISC_ISOLATE_SFPU
