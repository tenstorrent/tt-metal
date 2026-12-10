// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#define IS_EMPTY(...) P_CAT(IS_EMPTY_, IS_BEGIN_PARENS(__VA_ARGS__))(__VA_ARGS__)
#define IS_EMPTY_0(...) IS_BEGIN_PARENS(IS_EMPTY_NON_FUNCTION_C __VA_ARGS__())
#define IS_EMPTY_1(...) 0
#define IS_EMPTY_NON_FUNCTION_C(...) ()

#define IS_BEGIN_PARENS(...) P_FIRST(P_CAT(P_IS_VARIADIC_R_, P_IS_VARIADIC_C __VA_ARGS__))

#define P_IS_VARIADIC_R_1 1,
#define P_IS_VARIADIC_R_P_IS_VARIADIC_C 0,
#define P_IS_VARIADIC_C(...) 1

#define P_FIRST(...) P_FIRST_(__VA_ARGS__, )
#define P_FIRST_(a, ...) a

#define P_CAT(a, ...) P_CAT_(a, __VA_ARGS__)
#define P_CAT_(a, ...) a##__VA_ARGS__

#define P_COMPL(b) P_CAT(P_COMPL_, b)
#define P_COMPL_0 1
#define P_COMPL_1 0

#define PROCESS_ACTIVATIONS(op, i) PROCESS_ACTIVATIONS_(op)(i)
#define PROCESS_ACTIVATIONS_(op) PROCESS_##op##_ACTIVATIONS
#define HAS_ACTIVATIONS(op) P_COMPL(IS_EMPTY(PROCESS_ACTIVATIONS(op, 0)))

// Physical LHS means the tensor in dfb::in_a, not necessarily the mathematical LHS.
// This is a FORMAT reference, not necessarily the buffer supplying the next tile:
// binary_ng_program_factory gives the LHS broadcast temporary (dfb::bcast_a) the same
// format as the original LHS (dfb::in_a). With LHS activation, use its intermediate
// (dfb::lhs), whose format can differ from dfb::in_a (e.g. LOGADDEXP).
// The host binds dfb::lhs / dfb::rhs exactly when the matching activation list is non-empty,
// so the choice is made by the preprocessor: a DFB token exists only when its DFB is bound.
#if HAS_ACTIVATIONS(LHS)
#define BINARY_PHYSICAL_LHS_FORMAT_CB dfb::lhs
#else
#define BINARY_PHYSICAL_LHS_FORMAT_CB dfb::in_a
#endif

// FPU scalar-first kernels start SrcA from physical RHS (the scalar), and keep
// that operand order in binary_tiles_init. Host activation defines are already
// mapped to physical slots, so RHS selects dfb::in_b/dfb::rhs here, not the logical RHS.
// SFPU scalar-first kernels instead load dfb::in_a first and swap DST operand indices;
// their preprocessing must continue to restore BINARY_PHYSICAL_LHS_FORMAT_CB.
#if SCALAR_IS_LHS
#if HAS_ACTIVATIONS(RHS)
#define BINARY_FPU_SRCA_FORMAT_CB dfb::rhs
#else
#define BINARY_FPU_SRCA_FORMAT_CB dfb::in_b
#endif
#else
#define BINARY_FPU_SRCA_FORMAT_CB BINARY_PHYSICAL_LHS_FORMAT_CB
#endif

#if defined(TRISC_UNPACK) && !HAS_ACTIVATIONS(LHS) && HAS_ACTIVATIONS(RHS)
// With only RHS activation, preprocessing restores SrcA using dfb::in_a's settings,
// even when LHS broadcast tiles are in dfb::bcast_a. If dfb::bcast_a is bound, its formats
// and tile geometry must match dfb::in_a so that restoration is safe. When it is not bound
// there is nothing to check.
namespace binary_ng_detail {
template <typename BcastToken>
constexpr bool lhs_bcast_matches_in_a(const BcastToken* bcast_a) {
    if (bcast_a == nullptr) {
        return true;
    }
    const uint32_t a = dfb::in_a;
    const uint32_t s = *bcast_a;
    return unpack_src_format[a] == unpack_src_format[s] && unpack_dst_format[a] == unpack_dst_format[s] &&
           unpack_tile_num_faces[a] == unpack_tile_num_faces[s] &&
           unpack_tile_face_r_dim[a] == unpack_tile_face_r_dim[s] && unpack_partial_face[a] == unpack_partial_face[s] &&
           unpack_narrow_tile[a] == unpack_narrow_tile[s] && unpack_tile_r_dim[a] == unpack_tile_r_dim[s] &&
           unpack_tile_c_dim[a] == unpack_tile_c_dim[s] && unpack_tile_size[a] == unpack_tile_size[s];
}
}  // namespace binary_ng_detail
static_assert(
    binary_ng_detail::lhs_bcast_matches_in_a(dfb::get_token_if_present<"bcast_a">()),
    "binary_ng: LHS broadcast buffer no longer matches the shared SrcA format reference");
#endif

#define BCAST_OP P_CAT(BCAST_OP_, BCAST_INPUT)
#define OTHER_OP P_CAT(BCAST_OP_, P_COMPL(BCAST_INPUT))
#define BCAST_OP_0 LHS
#define BCAST_OP_1 RHS

// In that build, the SFPU tile API takes two extra runtime-arg scalars
// (rtol/atol IEEE-754 bits) which are read once at the top of kernel_main and
// then forwarded into the inlined process_tile helpers via these macros.
#ifdef ISCLOSE_OP
#define ISCLOSE_RT_ARG_PARAMS , uint32_t rtol_bits, uint32_t atol_bits
#define ISCLOSE_RT_ARG_FWD , rtol_bits, atol_bits
#else
#define ISCLOSE_RT_ARG_PARAMS
#define ISCLOSE_RT_ARG_FWD
#endif
