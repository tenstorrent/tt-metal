// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 overlay of binary_ng's eltwise_binary_sfpu_scalar compute kernel (llk-regen run rung2-bt, unit
// u05-sfpu-scalar): out = lhs * scalar, the scalar the one tile at the front of the RHS buffer, through the SFPU.
// A drop-in: the same compile-time args (0: tiles per cycle), runtime args (0: this core's tiles), defines and CBs
// (c_0 lhs, c_1 scalar, c_2 out) as the 1.0 kernel, and the same CB traffic (R-12): the scalar waited for once at the
// start and popped once at the end; per block of n tiles, n lhs pages waited for and popped, n out pages reserved and
// pushed.
//
// Ported: BINARY_SFPU_OP = mul_binary_tile without activations, ISCLOSE_OP, PACK_RELU or SCALAR_IS_LHS (bert_tiny's
// one variant). Every other variant includes the 1.0 kernel unchanged (below).
//
// Per block of n tiles (tiles_per_cycle of them, the last block what is left; 1.0's process_sfpu_scalar_tiles):
//   x = copy(lhs[0..n))               Dest tiles 0..n-1
//   s = copy(scalar) n times          Dest tiles T..T+n-1 (T = tiles_per_cycle)
//   y = vec_mul(x, s) into x          1.0's mul_binary_tile: the SFPMAD, and with a 16-bit Dest its software RNE to
//                                     bf16 and 0 * x = x * 0 = 0 (llk_lib/vec/binary_arith.h)
//   pack(y, out[0..n))                one pack call
//
// Deliberate differences from 1.0, none of which changes a bit of the output:
//   - Dest tile positions: 1.0 interleaves lhs tile i at 2i and its scalar copy at 2i + 1; here the lhs tiles are
//     0..n-1 and the scalar copies T..T+n-1, so the n results leave in one pack call (R-06). The SFPU multiply is per
//     datum and reads each operand in place, so where a tile sits changes nothing.
//   - No init, reconfig or hw_startup calls (R-05): every op configures itself.
//   - The lhs pages are waited for inside the copy, after its unpack configure (R-07, wait_front_deferred).
//   - n multiplies are one vec_mul call over n tiles, and the n results one pack call; 1.0 made n calls of each.

#include <cstdint>

#include "ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils_common.hpp"

#define LLK2_U05_CAT_(a, b) a##b
#define LLK2_U05_CAT(a, b) LLK2_U05_CAT_(a, b)
#define LLK2_U05_IS_MUL_mul_binary_tile 1  // LLK2_U05_CAT(LLK2_U05_IS_MUL_, BINARY_SFPU_OP) is 1 for mul_binary_tile only

#if defined(ISCLOSE_OP) || defined(PACK_RELU) || SCALAR_IS_LHS || HAS_ACTIVATIONS(LHS) || HAS_ACTIVATIONS(RHS) || \
    HAS_ACTIVATIONS(POST) || !defined(BINARY_SFPU_OP) || !LLK2_U05_CAT(LLK2_U05_IS_MUL_, BINARY_SFPU_OP)

// Not ported: the 1.0 kernel.
#include "ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_binary_sfpu_scalar.cpp"

#else

#include "api/compute/common.h"  // get_arg_val only: no 1.0 compute API call in this file
#include "api/compute/llk2_kernel_args.h"
#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/deferred.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/sync.h"
#include "compute_api/vec_binary.h"

namespace {

using namespace llk;

constexpr std::uint32_t tiles_per_cycle = get_compile_time_arg_val(0);  // compile-time arg 0 of the 1.0 kernel
static_assert(tiles_per_cycle >= 1, "tiles per cycle is at least 1");

constexpr auto cb_lhs = tt::CBIndex::c_0;
constexpr auto cb_rhs = tt::CBIndex::c_1;
constexpr auto cb_out = tt::CBIndex::c_2;

template <std::uint32_t N>
inline constexpr const auto& lhs_spec = l1_spec<default_tile_dim, N * default_tile_dim, LLK2_CB_ID_FORMAT(cb_lhs)>;
template <std::uint32_t N>
inline constexpr const auto& out_spec = l1_spec<default_tile_dim, N * default_tile_dim, LLK2_CB_ID_FORMAT(cb_out)>;
inline constexpr const auto& scalar_spec = l1_spec<default_tile_dim, default_tile_dim, LLK2_CB_ID_FORMAT(cb_rhs)>;

/// A Dest section of 2 T tiles: the lhs tiles at 0..T-1, the scalar's copies at T..2T-1.
using AccRing = DestRing<dst_spec<default_tile_dim, 2 * tiles_per_cycle * default_tile_dim, kernel_dest_format>>;

/// The scalar copied to Dest tiles T..T+N-1 of acc (1.0: copy_tile(cb_rhs, 0, 2i + 1) for i < N); returned as the
/// FPU's, joined over the N copies.
template <std::uint32_t N, class Scalar, class Acc>
inline __attribute__((always_inline)) auto scalar_copies(const Scalar& scalar, const Acc& acc) {
    if constexpr (N == 1) {
        return copy(scalar, tile(acc, tiles_per_cycle));
    } else {
        for (std::uint32_t i = 0; i + 1 < N; ++i) {
            copy(scalar, tile(acc, tiles_per_cycle + i));
        }
        const auto last = copy(scalar, tile(acc, tiles_per_cycle + N - 1));
        return rejoin(tiles<N>(acc, tiles_per_cycle), last);
    }
}

/// out = lhs * scalar for the next N tiles of lhs (1.0's process_sfpu_scalar_tiles(N, ...)).
template <std::uint32_t N, class Scalar>
inline __attribute__((always_inline)) void block(DataflowBuffer& lhs, DataflowBuffer& out, const Scalar& scalar) {
    const auto a = wait_front_deferred<lhs_spec<N>>(lhs);
    const auto acc = reserve_back<AccRing>();
    const auto x = copy(a, tiles<N>(acc, 0));
    release(a);
    const auto s = scalar_copies<N>(scalar, acc);
    const auto y = vec_mul(x, s, x);
    release(pack(y, reserve_back<out_spec<N>>(out)));
    release(acc);
}

}  // namespace

void kernel_main() {
    DataflowBuffer lhs(cb_lhs);
    DataflowBuffer rhs(cb_rhs);
    DataflowBuffer out(cb_out);

    const std::uint32_t num_tiles = get_arg_val<std::uint32_t>(0);

    const auto scalar = peek_front<scalar_spec>(rhs);  // waited for once; popped at the end (R-12)

    const std::uint32_t full_chunks = num_tiles / tiles_per_cycle;
    for (std::uint32_t chunk = 0; chunk < full_chunks; ++chunk) {
        block<tiles_per_cycle>(lhs, out, scalar);
    }
    if constexpr (tiles_per_cycle > 1) {
        // The remainder: fewer than tiles_per_cycle tiles; one block of that many.
        const std::uint32_t remainder = num_tiles % tiles_per_cycle;
        if constexpr (tiles_per_cycle == 2) {
            if (remainder == 1) {
                block<1>(lhs, out, scalar);
            }
        } else {
            static_assert(tiles_per_cycle == 2, "binary_ng's SFPU kernels run 1 or 2 tiles per cycle");
        }
    }

    pop_front<scalar_spec>(rhs);
}

#endif
