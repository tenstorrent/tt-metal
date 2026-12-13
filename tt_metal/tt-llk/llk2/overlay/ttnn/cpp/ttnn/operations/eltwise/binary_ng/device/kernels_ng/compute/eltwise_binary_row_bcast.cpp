// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 overlay of ttnn's binary_ng eltwise_binary_row_bcast compute kernel
// (ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels_ng/compute/eltwise_binary_row_bcast.cpp).
//
// Ported variant (the one bert_tiny compiles): SRC_BCAST_B=1 (B's row 0 goes down every row), BINARY_OP=add_tiles,
// no LHS / RHS / POST activations, no PACK_RELU, a 16-bit Dest. Every other variant #includes the original (below).
//
// Per tile (num_tiles_per_cycle is 1 for every row broadcast: binary_ng_program_factory.cpp):
//   a = lhs (c_0), b = bcast (c_1)          deferred waits (R-07): add configures, then waits, then unpacks
//   y = add<Row>(a, b)                      into a Dest section: y = a + b's row 0, repeated down every row
//   pack(y, reserve_back(out (c_2)))        one tile: the 1.0 kernel's CB page group (R-06)
//   release everything                      pops c_0 and c_1 once, pushes c_2 once, as 1.0 does (R-12)
//
// Deliberate differences from 1.0:
//   D1  1.0 does the broadcast in two passes: unary_bcast<ROW> copies b's row 0 down a Dest tile, packs it to the
//       intermediate c_6 (cb_llk_post), then add_tiles(c_0, c_6). Here one add with a Row broadcast on SrcB does
//       both. c_6 is internal to the compute kernel (no reader or writer kernel names it; binary_ng_program_factory
//       creates it for the compute kernel alone) and its reserve / push / wait / pop were balanced per tile, so
//       dropping it leaves every CB a DM kernel sees unchanged (R-12). Bit identity (R-01): the copy and pack of a
//       Float16_b tile through a Float16_b Dest into a Float16_b CB are exact, and the FPU add then sees the same
//       SrcA / SrcB values as 1.0's ELWADD; checked on the gate, not assumed.
//   D2  No init / reconfig / hw_startup calls (R-05).

#include <cstdint>

#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_utils_common.hpp"

// add_tiles is the only BINARY_OP this port takes: BINARY_OP's token, pasted onto _llk2_is_add, names 1 only for it.
#define LLK2_RB_CAT_(a, b) a##b
#define LLK2_RB_CAT(a, b) LLK2_RB_CAT_(a, b)
#define add_tiles_llk2_is_add 1

#if defined(SRC_BCAST_B) && SRC_BCAST_B && !(defined(SRC_BCAST) && SRC_BCAST) && defined(BINARY_OP) &&               \
    LLK2_RB_CAT(BINARY_OP, _llk2_is_add) && !HAS_ACTIVATIONS(LHS) && !HAS_ACTIVATIONS(RHS) &&                           \
    !HAS_ACTIVATIONS(POST) && !defined(PACK_RELU) && defined(LLK2_JIT_DEST_FP32) && (LLK2_JIT_DEST_FP32 == 0)

#include "api/compute/common.h"  // get_arg_val, get_compile_time_arg_val only: no 1.0 compute API call in this path
#include "api/compute/llk2_kernel_args.h"
#include "api/dataflow/circular_buffer.h"
#include "compute_api/dataflow.h"
#include "compute_api/deferred.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/pack.h"

namespace {

using namespace llk;

constexpr std::uint32_t num_tiles_per_cycle = get_compile_time_arg_val(0);
static_assert(num_tiles_per_cycle == 1, "binary_ng's row broadcast runs one tile per cycle (and 1.0's kernel handles only tile 0)");

constexpr auto cb_lhs = tt::CBIndex::c_0;
constexpr auto cb_bcast = tt::CBIndex::c_1;
constexpr auto cb_out = tt::CBIndex::c_2;

inline constexpr auto& lhs_spec = l1_spec<default_tile_dim, default_tile_dim, LLK2_CB_ID_FORMAT(cb_lhs)>;
inline constexpr auto& bcast_spec = l1_spec<default_tile_dim, default_tile_dim, LLK2_CB_ID_FORMAT(cb_bcast)>;
inline constexpr auto& out_spec = l1_spec<default_tile_dim, default_tile_dim, LLK2_CB_ID_FORMAT(cb_out)>;
using AccRing = DestRing<dst_spec<default_tile_dim, default_tile_dim, kernel_dest_format>>;

inline constexpr add_modifiers row_bcast{.bcast = Broadcast::Row};

}  // namespace

void kernel_main() {
    const std::uint32_t num_tiles = get_arg_val<std::uint32_t>(0);

    CircularBuffer lhs(cb_lhs);
    CircularBuffer bcast(cb_bcast);
    CircularBuffer out(cb_out);

    for (std::uint32_t tile_id = 0; tile_id < num_tiles; ++tile_id) {
        auto b = wait_front_deferred<bcast_spec>(bcast);
        auto a = wait_front_deferred<lhs_spec>(lhs);
        const auto acc = add<row_bcast>(a, b, reserve_back<AccRing>());
        release(b);
        release(a);
        release(pack(acc, reserve_back<out_spec>(out)));
        release(acc);
    }
}

#else
#include "ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels_ng/compute/eltwise_binary_row_bcast.cpp"
#endif
