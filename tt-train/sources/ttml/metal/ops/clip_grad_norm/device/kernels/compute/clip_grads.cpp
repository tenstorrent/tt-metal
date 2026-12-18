// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tt-train/sources/ttml/metal/common/sfpu_reduce_utils.hpp"
#include "tt-train/sources/ttml/metal/ops/clip_grad_norm/device/clip_grad_norm_layout.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/predicates.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/scalar.hpp"

namespace ckl = compute_kernel_lib;
namespace clip_layout = ttml::metal::ops::clip_grad_norm;

constexpr uint32_t cb_grad = tt::CBIndex::c_0;      // gradient tiles, bf16 or fp32
constexpr uint32_t cb_sums = tt::CBIndex::c_1;      // fp32: partial sums of |g|^p, one per 64-byte slot
constexpr uint32_t cb_sum_tile = tt::CBIndex::c_2;  // fp32: the partial-sum tiles added elementwise
constexpr uint32_t cb_norm = tt::CBIndex::c_4;      // fp32: the norm at element 0
constexpr uint32_t cb_coef = tt::CBIndex::c_5;      // fp32: the clip coefficient at element 0
constexpr uint32_t cb_out = tt::CBIndex::c_6;       // scaled gradient tiles

constexpr uint32_t inv_p_bits = get_compile_time_arg_val(0);  // 1/p as float bits, for POW_GENERAL

constexpr uint32_t kEpsBits = 0x358637BDU;     // 1e-6f, the guard against a zero norm
constexpr uint32_t kLowestBits = 0xFF7FFFFFU;  // -FLT_MAX

// The scaling chain runs blocks of DEST_AUTO_LIMIT tiles and only a core's last block may be short, so a block must
// never straddle the end of cb_grad or cb_out (two reader or writer blocks each).
constexpr uint32_t block = ckl::DEST_AUTO_LIMIT;
static_assert((2U * clip_layout::kBlockTiles) % block == 0U);

// From the total Sum[|g|^p] at element 0 of DEST[0]: the norm total^(1/p) in DEST[0], +inf when the total is not
// finite (the SFPU power reads inf and NaN as 2^128), and the clip coefficient min(max_norm / (norm + 1e-6), 1) in
// DEST[2]. DEST[1] holds a copy of the total for the finiteness check.
ALWI void norm_and_coefficient(const uint32_t max_norm_bits) {
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(/* from */ 0, /* to */ 1);
#if defined(POW_TWO)
    sqrt_tile_init();
    sqrt_tile(0);
#elif defined(POW_GENERAL)
    power_tile_init();
    power_tile(0, inv_p_bits);
#endif
    isfinite_tile_init();
    isfinite_tile(1);
    mask_tile_init();
    mask_posinf_tile(/* data */ 0, /* mask */ 1);
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(/* from */ 0, /* to */ 2);
    binop_with_scalar_tile_init();
    add_unary_tile(2, kEpsBits);
    rdiv_tile_init();
    rdiv_tile(2, max_norm_bits);
    clamp_tile_init();
    clamp_tile(2, kLowestBits, clip_layout::kNoClipCoefBits);
}

// Every core turns the partial sums into the norm and the clip coefficient itself, so all of them get the same
// values without exchanging any; it then scales its tiles unless the coefficient is exactly 1.
void kernel_main() {
    const uint32_t num_sum_tiles = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t max_norm_bits = get_arg_val<uint32_t>(2);

    DataflowBuffer grad(cb_grad);
    DataflowBuffer sums(cb_sums);
    DataflowBuffer sum_tile(cb_sum_tile);
    DataflowBuffer coef(cb_coef);
    DataflowBuffer out(cb_out);
    compute_kernel_hw_startup(cb_sums, cb_sum_tile);

    ckl::eltwise_chain(
        ckl::IterationShape::tiles(num_sum_tiles),
        ckl::CopyTile<ckl::input(cb_sums)>{sums},
        ckl::PackTile<ckl::output(
            cb_sum_tile,
            ckl::ReservePolicy::OneUpfront,
            ckl::PushPolicy::OneAtEnd,
            ckl::DataFormatReconfig::Enabled,
            ckl::TileAddressing::Direct,
            ckl::DestAccumulation::Disabled,
            ckl::L1Accumulation::Enabled)>{sum_tile});
    sum_tile_to_dest_fp32(cb_sum_tile, [max_norm_bits]() { norm_and_coefficient(max_norm_bits); });
    pack_and_push_two_tiles(/* norm */ 0, cb_norm, /* coefficient */ 2, cb_coef);

    // The reader and the writer read the coefficient from cb_coef too, so nobody pops it.
    coef.wait_front(onetile);
    const uint32_t coef_bits = read_tile_value(cb_coef, /* tile_index */ 0, /* element_offset */ 0);
    if (coef_bits == clip_layout::kNoClipCoefBits) {
        return;
    }
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(num_tiles).block_size(block),
        ckl::CopyTile<ckl::input(
            cb_grad, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block)>{grad},
        ckl::MulUnary<>{coef_bits},
        ckl::PackTile<ckl::output(cb_out, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>{out});
}
