// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "tt-train/sources/ttml/metal/common/sfpu_reduce_utils.hpp"
#include "tt-train/sources/ttml/metal/ops/clip_grad_norm/device/clip_grad_norm_layout.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/generators/fill.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/predicates.hpp"

namespace ckl = compute_kernel_lib;

constexpr uint32_t cb_grad = tt::CBIndex::c_0;      // gradient tiles, bf16 or fp32
constexpr uint32_t cb_chunk = tt::CBIndex::c_1;     // fp32: sum of |x|^p over one chunk of tiles
constexpr uint32_t cb_core_sum = tt::CBIndex::c_2;  // fp32: sum over all of this core's tiles
constexpr uint32_t cb_partial = tt::CBIndex::c_3;   // fp32: this core's sum, at element 0
constexpr uint32_t cb_gather = tt::CBIndex::c_4;    // fp32, core 0: every core's partial
constexpr uint32_t cb_out = tt::CBIndex::c_5;       // fp32, core 0: the device's sum, at element 0

constexpr uint32_t chunk_tiles = ttml::metal::ops::clip_grad_norm::kChunkTiles;
constexpr uint32_t p_bits = get_compile_time_arg_val(0);  // p as float bits, for POW_GENERAL

// The chain below runs blocks of DEST_AUTO_LIMIT tiles, or fewer when a tile takes two DEST slots, and only a core's
// last block may be short. A block must therefore never straddle the end of cb_grad (two reader blocks) or a chunk.
constexpr uint32_t block = ckl::DEST_AUTO_LIMIT;
static_assert((2U * ttml::metal::ops::clip_grad_norm::kBlockTiles) % block == 0U && chunk_tiles % block == 0U);

#if defined(POW_TWO)
constexpr bool kSquare = true;
#else
constexpr bool kSquare = false;
#endif
#if defined(POW_GENERAL)
constexpr bool kPower = true;
#else
constexpr bool kPower = false;
#endif

// Adds |x|^p over the next num_tiles tiles of cb_grad onto `pack`'s tile, elementwise, in fp32 in the packer. The
// SFPU power reads inf and NaN as 2^128 and can return a finite value for them, so after it those elements are set to
// +inf: a non-finite gradient must give a non-finite sum.
template <class Pack>
ALWI void accumulate_pow(DataflowBuffer& grad, uint32_t num_tiles, Pack pack) {
    constexpr auto in =
        ckl::input(cb_grad, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block);
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(num_tiles).block_size(block),
        ckl::CopyTile<in>{grad},
        ckl::Optional<kSquare, ckl::Square<>>{},
        ckl::Optional<!kSquare, ckl::Abs<>>{},
        ckl::Optional<kPower, ckl::CopyDest<ckl::Dst::D0, ckl::Dst::D1, DataFormat::Float32>>{},
        ckl::Optional<kPower, ckl::Power<ckl::Dst::D0>>{p_bits},
        ckl::Optional<kPower, ckl::Isfinite<ckl::Dst::D1>>{},
        ckl::Optional<kPower, ckl::MaskPosInf<ckl::Dst::D0>>{},
        pack);
}

// Sum of |x|^p over this core's tiles, reduced to one fp32 value; core 0 then adds every core's value. The packer
// accumulates each chunk of chunk_tiles tiles into cb_chunk and each chunk's sum into cb_core_sum, so no running sum is
// the result of more than ~chunk_tiles + num_tiles / chunk_tiles roundings, and none passes the TF32 source registers.
void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    const bool is_origin = get_arg_val<uint32_t>(1) != 0U;

    DataflowBuffer grad(cb_grad);
    DataflowBuffer chunk(cb_chunk);
    DataflowBuffer core_sum(cb_core_sum);
    compute_kernel_hw_startup(cb_grad, cb_chunk);

    using SeedChunk = ckl::PackTile<ckl::output(
        cb_chunk,
        ckl::ReservePolicy::OneUpfront,
        ckl::PushPolicy::OneAtEnd,
        ckl::DataFormatReconfig::Enabled,
        ckl::TileAddressing::Direct,
        ckl::DestAccumulation::Disabled,
        ckl::L1Accumulation::Enabled)>;
    using AddToCore = ckl::PackTile<ckl::output(
        cb_core_sum,
        ckl::ReservePolicy::None,
        ckl::PushPolicy::None,
        ckl::DataFormatReconfig::Enabled,
        ckl::TileAddressing::Direct,
        ckl::DestAccumulation::Disabled,
        ckl::L1Accumulation::AddToExisting)>;

    core_sum.reserve_back(onetile);
    ckl::eltwise_chain(
        ckl::IterationShape::one_tile(),
        ckl::FillScalar<ckl::Dst::D0>{0.0F},
        ckl::PackTile<ckl::output(cb_core_sum, ckl::ReservePolicy::None, ckl::PushPolicy::None)>{core_sum});
    for (uint32_t done = 0; done < num_tiles; done += chunk_tiles) {
        accumulate_pow(grad, std::min(chunk_tiles, num_tiles - done), SeedChunk{chunk});
        ckl::eltwise_chain(
            ckl::IterationShape::one_tile(), ckl::CopyTile<ckl::input(cb_chunk)>{chunk}, AddToCore{core_sum});
    }
    core_sum.push_back(onetile);

    sum_tile_to_scalar_fp32(cb_core_sum, cb_partial);
    if (is_origin) {
        sum_tile_to_scalar_fp32(cb_gather, cb_out);
    }
}
