// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// ttnn's eltwise_typecast compute kernel (copy/typecast/device/kernels/compute/) on LLK 2.0, as an overlay drop-in:
// the same named compile-time args, DFBs and CB traffic as the original.
//
// Ported: Float32 -> Float16_b in a 32-bit Dest, one page per outer block (per_core_block_dim == 1, a TILE-layout
// tensor): the variants bert_tiny compiles. Every other variant (other formats, row-major pages of several tiles)
// runs the original LLK 1.0 kernel, included below under another name.
//
// Per tile, as 1.0's unary<Typecast<Float32, Float16_b>> with PerTile input and PerOuter output (= per tile here):
//   x   = wait_front_deferred(in)            1 page; waited for after copy's unpack configure (R-07)
//   acc = reserve_back<AccRing>()            one FP32 tile of Dest
//   copy(x, acc)                             the factory sets UnpackToDest for a Float32 input
//                                            (preserve_fp32_precision): straight to Dest, all 32 bits, as 1.0
//   vec_round_bf16(acc)                      1.0's calculate_typecast_fp32_to_fp16b, instruction for instruction
//   pack(acc, reserve_back(out))             the high halves as Float16_b (the low ones are zero)
//   release: pop 1 in, push 1 out, free the Dest section (y, acc's section as the SFPU's)
// No init / reconfig calls (R-05). Deliberate differences from 1.0: none in the results (bit-identical by
// construction: same unpack-to-Dest path, same SFPU instructions and constants, exact pack).

#include <cstdint>

#include "api/compute/common.h"  // get_arg / named args only
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "api/compute/llk2_kernel_args.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/deferred.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"

// The original kernel, for the variants not ported: its kernel_main under another name.
#define kernel_main eltwise_typecast_llk1_kernel_main
#include "ttnn/cpp/ttnn/operations/copy/typecast/device/kernels/compute/eltwise_typecast.cpp"
#undef kernel_main

namespace eltwise_typecast_llk2 {

using namespace llk;

constexpr std::uint32_t per_core_block_cnt = get_arg(args::per_core_block_cnt);
constexpr std::uint32_t per_core_block_dim = get_arg(args::per_core_block_dim);
constexpr std::uint32_t in_data_format = get_arg(args::in_data_format);
constexpr std::uint32_t out_data_format = get_arg(args::out_data_format);

constexpr bool ported = in_data_format == static_cast<std::uint32_t>(DataFormat::Float32) &&
                        out_data_format == static_cast<std::uint32_t>(DataFormat::Float16_b) &&
                        per_core_block_dim == 1 && kernel_settings.dest_fp32;

inline constexpr const auto& in_spec = l1_spec<default_tile_dim, default_tile_dim, LLK2_CB_ID_FORMAT(dfb::in)>;
inline constexpr const auto& out_spec = l1_spec<default_tile_dim, default_tile_dim, LLK2_CB_ID_FORMAT(dfb::out)>;

/// The ported body. A template on the Dest format so that it is compiled only for the variants that run it
/// (a 16-bit Dest variant of the original kernel would fail round_bf16's 32-bit Dest check).
template <DataFormat DestFormat>
inline __attribute__((always_inline)) void run() {
    using AccRing = DestRing<dst_spec<default_tile_dim, default_tile_dim, DestFormat>>;
    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);
    for (std::uint32_t block = 0; block < per_core_block_cnt; block++) {
        auto x = wait_front_deferred<in_spec>(in);
        const auto acc = reserve_back<AccRing>();
        const auto y = vec_round_bf16(copy(x, acc));
        release(x);
        release(pack(y, reserve_back<out_spec>(out)));
        release(y);  // the Dest section back to the ring (y is acc's section)
    }
}

template <bool Ported>
inline __attribute__((always_inline)) void dispatch() {
    if constexpr (Ported) {
        run<kernel_dest_format>();
    } else {
        eltwise_typecast_llk1_kernel_main();
    }
}

}  // namespace eltwise_typecast_llk2

void kernel_main() { eltwise_typecast_llk2::dispatch<eltwise_typecast_llk2::ported>(); }
