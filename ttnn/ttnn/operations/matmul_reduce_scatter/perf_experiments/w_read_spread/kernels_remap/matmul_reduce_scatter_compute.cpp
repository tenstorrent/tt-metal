// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core compute: matmul_piece, relay_add, final_add.
//
// Per round: the G matmuls of this chip's steps (MM_LEAD of them ahead of the adds), then each step's add, exactly
// the stock reduce-scatter datapath (exactness facts 1 and 2 of the task):
//   matmul_piece: compute_kernel_lib::matmul_block, bm x bn, K ascending in fp32 DEST (spill between K-blocks through
//                 the UnpackToDestFp32 cb_spill: lossless), packed fp32 -> cb_partial, or straight into cb_send when
//                 this chip starts the slice's chain (SEND_RAW).
//   relay_add:    add_tiles(cb_partial, cb_land_d) -> cb_send   (two fp32 CB operands; the unpacker truncates both to
//                 tf32, the sum lands in fp32 DEST, packed fp32: one stock line_reduction add)
//   final_add:    sum1 = add(P, F); out = add(sum1, B)          (forward first, then backward, as stock)
// Every operand and output is a nominal bm x bn piece; tiles past the slice edge are computed and dropped.

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/w_read_spread/kernels_remap/matmul_reduce_scatter_common.hpp"

namespace ckl = compute_kernel_lib;

// The final add -> cb_out. A bf16 output is the fp32 sum rounded to nearest-even (= ttnn.typecast of the fp32
// result): an SFPU typecast in DEST after the FPU add, then a pack of an exactly representable value. The packer's own
// fp32 -> bf16 conversion does not round to nearest-even.
template <bool OUT_BF16, uint32_t CB_A, uint32_t CB_B, uint32_t P>
ALWI void final_add(DataflowBuffer& a, DataflowBuffer& b, DataflowBuffer& out) {
    constexpr auto tiles = ckl::IterationShape::tiles(P);
    if constexpr (OUT_BF16) {
        ckl::eltwise_chain(
            tiles,
            ckl::BinaryFpu<ckl::BinaryFpuOp::Add, ckl::input(CB_A), ckl::input(CB_B)>{a, b},
            ckl::Typecast<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>{},
            ckl::PackTile<ckl::output(mrs::cb::OUT)>{out});
    } else {
        ckl::add<ckl::input(CB_A), ckl::input(CB_B), ckl::output(mrs::cb::OUT)>(tiles, a, b, out);
    }
}

void kernel_main() {
    constexpr uint32_t kb = get_compile_time_arg_val(0);
    constexpr uint32_t nkb = get_compile_time_arg_val(1);
    constexpr uint32_t bm = get_compile_time_arg_val(2);
    constexpr uint32_t bn = get_compile_time_arg_val(3);
    constexpr uint32_t sb_h = get_compile_time_arg_val(6);
    constexpr uint32_t sb_w = get_compile_time_arg_val(7);
    constexpr uint32_t lead = get_compile_time_arg_val(8);
    constexpr uint32_t P = bm * bn;
    constexpr bool out_bf16 = get_compile_time_arg_val(9) != 0;  // round the final fp32 sum to bf16 (RNE) in DEST

    constexpr uint32_t cb_act = mrs::cb::ACT, cb_wgt = mrs::cb::WGT, cb_spill = mrs::cb::SPILL;
    constexpr uint32_t cb_partial = mrs::cb::PARTIAL, cb_send = mrs::cb::SEND, cb_sum1 = mrs::cb::SUM1;
    constexpr uint32_t cb_land_f = mrs::cb::LAND_FWD, cb_land_b = mrs::cb::LAND_BWD, cb_out = mrs::cb::OUT;

    const uint32_t Rm = get_common_arg_val<uint32_t>(mrs::common::RM);
    const uint32_t Rn = get_common_arg_val<uint32_t>(mrs::common::RN);
    const uint32_t n_steps = get_common_arg_val<uint32_t>(mrs::common::N_STEPS);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_wgt, cb_partial);
    DataflowBuffer act(cb_act), wgt(cb_wgt), partial(cb_partial), send(cb_send), spill(cb_spill);
    DataflowBuffer land_f(cb_land_f), land_b(cb_land_b), sum1(cb_sum1), out(cb_out);
    const auto shape = ckl::MatmulBlockShape::of(bm / sb_h, bn / sb_w, sb_h, sb_w, kb, nkb);
    constexpr auto tiles = ckl::IterationShape::tiles(P);

    auto matmul_piece = [&](DataflowBuffer& target) {
        MaybeDeviceZoneScope("c_mm");
        if constexpr (nkb > 1) {
            ckl::matmul_block(act, wgt, target, spill, shape);
        } else {
            ckl::matmul_block(act, wgt, target, target, shape);
        }
    };

    for (uint32_t r = 0; r < Rm * Rn; ++r) {
        uint32_t issued = 0;
        for (uint32_t s = 0; s < n_steps; ++s) {
            while (issued < n_steps && issued <= s + lead) {
                const uint32_t w = get_common_arg_val<uint32_t>(mrs::common::STEPS + issued);
                matmul_piece(mrs::step::kind(w) == mrs::step::SEND_RAW ? send : partial);
                ++issued;
            }
            const uint32_t w = get_common_arg_val<uint32_t>(mrs::common::STEPS + s);
            const uint32_t kind = mrs::step::kind(w);
            if (kind == mrs::step::SEND_RELAY) {
                MaybeDeviceZoneScope("c_relay");
                if (mrs::step::dir(w) == 0) {
                    ckl::add<ckl::input(cb_partial), ckl::input(cb_land_f), ckl::output(cb_send)>(
                        tiles, partial, land_f, send);
                } else {
                    ckl::add<ckl::input(cb_partial), ckl::input(cb_land_b), ckl::output(cb_send)>(
                        tiles, partial, land_b, send);
                }
            } else if (kind == mrs::step::FINAL) {
                MaybeDeviceZoneScope("c_final");
                const bool f = mrs::step::has_f(w), b = mrs::step::has_b(w);
                if (f && b) {
                    ckl::add<ckl::input(cb_partial), ckl::input(cb_land_f), ckl::output(cb_sum1)>(
                        tiles, partial, land_f, sum1);
                    final_add<out_bf16, cb_sum1, cb_land_b, P>(sum1, land_b, out);
                } else if (f) {
                    final_add<out_bf16, cb_partial, cb_land_f, P>(partial, land_f, out);
                } else {
                    final_add<out_bf16, cb_partial, cb_land_b, P>(partial, land_b, out);
                }
            }
        }
    }
}
