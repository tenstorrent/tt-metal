// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// perf_experiments/last_kblock_finalize: one core's bias-free K-walk (num_k_blocks K-blocks of a
// (in0_num_subblocks * sb_h) x (in1_num_subblocks * sb_w) block, block_k deep) + its finalize, num_blocks times.
// FIN_VARIANT selects the walk (see bench.py VARIANTS):
//   0 floor      raw walk into the fp32 partials, no finalize (pops the partials itself; output not produced)
//   1 helper     compute_kernel_lib::matmul_block<..., LastBlockTarget::Out, ...> (the op's helper walk)
//   2 stream     the op's raw walk, stream_out = true (kw::matmul_accumulate_interm)
//   3 tailcopy   raw walk into the partials, then ONE whole-block identity copy
//   4 reload     fw::walk_reload<Reentry::Full>
//   5 reload_lite   fw::walk_reload<Reentry::Lite>
//   6 reload_direct fw::walk_reload<Reentry::Direct>
//   7 reload_direct_pf  fw::walk_reload<Reentry::Direct, prefetch>: the first subblock's reload before the wait on
//                       the last K-block's operands
//   9 reload_tile       fw::walk_reload<Reentry::DirectTile>: whole-tile partials UNPACR + 8 ELWADDs per tile
//  10 reload_tile_pf    the same + prefetch
//   8 reload_pf         fw::walk_reload<Reentry::Full, prefetch> (copy_tile: the UnpackToDestFp32-capable reload)

#include <cstdint>
#include <type_traits>
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/reconfig_data_format.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/sfpu_activation_helpers.hpp"
#include "ttnn/ttnn/operations/g1_linear/perf_experiments/last_kblock_finalize/kernels/fin_kwalk.hpp"

namespace ckl = compute_kernel_lib;

constexpr uint32_t cb_act = get_compile_time_arg_val(0);
constexpr uint32_t cb_weight = get_compile_time_arg_val(1);
constexpr uint32_t cb_out = get_compile_time_arg_val(2);
constexpr uint32_t cb_partials = get_compile_time_arg_val(3);
constexpr uint32_t in0_num_subblocks = get_compile_time_arg_val(4);
constexpr uint32_t in1_num_subblocks = get_compile_time_arg_val(5);
constexpr uint32_t sb_h = get_compile_time_arg_val(6);
constexpr uint32_t sb_w = get_compile_time_arg_val(7);
constexpr uint32_t block_k = get_compile_time_arg_val(8);
constexpr uint32_t num_k_blocks = get_compile_time_arg_val(9);
constexpr uint32_t num_blocks = get_compile_time_arg_val(10);
constexpr uint32_t block_m = in0_num_subblocks * sb_h;
constexpr uint32_t block_n = in1_num_subblocks * sb_w;
constexpr uint32_t block_tiles = block_m * block_n;

#ifndef FIN_VARIANT
#define FIN_VARIANT 2
#endif
constexpr uint32_t variant = FIN_VARIANT;

// FIN_ACT: 0 none, 1 relu (PACK_RELU), 2 silu, 3 exact-erf gelu (packer-thread SFPU) -- the op's activation enum.
#ifndef FIN_ACT
#define FIN_ACT 0
#endif
constexpr uint32_t activation = FIN_ACT;
#ifndef FIN_TRANSPOSE_B
#define FIN_TRANSPOSE_B 0
#endif
constexpr bool tb = FIN_TRANSPOSE_B != 0;
constexpr bool act_relu = activation == 1;
using PackAct = std::conditional_t<
    activation == 2,
    ckl::SiluActivation,
    std::conditional_t<activation == 3, ckl::GeluActivation<0>, ckl::NoneActivation>>;

// the op's PACK_RELU disarm after the helper's last K-block (OutWithRelu arms it and never disarms it)
struct DisarmReluAfterLast {
    ALWI void operator()(uint32_t, uint32_t, bool last) const {
        if (last) {
            pack_relu_config(ReluConfig::none());
        }
    }
};

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_weight, cb_out);
    if constexpr (PackAct::activation != KernelActivation::NONE) {
        ckl::ActivationInitHelper<PackAct::activation, PackAct::param0, PackAct::param1>::init();
    }
    CircularBuffer act_buf(cb_act), weight_buf(cb_weight), out_buf(cb_out), interm_buf(cb_partials);

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        if constexpr (variant == 0) {
            fw::walk_kw<sb_h, sb_w, in0_num_subblocks, in1_num_subblocks, block_k, num_k_blocks, block_k, false>(
                cb_act, cb_weight, cb_partials, cb_out);
            cb_wait_front(cb_partials, block_tiles);
            cb_pop_front(cb_partials, block_tiles);
        } else if constexpr (variant == 1) {
            const auto shape =
                ckl::MatmulBlockShape::of(in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, block_k, num_k_blocks, 1);
            // the op's run_matmul<Out> (g1_linear_compute.cpp), transpose / residency off
            using PostKBlock = std::conditional_t<act_relu, DisarmReluAfterLast, ckl::NoPostKBlock>;
            ckl::matmul_block<
                /*transpose=*/tb,
                /*packer_l1_acc=*/true,
                act_relu ? ckl::LastBlockTarget::OutWithRelu : ckl::LastBlockTarget::Out,
                ckl::OutputCBLayout::TileRowMajor,
                ckl::matmul_config::InitMode::Short,
                ckl::InputPolicy::WaitAndPopPerKBlock,
                ckl::InputPolicy::WaitAndPopPerKBlock,
                ckl::NoPostCompute,
                ckl::NoPreKBlock,
                PostKBlock,
                /*untilize_block_ct_dim=*/0,
                ckl::NoKBlockInnerDimFn,
                ckl::NoIn0Source,
                ckl::NoIn1BaseOffset,
                /*caller_owns_pack_target=*/false,
                PackAct>(
                act_buf,
                weight_buf,
                out_buf,
                interm_buf,
                shape,
                ckl::NoPostCompute{},
                ckl::NoPreKBlock{},
                /*in1_per_core_w=*/block_n,
                /*out_row_width=*/block_n,
                PostKBlock{});
        } else if constexpr (variant == 2) {
            fw::walk_kw<sb_h, sb_w, in0_num_subblocks, in1_num_subblocks, block_k, num_k_blocks, block_k, true>(
                cb_act, cb_weight, cb_partials, cb_out);
        } else if constexpr (variant == 3) {
            fw::walk_kw<sb_h, sb_w, in0_num_subblocks, in1_num_subblocks, block_k, num_k_blocks, block_k, false>(
                cb_act, cb_weight, cb_partials, cb_out);
            cb_wait_front(cb_partials, block_tiles);
            reconfig_data_format_srca(cb_weight, cb_partials);
            copy_init(cb_partials);
            PACK((pack_reconfig_data_format(cb_out)));
            PACK((llk_pack_reconfig_l1_acc(0)));
            cb_reserve_back(cb_out, block_tiles);
            fw::copy_tiles<sb_h * sb_w>(cb_partials, cb_out, 0, 0, block_tiles);
            cb_push_back(cb_out, block_tiles);
            cb_pop_front(cb_partials, block_tiles);
        } else if constexpr (variant == 4) {
            fw::walk_reload<
                sb_h,
                sb_w,
                in0_num_subblocks,
                in1_num_subblocks,
                block_k,
                num_k_blocks,
                block_k,
                fw::Reentry::Full,
                false,
                tb,
                PackAct,
                act_relu>(cb_act, cb_weight, cb_partials, cb_out);
        } else if constexpr (variant == 5) {
            fw::walk_reload<
                sb_h,
                sb_w,
                in0_num_subblocks,
                in1_num_subblocks,
                block_k,
                num_k_blocks,
                block_k,
                fw::Reentry::Lite,
                false,
                tb,
                PackAct,
                act_relu>(cb_act, cb_weight, cb_partials, cb_out);
        } else if constexpr (variant == 6) {
            fw::walk_reload<
                sb_h,
                sb_w,
                in0_num_subblocks,
                in1_num_subblocks,
                block_k,
                num_k_blocks,
                block_k,
                fw::Reentry::Direct,
                false,
                tb,
                PackAct,
                act_relu>(cb_act, cb_weight, cb_partials, cb_out);
        } else if constexpr (variant == 7) {
            fw::walk_reload<
                sb_h,
                sb_w,
                in0_num_subblocks,
                in1_num_subblocks,
                block_k,
                num_k_blocks,
                block_k,
                fw::Reentry::Direct,
                /*prefetch=*/true,
                tb,
                PackAct,
                act_relu>(cb_act, cb_weight, cb_partials, cb_out);
        } else if constexpr (variant == 8) {
            fw::walk_reload<
                sb_h,
                sb_w,
                in0_num_subblocks,
                in1_num_subblocks,
                block_k,
                num_k_blocks,
                block_k,
                fw::Reentry::Full,
                /*prefetch=*/true,
                tb,
                PackAct,
                act_relu>(cb_act, cb_weight, cb_partials, cb_out);
        } else if constexpr (variant == 9) {
            fw::walk_reload<
                sb_h,
                sb_w,
                in0_num_subblocks,
                in1_num_subblocks,
                block_k,
                num_k_blocks,
                block_k,
                fw::Reentry::DirectTile,
                false,
                tb,
                PackAct,
                act_relu>(cb_act, cb_weight, cb_partials, cb_out);
        } else if constexpr (variant == 10) {
            fw::walk_reload<
                sb_h,
                sb_w,
                in0_num_subblocks,
                in1_num_subblocks,
                block_k,
                num_k_blocks,
                block_k,
                fw::Reentry::DirectTile,
                /*prefetch=*/true,
                tb,
                PackAct,
                act_relu>(cb_act, cb_weight, cb_partials, cb_out);
        }
    }
}
