// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 overlay of ttnn's bmm_large_block_zm_fused_bias_activation_metal2 compute kernel (the TTNN matmul).
// A drop-in: the same named compile-time args, DFB bindings, defines and CB traffic as the 1.0 kernel (RULES R-12).
// Started from tt_metal/tt-llk/llk2/kernels/bmm_large_block_zm_fused_bias_activation.cpp (the llk2 reference kernel),
// extended to the metal2 interface and to more than one in0 subblock.
//
// Flow, per output block (1.0's batch / bh / bw loop), and per K block:
//   x, w = in0's [H, KB] and in1's [KB, W] tiles (W = out_subblock_w, one in1 subblock)
//   for each in0 subblock s (rows s*SH .. s*SH+SH-1 of x):
//     acc = a Dest ring section (zero)
//     reload: copy(partials' subblock, acc)                1.0's reload_from_dfb_to_dst
//     y = matmul(rows(x), w, acc)                          == 1.0's per-k matmul_block loop, bit for bit (R-02)
//     last K block: pack y (activation without FUSE_BIAS) to the output, with FUSE_BIAS to the partials
//     else:         pack y to the partials (L1 acc on from the second K block with PACKER_L1_ACC)
//   PACKER_L1_ACC: 1.0's drain of the partials (wait / pop per subblock) so the next block reserves the same pages
//   FUSE_BIAS: per subblock y = partials + bias's row 0 (Broadcast::Row), activation on the pack thread, pack to out
//
// Deliberate differences from 1.0 (none change a bit or a CB count):
//   - no init / reconfig calls (R-05): every op configures itself
//   - in1 is waited for inside the matmul (wait_front_deferred, R-07), and so is in0 when the block has one subblock;
//     the reload copy may therefore run before in0 / in1 arrive. Page counts and pop order per CB are 1.0's
//   - in0 / in1 are popped right after the last matmul of the K block, before the L1-acc drain of the partials
//     (1.0: after it). Different CBs; each CB's own sequence of waits / pops / pushes is unchanged
//
// Variants not ported fall back to the 1.0 kernel (#include below): in0 / in1 tile transpose, DRAM-sharded padding,
// the reload alias, Quasar, FUSE_BIAS_SFPU, a full-block or per-group bias, PACK_RELU, SKIP_COMPUTE, a 32-bit Dest.
// Named-arg cases this port refuses at compile time (no preprocessor fallback is possible for them): untilize_out,
// get_batch_from_reader, more than one in1 subblock, an element-wise (non row-broadcast) bias, and activations other
// than gelu, silu, relu6 and hardtanh.

#if defined(IN0_TRANSPOSE_TILE) || defined(IN1_TRANSPOSE_TILE) || defined(MATMUL_DRAM_SHARDED) ||          \
    defined(MM_PARTIALS_RELOAD_ALIAS) || defined(BATCH_VALID_DFB) || defined(ARCH_QUASAR) ||               \
    defined(FUSE_BIAS_SFPU) || defined(BIAS_FULL_BLOCK) || defined(BIAS_PER_GROUP) || defined(PACK_RELU) || \
    defined(SKIP_COMPUTE) || defined(FP32_DEST_ACC_EN) || !defined(ARCH_BLACKHOLE) ||                       \
    !defined(LLK2_JIT_DEST_FP32) || (LLK2_JIT_DEST_FP32 != 0)
#include "ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation_metal2.cpp"
#else

#include <cstdint>

#include "experimental/kernel_args.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/compute/llk2_kernel_args.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/deferred.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "compute_api/sync.h"
#include "compute_api/vec.h"
#ifdef SFPU_ACTIVATION
#include "ttnn/cpp/ttnn/operations/matmul/shared_with_host/activation_type.hpp"
#endif

namespace {

using namespace llk;

constexpr std::uint32_t in0_block_w = get_arg(args::in0_block_w);
constexpr std::uint32_t in0_num_subblocks = get_arg(args::in0_num_subblocks);
constexpr std::uint32_t in0_block_num_tiles = get_arg(args::in0_block_num_tiles);
constexpr std::uint32_t in1_num_subblocks = get_arg(args::in1_num_subblocks);
constexpr std::uint32_t in1_block_num_tiles = get_arg(args::in1_block_num_tiles);
constexpr std::uint32_t in1_block_w = get_arg(args::in1_block_w);
constexpr std::uint32_t k_blocks = get_arg(args::num_blocks_inner_dim);
constexpr std::uint32_t num_blocks_w_dim = get_arg(args::num_blocks_w_dim);
constexpr std::uint32_t num_blocks_h_dim = get_arg(args::num_blocks_h_dim);
constexpr std::uint32_t out_subblock_h = get_arg(args::out_subblock_h);
constexpr std::uint32_t out_subblock_w = get_arg(args::out_subblock_w);
constexpr std::uint32_t out_subblock_num_tiles = get_arg(args::out_subblock_num_tiles);
constexpr std::uint32_t batch = get_arg(args::batch);
constexpr std::uint32_t out_block_num_tiles = get_arg(args::out_block_num_tiles);
constexpr bool untilize_out = get_arg(args::untilize_out) != 0;
constexpr bool get_batch_from_reader = get_arg(args::get_batch_from_reader) != 0;

static_assert(!untilize_out, "LLK 2.0 overlay: untilize_out is not ported");
static_assert(!get_batch_from_reader, "LLK 2.0 overlay: get_batch_from_reader is not ported");
static_assert(in1_num_subblocks == 1, "LLK 2.0 overlay: one in1 subblock (out_subblock_w = in1_block_w)");
static_assert(in1_block_w == out_subblock_w && out_subblock_num_tiles == out_subblock_h * out_subblock_w);
static_assert(in0_block_num_tiles == in0_num_subblocks * out_subblock_h * in0_block_w);
static_assert(in1_block_num_tiles == in0_block_w * in1_block_w);
static_assert(out_block_num_tiles == in0_num_subblocks * out_subblock_num_tiles);

constexpr std::uint32_t td = default_tile_dim;
constexpr std::uint32_t out_blocks = batch * num_blocks_h_dim * num_blocks_w_dim;

#ifdef SFPU_ACTIVATION
using ttnn::operations::matmul::KernelActivation;
constexpr KernelActivation kernel_activation = static_cast<KernelActivation>(get_arg(args::activation_type));
constexpr std::uint32_t param0 = get_arg(args::activation_param0);
constexpr std::uint32_t param1 = get_arg(args::activation_param1);
static_assert(
    kernel_activation == KernelActivation::GELU || kernel_activation == KernelActivation::SILU ||
        kernel_activation == KernelActivation::RELU6 || kernel_activation == KernelActivation::HARDTANH,
    "LLK 2.0 overlay: only gelu, silu, relu6 and hardtanh are wired up");
constexpr bool has_activation = true;
#else
constexpr bool has_activation = false;
#endif

#ifdef PACKER_L1_ACC
constexpr bool l1_acc = true;
#else
constexpr bool l1_acc = false;
#endif
#ifdef FUSE_BIAS
constexpr bool fuse_bias = true;
static_assert(get_arg(args::row_broadcast_bias) != 0, "LLK 2.0 overlay: only a row-broadcast bias is ported");
static_assert(get_arg(args::bias_ntiles) == in1_block_w, "LLK 2.0 overlay: the bias is one tile row of in1_block_w tiles");
constexpr L1Format bias_format = LLK2_CB_ID_FORMAT(dfb::bias);
#else
constexpr bool fuse_bias = false;
constexpr L1Format bias_format{DataFormat::Float16_b};  // no bias buffer: never used
#endif

constexpr std::uint32_t sub_rows = out_subblock_h * td, sub_cols = out_subblock_w * td, k_cols = in0_block_w * td;
constexpr const auto& x_spec = l1_spec<in0_num_subblocks * sub_rows, k_cols, LLK2_CB_ID_FORMAT(dfb::in0)>;  // [H, KB]
constexpr const auto& w_spec = l1_spec<k_cols, sub_cols, LLK2_CB_ID_FORMAT(dfb::in1)>;                      // [KB, W]
constexpr const auto& bias_spec = l1_spec<td, sub_cols, bias_format>;                                       // [1, W]
constexpr const auto& partials_spec = l1_spec<sub_rows, sub_cols, LLK2_CB_ID_FORMAT(dfb::intermed0)>;       // a subblock
constexpr const auto& out_spec = l1_spec<sub_rows, sub_cols, LLK2_CB_ID_FORMAT(dfb::out)>;                  // a subblock
constexpr const auto& acc_spec = dst_spec<sub_rows, sub_cols, kernel_dest_format>;
// The last K block packs to the output, or with FUSE_BIAS to the partials the bias stage reads (1.0's mm_out_dfb).
constexpr const auto& mm_out_spec = fuse_bias ? partials_spec : out_spec;

using AccRing = DestRing<acc_spec>;

/// 1.0's apply_activation_from_pack: the SFPU on the pack thread, so math moves on to the next subblock.
template <const Spec& D, class R>
inline __attribute__((always_inline)) auto activation(const Tensor<D, R>& y) {
#ifdef SFPU_ACTIVATION
    constexpr vec_modifiers mods{.thread = Thread::Pack};
    if constexpr (kernel_activation == KernelActivation::GELU) {
        static_assert(param0 == 0, "LLK 2.0 overlay: the accurate gelu only (activation_param0 == 0)");
        return vec_gelu<mods>(y);
    } else if constexpr (kernel_activation == KernelActivation::SILU) {
        return vec_silu<mods>(y);
    } else if constexpr (kernel_activation == KernelActivation::RELU6) {
        return vec_relu_max<mods>(y, param0 != 0 ? param0 : 0x40c00000u);  // 1.0's default of 6.0
    } else {
        return vec_hardtanh<mods>(y, param0, param1);
    }
#else
    return y;
#endif
}

/// The in0 operand of subblock s: all of x with one subblock (a deferred handle, taken whole), else its rows.
template <class X>
inline __attribute__((always_inline)) decltype(auto) in0_rows(const X& x, std::uint32_t s) {
    if constexpr (in0_num_subblocks == 1) {
        return (x);
    } else {
        return rows<out_subblock_h>(x, s * out_subblock_h);
    }
}

template <class X, class W, class Partials, class MmOut>
inline __attribute__((always_inline)) void k_block(
    const X& x, const W& w, Partials& partials, MmOut& mm_out, std::uint32_t block, bool reload) {
    const bool last_k_block = block == k_blocks - 1;
    for (std::uint32_t s = 0; s < in0_num_subblocks; ++s) {
        const auto acc = reserve_back<AccRing>();
        if (reload) {
            const auto partial = wait_front<partials_spec>(partials);
            copy(partial, acc);  // acc = the sum of the earlier K blocks
            release(partial);
        }
        const auto y = matmul(in0_rows(x, s), w, acc);  // y = acc + x * w
        if (last_k_block) {
            const auto slot = reserve_back<mm_out_spec>(mm_out);
            if constexpr (fuse_bias) {
                release(pack<pack_modifiers{.l1_acc = l1_acc ? Toggle::Runtime : Toggle::Off}>(y, slot, block > 0));
            } else {
                release(pack(activation(y), slot));
            }
        } else {
            const auto slot = reserve_back<partials_spec>(partials);
            release(pack<pack_modifiers{.l1_acc = l1_acc ? Toggle::Runtime : Toggle::Off}>(y, slot, block > 0));
        }
        release(y);
    }
}

template <class In0, class In1, class Bias, class Partials, class Out>
inline __attribute__((always_inline)) void run(In0& in0, In1& in1, Bias& bias, Partials& partials, Out& out) {
    auto& mm_out = [&]() -> auto& {
        if constexpr (fuse_bias) {
            return partials;
        } else {
            return out;
        }
    }();

    for (std::uint32_t block_out = 0; block_out < out_blocks; ++block_out) {
        bool reload = false;
        for (std::uint32_t block = 0; block < k_blocks; ++block) {
            auto w = wait_front_deferred<w_spec>(in1);
            if constexpr (in0_num_subblocks == 1) {
                auto x = wait_front_deferred<x_spec>(in0);
                k_block(x, w, partials, mm_out, block, reload);
                release(x);
            } else {
                const auto x = wait_front<x_spec>(in0);
                k_block(x, w, partials, mm_out, block, reload);
                release(x);
            }
            release(w);

            if constexpr (l1_acc) {
                // 1.0's drain: pop the partials so the next block reserves the same pages and accumulates into them.
                // Without FUSE_BIAS the one before last keeps them for the last block's reload.
                const bool pop = fuse_bias ? block + 1 < k_blocks : block + 2 < k_blocks;
                if (pop) {
                    for (std::uint32_t s = 0; s < in0_num_subblocks; ++s) {
                        release(wait_front<partials_spec>(partials));
                    }
                }
                reload = !fuse_bias && block + 2 == k_blocks;
            } else {
                reload = k_blocks > 1;
            }
        }

        if constexpr (fuse_bias) {
            // The reader pushes the bias once when num_blocks_w_dim == 1 (kept, popped at the end), else per block.
            const auto bias_row = peek_front<bias_spec>(bias);
            for (std::uint32_t s = 0; s < in0_num_subblocks; ++s) {
                const auto partial = wait_front<partials_spec>(partials);
                const auto y = add<add_modifiers{.bcast = Broadcast::Row}>(partial, bias_row, reserve_back<AccRing>());
                release(partial);
                release(pack(activation(y), reserve_back<out_spec>(out)));
                release(y);
            }
            if constexpr (num_blocks_w_dim > 1) {
                pop_front<bias_spec>(bias);
            }
        }
    }
    if constexpr (fuse_bias && num_blocks_w_dim == 1) {
        pop_front<bias_spec>(bias);  // balance the one push of the bias, as 1.0
    }
}

}  // namespace

void kernel_main() {
    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    DataflowBuffer partials(dfb::intermed0);
    DataflowBuffer out(dfb::out);
#ifdef FUSE_BIAS
    DataflowBuffer bias(dfb::bias);
#else
    AbsentBuffer bias(0);
#endif
    run(in0, in1, bias, partials, out);
}

#endif
