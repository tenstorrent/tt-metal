// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused-bias matmul on the 2.0 compute API (Quasar). Bound by the Quasar mcast_1d, mcast_2d, DRAM-sharded,
// batched-HS DRAM-sharded and optimized matmul factories.
//
// Engines: the kernel runs on every Tensix engine the host gives it (get_num_threads()). The output subblocks are
// dealt round-robin over the engines, counted over the whole run: engine t computes subblocks t, t + T, ... in its
// own Dest. Every engine reads all of in0, in1 and bias (DFBs bound ALL: one copy in L1, a read cursor per engine),
// so every engine waits and pops every chunk, with an unpack_nop when it had no subblock to unpack for.
//   - in0: IN0_RESIDENT names this node's shard of the in0 tensor (a LocalTensorAccessor, one in0 block after the
//     other per batch and block row); otherwise the cb_in0 DFB the reader fills.
//   - out: OUT_RESIDENT names this node's shard of the out tensor (a LocalTensorAccessor, one block after the
//     other; nobody reads it in this program, and it is never untilized); otherwise the cb_out DFB to the writer,
//     bound BLOCKED by one subblock on more than one engine so the writer still sees the subblocks in order.
//
// Per output block, K is split into num_blocks_inner_dim chunks:
//   - Chunks before the last pack each subblock into the partials. Chunk 0 overwrites, later chunks L1-accumulate
//     onto the same tiles. This is done with or without PACKER_L1_ACC: the result is the same sum.
//     The partials are the cb_intermed0 scratchpad, or with PARTIALS_ON_OUT the output block's own tiles of the
//     resident out shard (same format; the final pack of a subblock overwrites the tiles its reload read).
//     Only this kernel's PACK and UNPACK threads touch the partials, and each engine only its own subblocks, so
//     the compute semaphore `packed` (one count per engine) orders them (no DFB): PACK ups after the last partials
//     pack, UNPACK takes it for the reload.
//   - The last chunk seeds Dest with partials + bias (add_tiles_bcast<ROW> or add_tiles; a plain copy without bias),
//     adds its matmul on top and packs to out. With one chunk the seed is the bias alone, and there is no separate
//     bias pass, except for a 32-bit bias (Float32 at a 32-bit Dest): it cannot seed Dest through the Src registers,
//     so the one chunk is packed as partials and a pass of its own reloads partials + bias (the legacy route). Packer
//     ReLU (PACK_RELU) applies to the final pack only, so it sees the full sum.
//   - Bias is used on the last chunk because the reader pushes it after the block's last in1 chunk.
//   - untilize_out: the final subblocks are untilized from Dest straight into out.
//   - SFPU_ACTIVATION: the SFPU thread applies the activation (activation_type, activation_param0..2) to each final
//     subblock in Dest under a PACK loan, after tile_regs_wait and before the pack, as the legacy kernel did from the
//     packer. Sigmoid in R or C vector mode is a compile-time error (op::Sigmoid is RC only).
// Not expressible in 2.0 yet (compile error): batch-from-reader (no DM -> TRISC mailbox on Quasar, as before).
// Formats are the 2.0 Quasar set: inputs Float16_b / Float32 / MxFp8 / MxInt8, outputs Float16_b (or Float32 at a
// 32-bit Dest).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/experimental/2_0/bcast.h"
#include "api/compute/experimental/2_0/eltwise_binary.h"
#include "api/compute/experimental/2_0/hw_startup.h"
#include "api/compute/experimental/2_0/matmul.h"
#include "api/compute/experimental/2_0/pack.h"
#include "api/compute/experimental/2_0/pack_untilize.h"
#include "api/compute/experimental/2_0/reg_api.h"
#include "api/compute/experimental/2_0/sfpu.h"
#include "api/compute/experimental/2_0/tile_move_copy.h"
#include "api/compute/experimental/2_0/transpose.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "api/semaphore.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"

namespace ex = ckernel::experimental;

#ifdef SFPU_ACTIVATION
#include "ttnn/operations/experimental/quasar/matmul/shared_with_host/activation_type.hpp"

// Calls f(op tag, per-tile values...) for the fused activation, with the values the host passes (see
// matmul::utilities::get_activation_params; they are the legacy *_tile_pack values).
template <typename F>
ALWI void with_activation(F f) {
    using ttnn::operations::experimental::quasar::matmul::KernelActivation;
    namespace op = ckernel::op;
    constexpr auto ACT = static_cast<KernelActivation>(get_arg(args::activation_type));
    constexpr std::uint32_t P0 = get_arg(args::activation_param0);
    constexpr std::uint32_t P1 = get_arg(args::activation_param1);
    constexpr std::uint32_t P2 = get_arg(args::activation_param2);
    static_assert(
        ACT != KernelActivation::NONE && ACT <= KernelActivation::SOFTPLUS,
        "2.0 fused-bias matmul: unknown activation_type");
    static_assert(
        ACT != KernelActivation::SIGMOID || (P0 != 1 && P0 != 2),
        "2.0 fused-bias matmul: sigmoid in R or C vector mode (op::Sigmoid is RC only)");
    if constexpr (ACT == KernelActivation::SILU) {
        f(op::Silu{});
    } else if constexpr (ACT == KernelActivation::TANH) {
        f(op::Tanh{});  // P0 (fast) has no Quasar variant
    } else if constexpr (ACT == KernelActivation::GELU) {
        f(op::Gelu < P0 != 0 > {});
    } else if constexpr (ACT == KernelActivation::RELU6) {
        f(op::ReluMax{}, P0 != 0 ? P0 : 0x40c00000u);
    } else if constexpr (ACT == KernelActivation::SIGMOID) {
        f(op::Sigmoid{});  // P1 (fast) has no Quasar variant
    } else if constexpr (ACT == KernelActivation::HARDSIGMOID) {
        f(op::Hardsigmoid{});
    } else if constexpr (ACT == KernelActivation::HARDTANH) {
        f(op::Clamp{}, P0, P1);  // min, max
    } else if constexpr (ACT == KernelActivation::SELU) {
        f(op::Selu{}, P0, P1);          // scale, alpha
    } else {                            // SOFTPLUS
        f(op::Softplus{}, P0, P2, P1);  // beta, 1 / beta, threshold
    }
}
#endif

#ifdef IN1_TRANSPOSE_TILE
constexpr std::uint32_t IN1_TRANSPOSE = 1;
#else
constexpr std::uint32_t IN1_TRANSPOSE = 0;
#endif
#ifdef PACK_RELU
constexpr ex::Relu RELU = ex::Relu::Zero;
#else
constexpr ex::Relu RELU = ex::Relu::None;
#endif

// Copies an SW x SH block of `src` from tile `start` into Dest slots 0.. (a 32-bit format goes straight to Dest).
template <std::uint32_t SW, std::uint32_t SH, class Op>
inline void copy_to_dest(Op src, std::uint32_t start) {
    if constexpr (ex::llk_direct_path_format<Op::descriptor.format, DST_ACCUM_MODE>()) {
        ex::copy_direct_to_dest_init(src);
        ex::tile_regs_borrow<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
        ex::copy_direct_to_dest_block<SW, SH>(src, start);
        ex::tile_regs_return<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
    } else {
        ex::copy_src_to_dest_init(src);
        ex::copy_src_to_dest_block<SW, SH>(src, start);
    }
}

void kernel_main() {
#ifdef MATMUL_DRAM_SHARDED
    if (get_arg(args::is_worker_core) != 1) {
        return;
    }
    constexpr std::uint32_t VALID_W = get_arg(args::last_subblock_w_valid);
#else
    constexpr std::uint32_t VALID_W = get_arg(args::out_subblock_w);
#endif
    constexpr std::uint32_t KT = get_arg(args::in0_block_w);  // K tiles per chunk
    constexpr std::uint32_t in0_num_subblocks = get_arg(args::in0_num_subblocks);
    constexpr std::uint32_t in0_block_num_tiles = get_arg(args::in0_block_num_tiles);
    constexpr std::uint32_t in0_subblock_num_tiles = get_arg(args::in0_subblock_num_tiles);
    constexpr std::uint32_t in1_num_subblocks = get_arg(args::in1_num_subblocks);
    constexpr std::uint32_t in1_block_num_tiles = get_arg(args::in1_block_num_tiles);
    constexpr std::uint32_t in1_block_w = get_arg(args::in1_block_w);
    constexpr std::uint32_t NUM_K = get_arg(args::num_blocks_inner_dim);
    constexpr std::uint32_t num_blocks_w_dim = get_arg(args::num_blocks_w_dim);
    constexpr std::uint32_t num_blocks_h_dim = get_arg(args::num_blocks_h_dim);
    constexpr std::uint32_t SH = get_arg(args::out_subblock_h);
    constexpr std::uint32_t SW = get_arg(args::out_subblock_w);
    constexpr std::uint32_t SUB = get_arg(args::out_subblock_num_tiles);
    constexpr std::uint32_t batch = get_arg(args::batch);
    constexpr std::uint32_t OUT_BLK = get_arg(args::out_block_num_tiles);
    constexpr std::uint32_t OUT_W = SW * in1_num_subblocks;
    constexpr std::uint32_t BLOCK_SUBBLOCKS = in0_num_subblocks * in1_num_subblocks;
    constexpr bool UNTILIZE = get_arg(args::untilize_out);
    static_assert(
        !get_arg(args::get_batch_from_reader),
        "get_batch_from_reader (batch sparsity) is unsupported on Quasar: the DM -> TRISC is_batch_valid mailbox "
        "handoff is not wired yet.");
    static_assert(!(UNTILIZE && RELU == ex::Relu::Zero), "2.0 fused-bias matmul: untilize_out with packer ReLU");
    static_assert(VALID_W >= 1 && VALID_W <= SW);

    // First tile of the current block in a resident shard (0 on a DFB: its front / back is the block). The out
    // blocks follow each other in the shard as they did in the DFB that borrowed it.
    std::uint32_t in0_base = 0;
    std::uint32_t out_base = 0;
#if defined(IN0_TRANSPOSE_TILE_PATH) && defined(IN0_RESIDENT)
#error "2.0 fused-bias matmul: the in0 transpose path reads in0 from the cb_in0 DFB, not from a resident shard"
#endif
#if defined(PARTIALS_ON_OUT) && !defined(OUT_RESIDENT)
#error "2.0 fused-bias matmul: PARTIALS_ON_OUT needs the resident out shard (OUT_RESIDENT)"
#endif
#ifdef OUT_RESIDENT
    static_assert(!UNTILIZE, "2.0 fused-bias matmul: an untilized out goes through the cb_out DFB");
#endif
#if defined(IN0_TRANSPOSE_TILE_PATH)
    // in0 arrives in cb_in0; each chunk is transposed into cb_in0_transposed, which the matmul reads.
    using In0T = LLKOperandFrom<dfb::cb_in0>;
    using In0 = LLKOperandFrom<dfb::cb_in0_transposed>;
    DataflowBuffer in0_t(dfb::cb_in0);
    DataflowBuffer in0(dfb::cb_in0_transposed);
    const auto in0_front = [&] { return in0.front<In0>(); };
#elif defined(IN0_RESIDENT)
    using In0 = LLKOperandFrom<tensor::in0>;
    static_assert(NUM_K == 1, "2.0 fused-bias matmul: a resident in0 block is one K chunk (else the reader copies)");
    const In0 in0_shard = LocalTensorAccessor<std::uint16_t>(tensor::in0).operand<In0>();
    const auto in0_front = [&] { return in0_shard; };
#else
    using In0 = LLKOperandFrom<dfb::cb_in0>;
    DataflowBuffer in0(dfb::cb_in0);
    const auto in0_front = [&] { return in0.front<In0>(); };
#endif
    using In1 = LLKOperandFrom<dfb::cb_in1>;
    DataflowBuffer in1(dfb::cb_in1);
#ifdef OUT_RESIDENT
    // The shard is packed as the tiles the matmul produces, in0's tile rows by in1's tile columns (what the cb_out
    // DFB declares). The tensor itself may declare another tile over the same bytes (a caller's output_tile), so
    // only its format is taken from it.
    using Out = ex::LLKOperand<
        LLKOperandFrom<tensor::out>::descriptor.format,
        ckernel::TensorShape{
            In0::descriptor.shape.face_r_dim,
            In1::descriptor.shape.face_c_dim,
            In0::descriptor.shape.num_faces_r_dim,
            In1::descriptor.shape.num_faces_c_dim}>;
    const Out out_shard = LocalTensorAccessor<std::uint16_t>(tensor::out).operand<Out>();
    const auto out_back = [&] { return out_shard; };
#else
    using Out = LLKOperandFrom<dfb::cb_out>;
    DataflowBuffer out(dfb::cb_out);
    const auto out_back = [&] { return out.back<Out>(); };
#endif
#ifdef PARTIALS_ON_OUT
    using Part = Out;
    const Part part = out_shard;
#else
    using Part = LLKOperandFrom<scratch::cb_intermed0>;
    const Part part = Scratchpad<std::uint16_t>(scratch::cb_intermed0).operand<Part>();
#endif
    Semaphore packed(sem::packed);
    // Engine `me` of `engines` owns the subblocks whose running number is me modulo engines.
    const std::uint32_t engines = get_num_threads();
    const std::uint32_t me = get_my_thread_id();
    std::uint32_t first_subblock = 0;  // running number of the current block's subblock 0

#ifdef FUSE_BIAS
    using Bias = LLKOperandFrom<dfb::cb_bias>;
    constexpr std::uint32_t bias_ntiles = get_arg(args::bias_ntiles);
    constexpr bool ROW_BIAS = get_arg(args::row_broadcast_bias);  // else elementwise add of a full bias tile
    DataflowBuffer bias(dfb::cb_bias);
    constexpr bool FUSE = true;
    // One chunk and a 32-bit bias: a pass after the chunk adds the bias (see the header comment).
    constexpr bool BIAS_PASS = NUM_K == 1 && ex::llk_direct_path_format<Bias::descriptor.format, DST_ACCUM_MODE>();
#else
    constexpr bool FUSE = false;
    constexpr bool BIAS_PASS = false;
#endif
    constexpr std::uint32_t PASSES = NUM_K + BIAS_PASS;

    // matmul: in0 -> SrcB, in1 -> SrcA.
    ckernel::compute_kernel_hw_startup<SrcOrder::Reverse>(in0_front(), in1.front<In1>(), part);
    ex::matmul_block_init<SW, SH, KT>(in0_front(), in1.front<In1>(), IN1_TRANSPOSE);
    // The activation on the final subblock in Dest (no other SFPU init runs, so one init serves every call).
    const auto activate = [] {
#ifdef SFPU_ACTIVATION
        ex::tile_regs_borrow<ckernel::DstClient::PACK, ckernel::DstClient::SFPU>();
        with_activation([](auto tag, auto... values) {
            for (std::uint32_t i = 0; i < SUB; ++i) {
                ex::sfpu_dest_tile<decltype(tag), Out::descriptor.shape>(i, values...);
            }
        });
        ex::tile_regs_return<ckernel::DstClient::PACK, ckernel::DstClient::SFPU>();
#endif
    };
#ifdef SFPU_ACTIVATION
    with_activation([](auto tag, auto...) { ex::sfpu_dest_init<decltype(tag), Out::descriptor.shape>(); });
#endif

    for (std::uint32_t b = 0; b < batch; ++b) {
        for (std::uint32_t bh = 0; bh < num_blocks_h_dim; ++bh) {
            for (std::uint32_t bw = 0; bw < num_blocks_w_dim; ++bw) {
#ifdef IN0_RESIDENT
                in0_base = (b * num_blocks_h_dim + bh) * in0_block_num_tiles;
#endif
#ifdef PARTIALS_ON_OUT
                const std::uint32_t part_base = out_base;
#else
                constexpr std::uint32_t part_base = 0;
#endif
                bool mine = false;  // this engine has a subblock in this block (the same ones in every chunk)
                for (std::uint32_t k = 0; k < PASSES; ++k) {
                    const bool last = k == PASSES - 1;
                    const bool reload = last && PASSES > 1;
                    const bool mm = !BIAS_PASS || k < NUM_K;  // false in the bias pass: no chunk, no matmul
#ifdef IN0_TRANSPOSE_TILE_PATH
                    if (mm) {
                        // Transpose the chunk tile by tile into the matmul's in0 (the transpose is the unpack between
                        // each wait and pop, its pack the TDMA op between each reserve and push).
                        // A 32-bit in0 does not fit the Src registers: it goes straight to Dest and is transposed
                        // there.
                        constexpr bool IN0T_DIRECT =
                            ex::llk_direct_path_format<In0T::descriptor.format, DST_ACCUM_MODE>();
                        if constexpr (!IN0T_DIRECT) {
                            ex::transpose_init(in0_t.front<In0T>());
                        }
                        ex::pack_init(in0.back<In0>());
                        for (std::uint32_t t = 0; t < in0_block_num_tiles; ++t) {
                            in0_t.wait_front(1);
                            in0.reserve_back(1);
                            ckernel::tile_regs_acquire();
                            if constexpr (IN0T_DIRECT) {  // each init reprograms the math thread: both per tile
                                ex::copy_direct_to_dest_init(in0_t.front<In0T>());
                                ex::tile_regs_borrow<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
                                ex::copy_direct_to_dest_tile(in0_t.front<In0T>(), 0, 0);
                                ex::tile_regs_return<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
                                ex::transpose_dest_init();
                                ex::transpose_dest_tile(0);
                            } else {
                                ex::transpose_tile(in0_t.front<In0T>(), 0, 0);
                            }
                            ckernel::tile_regs_commit();
                            ckernel::tile_regs_wait();
                            ex::pack_tile(in0.back<In0>(), 0, 0);
                            ckernel::tile_regs_release();
                            in0.push_back(1);
                            in0_t.pop_front(1);
                        }
                        ex::matmul_block_init<SW, SH, KT>(in0_front(), in1.front<In1>(), IN1_TRANSPOSE);
                    }
#endif
                    if (mm) {
#ifndef IN0_RESIDENT
                        in0.wait_front(in0_block_num_tiles);
#endif
                        in1.wait_front(in1_block_num_tiles);
                    }
#ifdef FUSE_BIAS
                    // Pushed once when num_blocks_w_dim == 1 (resident for every block), else once per block.
                    if (last && ((b == 0 && bh == 0 && bw == 0) || num_blocks_w_dim > 1)) {
                        bias.wait_front(bias_ntiles);
                    }
#endif
                    if (reload) {
                        UNPACK((packed.wait_min(1)));  // the partials are packed
                    }
                    if (last) {
                        if constexpr (UNTILIZE) {
#ifndef OUT_RESIDENT
                            out.reserve_back(OUT_BLK);
#endif
                            ex::pack_untilize_dest_init<SW, OUT_W>(out_back());
                        } else {
                            ex::pack_init<RELU>(out_back());  // also clears L1 acc
                        }
                    } else {
                        ex::pack_init(part);  // every chunk packs (and L1-accumulates) onto the same tiles
                        ex::pack_reconfig_l1_acc(k > 0);
                    }

                    for (std::uint32_t sh = 0; sh < in0_num_subblocks; ++sh) {
                        for (std::uint32_t sw = 0; sw < in1_num_subblocks; ++sw) {
                            const std::uint32_t s = sh * in1_num_subblocks + sw;
                            if ((first_subblock + s) % engines != me) {
                                continue;  // another engine's subblock
                            }
                            mine = true;
                            const std::uint32_t in0_off = in0_base + sh * in0_subblock_num_tiles;
                            const std::uint32_t in1_off = sw * SW;
                            // DRAM-sharded: the last subblock's lanes past VALID_W have no in1 / bias tiles. They
                            // read bias tile 0 and get no matmul; the writer drops those columns.
                            const bool padded = VALID_W < SW && sw == in1_num_subblocks - 1;
                            ckernel::tile_regs_acquire();
                            // Seed Dest[r * SW + c] before the last chunk's matmul accumulates on top.
#ifdef FUSE_BIAS
                            const auto bias_tile = [&](std::uint32_t i) {
                                return (padded && i % SW >= VALID_W) ? 0u : in1_off + i % SW;
                            };
                            if (reload) {  // partials + bias of output column in1_off + c
                                const Part pf = part;
                                const Bias bf = bias.front<Bias>();
                                if constexpr (ROW_BIAS) {
                                    ex::bcast_init<EltwiseBinaryType::ELWADD, BroadcastType::ROW>(pf, bf);
                                    for (std::uint32_t i = 0; i < SUB; ++i) {
                                        ex::add_tiles_bcast<BroadcastType::ROW>(
                                            pf, bf, part_base + s * SUB + i, bias_tile(i), i);
                                    }
                                } else {
                                    ex::add_init(pf, bf);
                                    for (std::uint32_t i = 0; i < SUB; ++i) {
                                        ex::add_tiles(pf, bf, part_base + s * SUB + i, bias_tile(i), i);
                                    }
                                }
                            } else if constexpr (PASSES == 1) {  // one chunk: the bias alone
                                const Bias bf = bias.front<Bias>();
                                if constexpr (ROW_BIAS) {  // the op reads src tile 0: window the bias per tile
                                    ex::unary_bcast_init<BroadcastType::ROW>(bf);
                                    for (std::uint32_t i = 0; i < SUB; ++i) {
                                        ex::unary_bcast_tile<BroadcastType::ROW>(
                                            Bias{bf.l1_address, bf.tile(bias_tile(i)), bf.stride_tiles}, 0, i);
                                    }
                                } else {
                                    ex::copy_src_to_dest_init(bf);
                                    for (std::uint32_t i = 0; i < SUB; ++i) {
                                        ex::copy_src_to_dest_tile(bf, bias_tile(i), i);
                                    }
                                }
                            }
#else
                            if (reload) {  // partials
                                copy_to_dest<SW, SH>(part, part_base + s * SUB);
                            }
#endif
                            if (mm && last && (FUSE || reload)) {
                                ex::matmul_block_init<SW, SH, KT>(in0_front(), in1.front<In1>(), IN1_TRANSPOSE);
                            }
#ifndef SKIP_COMPUTE
                            for (std::uint32_t kt = 0; mm && kt < KT; ++kt) {
                                const std::uint32_t i0 = in0_off + kt;
                                const std::uint32_t i1 = in1_off + kt * in1_block_w;
                                if (padded) {
                                    ex::matmul_block<VALID_W, SH, KT>(in0_front(), in1.front<In1>(), i0, i1, 0);
                                } else {
                                    ex::matmul_block<SW, SH, KT>(in0_front(), in1.front<In1>(), i0, i1, 0);
                                }
                            }
#endif
                            ckernel::tile_regs_commit();
                            if (!last) {
                                ckernel::tile_regs_wait();
                                ex::pack_block<SW, SH>(part, 0, part_base + s * SUB);
                                ckernel::tile_regs_release();
                            } else if constexpr (UNTILIZE) {
                                // Row r of the subblock goes to output tile row sh * SH + r, column block sw.
                                const Out ob = out_back();
                                ckernel::tile_regs_wait();
                                activate();
                                for (std::uint32_t r = 0; r < SH; ++r) {
                                    ex::pack_untilize_dest_block<SW, OUT_W>(
                                        Out{ob.l1_address, ob.tile((sh * SH + r) * OUT_W), ob.stride_tiles},
                                        sw,
                                        r * SW);
                                }
                                ckernel::tile_regs_release();
                            } else {
#ifdef OUT_RESIDENT
                                ckernel::tile_regs_wait();
                                activate();
                                ex::pack_block<SW, SH>(out_shard, 0, out_base + s * SUB);
                                ckernel::tile_regs_release();
#else
                                out.reserve_back(SUB);
                                ckernel::tile_regs_wait();
                                activate();
                                ex::pack_block<SW, SH>(out.back<Out>(), 0);
                                ckernel::tile_regs_release();
                                out.push_back(SUB);
#endif
                            }
                        }
                    }
#ifndef OUT_RESIDENT
                    if constexpr (UNTILIZE) {
                        if (last) {
                            out.push_back(OUT_BLK);
                        }
                    }
#endif
                    if constexpr (PASSES > 1) {
                        if (k == PASSES - 2) {
                            PACK((packed.up(1)));  // the partials are complete: the last chunk reloads them
                        }
                        if (reload) {
                            UNPACK((packed.down(1)));  // after the reload's unpacks
                        }
                    }
                    if (!mm) {
                        // The bias pass programmed the unpacker and the math thread for its add. The next block's
                        // matmul needs its init again (the legacy kernel re-inits here too).
                        if constexpr (batch > 1 || num_blocks_w_dim > 1 || num_blocks_h_dim > 1) {
                            ex::matmul_block_init<SW, SH, KT>(in0_front(), in1.front<In1>(), IN1_TRANSPOSE);
                        }
                        continue;  // the bias pass took no chunk
                    }
                    if (!mine) {  // the unpack the hardware needs between each buffer's wait and pop
#ifndef IN0_RESIDENT
                        ex::unpack_nop(in0_front());
#endif
                        ex::unpack_nop(in1.front<In1>());
                    }
#ifndef IN0_RESIDENT
                    in0.pop_front(in0_block_num_tiles);
#endif
                    in1.pop_front(in1_block_num_tiles);
                }
                first_subblock += BLOCK_SUBBLOCKS;
#ifdef OUT_RESIDENT
                out_base += BLOCK_SUBBLOCKS * SUB;  // what a block pushes into a cb_out DFB
#endif
#ifdef FUSE_BIAS
                if constexpr (num_blocks_w_dim > 1) {
                    if (!mine) {
                        ex::unpack_nop(bias.front<Bias>());  // as for in1: this engine never read it
                    }
                    bias.pop_front(bias_ntiles);
                }
#endif
            }
        }
    }
#ifdef FUSE_BIAS
    if constexpr (num_blocks_w_dim == 1) {
        if (me >= first_subblock) {
            ex::unpack_nop(bias.front<Bias>());  // an engine with no subblock at all never read it
        }
        bias.pop_front(bias_ntiles);
    }
#endif
}
