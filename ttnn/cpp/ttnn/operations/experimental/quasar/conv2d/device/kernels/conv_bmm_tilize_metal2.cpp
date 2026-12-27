// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Conv tilize + matmul on the 2.0 compute API (Quasar sharded conv: ResNet 3x3 convs, the stem, strided 1x1).
//
// Per output block, for each K chunk (one filter row of the im2col window, or the whole window):
//   1. Tilize the chunk's row-major activation sticks into act_tilized. Height-sharded: every chunk, from act.
//      Block-sharded: every in0_nblocks_w_tilize chunks, from act_row_major; the reader mcasts it back as act.
//   2. Matmul the chunk. Chunks before the last pack each subblock into the partials scratchpad: chunk 0
//      overwrites, later chunks L1-accumulate onto the same tiles (with or without packer_l1_acc). The last chunk
//      seeds Dest with partials + bias row (a plain copy without bias; the bias row alone with one chunk), adds its
//      matmul on top and packs to out with packer ReLU. There is no separate bias pass.
// L1 this kernel both packs and unpacks is a scratchpad, ordered by the compute semaphore `packed` (capacity 1)
// instead of DFB tile counters:
//   - act_tilized when the matmul reads it (every case but the block-sharded act mcast, where the reader consumes
//     the act_tilized DFB): PACK wait_not_full, tilize, up; UNPACK wait_min, the chunk's unpacks, down. PACK runs in
//     order, so a chunk's up also says the previous chunk's partials are packed.
//   - the partials alone, under the act mcast: PACK ups after the last partials pack, UNPACK takes it for the reload.
// out is this node's shard of the output tensor (a LocalTensorAccessor): only this kernel writes it and nothing in
// the program reads it, so it needs no DFB and no sync; block b packs at tile b * OUT_BLK.
// Engines (height-sharded: up to four per node): engine e does the node's height blocks e, e + E, ... from its own
// act lane, into its own part of the scratchpads and its own output tiles. Weights and bias are one copy that
// every engine reads; every engine waits for and pops every weights chunk, so the one weights stream (one pass per
// round of E blocks) stays in step.
// skip_compute cores tilize and drain their activation only.
// untilize_out untilizes the final subblocks from Dest straight into out, with the same packer ReLU.
// SFPU_ACTIVATION_OP: the SFPU thread applies that op (with SFPU_ACTIVATION_INIT_ARGS / SFPU_ACTIVATION_TILE_ARGS,
// the legacy SFPU_OP_*_ACTIVATION call arguments) to each final subblock in Dest under a MATH loan, before
// tile_regs_commit, where the legacy kernel ran SFPU_OP_FUNC_ACTIVATION.
// Not expressible in 2.0 yet (compile error): partials aliased onto the output.
// SPLIT_READER / ACTIVATION_REUSE are forced off on Quasar.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/experimental/2_0/bcast.h"
#include "api/compute/experimental/2_0/hw_startup.h"
#include "api/compute/experimental/2_0/matmul.h"
#include "api/compute/experimental/2_0/pack.h"
#include "api/compute/experimental/2_0/pack_untilize.h"
#include "api/compute/experimental/2_0/reg_api.h"
#include "api/compute/experimental/2_0/sfpu.h"
#include "api/compute/experimental/2_0/tile_move_copy.h"
#include "api/compute/experimental/2_0/tilize.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "api/semaphore.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"

namespace ex = ckernel::experimental;

#if defined(SPLIT_READER) || defined(ACTIVATION_REUSE)
#error "2.0 conv: the split reader / activation reuse is not ported (forced off on Quasar)"
#endif
#ifdef SFPU_OP_INIT_ACTIVATION
#error "2.0 conv: the host passes the activation as SFPU_ACTIVATION_OP (to_sfpu_activation_defines)"
#endif

// Tilizes `rows` rows of KT row-major tiles from `in` into `out`, one row per DFB handoff.
template <std::uint32_t KT, std::uint32_t rows, class In, class Out, class DIn, class DOut>
inline void tilize_rows(DIn& in, DOut& out) {
    ex::tilize_init<KT>(in.template front<In>(), out.template back<Out>());
    for (std::uint32_t r = 0; r < rows; ++r) {
        in.wait_front(KT);
        out.reserve_back(KT);
        ex::tilize_block<KT>(in.template front<In>(), out.template back<Out>());  // the unpack between wait and pop
        out.push_back(KT);
        in.pop_front(KT);
    }
}

// Tilizes `rows` rows of KT row-major tiles from `in` into the L1 region `out`: row r lands at tile r * KT.
template <std::uint32_t KT, std::uint32_t rows, class In, class Out, class DIn>
inline void tilize_rows_into(DIn& in, Out out) {
    ex::tilize_init<KT>(in.template front<In>(), out);
    for (std::uint32_t r = 0; r < rows; ++r) {
        in.wait_front(KT);
        ex::tilize_block<KT>(in.template front<In>(), out, 0, r * KT);  // the unpack between wait and pop
        in.pop_front(KT);
    }
}

// Height-sharded: tilizes one act entry, a whole chunk of `rows` rows of KT row-major tiles, into the L1 region
// `out`. The act ring is STRIDED over the engines and front() cannot name a multi-tile entry of such a ring, so the
// entry is named by its L1 address, and the init comes after the wait so its buffer descriptor sits on this entry.
template <std::uint32_t KT, std::uint32_t rows, class In, class Out, class DIn>
inline void tilize_chunk_into(DIn& in, Out out) {
    in.wait_front(1);
#ifdef UCK_CHLKC_UNPACK
    const In src{in.get_read_ptr()};
#else
    const In src{0};
#endif
    ex::tilize_init<KT>(src, out);
    for (std::uint32_t r = 0; r < rows; ++r) {
        ex::tilize_block<KT>(src, out, r * KT, r * KT);  // the unpacks between wait and pop
    }
    in.pop_front(1);
}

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

// Drops `n` tiles from the front of `buf` unread (unpack_nop is the unpack Quasar needs between the wait and the pop).
template <class Op, class D>
inline void drop_front(D& buf, std::uint32_t n) {
    buf.wait_front(n);
    ex::unpack_nop(buf.template front<Op>());
    buf.pop_front(n);
}

void kernel_main() {
    constexpr std::uint32_t KT = get_arg(args::in0_block_w);  // K tiles per chunk
    constexpr std::uint32_t in0_num_subblocks = get_arg(args::in0_num_subblocks);
    constexpr std::uint32_t in0_block_num_tiles = get_arg(args::in0_block_num_tiles);
    constexpr std::uint32_t in0_subblock_num_tiles = get_arg(args::in0_subblock_num_tiles);
    constexpr std::uint32_t tilize_rows_per_chunk = get_arg(args::reader_num_h_subblocks);
    constexpr std::uint32_t in1_num_subblocks = get_arg(args::in1_num_subblocks);
    constexpr std::uint32_t in1_block_num_tiles = get_arg(args::in1_block_num_tiles);
    constexpr std::uint32_t in1_block_w = get_arg(args::in1_block_w);
    constexpr std::uint32_t num_blocks_h = get_arg(args::in0_num_blocks_h);
    constexpr std::uint32_t NUM_K = get_arg(args::in0_num_blocks_w);
    constexpr std::uint32_t num_blocks_w = get_arg(args::in1_num_blocks_w);
    constexpr std::uint32_t SH = get_arg(args::out_subblock_h);
    constexpr std::uint32_t SW = get_arg(args::out_subblock_w);
    constexpr std::uint32_t SUB = get_arg(args::out_subblock_num_tiles);
    constexpr std::uint32_t nchunks_per_tilize = get_arg(args::in0_nblocks_w_tilize);
    constexpr bool height_sharded = get_arg(args::height_sharded);
    constexpr bool UNTILIZE = get_arg(args::untilize_out);
    constexpr ex::Relu RELU = get_arg(args::pack_relu) ? ex::Relu::Zero : ex::Relu::None;
    constexpr std::uint32_t OUT_W = SW * in1_num_subblocks;
    constexpr std::uint32_t OUT_BLK = in0_num_subblocks * in1_num_subblocks * SUB;
    static_assert(!get_arg(args::partials_cb_uses_output), "2.0 conv: partials aliased onto the output");
    static_assert(in0_subblock_num_tiles == SH * KT && SUB == SW * SH, "2.0 conv: subblock shape");
    static_assert(in0_block_num_tiles == tilize_rows_per_chunk * KT, "2.0 conv: one tilized chunk is one in0 block");

    const std::uint32_t engines = get_num_threads();
    const std::uint32_t me = get_my_thread_id();
    const std::uint32_t rounds = (num_blocks_h + engines - 1) / engines;

    // Tilize source -> act_tilized; the matmul reads act_tilized (height-sharded, or block-sharded without the act
    // mcast) or the mcast act (block-sharded).
    Semaphore packed(sem::packed);
#ifdef HAS_ACT_ROW_MAJOR
    static_assert(!height_sharded);
    using ActRM = LLKOperandFrom<dfb::act_row_major>;
    DataflowBuffer act_rm(dfb::act_row_major);
#else
    static_assert(height_sharded, "2.0 conv: block-sharded binds act_row_major");
    using ActRM = LLKOperandFrom<dfb::act>;
    DataflowBuffer act_rm(dfb::act);
#endif
#if defined(HAS_ACT_ROW_MAJOR) && !defined(SKIP_ACT_MCAST)
    using Tilized = LLKOperandFrom<dfb::act_tilized>;
    using In0 = LLKOperandFrom<dfb::act>;
    DataflowBuffer tilized(dfb::act_tilized);
    DataflowBuffer act(dfb::act);
    constexpr bool SELF_TILIZE = false;
    const auto in0 = [&] { return act.front<In0>(); };
#else
    static_assert(height_sharded || nchunks_per_tilize == 1, "2.0 conv: one tilized block per matmul chunk");
    using In0 = LLKOperandFrom<scratch::act_tilized>;
    const In0 tilized_base = Scratchpad<std::uint16_t>(scratch::act_tilized).operand<In0>();
    const In0 tilized{tilized_base.l1_address, tilized_base.tile(me * in0_block_num_tiles), tilized_base.stride_tiles};
    constexpr bool SELF_TILIZE = true;
    const auto in0 = [&] { return tilized; };
#endif
    using In1 = LLKOperandFrom<dfb::weights>;
    using Part = LLKOperandFrom<scratch::matmul_partials>;
    using Out = LLKOperandFrom<tensor::output>;
    DataflowBuffer in1(dfb::weights);
    const Part part_base = Scratchpad<std::uint16_t>(scratch::matmul_partials).operand<Part>();
    const Part part{part_base.l1_address, part_base.tile(me * OUT_BLK), part_base.stride_tiles};
    const Out out = LocalTensorAccessor<std::uint16_t>(tensor::output).operand<Out>();

#ifdef FUSE_BIAS
    using Bias = LLKOperandFrom<dfb::bias>;
    constexpr std::uint32_t bias_ntiles = get_arg(args::bias_ntiles_w);
    DataflowBuffer bias(dfb::bias);
#endif
#ifdef CHECK_SKIP_COMPUTE
    const bool skip_compute = get_arg(args::skip_compute);
#else
    constexpr bool skip_compute = false;
#endif

    // matmul: in0 -> SrcB, in1 -> SrcA.
    ckernel::compute_kernel_hw_startup<SrcOrder::Reverse>(in0(), in1.front<In1>(), out);
#ifdef SFPU_ACTIVATION_OP
    namespace op = ckernel::op;
    // No other SFPU init runs, so one init serves every call.
    ex::sfpu_dest_init<SFPU_ACTIVATION_OP, Out::descriptor.shape>(SFPU_ACTIVATION_INIT_ARGS);
#endif

    for (std::uint32_t bw = 0; bw < num_blocks_w; ++bw) {
        const std::uint32_t bias_col = bw * in1_block_w;  // the block's first bias tile
        for (std::uint32_t round = 0; round < rounds; ++round) {
            const std::uint32_t bh = round * engines + me;                      // this engine's block of the round
            const std::uint32_t out_tile = (bw * num_blocks_h + bh) * OUT_BLK;  // the block's first output tile
            for (std::uint32_t k = 0; k < NUM_K; ++k) {
                if (bh >= num_blocks_h) {  // no block left for this engine in the last round: stay in step
                    drop_front<In1>(in1, in1_block_num_tiles);
                    continue;
                }
                if (height_sharded || k % nchunks_per_tilize == 0) {
#if defined(HAS_ACT_ROW_MAJOR) && !defined(SKIP_ACT_MCAST)
                    tilize_rows<KT, tilize_rows_per_chunk, ActRM, Tilized>(act_rm, tilized);
#else
                    PACK((packed.wait_not_full()));  // the matmul is done with the previous chunk
#ifdef HAS_ACT_ROW_MAJOR
                    tilize_rows_into<KT, tilize_rows_per_chunk, ActRM>(act_rm, tilized);
#else
                    tilize_chunk_into<KT, tilize_rows_per_chunk, ActRM>(act_rm, tilized);
#endif
                    PACK((packed.up(1)));
#endif
                }
                if (skip_compute) {  // drop the chunk unread
#if defined(HAS_ACT_ROW_MAJOR) && !defined(SKIP_ACT_MCAST)
                    drop_front<In0>(act, in0_block_num_tiles);
#else
                    UNPACK((packed.down(1)));
#endif
                    continue;
                }
                const bool last = k == NUM_K - 1;
                const bool reload = last && NUM_K > 1;
                // This chunk's unpacks read L1 the PACK thread wrote: act_tilized, and the partials on a reload.
                const bool gated = SELF_TILIZE || reload;
#if defined(HAS_ACT_ROW_MAJOR) && !defined(SKIP_ACT_MCAST)
                act.wait_front(in0_block_num_tiles);
#endif
                if (gated) {
                    UNPACK((packed.wait_min(1)));
                }
                in1.wait_front(in1_block_num_tiles);
#ifdef FUSE_BIAS
                // Pushed once, after the first block's last weights chunk; resident for every block.
                if (last && bw == 0 && round == 0) {
                    bias.wait_front(bias_ntiles);
                }
#endif
                if (last) {
                    if constexpr (UNTILIZE) {
                        // block_ct_dim, full_ct_dim, then the defaults up to the packer ReLU
                        ex::pack_untilize_dest_init<SW, OUT_W, false, false, TILE_C_DIM, false, true, RELU>(out);
                    } else {
                        ex::pack_init<RELU>(out);  // also clears L1 acc
                    }
                } else {
                    ex::pack_init(part);  // every chunk packs (and L1-accumulates) onto the same tiles
                    ex::pack_reconfig_l1_acc(k > 0);
                }
                ex::matmul_block_init<SW, SH, KT>(in0(), in1.front<In1>(), 0);

                for (std::uint32_t sh = 0; sh < in0_num_subblocks; ++sh) {
                    for (std::uint32_t sw = 0; sw < in1_num_subblocks; ++sw) {
                        const std::uint32_t s = sh * in1_num_subblocks + sw;
                        const std::uint32_t in0_off = sh * in0_subblock_num_tiles;
                        const std::uint32_t in1_off = sw * SW;
                        ckernel::tile_regs_acquire();
                        // Seed Dest[r * SW + c] before the last chunk's matmul accumulates on top.
#ifdef FUSE_BIAS
                        const Bias bf = bias.front<Bias>();
                        if (reload) {  // partials + bias row of output column in1_off + c
                            ex::bcast_init<EltwiseBinaryType::ELWADD, BroadcastType::ROW>(part, bf);
                            for (std::uint32_t i = 0; i < SUB; ++i) {
                                ex::add_tiles_bcast<BroadcastType::ROW>(
                                    part, bf, s * SUB + i, bias_col + in1_off + i % SW, i);
                            }
                        } else if (last) {  // one chunk: the bias row alone
                            ex::unary_bcast_init<BroadcastType::ROW>(bf);
                            for (std::uint32_t i = 0; i < SUB; ++i) {
                                ex::unary_bcast_tile<BroadcastType::ROW>(bf, bias_col + in1_off + i % SW, i);
                            }
                        }
                        constexpr bool SEEDED = true;
#else
                        if (reload) {  // partials
                            copy_to_dest<SW, SH>(part, s * SUB);
                        }
                        constexpr bool SEEDED = false;
#endif
                        if (last && (SEEDED || reload)) {
                            ex::matmul_block_init<SW, SH, KT>(in0(), in1.front<In1>(), 0);
                        }
                        for (std::uint32_t kt = 0; kt < KT; ++kt) {
                            ex::matmul_block<SW, SH, KT>(
                                in0(), in1.front<In1>(), in0_off + kt, in1_off + kt * in1_block_w, 0);
                        }
#ifdef SFPU_ACTIVATION_OP
                        if (last) {
                            ex::tile_regs_borrow<ckernel::DstClient::MATH, ckernel::DstClient::SFPU>();
                            for (std::uint32_t i = 0; i < SUB; ++i) {
                                ex::sfpu_dest_tile<SFPU_ACTIVATION_OP, Out::descriptor.shape>(
                                    SFPU_ACTIVATION_TILE_ARGS);
                            }
                            ex::tile_regs_return<ckernel::DstClient::MATH, ckernel::DstClient::SFPU>();
                        }
#endif
                        ckernel::tile_regs_commit();
                        if (!last) {
                            ckernel::tile_regs_wait();
                            ex::pack_block<SW, SH>(part, 0, s * SUB);
                            ckernel::tile_regs_release();
                        } else if constexpr (UNTILIZE) {
                            // Row r of the subblock goes to output tile row sh * SH + r, column block sw.
                            ckernel::tile_regs_wait();
                            for (std::uint32_t r = 0; r < SH; ++r) {
                                ex::pack_untilize_dest_block<SW, OUT_W>(
                                    out, sw, r * SW, out_tile + (sh * SH + r) * OUT_W);
                            }
                            ckernel::tile_regs_release();
                        } else {
                            ckernel::tile_regs_wait();
                            ex::pack_block<SW, SH>(out, 0, out_tile + s * SUB);
                            ckernel::tile_regs_release();
                        }
                    }
                }
                if constexpr (!SELF_TILIZE && NUM_K > 1) {
                    if (k == NUM_K - 2) {
                        PACK((packed.up(1)));  // the partials are complete: the last chunk reloads them
                    }
                }
                if (gated) {
                    UNPACK((packed.down(1)));  // after this chunk's unpacks
                }
#if defined(HAS_ACT_ROW_MAJOR) && !defined(SKIP_ACT_MCAST)
                act.pop_front(in0_block_num_tiles);
#endif
                in1.pop_front(in1_block_num_tiles);
            }
        }
    }
#ifdef FUSE_BIAS
    if (!skip_compute) {              // a skip_compute core's writer never pushes the bias
        bias.pop_front(bias_ntiles);  // the bias seeds were the unpacks between its wait and this pop
    }
#endif
}
