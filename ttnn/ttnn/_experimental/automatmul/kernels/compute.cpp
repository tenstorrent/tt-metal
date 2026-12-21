// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul compute: out[MR x W] (this core's M-slice x its strip) = act[MR x K] @ W[K x W], K in NB stream blocks of
// KB. in0 (activation) blocks: [MR][KB] row-major, block after block (resident: all NB blocks stay; else a ring). in1
// (weight) blocks: [KB][W] row-major (K-major strip rows), resident or a ring. SPILL == 0 (MR * W <= 8 fp32 Dst tiles):
// one Dst block accumulates over all of K, packed once. SPILL == 1: SBH x SBW Dst subblocks; every KCB stream blocks
// each subblock is packed into fp32 partials in L1
//   with packer L1 accumulation (exact fp32 adds, no reload), then the partials are copied out to bf16 once.
// The LLK unpacks the B operand (weight) once per tile pair when the subblock is at least as wide as tall, so
// subblocks are chosen wide (SBW >= SBH) by the host.
// One binary serves both strip widths (q and q+1): the body is a template on (W, SBH, SBW), instantiated for both
// compile-time widths, and runtime arg 1 picks one. Separate binaries per width split the program into 28-39 core
// ranges, whose dispatch (~1.25 us per range) cost more than the whole decode kernel.
// Fused activation (host defines, as tt-metal's bmm kernels): AMM_PACK_RELU sets the packer's ReLU for the final bf16
// packs only (never for the fp32 partials); AMM_SFPU_ACT = KernelActivation (+ AMM_ACT_P0..2) runs the activation on
// the pack thread over the final Dst tiles right before they are packed to cb_out (amm_act.h epi_pack): after
// all of K in the Dst path, after the partials (and, K split, the other bands' partials) are summed in the spill path;
// AMM_ACT_FAST (bf16-grade forms), AMM_ACT_HALF / AMM_ACT_ROWS (faces 0-1, top rows only): amm_act.h.
// SwiGLU (host define AMM_SWIGLU, a paired weight: W even, the strip's columns gate / up tile pairs): the pack thread
// computes silu(gate) * up into the gate tile of every pair (amm_act.h) and only those tiles are packed, so cb_out gets
// MR x W / 2 tiles (row-major); K split and spill partials keep all W columns. The output dtype is cb_out's (bf16, or
// fp32 for matmul(..., dtype=ttnn.float32): the fp32 Dst / partials packed as they are).
// AMM_BIAS (host define, = cb_bias; NAT 2026-12-04): a fused bias, one bf16 tile per output column of this core (the
// output RISC reads them before the stream). After all of K the fp32 result (the partials; SPILL == 0 first packs Dst
// into them) is added to the bias row broadcast over the tile's rows (add_tiles_bcast_rows, SrcA = partials, SrcB =
// bias), then the epilogue and the pack, as tt-metal's fused bias. K split: band 0's copy-out only.
// AMM_WSLOT (host define, VOC 2026-11-26; wstream.cpp): a weight ring of slots of AMM_WSLOT tiles for both strip widths
// (no common LCM ring); the block (KB x W tiles, row stride W) fills the front of its slot, so waits / pops / window
// offsets count slots. Not used by a resident strip.
// AMM_KV (host define, GCB 2026-12-17, DESIGN.md 2.64): only the first AMM_KV K tiles are real; block b multiplies its
// first min(KB, max(0, AMM_KV - b KB)) K tiles (the global CB's padded K rows hold whatever the prefetcher read past the
// weight's shard, as tt-metal's gathered program skips them by its unpadded in0 shard widths); a block with none is
// still waited for and popped. Without it every block is KB deep (the other programs: unchanged).
// AMM_KROT (host define, GCB3 2026-12-18, DESIGN.md 2.74): the blocks arrive rotated by this core's ring index
// (runtime arg 4): stream block b is K block (b + ring) % NB (tt-metal's stream_in1 ring order), so AMM_KV's real
// depth is taken at that K block.
// AMM_RKO (host define = the pipe ring's entries past the layer, GCB8, DESIGN.md 2.95 round 3; pipe programs, SPILL 0):
// tt-metal's gathered K-order consumer. The weight arrives in K order and the whole layer stays in the pipe's ring;
// compute walks it in ring order (block b is K block (b + ring) % NB, ring = runtime arg 4, with the activation's
// ring-order shards): it steps over the layer's first `ring` blocks (waits for and pops them unread), and after K block
// NB - 1 over the AMM_RKO entries past the layer, which brings the relay back round to K block 0 (pipe_in1.cpp
// AMM_PIPE_RKO publishes both spans again). As tt-metal's bmm_large_block_zm_fused_bias_activation_gathered.
// AMM_AVO (host define = the pipe ring's entries past the layer, GCB10, DESIGN.md 2.95 round 5; pipe programs, SPILL 0,
// no AMM_KV): availability order. pipe_in1.cpp AMM_PIPE_AVO picks this core's order at its start and passes it in the
// 1-entry DFB "ord" (1 ring order, 2 K order), read once on the unpacker and handed to math / pack (read_tile_value's
// mailboxes). Ring order walks the relay as AMM_RKO; K order as the default loop. The activation shards sit in K order
// (slot k = shard k) and land in ring order from this core's own (gcb_in0.cpp AMM_IN0_AVO, either gather): K block k is
// the ((k - ring) mod NB)-th to land, so its wait counts that many blocks, in either order. AMM_AVO_APLANT (race hook
// PIPE_AVOPLANT=a): every block waits for the first landing only: shards are read before they land (the check must
// fail). AMM_AVO_OWN (host define, GCB10 PIPE_OWN): this core's own K block is read in place from the activation
// tensor (the DFB "own", borrowed from it; gcb_in0.cpp publishes it at once) instead of from its in0 slot; with
// AMM_AVO the block whose K block is this core's ring index, else (ring order: stream_in1 / AMM_RKO, slot b = shard
// (ring + b) % NB) slot 0.
// AMM_PIPE (host define, GCB3, DESIGN.md 2.74): a Metal 2.0 program whose weight arrives over a PrefetcherPipe: in1 is
// the pipe's relay DFB (accessor "in1"), whose TRISC-side pointers must be aligned to the pipe's durable cursor by
// constructing it once before use (DataflowBuffer(dfb::in1)); every DFB id equals its CB index ct arg (checked).
// AMM_PIPE_PLANT (race-test hook, pipe programs only, SPILL 0): the planted race: each weight block is popped (its
// pipe entry handed back to the sender) before the unpacker reads it, which then reads the slot behind the moved
// read pointer; the race test must catch it.
// AMM_MATH_ACT (host define, GCB4, DESIGN.md 2.74 "Native epilogue"; pipe programs): any other ttnn unary op, by
// tt-metal's own SFPU defines (unary_op_utils get_defines, id ACTIVATION, idst i_): SFPU_OP_INIT_ACTIVATION once after
// the hw startup, SFPU_OP_FUNC_ACTIVATION on the math thread over the final Dst tiles before their commit (after the
// fused bias), as minimal_matmul's fused activation. Never with AMM_SFPU_ACT / AMM_SWIGLU / AMM_PACK_RELU.
// AMM_UNTILIZE (host define = the row-major output CB's index, GCB4, DESIGN.md 2.74 "Native epilogue"; pipe programs):
// tt-metal's untilize_out. The body packs its tilized [MR][W] result (epilogue applied) into cb_out (ct arg 2, then an
// L1 staging CB) as always; a last pass copies each tile row's W tiles back into Dst, AMM_UNT_B at a time
// (AMM_UNT_B divides W, <= 4), and pack_untilize_dest<AMM_UNT_B, W> writes them as 32 rows of W x 32 datums into the
// row-major CB (reserve / push W tiles' bytes per tile row), as tt-metal's reblock_and_untilize.
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/debug/kernel_profiler.hpp"
#include "mm_fast.h"
#ifdef AMM_BIAS
#include "api/compute/bcast.h"
#endif
#ifdef AMM_PIPE
#include "api/dataflow/dataflow_buffer.h"
#endif
#if defined(AMM_PIPE_PLANT) && !defined(AMM_PIPE_PLANT_WAIT)
#define AMM_PIPE_PLANT_WAIT 8000  // cycles the planted read waits after its pop (the race test's hook only)
#endif
#ifndef AMM_FAST_MM
#define AMM_FAST_MM 0  // 1: mm_fast.h inner loop (32-row activation tiles only; the host sets it)
#endif
// AMM_IN1_TR (NWT R2): the weight's tiles are stored transposed (ttnn transpose_tile): each in1 tile is transposed in
// the unpacker (matmul_block's transpose argument, as tt-metal's IN1_TRANSPOSE_TILE); the row loop does not transpose
#ifndef AMM_IN1_TR
#define AMM_IN1_TR 0
#endif
#if AMM_IN1_TR && AMM_FAST_MM
#error "AMM_IN1_TR needs matmul_block (no AMM_FAST_MM)"
#endif
#if defined(AMM_SFPU_ACT) || defined(AMM_SWIGLU)
#include "amm_act.h"
#endif
#ifdef AMM_OUT_RM
// NAT17 / NAT19 (NAT13-2, DESIGN.md "Row-major output"): BANDS / ROWS write a row-major output: cb_out (MR x W tiles,
// row-major, epilogue applied) is untilized after the last pack into the row-major CB AMM_OUT_RM (amm_rm.h
// untilize_rows: fast untilize for bf16, else copy + pack_untilize_dest; two tile rows of W tiles), which astream_out
// writes as row pages
#if defined(AMM_SWIGLU) || defined(AMM_UNTILIZE)
#error "AMM_OUT_RM: no SwiGLU pairs, not with the GCB untilize"
#endif
#include "amm_rm.h"
#endif
#include "amm_epi.h"
#ifdef AMM_IN0_TR
// AMM_IN0_TR (host define = the raw activation DFB's id, GCB4 transpose_a; pipe programs, SPILL 1, KCB 1, A_RES 0):
// the reader lands each block's tiles as stored ([K, M]: transposed tiles) in the raw DFB (resident; AMM_IN0_TR_RING:
// a two-block ring); before each block's matmul compute transposes its MR x KB tiles into cb_in0 (a two-block ring,
// 4 tiles per Dst acquire, packer L1 accumulation off for them), then restores the matmul's configuration, as
// mm2d_compute.cpp's AMM_IN0_TR (tt-metal's transpose_tile_block)
#include "api/compute/transpose.h"
#endif  // AMM_MATH_EPI / AMM_MATH_EPI_INIT (AMM_MATH_ACT), amm_epi::untilize_rows (AMM_UNTILIZE)
#if defined(AMM_SWIGLU)
// the pack thread waits for the math thread's Dst, folds every gate / up pair into its gate tile, packs those
#define AMM_OUT_STEP 2
#else
#define AMM_OUT_STEP 1
#endif
#if defined(AMM_SWIGLU) || defined(AMM_SFPU_ACT)
// the pack thread waits for the math thread's Dst, runs the epilogue on the n tiles and packs them (amm_act.h)
#define AMM_PACK_OUT(n, cb) amm_act::epi_pack<AMM_OUT_STEP>(n, cb)
#else
#define AMM_PACK_OUT(n, cb)                     \
    do {                                        \
        tile_regs_wait();                       \
        for (uint32_t i_ = 0; i_ < (n); ++i_) { \
            pack_tile(i_, cb);                  \
        }                                       \
    } while (0)
#endif
#ifdef AMM_PACK_RELU
#define AMM_RELU_ON() pack_relu_config(ReluConfig::zero())
#define AMM_RELU_OFF() pack_relu_config(ReluConfig::none())
#else
#define AMM_RELU_ON()
#define AMM_RELU_OFF()
#endif

#ifdef AMM_BIAS
// the fp32 partials (n tiles, row-major MR x W) + the bias row of each column -> Dst -> epilogue -> cb_out; srca_cb /
// srcb_cb: the formats SrcA / SrcB were configured for
template <uint32_t W>
inline void bias_copy_out(uint32_t srca_cb, uint32_t srcb_cb, uint32_t cb_part, uint32_t cb_out, uint32_t n_tiles,
                          uint32_t outn) {
    constexpr uint32_t cb_bias = AMM_BIAS;
    cb_wait_front(cb_part, n_tiles);
    cb_wait_front(cb_bias, W);
    reconfig_data_format(srca_cb, cb_part, srcb_cb, cb_bias);
    pack_reconfig_data_format(cb_part, cb_out);
    add_bcast_rows_init(cb_part, cb_bias);
    AMM_MATH_EPI_INIT();
    cb_reserve_back(cb_out, outn);
    AMM_RELU_ON();
    for (uint32_t t0 = 0; t0 < n_tiles; t0 += 8) {  // (SwiGLU never has a bias: no pair alignment needed)
        const uint32_t n = (t0 + 8 <= n_tiles) ? 8 : n_tiles - t0;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            add_tiles_bcast_rows(cb_part, cb_bias, t0 + i, (t0 + i) % W, i);
        }
        AMM_MATH_EPI(n);
        tile_regs_commit();
        AMM_PACK_OUT(n, cb_out);
        tile_regs_release();
    }
    AMM_RELU_OFF();
    cb_push_back(cb_out, outn);
    cb_pop_front(cb_part, n_tiles);
    cb_pop_front(cb_bias, W);
}
#endif

template <uint32_t W, uint32_t SBH, uint32_t SBW>
inline void body() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in1 = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t cb_part = get_compile_time_arg_val(3);
    constexpr uint32_t MR = get_compile_time_arg_val(4);
    constexpr uint32_t KB = get_compile_time_arg_val(6);
    constexpr uint32_t NB = get_compile_time_arg_val(7);
    constexpr uint32_t SPILL = get_compile_time_arg_val(10);
    constexpr uint32_t KCB = get_compile_time_arg_val(11);
    constexpr uint32_t A_RES = get_compile_time_arg_val(12);
    constexpr uint32_t W_RES = get_compile_time_arg_val(13);
    constexpr uint32_t SKIP = get_compile_time_arg_val(14);

    DeviceZoneScopedN("C_ALL");
#ifdef AMM_KV
    constexpr uint32_t KVT = AMM_KV;
#ifdef AMM_KROT
    const uint32_t krot = get_arg_val<uint32_t>(4);
    auto nk_of = [krot](uint32_t s) -> uint32_t {
        const uint32_t b = (s + krot) % NB;
        return KVT > b * KB ? ((KVT - b * KB) < KB ? (KVT - b * KB) : KB) : 0u;
    };
#else
    auto nk_of = [](uint32_t b) -> uint32_t {
        return KVT > b * KB ? ((KVT - b * KB) < KB ? (KVT - b * KB) : KB) : 0u;
    };
#endif
#else
    auto nk_of = [](uint32_t) -> uint32_t { return KB; };
#endif
    constexpr uint32_t ablk = MR * KB;
    constexpr uint32_t wblk = KB * W;
#ifdef AMM_WSLOT
    constexpr uint32_t wslot = W_RES ? wblk : AMM_WSLOT;  // ring slot (tiles) of one weight block
#else
    constexpr uint32_t wslot = wblk;
#endif
#ifdef AMM_AVO_OWN
    static_assert(SPILL == 0, "AMM_AVO_OWN: the own shard in place is read by the unspilled (SPILL 0) loop only");
#endif
#if defined(AMM_RKO) || defined(AMM_AVO)
    static_assert(SPILL == 0 && !W_RES, "AMM_RKO / AMM_AVO: an unspilled output block over the pipe's relay");
#ifdef AMM_AVO
#if defined(AMM_RKO) || defined(AMM_KV)
#error "AMM_AVO: no AMM_RKO (it is the ring order's own form) and no padded K"
#endif
    static_assert(A_RES, "AMM_AVO: the resident activation (gather_in0)");
    constexpr uint32_t RKO_PAST = AMM_AVO;
    const uint32_t ring_i = get_arg_val<uint32_t>(4);
    uint32_t rko_ring = 0;  // (this core's order: set from the "ord" word after the startup)
#else
    constexpr uint32_t RKO_PAST = AMM_RKO;
    const uint32_t rko_ring = get_arg_val<uint32_t>(4);
#endif
    auto rko_skip = [&](uint32_t n) {  // step over n published blocks (pops them unread)
        for (uint32_t j = 0; j < n; ++j) {
            cb_wait_front(cb_in1, wslot);
            cb_pop_front(cb_in1, wslot);
        }
    };
#endif
#ifdef AMM_SFPU_ACT
    amm_act::init();  // before the hw startup, as tt-metal's bmm kernels
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
#ifdef AMM_MATH_ACT
    SFPU_OP_INIT_ACTIVATION
#endif
#ifdef AMM_SWIGLU
    amm_act::swiglu_init();  // after the hw startup, as minimal_matmul's fused SwiGLU
#endif
    constexpr uint32_t OUTN = MR * W / AMM_OUT_STEP;  // output tiles of this core

    if constexpr (SPILL == 0) {
        matmul_block_init(cb_in0, cb_in1, AMM_IN1_TR, W, MR, KB);
        // the row loop reuses the activation tile along a row: only when the block is at least as wide as tall (taller
        // blocks keep matmul_block, which reuses the weight tile down a column instead)
        constexpr bool FAST = AMM_FAST_MM && !AMM_IN1_TR && W >= MR;
        if constexpr (FAST) {
            MATH((amm::row_mop_init<MATH_FIDELITY, true>(W)));
        }
#ifdef AMM_AVO_OWN
        constexpr uint32_t cb_own = uint32_t(dfb::own);
        cb_wait_front(cb_own, ablk);
#endif
#ifdef AMM_AVO
        {
            constexpr uint32_t cb_ord = uint32_t(dfb::ord);
            cb_wait_front(cb_ord, 1);
            rko_ring = read_tile_value(cb_ord, 0, 0) == 1u ? ring_i : 0u;  // (every thread: the unpacker's mailboxes)
            cb_pop_front(cb_ord, 1);
        }
#endif
        tile_regs_acquire();
#if defined(AMM_RKO) || defined(AMM_AVO)
        rko_skip(rko_ring);  // to this core's own K block
#endif
        for (uint32_t b = 0; b < NB; ++b) {
#ifdef AMM_AVO
            const uint32_t kb = (b + rko_ring) % NB;  // the K block (ring order: this core's own first)
#ifdef AMM_AVO_APLANT
            const uint32_t a_wait = ablk;
#else
            const uint32_t a_wait = (((kb + NB - ring_i) % NB) + 1) * ablk;  // it lands after this many (ring order)
#endif
#ifdef AMM_AVO_OWN
            const bool own = kb == ring_i;
            const uint32_t cba = own ? cb_own : cb_in0;
            const uint32_t i0 = own ? 0u : kb * ablk;
#else
            const uint32_t i0 = kb * ablk;
#endif
#elif defined(AMM_TTL)
            // (GCB11 A/B hook PIPE_TTPROG=cmp: tt-metal's buffers: the own block in place ("own" = its in0), the other
            // R - 1 in arrival order from slot 0 of in0 (= its in2))
            static_assert(A_RES, "AMM_TTL: the resident activation (gather_in0, ring order, own in place)");
            const uint32_t a_wait = b * ablk;
            const bool own = b == 0;
            const uint32_t cba = own ? cb_own : cb_in0;
            const uint32_t i0 = own ? 0u : (b - 1) * ablk;
#else
            const uint32_t a_wait = A_RES ? (b + 1) * ablk : ablk;
#ifdef AMM_AVO_OWN
            static_assert(A_RES, "AMM_AVO_OWN: the resident activation (gather_in0)");
            const bool own = b == 0;
            const uint32_t cba = own ? cb_own : cb_in0;
            const uint32_t i0 = own ? 0u : b * ablk;
#else
            const uint32_t i0 = A_RES ? b * ablk : 0;
#endif
#endif
#ifdef AMM_NO_BLKZONE  // (GCB6 profiling hook PIPE_NOBLKZ: no per-block zones, the kernels' spans comparable)
            cb_wait_front(cb_in1, W_RES ? (b + 1) * wblk : wslot);
            cb_wait_front(cb_in0, a_wait);
#else
            {
                DeviceZoneScopedN("C_W1");
                cb_wait_front(cb_in1, W_RES ? (b + 1) * wblk : wslot);
            }
            {
                DeviceZoneScopedN("C_W0");
                cb_wait_front(cb_in0, a_wait);
            }
#endif
            const uint32_t i1 = W_RES ? b * wblk : 0;
            const uint32_t nk = nk_of(b);
#ifdef AMM_PIPE_PLANT
            static_assert(!W_RES, "AMM_PIPE_PLANT: a weight ring");
            // the planted race: hand the block back before reading it, then read it behind the moved pointer
            cb_pop_front(cb_in1, wslot);
            UNPACK(({
                auto& itf = get_local_cb_interface(cb_in1);
                const uint32_t blk = wslot * itf.fifo_page_size;
                itf.fifo_rd_ptr = (itf.fifo_rd_ptr - blk >= itf.fifo_limit - itf.fifo_size) ? itf.fifo_rd_ptr - blk
                                                                                          : itf.fifo_limit - blk;
            }));
            // GCB5: hold the read back past one producer credit loop (~1-3 k cycles), so a refill of the handed-back
            // slot lands before the unpacker reads it (QB2 292978: without the delay the plant went undetected)
            UNPACK((ckernel::wait(AMM_PIPE_PLANT_WAIT)));
#endif
            if constexpr (!SKIP) {
#ifndef AMM_AVO_OWN
                constexpr uint32_t cba = cb_in0;
#endif
                if constexpr (FAST) {
                    if (nk > 0) {
                        for (uint32_t t = 0; t < MR; ++t) {
                            UNPACK((amm::unpack_row(cba, cb_in1, i0 + t * KB, i1, W, nk, W)));
                            MATH((amm::row_k_block(t * W, nk)));
                        }
                    }
                } else {
                    for (uint32_t kk = 0; kk < nk; ++kk) {
                        matmul_block(cba, cb_in1, i0 + kk, i1 + kk * W, 0, AMM_IN1_TR, W, MR, KB);
                    }
                }
            }
#ifdef AMM_PIPE_PLANT
            UNPACK(({
                auto& itf = get_local_cb_interface(cb_in1);
                const uint32_t blk = wslot * itf.fifo_page_size;
                itf.fifo_rd_ptr = (itf.fifo_rd_ptr + blk >= itf.fifo_limit) ? itf.fifo_limit - itf.fifo_size
                                                                          : itf.fifo_rd_ptr + blk;
            }));
#else
            if constexpr (!W_RES) {
                cb_pop_front(cb_in1, wslot);
            }
#endif
            if constexpr (!A_RES) {
                cb_pop_front(cb_in0, ablk);
            }
#if defined(AMM_RKO) || defined(AMM_AVO)
            if (rko_ring > 0 && (b + rko_ring) % NB == NB - 1) {
                rko_skip(RKO_PAST);  // past the ring's entries beyond the layer, back round to K block 0
            }
#endif
        }
#ifdef AMM_AVO_OWN
        cb_pop_front(cb_own, ablk);
#endif
#ifndef AMM_BIAS
        AMM_MATH_EPI(MR * W);  // (with a bias: after it, in bias_copy_out)
#endif
        tile_regs_commit();
#ifdef AMM_BIAS
        // Dst -> the fp32 partials, then partials + bias -> cb_out
        pack_reconfig_data_format(cb_out, cb_part);
        cb_reserve_back(cb_part, MR * W);
        tile_regs_wait();
        for (uint32_t i = 0; i < MR * W; ++i) {
            pack_tile(i, cb_part);
        }
        tile_regs_release();
        cb_push_back(cb_part, MR * W);
        bias_copy_out<W>(cb_in1, cb_in0, cb_part, cb_out, MR * W, OUTN);
#else
        cb_reserve_back(cb_out, OUTN);
#ifdef AMM_OUT_RECONF
        pack_reconfig_data_format(cb_out);  // NAT-4: block-float tiny output (tile dims, exponent section) before the pack
#endif
        AMM_RELU_ON();
        AMM_PACK_OUT(MR * W, cb_out);
        AMM_RELU_OFF();
        tile_regs_release();
        cb_push_back(cb_out, OUTN);
#endif
    } else {
        constexpr uint32_t NCB = NB / KCB;
        matmul_block_init(cb_in0, cb_in1, AMM_IN1_TR, SBW, SBH, KB);
        constexpr bool FAST = AMM_FAST_MM && !AMM_IN1_TR && SBW >= SBH;
        if constexpr (FAST) {
            MATH((amm::row_mop_init<MATH_FIDELITY, true>(SBW)));
        }
        pack_reconfig_data_format(cb_out, cb_part);
        cb_reserve_back(cb_part, MR * W);
        for (uint32_t cbk = 0; cbk < NCB; ++cbk) {
            const uint32_t b0 = cbk * KCB;
#ifdef AMM_IN0_TR
            {
                constexpr uint32_t cb_raw = AMM_IN0_TR;
                static_assert(!A_RES && KCB == 1, "AMM_IN0_TR: a two-block in0 ring, one block per pass");
#ifdef AMM_IN0_TR_RING
                constexpr bool RAW_RES = false;
#else
                constexpr bool RAW_RES = true;
#endif
                cb_wait_front(cb_raw, RAW_RES ? (b0 + 1) * ablk : ablk);
                const uint32_t r0 = RAW_RES ? b0 * ablk : 0;
                pack_reconfig_l1_acc(0);
                reconfig_data_format_srca(cb_in1, cb_raw);
                pack_reconfig_data_format(cb_part, cb_in0);
                transpose_init(cb_raw);
                for (uint32_t t0 = 0; t0 < ablk; t0 += 4) {
                    const uint32_t n = (t0 + 4 <= ablk) ? 4 : ablk - t0;
                    cb_reserve_back(cb_in0, n);
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < n; ++i) {
                        transpose_tile(cb_raw, r0 + t0 + i, i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < n; ++i) {
                        pack_tile(i, cb_in0);
                    }
                    tile_regs_release();
                    cb_push_back(cb_in0, n);
                }
                if constexpr (!RAW_RES) {
                    cb_pop_front(cb_raw, ablk);
                }
                reconfig_data_format_srca(cb_raw, cb_in1);
                pack_reconfig_data_format(cb_in0, cb_part);
                matmul_block_init(cb_in0, cb_in1, AMM_IN1_TR, SBW, SBH, KB);
                if constexpr (FAST) {
                    MATH((amm::row_mop_init<MATH_FIDELITY, true>(SBW)));
                }
                if (cbk > 0) {
                    pack_reconfig_l1_acc(1);
                }
            }
#endif
            cb_wait_front(cb_in1, W_RES ? (b0 + KCB) * wblk : KCB * wslot);
            cb_wait_front(cb_in0, A_RES ? (b0 + KCB) * ablk : KCB * ablk);
            const uint32_t i0 = A_RES ? b0 * ablk : 0;
            const uint32_t i1 = W_RES ? b0 * wblk : 0;
            for (uint32_t sr = 0; sr < MR / SBH; ++sr) {
                for (uint32_t sc = 0; sc < W / SBW; ++sc) {
                    tile_regs_acquire();
                    if constexpr (SKIP) {
                    } else if constexpr (FAST) {
                        for (uint32_t j = 0; j < KCB; ++j) {
                            const uint32_t nk = nk_of(b0 + j);
                            if (nk == 0) {
                                continue;
                            }
                            for (uint32_t t = 0; t < SBH; ++t) {
                                UNPACK((amm::unpack_row(
                                    cb_in0,
                                    cb_in1,
                                    i0 + j * ablk + (sr * SBH + t) * KB,
                                    i1 + j * wslot + sc * SBW,
                                    SBW,
                                    nk,
                                    W)));
                                MATH((amm::row_k_block(t * SBW, nk)));
                            }
                        }
                    } else {
                        for (uint32_t j = 0; j < KCB; ++j) {
                            const uint32_t nk = nk_of(b0 + j);
                            for (uint32_t kk = 0; kk < nk; ++kk) {
                                matmul_block(
                                    cb_in0,
                                    cb_in1,
                                    i0 + j * ablk + sr * SBH * KB + kk,
                                    i1 + j * wslot + kk * W + sc * SBW,
                                    0,
                                    AMM_IN1_TR,
                                    SBW,
                                    SBH,
                                    KB);
                            }
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < SBH * SBW; ++i) {
                        const uint32_t r = sr * SBH + i / SBW, c = sc * SBW + i % SBW;
                        pack_tile<true>(i, cb_part, r * W + c);
                    }
                    tile_regs_release();
                }
            }
            if (cbk == 0) {
                pack_reconfig_l1_acc(1);
            }
            if constexpr (!W_RES) {
                cb_pop_front(cb_in1, KCB * wslot);
            }
            if constexpr (!A_RES) {
                cb_pop_front(cb_in0, KCB * ablk);
            }
        }
        // K split, band 0: add the other bands' fp32 partials into cb_part (copy to Dst, pack with L1 accumulation)
        const uint32_t ks_role = get_arg_val<uint32_t>(2);
        constexpr uint32_t cb_recv = get_compile_time_arg_val(18);
        uint32_t srca_cb = cb_in1;
        if (ks_role == 1) {
            const uint32_t nparts = get_arg_val<uint32_t>(3);
            if (NCB == 0) {
                pack_reconfig_l1_acc(1);
            }
            reconfig_data_format_srca(cb_in1, cb_recv);
            srca_cb = cb_recv;
            copy_init(cb_recv);
            for (uint32_t g = 0; g < nparts; ++g) {
                cb_wait_front(cb_recv, MR * W);
                for (uint32_t t0 = 0; t0 < MR * W; t0 += 8) {
                    const uint32_t n = (t0 + 8 <= MR * W) ? 8 : MR * W - t0;
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < n; ++i) {
                        copy_tile(cb_recv, t0 + i, i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < n; ++i) {
                        pack_tile<true>(i, cb_part, t0 + i);
                    }
                    tile_regs_release();
                }
                cb_pop_front(cb_recv, MR * W);
            }
        }
        pack_reconfig_l1_acc(0);
#if defined(AMM_IN0_TR) && !defined(AMM_IN0_TR_RING)
        cb_pop_front(AMM_IN0_TR, NB * ablk);  // the raw resident blocks
#endif
        cb_push_back(cb_part, MR * W);
        if (ks_role == 2) {  // K split, other bands: the writer sends cb_part to band 0
            if constexpr (W_RES) {
                cb_pop_front(cb_in1, NB * wblk);
            }
            if constexpr (A_RES) {
                cb_pop_front(cb_in0, NB * ablk);
            }
            return;
        }
#ifdef AMM_BIAS
        bias_copy_out<W>(srca_cb, cb_in0, cb_part, cb_out, MR * W, OUTN);
#else
        // fp32 partials -> bf16 output, 8 Dst tiles at a time
        cb_wait_front(cb_part, MR * W);
        reconfig_data_format_srca(srca_cb, cb_part);
        pack_reconfig_data_format(cb_part, cb_out);
        copy_init(cb_part);
        AMM_MATH_EPI_INIT();
        cb_reserve_back(cb_out, OUTN);
        AMM_RELU_ON();
        // chunks of 8 Dst tiles: with SwiGLU every chunk holds whole pairs (W even, so pairs start at even indices)
        for (uint32_t t0 = 0; t0 < MR * W; t0 += 8) {
            const uint32_t n = (t0 + 8 <= MR * W) ? 8 : MR * W - t0;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                copy_tile(cb_part, t0 + i, i);
            }
            AMM_MATH_EPI(n);
            tile_regs_commit();
            AMM_PACK_OUT(n, cb_out);
            tile_regs_release();
        }
        AMM_RELU_OFF();
        cb_push_back(cb_out, OUTN);
        cb_pop_front(cb_part, MR * W);
#endif
    }
#ifdef AMM_UNTILIZE
    amm_epi::untilize_rows<AMM_UNT_B, W>(cb_out, AMM_UNTILIZE, MR);
#endif
#ifdef AMM_OUT_RM
    // NAT19 (amm_rm.h): cb_out's MR tile rows (row-major, epilogue applied) untilized into the two-row row-major CB, tile
    // row by tile row (K split: only band 0 gets here, the others returned above)
    {
        DeviceZoneScopedN("C_RMR");
        amm_rm::remap_on();
        amm_rm::untilize_rows<W, 1, W, AMM_RM_FAST && W >= 2>(cb_out, AMM_OUT_RM, MR);
    }
#endif
    if constexpr (W_RES) {
        cb_pop_front(cb_in1, NB * wblk);
    }
    if constexpr (A_RES) {
#ifdef AMM_TTL
        cb_pop_front(cb_in0, (NB - 1) * ablk);
#else
        cb_pop_front(cb_in0, NB * ablk);
#endif
    }
}

void kernel_main() {
    if (get_arg_val<uint32_t>(0) == 0) {
        return;
    }
#ifdef AMM_PIPE
    // the Metal 2.0 DFB ids are the ct CB indices (declaration order), and the relay's TRISC pointers start at the
    // pipe's durable cursor (the constructor aligns them; nothing else is done with the object)
#ifdef AMM_UNTILIZE
    static_assert(uint32_t(dfb::in0) == get_compile_time_arg_val(0) && uint32_t(dfb::in1) == get_compile_time_arg_val(1) &&
                      uint32_t(dfb::tl) == get_compile_time_arg_val(2) && uint32_t(dfb::out) == AMM_UNTILIZE,
                  "AMM_PIPE: DFB ids differ from the ct CB indices");
#else
    static_assert(uint32_t(dfb::in0) == get_compile_time_arg_val(0) && uint32_t(dfb::in1) == get_compile_time_arg_val(1) &&
                      uint32_t(dfb::out) == get_compile_time_arg_val(2),
                  "AMM_PIPE: DFB ids differ from the ct CB indices");
#endif
    { DataflowBuffer relay_align(dfb::in1); }
#endif
    if (get_arg_val<uint32_t>(1) == 0) {
        body<get_compile_time_arg_val(5), get_compile_time_arg_val(8), get_compile_time_arg_val(9)>();
    } else {
        body<get_compile_time_arg_val(15), get_compile_time_arg_val(16), get_compile_time_arg_val(17)>();
    }
}
