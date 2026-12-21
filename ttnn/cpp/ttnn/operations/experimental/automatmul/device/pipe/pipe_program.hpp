// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// automatmul PIPE (GCB3, DESIGN.md 2.74): a matmul whose weight arrives over tt-metal PrefetcherPipes (the transport
// ttnn.dram_prefetcher(prefetcher_pipes=...) and the tensor prefetcher write into: worker- or DRAM-sender pipes, one
// pipe entry = one K block of a receiver's columns). The call semantics are tt-metal's matmul with prefetcher_pipes, a
// MatmulMultiCoreReuseMultiCast1DProgramConfig and either form:
// - gather_in0: ring core i (the i-th core of the activation's shard grid, row-major) holds activation shard i (K block
//   i, [MR][KB] tiles) and computes output shard i ([MR][W]) from the K blocks its pipe delivers: K order
//   (stream_in1=False) or ring order, its own first (stream_in1=True);
// - mcast_in0: worker i (the i-th core of the config's grid, row-major) computes output column block i ([MR][W], all of
//   M) from its pipe's K blocks (in0_block_w deep, K order); the activation is L1 width-sharded or interleaved.
// automatmul's program on those cores (Metal 2.0, the only host API a pipe binds through): the activation read
// directly by every core into a resident in0 DFB (kernels/gcb_in0.cpp for gather_in0, pipe_in0.cpp for mcast_in0),
// the pipe consumed entry by entry through its relay DFB with each entry handed back as soon as compute has drained it
// (pipe_in1.cpp), compute.cpp (the BANDS compute: the whole output block in Dst across K when MR x W <= 8, AMM_KV /
// AMM_KROT for padded / rotated K), the output in place (sharded) or written by pipe_in1.cpp (interleaved).

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>

#include "../automatmul_weight_layout.hpp"

namespace ttnn::experimental::prim::automatmul::pipe {

enum class PipeForm : uint8_t { Gather = 0, Mcast = 1 };
// where the mcast_in0 form's activation comes from (pipe_in0.cpp MODE): L1 width-sharded shards, or interleaved pages
enum class In0Src : uint8_t { Shards = 0, Interleaved = 1 };

// The call as the planner sees it (no device handles): R workers (receivers), the activation [MR][NB x KB] tiles (KV
// real K tiles; gather_in0: KB = the shard width, NB = R), W output (and pipe-entry) columns per worker, the dtypes and
// tile bytes, the pipe ring's whole entries (ring_blocks), whether the producer streams ring order.
struct PipeShape {
    PipeForm form = PipeForm::Gather;
    uint32_t R = 0, MR = 1, KB = 1, NB = 1, KV = 1, W = 1;
    uint32_t a_tb = 2048, w_tb = 1088, o_tb = 2048;
    tt::DataFormat w_fmt = tt::DataFormat::Bfp8_b;
    uint32_t ring_blocks = 0;  // whole entries the pipe's ring holds
    uint32_t rpb = 1;          // GCB5: receivers of the busiest pipe (its sender writes each block to all of them)
    uint32_t n_rects = 1;      // GCB5: the workers' core rectangles (one kernel group each: the dispatch's launches)
    // GCB6: n_rects 1: the activation multicast's reach (DESIGN.md 2.88); force_in0: the A/B hook PIPE_IN0MODE (-1 by
    // price; 0 peers, 1 DIRECT, 2 MCAST where it applies)
    uint32_t mc_hops = 0;  // the hops from the multicast's sender corner to the rectangle's far corner (its NoC)
    // GCB6 gather_in0: the busiest link of the ring cores' direct gather (bytes over the column model's routes on the
    // gather's NoC: every reader's R - 1 shard replies, injection / ejection included), 0 when not computed; force_gmc:
    // the A/B hook PIPE_GMC (-1 by price, 0 direct gather, 1 the sender's multicast)
    double g_link_b = 0;
    // GCB6 (GCB5-1): worker-sender pipes: the busiest NoC0 link's bytes per K block of the senders' writes (every
    // sender writes one entry to each of its receivers per block, routed on the column model), 0 when not computed
    double snd_link_b = 0;
    // GCB7 (DESIGN.md 2.95): DRAM-sender pipes: the DRISC sender cores per bank (2: the tensor prefetcher's
    // receiver-contiguous split, a bank's receivers halved over its two DRISCs; 1: one sender per bank) and the
    // receivers of the busiest DRISC (it serves them one after another in each round)
    uint32_t dram_spb = 1;
    uint32_t dram_nps = 0;
    int32_t force_gmc = -1;
    int32_t force_pace = -1;  // GCB7: the A/B hook PIPE_PACE (-1 by price, 0 never, N > 0 forced with P = N)
    int32_t force_ring = -1;  // GCB8: the A/B hook PIPE_RING (-1 by price, 0 never, 1 the neighbour ring forced)
    int32_t force_rko = -1;   // GCB8: the A/B hook PIPE_RKO (1: K-order arrival computed in ring order, over the ring)
    // GCB10: the A/B hooks PIPE_AVO (-1 by price, 0 never: the head's K order, 1 forced where it applies, 2 / 3 forced with
    // every core in ring / K order) and PIPE_AVOG (-1 by price, 0 the direct reads, 1 the neighbour ring)
    int32_t force_avo = -1;
    int32_t force_avog = -1;
    int32_t force_own = -1;  // GCB10: the A/B hook PIPE_OWN (-1 by price, 0 never, 1 where it applies)
    int32_t force_in0 = -1;
    bool ring_order = false;   // gather_in0 + stream_in1: block b of worker i is K block (i + b) % NB
    bool dram_sender = false;  // the pipes' senders are DRAM cores (the tensor prefetcher)
    In0Src in0 = In0Src::Shards;
    bool in0_dram = false;      // Interleaved: DRAM (else L1)
    uint32_t in0_shards = 0;    // Shards (mcast_in0): shard cores
    uint32_t in0_sw = 0;        // Shards: shard width in tiles
    bool out_sharded = true;    // the output in place (L1 width-sharded on the workers); else interleaved pages
    bool out_dram = false;
    uint32_t Nt = 0;            // the output's columns in tiles (interleaved writer: row pitch, real columns)
    bool in0_tr = false;        // GCB4 transpose_a: [K, M] tiles read in place, transposed by compute per block
    bool in0_stream = false;    // GCB4: mcast_in0's M x K does not fit L1: a two-block ring, each worker reads every block
    bool untilize = false;      // GCB4: tt-metal's untilize_out (a row-major output, compute.cpp AMM_UNTILIZE)
    uint32_t o_row_b = 0;       // untilize, interleaved: the output's aligned page (row) bytes
    uint32_t m_rows = 0;        // untilize, interleaved: the output's rows (pages); padded tile rows past it are not written
    bool bias = false;          // mcast_in0's fused bias (row tile 0 of an interleaved [.., N] bias)
    bool bias_dram = false;
    uint32_t b_tb = 2048;
    tt::DataFormat b_fmt = tt::DataFormat::Float16_b;
    Fidelity fid = Fidelity::HiFi2;
    bool dst32 = true;
    Epilogue epi;
};

// The plan and its price (closed form; DESIGN.md 2.74 "Price").
struct PipePlan {
    uint32_t spill = 0, sbh = 1, sbw = 1, win = 2;
    // GCB5: mcast_in0 interleaved: every worker reads every block from the banks (pipe_in0 DIRECT); in0_win: DIRECT's
    // reads in flight (0: the kernel's 8). GCB6: in0_direct 2 = MCAST (worker 0 reads every block once and multicasts
    // it to the workers' rectangle, DESIGN.md 2.88)
    uint32_t in0_direct = 0, in0_win = 0;
    uint32_t in0_mcg = 1;  // GCB6 MCAST: blocks per multicast after block 0 (pipe_in0 IN0_MC_G)
    uint32_t in0_gmc = 0;  // GCB6 GMC: gather_in0 K order, one sender multicasts the shards (gcb_in0 AMM_IN0_GMC)
    // GCB7 (DESIGN.md 2.95): the paced gather (gcb_in0 AMM_IN0_PACE): 0 = the burst; P > 0 = shard j is read once this
    // core's pipe has landed block j - P (ring order: the direct reads; K order: GMC's sender)
    uint32_t in0_pace = 0;
    // GCB8 (DESIGN.md 2.95 round 3): gather_in0's neighbour ring (gcb_in0 AMM_IN0_NRING): every ring core forwards the
    // shard it holds to its ring neighbour, one at a time (tt-metal's ring all-gather), in either order
    uint32_t in0_ring = 0;
    // GCB8: K-order arrival computed in ring order over a ring that holds the layer (tt-metal's gathered K-order
    // consumer: compute steps over the blocks it does not need yet, the layer is handed back at the end; compute.cpp
    // AMM_RKO, pipe_in1.cpp AMM_PIPE_RKO), with the ring-order neighbour ring
    uint32_t in1_rko = 0;
    // GCB10 (DESIGN.md 2.95 round 5): gather_in0 K order over a ring that holds the layer, availability order: each core
    // looks once at its pipe when it starts and consumes in ring order if the layer has already landed (its own block
    // first, the layer handed back at the end: as in1_rko), else in K order (one block of tail after the last landing);
    // the activation in K-order slots, landing in ring order (either gather: in0_ring); avo_mode 0 by availability,
    // 1 / 2 every core in ring / K order (the A/B hook)
    uint32_t in1_avo = 0, avo_mode = 0;
    // GCB10 (PIPE_OWN): availability order's own shard read in place: compute reads this core's activation shard from
    // the activation tensor itself (a DFB borrowed from it, as tt-metal's ring gather) instead of the gather's NoC copy of
    // it into its slot
    uint32_t in0_own = 0;
    // GCB6: activation block 0 on every worker (cycles from the kernels' start): it gates compute's first block and so
    // the pipe's first ack (the stream starts at the later of it and the first entry)
    double t_a0_cyc = 0;
    // GCB5: the producer's credit loop per block (ack to the sender, its writes, the credit back), the stream's period
    // per block with the chosen window, cycles at the price clock
    double turn_cyc = 0, period_cyc = 0;
    // GCB7: DRAM senders split over two DRISCs per bank: one DRISC round of one block per receiver (cycles), and the
    // blocks per receiver its rounds carry under WIN 1 (as many as its receivers have acked when a round starts)
    double drisc_round_cyc = 0;
    uint32_t drisc_b1 = 0;
    double f_ghz = 1.35;
    // us at the price clock: the activation resident on the slowest worker, compute (every block's tile pairs + the
    // final pack and epilogue), the matmul with the weight already in the ring, the consumer's share of the stream
    // (blocks arriving one entry time apart), the output writes (interleaved), the price
    double t_in0_us = 0, t_compute_us = 0, t_resident_us = 0, t_stream_us = 0, t_out_us = 0, price_us = 0;
    double t_disp_us = 0;  // GCB5: the launch's dispatch (dispatch.hpp: a floor of the period, overlapping the previous program)
};

PipePlan plan_pipe(const PipeShape& s);

}  // namespace ttnn::experimental::prim::automatmul::pipe
