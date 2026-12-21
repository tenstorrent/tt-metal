// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// automatmul PIPE: plan and price (pipe_program.hpp; DESIGN.md 2.74).

#include "pipe_program.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "../amm_hw.hpp"
#include "../model/clock.hpp"
#include "../model/cost_bands_internal.hpp"
#include "../model/dispatch.hpp"
#include "../model/noc.hpp"

namespace ttnn::experimental::prim::automatmul::pipe {

namespace {

// GCB7: the Blackhole tensor prefetcher's DRISC stage (tt_metal/impl/buffers/prefetcher_matmul_design.md section 6 "L1
// budget": ~70 KB of stage, three rotating thirds on the receiver-contiguous path) and its visit cap (tensor_prefetcher_
// manager.cpp: target_per_visit_pages = 6 stage thirds' worth of entries)
constexpr double TP_STAGE_THIRD = 23.0 * 1024.0;
constexpr double TP_VISIT_SLOTS = 6.0;

uint32_t largest_divisor_le(uint32_t x, uint32_t cap) {
    uint32_t best = 1;
    for (auto d : hw::divisors(x)) {
        if (d <= cap) {
            best = std::max(best, d);
        }
    }
    return best;
}

}  // namespace

PipePlan plan_pipe(const PipeShape& s) {
    if (s.R == 0 || s.MR == 0 || s.KB == 0 || s.NB == 0 || s.W == 0) {
        throw std::invalid_argument("automatmul: prefetcher_pipes: an empty ring, activation or output block");
    }
    if (s.ring_blocks < 2) {
        throw std::invalid_argument("automatmul: prefetcher_pipes: the pipe ring holds " +
                                    std::to_string(s.ring_blocks) + " K block(s) of " +
                                    std::to_string(s.KB * s.W * s.w_tb) +
                                    " B; the consumer needs two (one published, one compute may still drain)");
    }
    PipePlan p;
    // Dst: the whole MR x W output block accumulates across K when it fits 8 fp32 Dst tiles (compute.cpp SPILL 0);
    // else SBH x SBW subblocks packed to fp32 partials with L1 accumulation after every block (SPILL 1, KCB 1: two
    // blocks per partials pass would read across the relay's wrap whenever the pipe's durable cursor starts at an odd
    // entry, which the program cannot know)
    // (transpose_a transposes each block in Dst before its matmul, so the output block cannot stay in Dst across K)
    p.spill = (s.MR * s.W > 8 || s.in0_tr) ? 1u : 0u;
    if (p.spill) {
        p.sbw = largest_divisor_le(s.W, 8);
        p.sbh = 1;
        for (auto d : hw::divisors(s.MR)) {
            if (d * p.sbw <= 8 && d <= p.sbw) {
                p.sbh = std::max(p.sbh, d);
            }
        }
    } else {
        p.sbh = s.MR;
        p.sbw = s.W;
    }
    // pipe_in1's window (the blocks it holds unacked) is chosen below, with the price of the stream

    // ---- price (DESIGN.md 2.74 "Price"), cycles at the price clock (the pinned clock, else F_MAX) ----
    const double f = clk::price_clock();
    p.f_ghz = f;
    // one NoC round trip (a request and its reply cover each torus ring once; the target's service; injection /
    // ejection at both ends)
    const double rt = 2.0 * (noc::L_INJ + noc::L_EJ) + noc::L_HOP * noc::FENCE_RT_HOPS + noc::T_SVC_L1;
    // compute: per block its real K tiles x MR x W tile pairs; the final pack (or, spilling, an accumulating pack per
    // block and the fp32 copy-out); the epilogue on the pack thread
    const double pair = hw::mm_pair_cycles(32, p.spill ? p.sbh : s.MR, p.spill ? p.sbw : s.W, s.fid, s.w_tb, s.KB);
    double comp = 0, c_block = 0;
    for (uint32_t b = 0; b < s.NB; ++b) {
        const uint32_t nk = s.KV > b * s.KB ? std::min(s.KB, s.KV - b * s.KB) : 0u;
        const double cb_ = double(nk) * s.MR * s.W * pair;
        comp += cb_;
        c_block = std::max(c_block, cb_);
    }
    const double out_tiles = double(s.MR) * s.W;
    double pack = cost::C::C_PACK_BF16 * out_tiles + cost::C::C_PACK_BF16_PASS;
    if (p.spill) {
        pack = cost::C::C_PACK_ACC * out_tiles * double(s.NB) + cost::C::C_COPY * out_tiles + cost::C::C_COPY_PASS;
    }
    pack += hw::act_cycles(s.epi.act, 0) * out_tiles;
    if (s.untilize) {  // GCB4: the untilize pass (each tile copied back into Dst, packed untilized: one pass per tile row)
        pack += cost::C::C_COPY * out_tiles + cost::C::C_COPY_PASS * s.MR + cost::C::C_PACK_BF16 * out_tiles;
    }

    // the stream (GCB5, DESIGN.md 2.74 "Window"). The producer (tt-metal's sender: one per pipe, writing each block to
    // its rpb receivers) refills a ring slot only once that slot's receiver acked it, so per block it runs a credit
    // loop: the ack atomic reaches the sender's L1 (C_CRED_RET1, a lone credit's issue to completion), the sender sees
    // it (C_CRED_SEEN), writes the block to its rpb receivers through its NIU (a flit per cycle, a header flit per
    // packet; the writes leave before the credit, which travels behind them), the credit atomic completes at the
    // receiver (C_CRED_RET1) and its poll sees it (C_CRED_SEEN): turn. pipe_in1 with a window of WIN blocks acks block
    // b once compute drained it AND (WIN 2) block b + 1 has landed, so with a ring of E whole entries:
    //   WIN 2: block b + E lands one turn after block b + 1 did: a period of turn / (E - 1);
    //   WIN 1: block b + E lands one turn after compute drained block b: (turn + c_block + h) / E, but compute then
    //          waits for each block's hand-off (pipe_in1 blocks in the ack until compute drained the previous block,
    //          and only then publishes the next): c_block + h, h = the ack's issue (C_ATOM_ISS) and two L1 polls seeing
    //          the other side (C_CRED_SEEN each).
    // Both are bounded below by the sender's own writes and by its bank's channel (the sender reads each block of its
    // rpb receivers from one GDDR channel, CH_GBPS on the GDDR clock). The smaller period wins; a tie keeps tt-metal's
    // WIN 2 (the first block's latency is the same, the last block is acked once drained either way).
    const double entry_b = double(s.KB) * s.W * s.w_tb;
    const double snd_b = entry_b * double(std::max(1u, s.rpb));
    const double snd_wr = snd_b / noc::LINK_B + std::ceil(entry_b / noc::PKT_MAX) * std::max(1u, s.rpb);
    const double loop = 2.0 * (cost::C::C_CRED_RET1 + cost::C::C_CRED_SEEN);  // the ack to the sender, the credit back
    double turn = loop + snd_wr;
    // (GCB6, GCB5-1: and the busiest link the senders' writes share, a flit per cycle: wk_mcast_r2's senders sit in one
    // row and their writes cross that row's links to the receivers' columns; where it binds, neither window's credit
    // loop sets the period and the tie keeps tt-metal's WIN 2)
    const double floor_cyc = std::max({snd_wr, snd_b / (noc::CH_GBPS / f), s.snd_link_b / noc::LINK_B});
    const double E = double(std::max(2u, s.ring_blocks));
    const double h = noc::C_ATOM_ISS + 2.0 * cost::C::C_CRED_SEEN;
    double per2 = std::max({turn / (E - 1.0), c_block, floor_cyc});
    double per1 = std::max({(turn + c_block + h) / E, c_block + h, floor_cyc});
    // GCB7 (DESIGN.md 2.95, GCB6-2): the tensor prefetcher's receiver-contiguous delivery (two DRISC senders per bank,
    // tensor_prefetcher.cpp). A DRISC works in rounds: it polls until every one of its nps receivers has a free entry,
    // takes B = the fewest free entries (at most the visit cap, never across the ring's end), then serves its receivers
    // one after another, B entries each (GDDR DMA into a stage slot, posted writes out of it, depth-2 pipelined), and
    // credits all of them at the round's end (a flush, then one credit atomic per receiver). So every receiver's entries
    // land at the round's end, and a round costs
    //   T(B) = B x F + T0,  F = rpb x entry / the channel's rate (the bank's two DRISCs read their receivers' entries
    //          from the one GDDR channel; the busiest DRISC's own writes, nps x entry at a flit per cycle, under it),
    //   T0 = the round's first DMA's door latency (DOOR_LAT_CYC) + its last chunk's writes after their DMA (chunk /
    //        LINK_B: the flush waits for them) + nps credit atomics (C_ATOM_ISS each) + the poll (C_ISS_FLOOR).
    // Measured (Galaxy 296516, PIPE_ZACK, mean landing period): ff1_r64 (rpb 8, 15 KB) WIN 2 3139 (T(1) 3113), WIN 1
    // 2962 (2942); ring32 (rpb 4, 13 KB) WIN 2 1510 (T(1) 1544). The DRISC is the bound when its rounds run back to
    // back:
    //   WIN 2 holds two entries, so a round finds E - 2 free: B2 = min(cap, E - 2), period (ceil(E / B2) T0 + E F) / E;
    //   WIN 1 holds one, but a round finds only the entries its receivers acked during the round before it (a round of
    //   one block: T(1)), each after the credit loop and one compute block + hand-off (c_block + h) per entry:
    //   B1 = clamp((T(1) - loop) / (c_block + h), 1, min(cap, E - 1)). B1 > 1 amortizes T0 over more blocks (ff1_r64:
    //   B1 2, WIN 1 5.3 % faster); B1 = 1 is WIN 2's period, a tie, which keeps tt-metal's WIN 2 (ring32: (1544 - 734)
    //   / 522 = 1.55, measured WIN 1 1.0195 vs WIN 2 1.0064 of tt-metal).
    // The first entry lands one credit loop and one round after its slot frees (the turn).
    if (s.dram_sender && s.dram_spb >= 2 && s.dram_nps > 0) {
        const double nps = double(s.dram_nps);
        const double chunk = std::min(entry_b, TP_STAGE_THIRD);
        const double cap = entry_b <= TP_STAGE_THIRD ? TP_VISIT_SLOTS * std::floor(TP_STAGE_THIRD / entry_b) : 1.0;
        const double F = std::max(snd_b / (noc::CH_GBPS / f), nps * entry_b / noc::LINK_B +
                                                                   std::ceil(entry_b / noc::PKT_MAX) * nps);
        const double T0 = noc::DOOR_LAT_CYC + chunk / noc::LINK_B + nps * noc::C_ATOM_ISS + noc::C_ISS_FLOOR;
        const double T1 = F + T0;
        auto per_drisc = [&](double B) { return (std::ceil(E / B) * T0 + E * F) / E; };
        const double B2 = std::max(1.0, std::min(cap, E - 2.0));
        const double B1 = std::clamp(std::floor((T1 - loop) / (c_block + h)), 1.0, std::max(1.0, std::min(cap, E - 1.0)));
        turn = loop + T1;
        per2 = std::max({turn / (E - 1.0), c_block, per_drisc(B2)});
        per1 = std::max({(turn + c_block + h) / E, c_block + h, per_drisc(B1)});
        p.drisc_round_cyc = T1;
        p.drisc_b1 = uint32_t(B1);
    }
    p.win = per1 < per2 ? 1u : 2u;
    p.turn_cyc = turn;
    p.period_cyc = p.win == 1 ? per1 : per2;
    // the stream from its first entry: it starts at the later of the first entry (one turn) and activation block
    // 0 on every worker (GCB6: compute's first block, so the pipe's first ack, waits for both), then NB - 1 periods,
    // the last block's compute and the pack
    auto stream_from = [&](double a0) {
        return std::max(turn, a0) + double(s.NB - 1) * p.period_cyc + c_block + pack;
    };
    // the activation on one worker (it ingests all of it through its NIU at a flit per cycle, a header flit per packet,
    // reads issued back to back at C_ISS_FLOOR)
    const double a_bytes = double(s.MR) * s.NB * s.KB * s.a_tb;
    double res_cyc = 0, in0_cyc = 0;
    if (s.form == PipeForm::Gather) {
        // R shard reads, every step a different owner (GCB's gather); K order: ring core 1 gets shard 0 last, so its
        // blocks start after R - 1 steps; ring order: block j is the j-th read, compute follows each landing
        const double shard_b = double(s.MR) * s.KB * s.a_tb;
        const double pkts = std::ceil(shard_b / noc::PKT_MAX);
        const double step = std::max(pkts * noc::C_ISS_FLOOR, shard_b / noc::LINK_B + pkts);
        // GCB6: R (R - 1) shard replies cross the ring's links at once: the busiest link (g_link_b, from the routes)
        // carries them at a flit per cycle, so the gather lasts at least that long (Galaxy 293450 tg_ff2: 15-20 k
        // cycles where R steps are 3.9 k)
        const double g_all = std::max(double(s.R) * step, s.g_link_b / noc::LINK_B);
        in0_cyc = rt + g_all;
        res_cyc = s.ring_order ? rt + std::max(step + comp, g_all + c_block) + pack
                               : rt + std::max(g_all * (s.R - 1) / s.R + comp, g_all + c_block) + pack;
        // GCB6 GMC (K order, the ring one rectangle): one sender reads the shards in K order (its NIU: R shards in) and
        // multicasts each behind its read with the landed count (mc_unlinked + a 4 B mc_packet to R - 1 destinations,
        // mc_hops to the far corner): shard 0 lands everywhere after one read and one multicast
        if (!s.ring_order && s.n_rects == 1 && s.R >= 2 && s.mc_hops > 0) {
            const double H = double(s.mc_hops);
            const double mcb = noc::mc_unlinked(shard_b, H, double(s.R - 1)) +
                               noc::mc_packet(4.0, H, double(s.R - 1), true, false);
            const double gm_all = rt + std::max(double(s.R) * step + mcb, double(s.R) * mcb) + noc::lat_oneway(H);
            const double gm0 = rt + step + mcb + noc::lat_oneway(H);
            const double gm_res = std::max(gm0 + comp, gm_all + c_block) + pack;
            // (Galaxy 295893: priced ahead of the direct gather on tg_ff2, measured behind it, 1.017 vs 1.0131 of
            // tt-metal, with the layer bound by the dram_prefetcher: the mechanism by which the gather's timing moves
            // the producer is not priced. Until it is, GMC is the A/B hook's only: DESIGN.md 2.88, section 4 GCB6-1)
            (void)gm_res;
            const bool take = s.force_gmc == 1;
            if (take) {
                p.in0_gmc = 1;
                in0_cyc = gm_all;
                res_cyc = gm_res;
            }
        }
        // GCB7 (DESIGN.md 2.95, section 4 GCB7-1): the paced gather. When the weight stream bounds the layer, the gather
        // need not run ahead of it: read shard j (one read at a time, in compute's order) only once this core's pipe
        // has landed block j - P. Measured (Galaxy 297599, the producer probe): the direct gather's start-of-call burst
        // (every ring core 23 shards in and out at once) slows the dram_prefetcher's writes into the same cores and
        // its layer-end barrier, +1.1 k cycles a layer on tg_ff2, so where the stream binds the burst costs the
        // producer. Ring order (stream_in1): the direct reads in compute's order, every step a different owner.
        // K order: shard 0 is needed first everywhere, so the K-order read goes through GMC's sender (one read and
        // one multicast per shard; R direct readers of one owner would queue at its port). P covers one shard's
        // latency at the stream's period: P = ceil(lat / period), at least 1. Taken when the paced gather's resident
        // matmul (the last shard one read after the stream's last block, or one read after the previous shard when a
        // read outlasts a period) stays within the stream: the price is unchanged. Hook PIPE_PACE=0 (never) / N (forced, P N).
        {
            const bool kord_ok = !s.ring_order && s.n_rects == 1 && s.R >= 2 && s.mc_hops > 0 && s.force_gmc != 0;
            const double H = double(s.mc_hops);
            const double lat = s.ring_order ? rt + step
                                            : rt + step + noc::mc_unlinked(shard_b, H, double(s.R - 1)) +
                                                  noc::mc_packet(4.0, H, double(s.R - 1), true, false) +
                                                  noc::lat_oneway(H);
            const double a0p = s.ring_order ? rt + step : lat;
            // the paced gather: shard j lands one read after block j - P lands, or one read after shard j - 1 when a
            // read outlasts a period (one read at a time)
            const double in0_p = lat + double(s.NB - 1) * std::max(p.period_cyc, lat);
            const double res_p = std::max(a0p + comp, in0_p + c_block) + pack;
            // (Galaxy 297768, 5 ABBA rounds, paced vs not: ring32_stream 1.0056 vs 1.0105 of tt-metal (10 rounds 1.0042
            // vs 1.0091), ff1_r64_stream 0.9450 vs 0.9466; K order through GMC: tg_ff2 1.0116 vs 1.0144 but tg_ff1
            // 1.0032 vs 1.0002. The producer probe shows the paced K-order gather equalizes the producer's writes with
            // tt-metal's, while its reader-side staging waits grow by about as much: the K-order (GMC) pace is not
            // a gain that holds, so it is the hook's only (PIPE_PACE=N); ring order is taken by price.)
            bool pace = s.ring_order && res_p <= stream_from(a0p);
            uint32_t P = uint32_t(std::clamp(std::ceil(lat / std::max(1.0, p.period_cyc)), 1.0, double(s.R - 1)));
            if (s.force_pace == 0) {
                pace = false;
            } else if (s.force_pace > 0 && (s.ring_order || kord_ok)) {
                pace = true;
                P = uint32_t(s.force_pace);
            }
            if (pace) {
                p.in0_pace = P;
                if (!s.ring_order) {
                    p.in0_gmc = 1;
                }
                in0_cyc = in0_p;
                res_cyc = res_p;
            }
        }
        // GCB8 (DESIGN.md 2.95 round 3, section 4 GCB7-1): the neighbour ring (tt-metal's ring all-gather). Ring core i
        // forwards the shard it holds to ring core i - 1, one shard at a time: a step is one shard's write over one
        // hop (its flits at a flit per cycle, a header flit per packet), its flush, the count's atomic and the
        // neighbour's poll seeing it; R - 1 steps carry every shard everywhere. Ring order: step s's shard is compute's
        // block s; K order: ring core 1 gets shard 0 (its first block) last, after R - 1 steps, and then computes the
        // layer. Hook PIPE_RING=1 (forced) / 0 (never).
        if ((s.force_ring == 1 || s.force_rko == 1) && s.R >= 2) {
            const double pkts_r = std::ceil(shard_b / noc::PKT_MAX);
            const double step_r = shard_b / noc::LINK_B + pkts_r + noc::lat_oneway(1.0) + noc::C_ATOM_ISS +
                                  cost::C::C_CRED_SEEN;
            const double g_ring = rt + double(s.R - 1) * step_r;
            p.in0_ring = 1;
            p.in0_gmc = 0;
            p.in0_pace = 0;
            in0_cyc = g_ring;
            res_cyc = s.ring_order ? std::max(rt + comp, g_ring + c_block) + pack : g_ring + comp + pack;
            // (PIPE_RKO: K-order arrival in ring order: compute follows the ring's steps, its own block first, and the
            // layer goes back at the end)
            if (s.force_rko == 1 && !s.ring_order && s.ring_blocks >= s.NB && p.spill == 0) {
                p.in1_rko = 1;
                p.win = s.NB;
                res_cyc = std::max(rt + comp, g_ring + c_block) + pack;
            }
        }
        // GCB10 (DESIGN.md 2.95 round 5): availability order (gather_in0 K order over a ring that holds the layer, an
        // unspilled output block, no padded K). The producer delivers a layer either before the call (its sender's
        // layer-end barrier released early in the previous call and it read and wrote the next layer meanwhile) or
        // during it (the critical sender: its barrier released at the previous call's end, so this layer streams). Each
        // core looks once at its pipe when it starts: a landed layer is consumed in ring order (its own shard first: no
        // gather wait, so every such core finishes, and releases its sender's barrier, one resident matmul after the
        // start), a streaming one in K order (after the last landing one block of compute, where ring order would
        // compute ring index + 1 blocks). Per core it is the earlier of the two orders' ends for the layer it gets, so
        // it is taken wherever it applies; its resident term (a landed layer, ring order) is priced here, the stream
        // term is K order's (stream_from, unchanged). The gather: the shards land in ring order into K-order slots,
        // either by the direct reads (the R reads at once, up to IN0_WIN in flight) or by the neighbour ring (R - 1
        // one-hop steps). Which order the cores mostly take follows the producer: the dram_prefetcher (worker senders)
        // pushes its layers ahead into rings that hold a layer, so every sender but the critical one has landed its
        // layer before the call (ring order); the tensor prefetcher (DRAM senders) serves each call's request with the
        // call, so its layers stream (K order). Ring order: the gather with the earlier resident matmul (the ring's own
        // shard first and one hop a step vs the direct reads' start-of-call burst), ties to the direct reads. K order:
        // the head's direct reads. There every core's resident matmul sits under the stream (o_proj_r64: ~4-10 us of a
        // 36 us stream), so the resident time does not separate the gathers, and the ring makes ring core 1 wait R - 1
        // hops for shard 0 while the layer streams (Galaxy 298911 / 299281, 8 rounds each: o_proj_r64 with the ring
        // 1.0059 / 1.0057 of the head's direct K order; tg_ff2 the ring 0.9879 of tt-metal, the direct reads 1.0108).
        // Not priced: when the released senders read their next layer against the critical sender's reads (the
        // dram_prefetcher's sender contention, Galaxy 298616: section 4 GCB10-1).
        // Taken for worker senders only: under the tensor prefetcher (DRAM senders) every core takes K order, so the
        // form would be the head's K order plus one look per call, and a tie keeps the head's program (Galaxy 299541, 8
        // rounds, new / head with the direct reads: o_proj_r64 0.9975, qkv_r64 0.9999, ff1_r64 1.0004). The hook
        // (PIPE_AVO=1 / ring / k) still forces it there.
        if (!s.ring_order && s.R >= 2 && s.ring_blocks >= s.NB && p.spill == 0 && s.KV == s.NB * s.KB &&
            p.in1_rko == 0 && (s.dram_sender ? s.force_avo >= 1 : s.force_avo != 0) && s.force_ring != 1 &&
            s.force_gmc != 1 && s.force_pace <= 0) {
            const double pkts_r = std::ceil(shard_b / noc::PKT_MAX);
            const double step_r = shard_b / noc::LINK_B + pkts_r + noc::lat_oneway(1.0) + noc::C_ATOM_ISS +
                                  cost::C::C_CRED_SEEN;
            const double g_ring = rt + double(s.R - 1) * step_r;
            const bool landed = !s.dram_sender;  // the order most cores take (above)
            const double res_ring = landed ? std::max(rt + comp, g_ring + c_block) + pack : g_ring + comp + pack;
            const double res_dir = landed ? rt + std::max(step + comp, g_all + c_block) + pack
                                          : rt + std::max(g_all * (s.R - 1) / s.R + comp, g_all + c_block) + pack;
            const bool ring = s.force_avog >= 0 ? s.force_avog == 1 : landed && res_ring < res_dir;
            p.in1_avo = 1;
            p.avo_mode = s.force_avo >= 2 ? uint32_t(s.force_avo - 1) : 0u;
            p.in0_ring = ring ? 1u : 0u;
            p.in0_gmc = 0;
            p.in0_pace = 0;
            in0_cyc = ring ? g_ring : rt + g_all;
            res_cyc = ring ? res_ring : res_dir;
        }
        // GCB10 (PIPE_OWN, A/B hook): the own shard read in place (tt-metal's ring gather borrows the activation's L1 for
        // it), with availability order or ring order (stream_in1 / RKO), not with GMC's multicast; an unspilled output
        // block only (compute's SPILL 1 path reads every K block from the in0 slots; Galaxy 299281: ring32_bf8_spill
        // and untilize_spill_square read the own slot unfilled with the hook forced)
        if (s.force_own == 1 && (s.ring_order || p.in1_rko || p.in1_avo) && p.in0_gmc == 0 && p.spill == 0) {
            p.in0_own = 1;
        }
    } else if (s.in0_stream) {
        // GCB4 streamed activation (M x K over L1): every worker reads all NB blocks itself, one at a time into a
        // two-block ring, at its NIU's rate (MODE 1: a read per tile; MODE 0: a read per (block, row, shard run));
        // DRAM: the R workers' reads of R x the activation share the 8 channels. Compute follows block by block (the
        // ring lets block b + 1 land while b is computed): the slower of the reads and the compute, plus one block of
        // each and the pack.
        const double nreads = s.in0 == In0Src::Shards
                                  ? double(s.NB) * s.MR * (std::ceil(double(s.KB) / std::max(1u, s.in0_sw)) + 1.0)
                                  : double(s.NB) * s.MR * s.KB;
        double rd = std::max(nreads * noc::C_ISS_FLOOR, a_bytes / noc::LINK_B + nreads);
        if (s.in0 == In0Src::Interleaved && s.in0_dram) {
            rd = std::max(rd, double(s.R) * a_bytes / (8.0 * noc::CH_GBPS / f)) + noc::DOOR_LAT_CYC;
        } else {
            rd += rt;
        }
        in0_cyc = rd;
        const double blk_rd = rd / std::max(1u, s.NB);
        res_cyc = std::max(rd + c_block, blk_rd + comp) + pack;
    } else if (s.in0 == In0Src::Shards) {
        // every (block, row) is one read per shard run it crosses; the owners are spread by the rotated start, so the
        // reader's NIU binds
        const double runs_per_row = std::ceil(double(s.KB) / std::max(1u, s.in0_sw)) + (s.KB % std::max(1u, s.in0_sw) ? 1 : 0);
        const double nreads = double(s.NB) * s.MR * runs_per_row;
        in0_cyc = rt + std::max(nreads * noc::C_ISS_FLOOR, a_bytes / noc::LINK_B + nreads);
        // K-order compute behind the K-order prefix: worker i's first block lands after its rotation wraps
        res_cyc = std::max(in0_cyc + c_block, rt + comp) + pack;
    } else {
        // phase 1: this worker's NB / R blocks, tile by tile from the banks (DRAM: the channel's rate shared by every
        // worker's reads of the whole activation over the 8 banks; one door round trip first); its bits to the others
        // (R - 1 atomics); phase 2: the other blocks out of the owners' L1 (one read per owner block)
        // (GCB5: and block 0, which every worker reads from the banks itself: R - 1 more copies of it on the channels)
        const double own_blocks = std::ceil(double(s.NB) / s.R);
        const double blk0_tiles = s.NB > 1 ? double(s.MR) * s.KB : 0.0;
        const double own_tiles = own_blocks * s.MR * s.KB + blk0_tiles;
        const double own_b = own_tiles * s.a_tb;
        double ph1 = std::max(own_tiles * noc::C_ISS_FLOOR, own_b / noc::LINK_B + own_tiles);
        if (s.in0_dram) {
            // (GCB5: the first response of a 2 KB activation page under the weight's load, L_PAGE_DRAM_US: the
            // prefetcher's reads share the banks; DOOR_LAT_CYC is the idle door's latency)
            const double ch_b = a_bytes + double(s.R - 1) * blk0_tiles * s.a_tb;
            ph1 = std::max(ph1, ch_b / (8.0 * noc::CH_GBPS / f)) + cost::C::L_PAGE_DRAM_US * f * 1e3;
        } else {
            ph1 += rt;
        }
        const double sig = (s.R - 1) * noc::C_ATOM_ISS + rt;
        const double other_reads = std::max(0.0, double(s.NB) - own_blocks - (blk0_tiles > 0 ? 1.0 : 0.0));
        // (GCB5: and each owner's NIU sends its blocks to the R - 1 others: every reader takes the owners in K order,
        // so each owner serves all of them at once, one copy after another)
        // in waves of IN0_WIN (8) owners: a reader holds 8 owners' reads in flight
        const double waves = std::ceil(double(s.R - 1) / 8.0);
        const double owner_out =
            waves * own_blocks * double(s.R - 1) * double(s.MR) * s.KB * s.a_tb / noc::LINK_B;
        const double ph2 =
            std::max({other_reads * noc::C_ISS_FLOOR, std::max(0.0, a_bytes - own_b) / noc::LINK_B + other_reads,
                      owner_out}) +
            rt;
        in0_cyc = ph1 + sig + ph2;
        res_cyc = std::max(in0_cyc + c_block, ph1 + comp) + pack;
        // GCB5 (DESIGN.md 2.74 "Activation direct"): every worker reads every block from the banks itself, K order, up to
        // IN0_WIN (8) blocks in flight: no bits, no owners; R x the activation on the channels (DRAM), or the reader's
        // NIU / L1 banks (L1). Taken when its last block lands before the peer path's.
        const double tiles = double(s.NB) * s.MR * s.KB;
        const double lat0 = s.in0_dram ? cost::C::L_PAGE_DRAM_US * f * 1e3 : rt;  // a page's first response
        double dir = std::max(tiles * noc::C_ISS_FLOOR, a_bytes / noc::LINK_B + tiles);
        // GCB6: block 0 on the last worker: its MR x KB pages sit on min(MR KB, banks) banks, each page read by all R
        // workers at once, so a bank serves R copies of its pages of block 0 back to back (DRAM: at the channel's rate;
        // L1: at its port's flit per cycle)
        const double nbk = s.in0_dram ? 8.0 : 1.0;
        const double blk0_bank_b = double(s.R) * std::ceil(double(s.MR) * s.KB / nbk) * s.a_tb;
        double dir0 = double(s.MR) * s.KB * noc::C_ISS_FLOOR +
                      blk0_bank_b / (s.in0_dram ? noc::CH_GBPS / f : noc::LINK_B);
        if (s.in0_dram) {
            dir = std::max(dir, double(s.R) * a_bytes / (8.0 * noc::CH_GBPS / f)) + lat0;
        } else {
            dir += lat0;
        }
        dir0 += lat0;
        // block 0's landing on every worker, per path (the stream below starts at the later of it and the first entry)
        double a0 = std::max(ph1, dir0);
        // GCB6 MCAST (DESIGN.md 2.88; one rectangle of workers): one sender reads the activation once (its NIU takes
        // it in at a flit per cycle, reads issued at C_ISS_FLOOR; DRAM: once on the channels) and multicasts every
        // block behind its read (a path-reserving packet to R - 1 destinations: noc::mc_unlinked) and the landed count
        // behind it (a 4 B multicast write); its NIU sends while it receives (the two directions), so the last block
        // leaves after the slower of the reads and the sends, plus one block's multicast; the first flit reaches the
        // far corner mc_hops later. Block 0: its reads, its bytes in, its multicast and count, the trip.
        // After block 0 (alone: the first ack waits for it) the sender multicasts G landed blocks per write, G = the
        // blocks one packet holds (PKT_MAX; at most the reads in flight, 8, and at least 1): the path reservation and
        // the count are paid once per group.
        const double H = double(s.mc_hops);
        const double ablk_b = double(s.MR) * s.KB * s.a_tb;
        const uint32_t G = std::clamp<uint32_t>(uint32_t(double(noc::PKT_MAX) / ablk_b), 1u, std::min(8u, s.NB));
        auto mc_of = [&](double nbytes) {
            return noc::mc_unlinked(nbytes, H, double(s.R - 1)) + noc::mc_packet(4.0, H, double(s.R - 1), true, false);
        };
        const double mcb = mc_of(ablk_b), mcg = mc_of(G * ablk_b);
        double rd_mc = std::max(tiles * noc::C_ISS_FLOOR, a_bytes / noc::LINK_B + tiles);
        if (s.in0_dram) {
            rd_mc = std::max(rd_mc, a_bytes / (8.0 * noc::CH_GBPS / f));
        }
        const double ngrp = std::ceil(double(s.NB - 1) / G);
        const double mc_all = lat0 + std::max(rd_mc + mcg, mcb + ngrp * mcg) + noc::lat_oneway(H);
        const double mc0 = lat0 + double(s.MR) * s.KB * noc::C_ISS_FLOOR + ablk_b / noc::LINK_B + mcb +
                           noc::lat_oneway(H);
        const bool mc_ok = s.n_rects == 1 && s.R >= 2 && s.mc_hops > 0;
        // the path: by price (the slower of the resident matmul and the stream block 0 gates), unless the A/B hook
        // forces one
        auto total = [&](double in0, double blk0) {
            return std::max(std::max(in0 + c_block, blk0 + comp) + pack, stream_from(blk0));
        };
        const double t_peer = total(in0_cyc, a0), t_dir = total(dir, dir0), t_mc = mc_ok ? total(mc_all, mc0) : 1e300;
        int pick = 0;
        if (s.force_in0 >= 0) {
            pick = (s.force_in0 == 2 && !mc_ok) ? 1 : s.force_in0;
        } else {
            // (GCB5's rule kept for peers vs DIRECT: the last block's landing; GCB6: MCAST when its block 0 and its
            // resident matmul are both no later than DIRECT's / the peers')
            pick = dir < in0_cyc ? 1 : 0;
            const double t_pick = pick == 1 ? t_dir : t_peer;
            const double a_pick = pick == 1 ? dir0 : a0;
            if (mc_ok && t_mc <= t_pick && mc0 <= a_pick) {
                pick = 2;
            }
        }
        if (pick == 1) {
            p.in0_direct = 1;
            in0_cyc = dir;
            res_cyc = std::max(dir + c_block, dir0 + comp) + pack;
            a0 = dir0;
        } else if (pick == 2) {
            p.in0_direct = 2;
            p.in0_mcg = G;
            in0_cyc = mc_all;
            res_cyc = std::max(mc_all + c_block, mc0 + comp) + pack;
            a0 = mc0;
        }
        p.t_a0_cyc = a0;
    }
    if (p.in0_direct == 1) {
        // GCB5 (DESIGN.md 2.74 "Activation direct", QB2 294530): DIRECT's reads in flight cover the loaded DRAM page
        // latency at the stream's pace and no more: every worker's extra blocks in flight only queue at the banks
        // (R x n blocks; block 0 waits behind them and the prefetcher's reads share the banks). wk_mcast_r2: 8 in
        // flight 1.004 of tt-metal, 2 in flight 0.9995. Bounds: 2 = double buffering (the next block lands while the
        // current one is consumed; 1 would expose the latency per block), 15 = the NoC's read transaction ids
        // (pipe_in0 waits per block on its own id, 1..15)
        const double lat = cost::C::L_PAGE_DRAM_US * f * 1e3;
        p.in0_win = uint32_t(std::clamp(std::ceil(lat / std::max(1.0, p.period_cyc)), 2.0, 15.0));
    }
    // the last block lands (NB - 1) periods after the first, which lands one turn after the layer starts (the
    // sender's ring is empty at a layer's start: tt-metal's sender drains it with a barrier at every layer's end), or
    // (mcast_in0 interleaved, GCB6) after activation block 0 if that is later; then the last block's compute and the pack
    const double stream_cyc = stream_from(p.t_a0_cyc);
    // the interleaved output: one write per real tile, posted, then the fence's round trip to each bank
    double out_cyc = 0;
    if (!s.out_sharded) {
        // tiles, or (untilize) one write per real row of this worker's W columns
        const double wt = s.untilize ? double(s.m_rows ? std::min(s.m_rows, s.MR * 32) : s.MR * 32) : out_tiles;
        const double wb = s.untilize ? double(s.W) * s.o_tb / 32.0 : double(s.o_tb);
        out_cyc = std::max(wt * noc::C_ISS_FLOOR, wt * wb / noc::LINK_B + wt) + (s.out_dram ? noc::DOOR_LAT_CYC : rt);
    }
    p.t_in0_us = in0_cyc / (f * 1e3);
    p.t_compute_us = (comp + pack) / (f * 1e3);
    p.t_resident_us = res_cyc / (f * 1e3);
    p.t_stream_us = stream_cyc / (f * 1e3);
    p.t_out_us = out_cyc / (f * 1e3);
    // the launch (GCB5, DESIGN.md 2.74 "Dispatch"; dispatch.hpp): one kernel group per worker rectangle (the three
    // kernels share the workers), a config destination per rectangle and one more (the common runtime args); its
    // cost is a floor of the period, overlapping the previous program
    const int64_t n_kg = std::max<int64_t>(1, s.n_rects);
    p.t_disp_us = dispatch::terms(n_kg + 1, n_kg, f).disp;
    p.price_us = std::max((std::max(res_cyc, stream_cyc) + out_cyc) / (f * 1e3), p.t_disp_us);
    return p;
}

}  // namespace ttnn::experimental::prim::automatmul::pipe
