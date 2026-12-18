// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// automatmul GCB: plan, price and program (gcb_program.hpp; DESIGN.md 2.64).

#include "gcb_program.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "../amm_debug.hpp"
#include "../amm_hw.hpp"
#include "../model/clock.hpp"
#include "../model/cost_bands_internal.hpp"
#include "../model/dispatch.hpp"
#include "../model/noc.hpp"

namespace ttnn::experimental::prim::automatmul::gcb {

using namespace tt::tt_metal;

namespace {

MathFidelity fidelity(Fidelity f) {
    switch (f) {
        case Fidelity::LoFi: return MathFidelity::LoFi;
        case Fidelity::HiFi2: return MathFidelity::HiFi2;
        case Fidelity::HiFi4: return MathFidelity::HiFi4;
    }
    return MathFidelity::LoFi;
}

uint32_t largest_divisor_le(uint32_t x, uint32_t cap) {
    uint32_t best = 1;
    for (auto d : hw::divisors(x)) {
        if (d <= cap) {
            best = std::max(best, d);
        }
    }
    return best;
}

CBFormatDescriptor cbfmt(uint32_t index, tt::DataFormat f, uint32_t page) {
    CBFormatDescriptor d;
    d.buffer_index = static_cast<uint8_t>(index);
    d.data_format = f;
    d.page_size = page;
    return d;
}

}  // namespace

GcbPlan plan_gcb(const GcbShape& s) {
    if (s.R == 0 || s.MR == 0 || s.KB == 0 || s.W == 0) {
        throw std::invalid_argument("automatmul: global_cb: an empty ring, activation shard or output shard");
    }
    if (s.gcb_pages == 0) {
        throw std::invalid_argument("automatmul: global_cb: the global circular buffer does not hold one K block (" +
                                    std::to_string(s.KB * s.W * s.w_tb) + " B) of this receiver's weight slice");
    }
    GcbPlan p;
    // Dst: the whole MR x W output block accumulates across K when it fits 8 fp32 Dst tiles (compute.cpp SPILL 0, as
    // BANDS); else SBH x SBW subblocks packed to fp32 partials with L1 accumulation every KCB blocks (SPILL 1)
    p.spill = s.MR * s.W > 8 ? 1u : 0u;
    if (p.spill) {
        p.sbw = largest_divisor_le(s.W, 8);
        p.sbh = 1;
        for (auto d : hw::divisors(s.MR)) {
            if (d * p.sbw <= 8 && d <= p.sbw) {
                p.sbh = std::max(p.sbh, d);
            }
        }
        // one block per partials pass (GCBFIX, DESIGN.md 2.64 "KCB"): compute.cpp reads a KCB-block pass as one span
        // from the in1 read pointer, with no wrap, and the GCB ring's read pointer is the prefetcher's (it persists
        // across programs): a pair starting on the ring's last page would read its second page past the ring (wrong
        // data) whenever the GCB holds an odd number of pages, or an earlier call / tensor left the pointer on an odd
        // page. Hook GCB_KCB2=1 restores the old pair pick (the A/B that shows the straddle; never for use).
        p.kcb = (debug::get("GCB_KCB2") == std::optional<std::string>("1") && s.R % 2 == 0 && s.gcb_pages >= 2) ? 2u : 1u;
    } else {
        p.sbh = s.MR;
        p.sbw = s.W;
        p.kcb = 1;
    }
    // gcb_in1: blocks staged ahead of the one compute drains; the GCB must hold AHEAD + 1 of them (wait_front counts
    // from the remote read pointer, which moves only on an ack)
    p.ahead = std::min<uint32_t>(std::max<uint32_t>(1u, p.kcb - 1), s.gcb_pages - 1);

    // ---- price (DESIGN.md 2.64 "Price"), cycles at the price clock (the pinned clock, else F_MAX) ----
    const double f = clk::price_clock();
    p.f_ghz = f;
    const double shard_b = double(s.MR) * s.KB * s.a_tb;
    // gather: R reads of one shard each, at step j every core reads a different owner, so each step is one shard
    // through one owner's NIU and one reader's NIU at a flit per cycle; the reads issue back to back (C_ISS_FLOOR per
    // read, packets of PKT_MAX) and the first lands one round trip after its issue (a NoC1 request and its reply cover
    // each torus ring once: FENCE_RT_HOPS, the L1 target's service, injection / ejection at both ends)
    const double rt = 2.0 * (noc::L_INJ + noc::L_EJ) + noc::L_HOP * noc::FENCE_RT_HOPS + noc::T_SVC_L1;
    const double pkts = std::ceil(shard_b / noc::PKT_MAX);
    const double step = std::max(pkts * noc::C_ISS_FLOOR, shard_b / noc::LINK_B + pkts);  // + the header flit per packet
    // compute: per block its real K tiles x MR x W tile pairs (hw::mm_pair_cycles: the unpacker / FPU bound and the
    // per-call cost), plus the block's CB handshake (one wait on each operand and the pop: the BANDS model's per-block
    // overhead is not separated, so the pairs carry it through the per-call term); the final pack of MR x W tiles
    // (C_PACK_BF16 per tile + a pass) or, spilling, an accumulating pack per subblock tile per KCB blocks and the
    // fp32 copy-out; the epilogue on the pack thread (hw::act_cycles per output tile)
    const double pair = hw::mm_pair_cycles(32, p.spill ? p.sbh : s.MR, p.spill ? p.sbw : s.W, s.fid, s.w_tb, s.KB);
    double comp = 0;
    double c_block = 0;  // the busiest block (the last real block's compute follows its arrival)
    for (uint32_t b = 0; b < s.R; ++b) {
        const uint32_t nk = s.KV > b * s.KB ? std::min(s.KB, s.KV - b * s.KB) : 0u;
        const double cb_ = double(nk) * s.MR * s.W * pair;
        comp += cb_;
        c_block = std::max(c_block, cb_);
    }
    const double out_tiles = double(s.MR) * s.W;
    double pack = cost::C::C_PACK_BF16 * out_tiles + cost::C::C_PACK_BF16_PASS;
    if (p.spill) {
        pack = cost::C::C_PACK_ACC * out_tiles * double(s.R / p.kcb) +
               cost::C::C_COPY * out_tiles + cost::C::C_COPY_PASS;
    }
    pack += hw::act_cycles(s.epi.act, 0) * out_tiles;
    // resident weight: compute runs K order; ring core 1 gets shard 0 last (its read order starts at its own shard),
    // so its blocks start after R - 1 steps; core 0 streams from the first step: the slowest core is
    // rt + (R - 1) step + every block's compute + the pack, or rt + R step + the last block + the pack when compute
    // outruns the reads
    const double res_cyc = rt + std::max((s.R - 1) * step + comp, s.R * step + c_block) + pack;
    // the prefetcher's delivery of this weight (GCB-1, DESIGN.md 2.64 "GCB-1"; QB2 293806 zones of tt-metal's
    // dram_prefetcher, every 8th block, 12 shapes, rpb 8, KB 1-4, W 1-4). Its writer (writer_l1.cpp) binds: per block it
    // waits for the staged block and flushes after its writes (PF_BLK: 32 + 43), reserves every receiver's slot
    // (PF_RES_RCV per receiver: one poll of that receiver's acked count), then per receiver programs the NoC target and
    // issues the credit atomic after its rows (PF_WR_RCV) and one write per block row of its slice (PF_WR_ROW: KB rows,
    // the slice's W tiles coalesced into one page; the NIU's own time for a row, W x tile bytes / LINK_B, stays under
    // the issue at these sizes). Writer period = PF_BLK + rpb (PF_RES_RCV + PF_WR_RCV + KB PF_WR_ROW): 1530 / 1757 /
    // 2211 cycles for KB 1 / 2 / 4 against 1498 / 1771 / 2179-2310 measured. The reader (3 staging slots, it reserves
    // two ahead) waits on the writer (PF_R_RES 1.0-1.7 k cycles per block), so its DRAM issue and the channel (rpb x
    // the slice per block, CH_GBPS) are bounds, not the pace, here. The GCB holds the whole layer (gcb_pages >= R
    // blocks), so no credit loop within it; the layer-end barrier (the last receiver's last ack) is one block's
    // compute and an ack after the last arrival. Per receiver the R blocks arrive one writer period apart.
    constexpr double PF_BLK = 75.0, PF_RES_RCV = 25.3, PF_WR_RCV = 128.0, PF_WR_ROW = 28.5;  // Measured: QB2 293806
    const double rpb = double(std::max(1u, s.rpb));
    const double sender_block_b = double(s.KB) * s.W * rpb * s.w_tb;
    const double w_period = PF_BLK + rpb * (PF_RES_RCV + PF_WR_RCV + double(s.KB) * PF_WR_ROW);
    const double period = std::max({w_period, sender_block_b / (noc::CH_GBPS / f), sender_block_b / noc::LINK_B});
    const double stream_cyc = s.R * period + c_block + pack + rt;
    p.t_gather_us = (rt + s.R * step) / (f * 1e3);
    p.t_compute_us = (comp + pack) / (f * 1e3);
    p.t_resident_us = res_cyc / (f * 1e3);
    p.t_stream_us = stream_cyc / (f * 1e3);
    // the launch's dispatch (GCB5; dispatch.hpp): one kernel group per ring rectangle, one more config destination;
    // a floor of the period (it overlaps the previous program)
    const int64_t n_kg = std::max<int64_t>(1, s.n_rects);
    p.t_disp_us = dispatch::terms(n_kg + 1, n_kg, f).disp;
    p.price_us = std::max({p.t_resident_us, p.t_stream_us, p.t_disp_us});
    return p;
}

ProgramDescriptor build_gcb_program(const GcbShape& s, const GcbPlan& p, const GcbProgramIo& io) {
    if (io.gcb == nullptr || io.out_buffer == nullptr || io.ring.size() != s.R || io.ring_noc.size() != s.R) {
        throw std::invalid_argument("automatmul: global_cb: incomplete program io");
    }
    std::vector<CoreRange> rr;
    rr.reserve(io.ring.size());
    for (const auto& c : io.ring) {
        rr.emplace_back(c, c);
    }
    // GCB5 (DESIGN.md 2.74 "Dispatch"): merged into rectangles; one range per core made R kernel groups and config
    // destinations per launch
    const CoreRangeSet ring = CoreRangeSet(rr).merge_ranges();
    ProgramDescriptor pd;
    const uint32_t shard_tiles = s.MR * s.KB;
    const uint32_t wblk = s.KB * s.W;
    const uint32_t block_bytes = wblk * s.w_tb;
    // in0: the gathered activation, resident (R shards, K order)
    {
        CBDescriptor d;
        d.total_size = s.R * shard_tiles * s.a_tb;
        d.core_ranges = ring;
        d.format_descriptors.push_back(cbfmt(kCbIn0, io.a_fmt, s.a_tb));
        pd.cbs.push_back(std::move(d));
    }
    // in1: the GCB ring (local tiles + the remote CB of K-block pages), as tt-metal's gathered program creates it
    {
        CBDescriptor d;
        d.total_size = s.gcb_pages * block_bytes;
        d.core_ranges = ring;
        d.format_descriptors.push_back(cbfmt(kCbIn1, io.w_fmt, s.w_tb));
        d.remote_format_descriptors.push_back(cbfmt(kCbRemote, io.w_fmt, block_bytes));
        d.global_circular_buffer = io.gcb;
        pd.cbs.push_back(std::move(d));
    }
    // out: on the output shards (written in place by the packer)
    {
        CBDescriptor d;
        d.total_size = s.MR * s.W * s.o_tb;
        d.core_ranges = ring;
        d.format_descriptors.push_back(cbfmt(kCbOut, io.o_fmt, s.o_tb));
        d.buffer = io.out_buffer;
        pd.cbs.push_back(std::move(d));
    }
    const bool d32 = hw::dst_fp32(s.dst32, s.epi.fp32_out());
    if (p.spill) {
        CBDescriptor d;
        const uint32_t ptb = hw::part_tile_bytes(32, d32);
        d.total_size = s.MR * s.W * ptb;
        d.core_ranges = ring;
        d.format_descriptors.push_back(cbfmt(kCbPart, d32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b, ptb));
        pd.cbs.push_back(std::move(d));
    }

    // race-test hooks (DESIGN.md 2.64 "Race"): GCB_SWAP=1 puts the gather on NoC0 and the GCB consumer on NoC1 (each
    // RISC still on its own NoC); GCB_PLANT=1 plants the race the handshake prevents: every GCB page acked as soon as it
    // is staged, before compute has read it (the prefetcher may overwrite it mid-read: the race test must see it)
    const bool swap = debug::get("GCB_SWAP") == std::optional<std::string>("1");
    const bool plant = debug::get("GCB_PLANT") == std::optional<std::string>("1");
    KernelDescriptor k0;  // the activation gather: RISCV_1, NoC1
    k0.kernel_source = io.kernel_dir + "/gcb_in0.cpp";
    k0.source_type = KernelDescriptor::SourceType::FILE_PATH;
    k0.core_ranges = ring;
    k0.compile_time_args = {kCbIn0, s.R, shard_tiles * s.a_tb, shard_tiles};
    for (uint32_t i = 0; i < s.R; ++i) {
        std::vector<uint32_t> a{io.a_addr, i};
        for (const auto& c : io.ring_noc) {
            a.push_back(uint32_t(c.x));
            a.push_back(uint32_t(c.y));
        }
        k0.runtime_args.emplace_back(io.ring[i], std::move(a));
    }
    k0.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1,
                                             .noc = swap ? NOC::NOC_0 : NOC::NOC_1};

    KernelDescriptor k1;  // the GCB consumer: RISCV_0, NoC0
    k1.kernel_source = io.kernel_dir + "/gcb_in1.cpp";
    k1.source_type = KernelDescriptor::SourceType::FILE_PATH;
    k1.core_ranges = ring;
    k1.compile_time_args = {kCbIn1, kCbRemote, s.R, wblk, p.ahead};
    if (plant) {
        k1.defines.emplace_back("GCB_PLANT", "1");
    }
    k1.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0,
                                             .noc = swap ? NOC::NOC_1 : NOC::NOC_0};

    KernelDescriptor ck;  // compute.cpp: activation resident (A_RES), weight a ring (W_RES 0), K order
    ck.kernel_source = io.kernel_dir + "/compute.cpp";
    ck.source_type = KernelDescriptor::SourceType::FILE_PATH;
    ck.core_ranges = ring;
    ck.compile_time_args = {kCbIn0, kCbIn1, kCbOut, kCbPart, s.MR, s.W, s.KB, s.R, p.sbh, p.sbw, p.spill, p.kcb,
                            1u, 0u, 0u, s.W, p.sbh, p.sbw, kCbPart + 1};
    for (const auto& c : io.ring) {
        ck.runtime_args.emplace_back(c, std::vector<uint32_t>{1u, 0u, 0u, 0u});
    }
    ck.defines = hw::fast_mm_defines(32);
    ck.defines.emplace_back("AMM_KV", std::to_string(s.KV));
    const auto ad = hw::act_defines(s.epi.act, hw::act_half(s.epi.act, s.MR * 32, 32), s.epi.odt);
    ck.defines.insert(ck.defines.end(), ad.begin(), ad.end());
    ComputeConfigDescriptor cc;
    cc.math_fidelity = fidelity(s.fid);
    cc.fp32_dest_acc_en = d32;
    cc.dst_full_sync_en = true;
    cc.math_approx_mode = false;
    cc.unpack_to_dest_mode.assign(64, UnpackToDestMode::Default);
    if (p.spill && s.epi.fp32_out()) {
        cc.unpack_to_dest_mode[kCbPart] = UnpackToDestMode::UnpackToDestFp32;
    }
    ck.config = cc;

    pd.kernels.push_back(std::move(k0));
    pd.kernels.push_back(std::move(k1));
    pd.kernels.push_back(std::move(ck));
    return pd;
}

}  // namespace ttnn::experimental::prim::automatmul::gcb
