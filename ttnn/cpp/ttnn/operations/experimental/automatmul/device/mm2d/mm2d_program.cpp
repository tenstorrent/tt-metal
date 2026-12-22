// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _mm2d.program_2d (strip-layout weight, in1="strips"; out_nt0 / out_Nt_full / w_runs for the fused
// collectives, Mm2dExtra). Argument layouts are the kernels' (tt-metal's 2D matmul kernels
// in automatmul's own copies plus automatmul's in0 / in1 senders); cpp-op/parity checks the descriptors.

#include <cstdlib>
#include "mm2d_program.hpp"

#include <algorithm>
#include <cstdio>
#include <map>

#include <tt_stl/assert.hpp>

#include "../amm_debug.hpp"
#include "../amm_hw.hpp"
#include "../amm_lock_scheme.hpp"
#include "../model/cost_bands.hpp"  // SPM4: door_vcs (the sparse reader's crossing-free request VCs)
#include "../model/cost2d.hpp"      // NAT28 ILS: ils_enabled / ils_cols (the split read's columns, as priced)

namespace ttnn::experimental::prim::automatmul::mm2d {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t NUM_CBS = 64;
constexpr uint32_t SEM_IN0_S = 0, SEM_IN0_R = 1, SEM_IN1_S = 2, SEM_IN1_R = 3;
constexpr uint32_t SEM_SPLIT = 4;  // NWT-3 SPLIT: go (4), slot address (5), done (6)

uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

uint32_t in1_slots(uint32_t num_blocks) { return num_blocks >= 3 ? 3 : std::min<uint32_t>(num_blocks, 2); }

CoreRangeSet crs(std::initializer_list<std::array<int64_t, 4>> rects) {
    std::vector<CoreRange> rs;
    for (const auto& r : rects) {
        if (r[2] >= r[0] && r[3] >= r[1]) {
            rs.emplace_back(
                CoreCoord{static_cast<std::size_t>(r[0]), static_cast<std::size_t>(r[1])},
                CoreCoord{static_cast<std::size_t>(r[2]), static_cast<std::size_t>(r[3])});
        }
    }
    return CoreRangeSet(rs);
}

tt::DataFormat weight_format(WeightDtype d) {
    switch (d) {
        case WeightDtype::BF16: return tt::DataFormat::Float16_b;
        case WeightDtype::BF8: return tt::DataFormat::Bfp8_b;
        case WeightDtype::BF4: return tt::DataFormat::Bfp4_b;
        case WeightDtype::FP32: return tt::DataFormat::Float32;  // NAT-4
    }
    return tt::DataFormat::Invalid;
}

MathFidelity fidelity(Fidelity f) {
    switch (f) {
        case Fidelity::LoFi: return MathFidelity::LoFi;
        case Fidelity::HiFi2: return MathFidelity::HiFi2;
        case Fidelity::HiFi4: return MathFidelity::HiFi4;
    }
    return MathFidelity::LoFi;
}

// (SPM2: tile_h: the CB's tiles are tile_h x 32, tt-metal's tiny tiles, as bands_program.cpp's cb; NAT8: tile_w: 32 x
// tile_w tiles, a 32x16-tile weight's in1 / output / partials CBs)
CBDescriptor cb(uint32_t total, const CoreRangeSet& cores, uint8_t index, tt::DataFormat fmt, uint32_t page,
                std::optional<uint32_t> tile_h = std::nullopt, std::optional<uint32_t> tile_w = std::nullopt) {
    CBDescriptor d;
    d.total_size = total;
    d.core_ranges = cores;
    CBFormatDescriptor f;
    f.buffer_index = index;
    f.data_format = fmt;
    f.page_size = page;
    if (tile_h.has_value() || tile_w.has_value()) {
        f.tile = TileDescriptor(tile_h.value_or(32), tile_w.value_or(32), false);
    }
    d.format_descriptors.push_back(f);
    return d;
}

}  // namespace

// NAT round 3: the batched mode (a weight [B, K, N]). Core i = g s + x (row-major over the grid; s = Nt / pcn column
// parts, g < bg batch groups) computes output columns [x pcn, (x + 1) pcn) of batches [g bq, (g + 1) bq): its own in0
// sender (automatmul's mm2d_in0_sender, SKIP_MCAST: Mt x ibw pages per K block, Mt Kt per batch, one block ahead with
// three slots) and its own in1 sender-writer (SKIP_MCAST, the tile-by-tile read one block ahead, AMM_IN1_PIPE: KtNt
// per batch, bcast_B 0; the output MtNt per batch), mm2d_compute's phase loop over the bq batches (XRS_NPH). No
// multicast, no semaphore traffic.
static uint32_t batched_slots(uint32_t nb, uint32_t q) { return nb * q > 1 ? 3 : 1; }

Mm2dProgram build_batched_program(
    const WeightLayout& w, const Epilogue& epi, const CallIo& io, const std::vector<uint32_t>& w_accessor_ct,
    const Automatmul2DChunk& c) {
    const uint32_t Mt = c.Mt, Kt = w.Kt, NF = w.Nt, pcn = c.pcn, ibw = c.ibw, sh = c.sub_h, sw = c.sub_w;
    const uint32_t q = c.bq, G = c.bg, s = NF / pcn;
    TT_FATAL(!epi.bias && !hw::is_pair(epi.act), "automatmul batched: no fused bias / SwiGLU");
    TT_FATAL(NF % pcn == 0 && pcn % sw == 0 && Mt % sh == 0 && Kt % ibw == 0 && q * G == w.batch,
             "automatmul batched: inconsistent blocking");
    TT_FATAL(s * G <= w.gx * w.gy, "automatmul batched: {} cores > the grid", s * G);
    const uint32_t nb = Kt / ibw, pcm = Mt;
    // NWT-3: the L1 variants (a weight / output in L1 only; DESIGN 2.43 NWT-3)
    const bool w_l1 = w.l1_banks > 0;
    const bool inplace = (c.bl1 & BL1_INPLACE) && w_l1 && w.l1_bps > 0;
    const bool split = (c.bl1 & BL1_SPLIT) && w_l1 && !inplace;
    const bool tt2 = ((c.bl1 & BL1_TT2) || split) && w_l1 && !inplace;
    const bool wflush = (c.bl1 & BL1_WFLUSH) && io.out_l1 && !io.out_sharded;
    // PV: the NoCs swapped (the in0 RISC on NoC0, the in1 RISC on NoC1; still one RISC per NoC). Every read and write of
    // both kernels is addressed for its own noc_index (bank ids, TensorAccessor), so a DRAM activation / output takes
    // the door of the NoC it travels on (KRN's audit reads the NoC from these descriptors)
    const bool n0 = (c.bl1 & BL1_N0) && w_l1;
    const bool col = (c.bl1 & BL1_COL) && w_l1;
    const bool strd = (c.bl1 & BL1_STRIDE) && w_l1 && !col;
    const uint32_t st = std::max<uint32_t>(1u, w.gy / std::max<uint32_t>(1u, (s * G + w.gx - 1) / w.gx));
    if (inplace) {
        TT_FATAL(pcn == NF && q == w.l1_bps && G == w.l1_shard_cores.size() && !w.trb,
                 "automatmul batched: the in-place weight needs pcn = N, its batches per shard and its shard cores");
        TT_FATAL(io.w_buffer != nullptr, "automatmul batched: the in-place weight needs its buffer");
    }
    // NAT-15: both readers one block ahead (three slots) whenever a core has more than one block (K blocks x batches):
    // in0 through the sender's IN0_NSLOT prefetch, in1 through AMM_IN1_PIPE (the next batch's block 0 included).
    // NWT-3 TT2: an L1 weight read as tt-metal's reuse program reads it (two slots, no read-ahead: half the bytes in
    // flight per core on the die's NoC, which the L1-to-L1 stream saturates)
    const uint32_t dbuf = batched_slots(nb, q);
    const uint32_t dbuf1 = tt2 ? std::min<uint32_t>(dbuf, 2) : dbuf;
    // PV2 (DESIGN 2.101, BL1_I0S2): the activation in two slots (read, barrier, push), as tt-metal's reuse reader: one
    // activation block in flight per core (an L1 weight's TT2 / SPLIT / read-ahead pipe)
    const uint32_t dbuf0 = (w_l1 && !inplace && (c.bl1 & BL1_I0S2)) ? std::min<uint32_t>(dbuf, 2) : dbuf;
    const bool l1acc_en = c.l1acc && nb > 2;
    const uint32_t in0_tb = hw::dt_tile_bytes(epi.idt, 32), out_tb = hw::out_tile_bytes(32, epi.odt), in1_tb = w.tb;
    const uint32_t nsw = pcn / sw;
    std::vector<Core> cores;
    for (uint32_t i = 0; i < s * G; ++i) {
        // NWT-3: on the shard cores; L1SAT BL1_COL: column-major; BL1_STRIDE (probe): strided rows
        // (automatmul_program_config.hpp)
        cores.push_back(inplace ? w.l1_shard_cores[i]
                        : col   ? Core{i / w.gy, i % w.gy}
                        : strd  ? Core{i % w.gx, (st * (i / w.gx) + i % w.gx) % w.gy}
                                : Core{i % w.gx, i / w.gx});
    }
    const CoreRangeSet all = hw::rects_crs(cores);
    // in0: automatmul's own sender with SKIP_MCAST and AMM_NOB = bq (block j's rows start j Mt Kt pages on: batch j);
    // interleaved pages by bank, a sharded activation through its TensorAccessor (AMM_IN0_ACC, NAT-13)
    std::vector<uint32_t> in0_ct{1, Kt, ibw, pcm * Kt, ibw, pcm, pcm * ibw, 0, 0, 0, 0, 0, nb, 1, 1, SEM_IN0_S, SEM_IN0_R,
                                 0, 0, Mt * Kt, 1, 1, 0, 0, 0, 1, 0, 0};
    in0_ct.push_back(io.in_l1 ? 0 : 1);  // IN0_DRAM
    if (io.in_sharded) {
        TT_FATAL(!io.a_accessor_ct.empty(), "automatmul batched: a sharded activation needs its accessor args");
        in0_ct.insert(in0_ct.end(), io.a_accessor_ct.begin(), io.a_accessor_ct.end());
    }
    const uint32_t split_ct = in0_ct.size();  // NWT-3 SPLIT: the weight geometry and accessor for the NoC1 RISC
    if (split) {
        const uint32_t sw1 = w.trb ? Kt : 1, sh1 = w.trb ? 1 : NF, nbs1 = w.trb ? ibw : ibw * NF;
        in0_ct.insert(in0_ct.end(), {sh1, sw1, nbs1, Kt * NF, ibw, pcn, w.tb, (w.tb + 63u) & ~63u});
        in0_ct.insert(in0_ct.end(), w_accessor_ct.begin(), w_accessor_ct.end());
    }
    std::vector<uint32_t> in1_ct{1,         NF,        ibw * NF, pcn,      pcn, ibw, pcn * ibw, nb,       1, 1,
                                 SEM_IN1_S, SEM_IN1_R, 0,        0,        Kt * NF, q, 0,  0,         0,  1,
                                 NF,        sw,        sh * NF,  pcn,      pcm * NF, sw, sh, sw * sh, Mt * NF,
                                 0,         0,         0,        0};
    if (w.trb) {
        in1_ct[0] = Kt;
        in1_ct[1] = 1;
        in1_ct[2] = ibw;
    }
    in1_ct.insert(in1_ct.end(), w_accessor_ct.begin(), w_accessor_ct.end());
    in1_ct.insert(in1_ct.end(), {0, 0});
    in1_ct.insert(in1_ct.end(), io.out_accessor_ct.begin(), io.out_accessor_ct.end());
    std::vector<uint32_t> comp_ct{ibw, pcm / sh, pcm * ibw, sh * ibw, nsw, pcn * ibw, pcn, nb, 1,
                                  1,   sh,       sw,        sh * sw,  1,   pcm * pcn, 0,   0,  0};
    using RT = std::map<Core, std::vector<uint32_t>>;
    RT rt0, rt1;
    Mm2dProgram out;
    for (uint32_t i = 0; i < s * G; ++i) {
        const uint32_t x = i % s, g = i / s, b0 = g * q;
        const Core cc = cores[i];
        rt0[cc] = {io.a_addr, b0 * Mt * Kt, 0, 0, 0, 0, q * Mt};
        std::vector<uint32_t> a1{io.w_addr, b0 * Kt * NF + (w.trb ? x * pcn * Kt : x * pcn), 0, 0, 0, 0, 0, io.out_addr,
                                 b0 * Mt * NF + x * pcn};
        if (split) {  // NWT-3: the weight's address and this core's first weight tile for the NoC1 RISC
            rt0[cc].insert(rt0[cc].end(), {io.w_addr, a1[1]});
            out.io_slots.push_back(IoSlot{0, cc, 7, 1, 0});
        }
        a1.insert(a1.end(), {pcn, pcm / sh, sh, 0, nsw, nsw, sw, 0, 0, 0, 0, 1});
        rt1[cc] = a1;
        out.io_slots.push_back(IoSlot{0, cc, 0, 0, 0});
        out.io_slots.push_back(IoSlot{1, cc, 0, 1, a1[1] * 0});
        out.io_slots.push_back(IoSlot{1, cc, 7, 2, 0});
    }
    auto to_rt = [](const RT& m) {
        KernelDescriptor::RuntimeArgs r;
        for (const auto& [cc, v] : m) {
            r.emplace_back(CoreCoord{cc.first, cc.second}, v);
        }
        return r;
    };
    auto dm = [](DataMovementProcessor p, NOC n) { return DataMovementConfigDescriptor{.processor = p, .noc = n}; };
    const std::string kdir = io.kernel_dir;
    auto& pd = out.program;
    {
        KernelDescriptor k;
        k.kernel_source = kdir + "/mm2d_in0_sender.cpp";
        k.core_ranges = all;
        k.compile_time_args = in0_ct;
        k.runtime_args = to_rt(rt0);
        k.defines = {{"SKIP_MCAST", "1"}, {"IN0_NSLOT", std::to_string(dbuf0)}, {"IN0_PFCAP", "32"}, {"IN0_PFMIN", "48"}};
        if (q > 1) {
            k.defines.emplace_back("AMM_NOB", std::to_string(q));  // one M block per batch
            k.defines.emplace_back("AMM_NOBW", "1");
        }
        if (io.in_sharded) {
            k.defines.emplace_back("AMM_IN0_ACC", "1");
        }
        if (split) {
            k.defines.emplace_back("AMM_IN1_SPLIT", "1");
            k.defines.emplace_back("AMM_SPLIT_CT", std::to_string(split_ct));
            k.defines.emplace_back("AMM_IL_SEM", std::to_string(SEM_SPLIT));
        }
        k.named_compile_time_args = {{"cb_in0", 0}, {"cb_in0_sharded", 2}, {"cb_sparsity", 6}, {"num_active", 0}};
        k.config = dm(DataMovementProcessor::RISCV_1, n0 ? NOC::NOC_0 : NOC::NOC_1);
        pd.kernels.push_back(std::move(k));
    }
    {
        KernelDescriptor k;
        k.kernel_source = kdir + "/mm2d_in1_sender_writer.cpp";
        k.core_ranges = all;
        k.compile_time_args = in1_ct;
        k.runtime_args = to_rt(rt1);
        k.defines = {{"SKIP_MCAST", "1"}};
        if (w.trb) {
            k.defines.emplace_back("AMM_IN1_COLREAD", "1");
        }
        // KRN (DESIGN.md 2.41): a DRAM interleaved output's pages go posted, the writer fencing its own
        // (amm_ow_fence.h), as build_mm2d_program (exabox 285792: the launch check refused the acked batched writer,
        // five test_io_batched_weight cases)
        if (!io.out_l1 && !io.out_sharded && out_posted()) {
            k.defines.emplace_back("AMM_OUT_POSTED", "1");
        }
        if (inplace) {
            k.defines.emplace_back("IN1_SHARDED", "1");
            k.defines.emplace_back("AMM_IN1_INPLACE", "1");
        } else if (dbuf1 > 2) {
            k.defines.emplace_back("AMM_IN1_PIPE", "1");
            k.defines.emplace_back("IN1_NSLOT", std::to_string(dbuf1));
        }
        if (split) {
            k.defines.emplace_back("AMM_IN1_SPLIT", "1");
            k.defines.emplace_back("AMM_IL_SEM", std::to_string(SEM_SPLIT));
        }
        if (wflush) {
            k.defines.emplace_back("AMM_OUT_WFLUSH", "1");
        }
        k.named_compile_time_args = {{"cb_in1", 1}, {"cb_bias", 3}, {"cb_out", 4}, {"cb_sparsity", 7}, {"num_active", 0}};
        k.config = dm(DataMovementProcessor::RISCV_0, n0 ? NOC::NOC_1 : NOC::NOC_0);
        pd.kernels.push_back(std::move(k));
    }
    {
        ComputeConfigDescriptor cc;
        cc.math_fidelity = fidelity(w.fidelity);
        cc.fp32_dest_acc_en = true;
        cc.dst_full_sync_en = false;
        cc.math_approx_mode = false;
        cc.unpack_to_dest_mode.assign(NUM_CBS, UnpackToDestMode::Default);
        cc.unpack_to_dest_mode[5] = UnpackToDestMode::UnpackToDestFp32;
        KernelDescriptor k;
        k.kernel_source = kdir + "/mm2d_compute.cpp";
        k.core_ranges = all;
        k.compile_time_args = comp_ct;
        k.defines = {{"FP32_DEST_ACC_EN", "1"}};
        if (l1acc_en) {
            k.defines.emplace_back("PACKER_L1_ACC", "1");
        }
        if (w.tr_tiles()) {  // NWT R2: [N, K] or transposed-tile storage
            k.defines.emplace_back("AMM_IN1_TR", "1");
        } else {
            k.defines.emplace_back("AMM_FAST_MM", "1");
        }
        const auto ad = hw::act_defines(epi.act, 0, epi.odt);
        k.defines.insert(k.defines.end(), ad.begin(), ad.end());
        k.defines.emplace_back("AMM_FASTBLK", "1");
        if (q > 1) {
            k.defines.emplace_back("XRS_NPH", std::to_string(q));  // one phase per batch
        }
        // PV4 (DESIGN 2.104): a core's output block is one subblock (sh = Mt, sw = pcn): it stays in Dst (fp32) across
        // the K blocks (AMM_DSTRES), no partials packed per block, no reload before the last one. The probe hook
        // AMM_DSTRES_OFF=1 (an environment variable, measurement probes only) builds the spill path instead.
        if (nb >= 2 && sh == pcm && nsw == 1 && !std::getenv("AMM_DSTRES_OFF")) {
            k.defines.emplace_back("AMM_DSTRES", "1");
        }
        k.named_compile_time_args = {{"cb_in0", 0},       {"cb_in1", 1}, {"cb_bias", 3},         {"cb_out", 4},
                                     {"cb_intermed0", 5}, {"cb_in0_transposed", 10}, {"bias_ntiles", pcn}};
        k.config = cc;
        pd.kernels.push_back(std::move(k));
    }
    pd.cbs.push_back(cb(pcm * ibw * dbuf0 * in0_tb, all, 0, hw::dt_format(epi.idt), in0_tb));
    if (inplace) {  // NWT-3: the shard itself (every batch of the core), its address patched per call (native_override)
        auto d = cb(q * Kt * NF * in1_tb, all, 1, weight_format(w.wdtype), in1_tb);
        d.buffer = io.w_buffer;
        pd.cbs.push_back(d);
    } else {
        pd.cbs.push_back(cb(pcn * ibw * dbuf1 * in1_tb, all, 1, weight_format(w.wdtype), in1_tb));
    }
    pd.cbs.push_back(cb(pcm * pcn * out_tb, all, 4, hw::dt_format(epi.odt), out_tb));
    pd.cbs.push_back(cb(pcm * pcn * 4096, all, 5, tt::DataFormat::Float32, 4096));
    for (uint32_t i = 0; i < (split ? SEM_SPLIT + 3 : 4); ++i) {  // (NWT-3 SPLIT: + go, slot address, done)
        SemaphoreDescriptor sd;
        sd.id = i;
        sd.core_ranges = all;
        sd.initial_value = 0;
        pd.semaphores.push_back(sd);
    }
    for (const auto& c2 : pd.cbs) {
        out.cb_bytes += c2.total_size;
    }
    out.nbx = s;
    out.nby = G;
    return out;
}

// NWT R1 (DESIGN.md 2.43 R1): sparse_matmul on the batched mode's program shape. Core i = g s + x (s = Nt / pcn column
// parts, G = bg groups): output columns [x pcn, (x + 1) pcn) of the items of rank g (mod G) (kernels/amm_sparse.h). Per
// core: the in0 sender (mm2d_in0_sender, SKIP_MCAST + AMM_SPARSE: the item list from the mask, per item its activation
// row block, NoC1), the in1 reader-writer (amm_sp_in1rw.cpp on RISCV_0 / NoC0: the item list, the item count to the
// compute threads' BRISC mailboxes, each item's expert's weight tiles one block ahead, the output and the zero fill,
// posted DRAM writes with the fence), mm2d_compute with AMM_SPARSE (the phase count from the mailbox). No multicast,
// no semaphore. io: a 0, weight 1, output 2, mask / index 4.
static Mm2dProgram build_sparse_program(
    const WeightLayout& w, const Epilogue& epi, const CallIo& io, const std::vector<uint32_t>& w_accessor_ct,
    const Automatmul2DChunk& c) {
    const AutomatmulSparse& sp = *c.sparse;
    const uint32_t Mt = c.Mt, Kt = w.Kt, NF = w.Nt, pcn = c.pcn, ibw = c.ibw, sh = c.sub_h, sw = c.sub_w;
    const uint32_t G = c.bg, s = NF / pcn, qmax = std::max<uint32_t>(c.bq, 1);
    TT_FATAL(!hw::is_pair(epi.act), "automatmul sparse: no SwiGLU");
    // SPM: the indexed mode's per-group bias (tile row ids[j] per item, read by the in1 reader-writer, popped per phase)
    const bool bias = epi.bias;
    TT_FATAL(!bias || (sp.k && !io.bias_accessor_ct.empty()), "automatmul sparse: a per-group bias in indexed mode only");
    // SPM2: natural or transposed 32x32 tiles (ttr: the compute transposes them back, AMM_IN1_TR); never [N, K] storage
    TT_FATAL(!w.trb, "automatmul sparse: an [E, K, N] weight");
    TT_FATAL(NF % pcn == 0 && pcn % sw == 0 && Mt % sh == 0 && Kt % ibw == 0 && G >= 1,
             "automatmul sparse: inconsistent blocking");
    TT_FATAL(s * G <= w.gx * w.gy, "automatmul sparse: {} cores > the grid", s * G);
    // SPM: a sharded activation is read through its TensorAccessor (AMM_IN0_ACC, as the batched mode's NAT-13); a
    // sharded output through the writer's accessor (SPM2: DRAM-sharded too, its fence banks from the accessor's page
    // map, AMM_OUT_DSH)
    TT_FATAL(!io.in_sharded || !io.a_accessor_ct.empty(), "automatmul sparse: a sharded activation needs its accessor");
    TT_FATAL(!io.sp_accessor_ct.empty(), "automatmul sparse: no mask / index tensor");
    TT_FATAL(sp.T >= 1 && sp.T < 65536 && sp.E >= 1 && (sp.k ? sp.T % sp.k == 0 : sp.T == sp.pages * sp.E),
             "automatmul sparse: item space {} (E {}, k {}, pages {})", sp.T, sp.E, sp.k, sp.pages);
    const uint32_t nb = Kt / ibw, pcm = Mt;
    const uint32_t dbuf = nb * qmax > 1 ? 3 : 1;
    const uint32_t dbuf1 = sp.in1_slots ? sp.in1_slots : sparse_in1_slots(nb * qmax, ibw * pcn);  // SPM2: read-ahead
    // SPM: the resident activation: the in0 CB is the row block (one slot per K block), same-row items replay it
    TT_FATAL(!sp.res || sp.D0 != 1, "automatmul sparse: a resident activation needs items that share a row block");
    const uint32_t dbuf0 = sp.res ? nb : dbuf;
    const bool l1acc_en = c.l1acc && nb > 2;
    // SPM2: th-row activation and output tiles (tt-metal's tiny tiles: io.in_tile_h; the output in th x 32 tiles as
    // tt-metal's sparse factory). CB slots are 64 B-aligned pages (a block-float th-row tile, e.g. bf8 16 x 32 = 544 B,
    // sits at the buffer's aligned page size in DRAM and at the same stride in the CB, as tt-metal's aligned tile size):
    // the readers / writer then move whole aligned pages (AMM_IN0_TB / AMM_OUT_TB)
    const uint32_t th = io.in_tile_h;
    TT_FATAL(th == 1 || th == 2 || th == 4 || th == 8 || th == 16 || th == 32, "automatmul sparse: tile height {}", th);
    // SPM7-T16 (DESIGN §2.87): experts in 32x16 tiles (w.tw 16), as NAT8's 2D program (§2.73): the in1 CB's pages are
    // 32x16 tiles at their DRAM-aligned size (w.tb; the reader steps by it, AMM_IN1_PS), the output / partials / zero /
    // bias CBs [32, 16] tiles (tt-metal's output tile {in0 h, in1 w}), matmul_block (no mm_fast.h row loop)
    const uint32_t tw = w.tw;
    TT_FATAL(tw == 32 || (tw == 16 && th == 32 && !w.tr_tiles()),
             "automatmul sparse: experts in 32x16 tiles take 32-row activation tiles, untransposed");
    const std::optional<uint32_t> tile_w = tw == 32 ? std::nullopt : std::optional<uint32_t>(tw);
    const uint32_t in0_raw = hw::dt_tile_bytes(epi.idt, th), out_raw = hw::out_tile_bytes(th, epi.odt, tw);
    const uint32_t in0_tb = (in0_raw + 63) / 64 * 64, out_tb = (out_raw + 63) / 64 * 64, in1_tb = w.tb;
    const uint32_t part_tb = th * tw * 4;
    const std::optional<uint32_t> tdesc = th == 32 ? std::nullopt : std::optional<uint32_t>(th);
    const uint32_t nsw = pcn / sw;
    // the mask rows at a 64 B stride (DRAM reads land at the source's alignment), then the item lists (amm_sparse.h
    // build_list: slot and aux, 2 B each per item; the in1 reader-writer also the inactive slots), and 64 B of slack for
    // the fence's aligned scratch
    const uint32_t stride = sparse_stride(sp);
    const uint32_t sp_cb0 = sparse_scratch_bytes(sp, false);
    const uint32_t sp_cb1 = sparse_scratch_bytes(sp, true);
    // SPM2: the multicast activation (sp.mc): each group's s column parts on one row segment (gpr groups per row), its
    // first core reads the item's activation blocks and multicasts them to the other s - 1 (mm2d_in0_sender's row
    // multicast, as tt-metal's in0 sender); the receivers run amm_sp_in0r.cpp (the same item list, tt-metal's
    // receiver handshake). Without it core i = g s + x row-major, every core its own reader.
    const bool mc = sp.mc && s > 1;
    const uint32_t gpr = std::max<uint32_t>(1, w.gx / s);
    TT_FATAL(!mc || (s <= w.gx && G <= gpr * w.gy), "automatmul sparse: {} groups of {} on rows of {}", G, s, w.gx);
    std::vector<Core> cores;
    for (uint32_t i = 0; i < s * G; ++i) {
        const uint32_t x = i % s, g = i / s;
        // (mc: the sender, column part 0, at the segment's east end and part x at x0 + s - 1 - x: NoC1 runs west, so
        // each row multicast stays inside its own segment; from the west end it would wrap the row's torus through the
        // other groups' segments: the launch check's K6, a linked multicast holding a link another one reserves)
        cores.push_back(mc ? Core{(g % gpr) * s + (s - 1 - x), g / gpr} : Core{i % w.gx, i / w.gx});
    }
    std::vector<Core> snd_cores, rcv_cores;
    for (uint32_t i = 0; i < s * G; ++i) {
        (!mc || i % s == 0 ? snd_cores : rcv_cores).push_back(cores[i]);
    }
    const CoreRangeSet all = hw::rects_crs(cores);
    // amm_sparse.h build_list's arguments: entries per row (E, or k for the index row), indexed, in0 batch = t
    const std::vector<std::pair<std::string, uint32_t>> sp_named{
        {"sp_T", sp.T},          {"sp_E", sp.k ? sp.k : sp.E},     {"sp_pages", sp.pages},
        {"sp_page_bytes", sp.page_bytes}, {"sp_stride", stride}, {"sp_idx", sp.k ? 1u : 0u},
        {"sp_d0one", sp.D0 == 1 ? 1u : 0u}, {"sp_G", G},        {"sp_cap", sp.cap}};
    // the mask's reads on NoC1 (the in0 sender) are <= 1024 B by amm_sparse.h; under the NoC-split scheme every read
    const std::string sp_rd = LOCK_RD_SPLIT ? "1024" : "16384";
    // in0: as the batched mode's (ct 0-27 tt-metal's layout, IN0_DRAM at 28), then the mask accessor
    std::vector<uint32_t> in0_ct{1, Kt, ibw, pcm * Kt, ibw, pcm, pcm * ibw, 0, 0, 0, 0, 0, nb, 1, 1, SEM_IN0_S, SEM_IN0_R,
                                 mc ? s - 1 : 0, mc ? s - 1 : 0, Mt * Kt, 1, 1, 0, 0, 0, 1, 0, 0};
    in0_ct.push_back(io.in_l1 ? 0 : 1);  // IN0_DRAM
    if (io.in_sharded) {  // SPM: AMM_IN0_ACC's accessor args at ct 29
        in0_ct.insert(in0_ct.end(), io.a_accessor_ct.begin(), io.a_accessor_ct.end());
    }
    const uint32_t sp_acc_off = uint32_t(in0_ct.size());
    in0_ct.insert(in0_ct.end(), io.sp_accessor_ct.begin(), io.sp_accessor_ct.end());
    // in1 reader-writer: the weight, mask and output accessors from ct 0
    std::vector<uint32_t> in1_ct = w_accessor_ct;
    in1_ct.insert(in1_ct.end(), io.sp_accessor_ct.begin(), io.sp_accessor_ct.end());
    in1_ct.insert(in1_ct.end(), io.out_accessor_ct.begin(), io.out_accessor_ct.end());
    if (bias) {  // SPM: the bias accessor after the output's
        in1_ct.insert(in1_ct.end(), io.bias_accessor_ct.begin(), io.bias_accessor_ct.end());
    }
    std::vector<uint32_t> comp_ct{ibw, pcm / sh, pcm * ibw, sh * ibw, nsw, pcn * ibw, pcn, nb, 1,
                                  1,   sh,       sw,        sh * sw,  1,   pcm * pcn, 0,   0,  0};
    using RT = std::map<Core, std::vector<uint32_t>>;
    RT rt0, rt1, rtr;
    Mm2dProgram out;
    // SPM10 (DESIGN 2.93): where the senders or the receivers span several rectangles (several groups a row), one in0
    // kernel for both (mm2d_in0_sender.cpp AMM_SP_ROLE, rt 9 the role), so the program is one kernel group: tt-metal
    // sends each kernel group's binaries once per core range of the group, and the separate receiver kernel
    // (amm_sp_in0r.cpp) split such cores into two groups of 3 rectangles each: kernels started 2.4-2.6 k cycles later
    // (Galaxy 297309), the role removes it (297590: 0.85-0.98 of the split program). With one rectangle each (one group a
    // row) the split program stays (297590: the role 0.99-1.01 there). Debug hook SP_SPLIT_IN0=1: always split (A / B)
    const bool role = mc && debug::get_or("SP_SPLIT_IN0", "0") != "1" &&
                      (hw::rects_crs(snd_cores).ranges().size() > 1 || hw::rects_crs(rcv_cores).ranges().size() > 1);
    for (uint32_t i = 0; i < s * G; ++i) {
        const uint32_t x = i % s, g = i / s;
        const Core cc = cores[i];
        if (mc && x > 0 && role) {  // SPM10: a receiver in the in0 kernel: rt 2 / 3 its sender, 7 / 8 the mask and group
            const Core sc = cores[i - x];
            const auto& v = w.co.at({sc.first, sc.second});
            rt0[cc] = {0, 0, v[0], v[1], 0, 0, 0, io.sp_addr, g, 1};
            out.io_slots.push_back(IoSlot{0, cc, 7, 4, 0});
        } else if (mc && x > 0) {  // SPM2: a receiver: its group's sender (NoC coordinates), the mask, the group
            const Core sc = cores[i - x];
            const auto& v = w.co.at({sc.first, sc.second});
            rtr[cc] = {v[0], v[1], io.sp_addr, g};
            out.io_slots.push_back(IoSlot{3, cc, 2, 4, 0});
        } else {
            uint32_t r[4] = {0, 0, 0, 0};
            if (mc) {  // the receivers' row segment on NoC1: from its east end (part 1) to its west end (part s - 1)
                const Core e0 = cores[i + 1], e1 = cores[i + s - 1];
                const auto& ve = w.co.at({e0.first, e0.second});
                const auto& vb = w.co.at({e1.first, e1.second});
                r[0] = ve[0];
                r[1] = ve[1];
                r[2] = vb[0];
                r[3] = vb[1];
            }
            rt0[cc] = {io.a_addr, 0, r[0], r[1], r[2], r[3], Mt, io.sp_addr, g};
            if (role) {
                rt0[cc].push_back(0);  // SPM10: the sender's role
            }
            out.io_slots.push_back(IoSlot{0, cc, 0, 0, 0});
            out.io_slots.push_back(IoSlot{0, cc, 7, 4, 0});
        }
        rt1[cc] = {io.w_addr, x * pcn, io.out_addr, x * pcn, io.sp_addr, g};
        if (bias) {
            rt1[cc].push_back(io.bias_addr);
            out.io_slots.push_back(IoSlot{1, cc, 6, 3, 0});
        }
        out.io_slots.push_back(IoSlot{1, cc, 0, 1, 0});
        out.io_slots.push_back(IoSlot{1, cc, 2, 2, 0});
        out.io_slots.push_back(IoSlot{1, cc, 4, 4, 0});
    }
    auto to_rt = [](const RT& m) {
        KernelDescriptor::RuntimeArgs r;
        for (const auto& [cc, v] : m) {
            r.emplace_back(CoreCoord{cc.first, cc.second}, v);
        }
        return r;
    };
    auto dm = [](DataMovementProcessor p, NOC n) { return DataMovementConfigDescriptor{.processor = p, .noc = n}; };
    const std::string kdir = io.kernel_dir;
    auto& pd = out.program;
    {
        KernelDescriptor k;
        k.kernel_source = kdir + "/mm2d_in0_sender.cpp";
        k.core_ranges = role ? all : hw::rects_crs(snd_cores);
        k.compile_time_args = in0_ct;
        k.runtime_args = to_rt(rt0);
        k.defines = {{"IN0_NSLOT", std::to_string(dbuf0)}, {"IN0_PFCAP", "32"}, {"IN0_PFMIN", "48"},
                     {"AMM_SPARSE", "1"}, {"AMM_SP_ACC_OFF", std::to_string(sp_acc_off)}, {"AMM_SP_RD_MAX", sp_rd}};
        if (role) {
            k.defines.emplace_back("AMM_SP_ROLE", "1");
        }
        if (!mc) {
            k.defines.emplace(k.defines.begin(), "SKIP_MCAST", "1");
        }
        if (sp.res) {
            k.defines.emplace_back("AMM_SP_RES", "1");
        }
        if (LOCK_RD_SPLIT) {
            k.defines.emplace_back("AMM_RD1", "1");
        }
        if (io.in_sharded) {
            k.defines.emplace_back("AMM_IN0_ACC", "1");
        }
        if (in0_tb != in0_raw) {  // SPM2: block-float tiny tiles: whole 64 B-aligned pages
            k.defines.emplace_back("AMM_IN0_TB", std::to_string(in0_tb));
        }
        k.named_compile_time_args = {{"cb_in0", 0}, {"cb_in0_sharded", 2}, {"cb_sparsity", 6}, {"num_active", 0}};
        k.named_compile_time_args.insert(k.named_compile_time_args.end(), sp_named.begin(), sp_named.end());
        k.config = dm(DataMovementProcessor::RISCV_1, NOC::NOC_1);
        pd.kernels.push_back(std::move(k));
    }
    {
        KernelDescriptor k;
        k.kernel_source = kdir + "/amm_sp_in1rw.cpp";
        k.core_ranges = all;
        k.compile_time_args = in1_ct;
        k.runtime_args = to_rt(rt1);
        k.defines = {{"AMM_SP_RD_MAX", sp_rd}};
        if (bias) {
            k.defines.emplace_back("AMM_SP_BIAS", "1");
        }
        if (!io.out_l1 && out_posted()) {  // KRN: posted DRAM output pages, the writer's own fence
            k.defines.emplace_back("AMM_OUT_POSTED", "1");
            if (io.out_sharded) {  // SPM2: a DRAM-sharded output: each page's bank from the accessor's page map
                k.defines.emplace_back("AMM_OUT_DSH", "1");
            }
        }
        if (out_tb != out_raw) {  // SPM2: block-float tiny output tiles: whole 64 B-aligned pages
            k.defines.emplace_back("AMM_OUT_TB", std::to_string(out_tb));
        }
        if (tw != 32) {  // SPM7-T16: the in1 CB's page (a 32x16 tile's DRAM-aligned bytes: bf8 576, bf4 320)
            k.defines.emplace_back("AMM_IN1_PS", std::to_string(in1_tb));
        }
        if (sp.frd && w.l1_banks == 0 && w.bpb == 0 && in1_tb % 64 == 0) {
            // SPM4: grouped stateful weight reads (amm_sp_in1rw read_blk): the interleaved pages' bank stride
            k.defines.emplace_back("AMM_SP_FASTRD", std::to_string(in1_tb));
        }
        if (sp.vc && w.l1_banks == 0 && w.bpb == 0) {
            // SPM4: a DRAM-interleaved weight's reads (page t in bank t % 8) on static request VCs per bank: vc 1 bank & 3,
            // as the strips (mode1d strip_vcmap); vc 2 crossing-free over this program's own (core, bank) request routes
            // on NoC0 (cost_bands door_vcs = noc::assign_vcs, as R2D's 2D_I1VC): requests queued for one door no longer
            // hold the other doors' requests on one VC
            uint32_t vcmap = 0;
            std::map<uint32_t, uint32_t> dv;
            if (sp.vc >= 2) {
                std::vector<std::pair<Core, uint32_t>> rd;
                for (uint32_t i = 0; i < s * G; ++i) {
                    const uint32_t x = i % s;
                    bool seen[8] = {false, false, false, false, false, false, false, false};
                    for (uint32_t kk = 0; kk < 8 && kk < Kt; ++kk) {
                        for (uint32_t ww = 0; ww < pcn; ++ww) {
                            seen[(kk * w.Nt + x * pcn + ww) % 8] = true;
                        }
                    }
                    for (uint32_t b = 0; b < 8; ++b) {
                        if (seen[b]) {
                            rd.emplace_back(cores[i], b);
                        }
                    }
                }
                dv = cost::door_vcs(w, rd, 0);
            }
            for (uint32_t b = 0; b < 8; ++b) {
                const auto it = dv.find(b);
                vcmap += (sp.vc >= 2 ? (it != dv.end() ? it->second : 1u) : (b & 3)) << (2 * b);
            }
            k.defines.emplace_back("AMM_SP_VCMAP", std::to_string(vcmap));
        }
        k.named_compile_time_args = {{"Kt", Kt},          {"NF", NF},           {"Mt", Mt},
                                     {"ibw", ibw},        {"pcn", pcn},         {"sh", sh},
                                     {"sw", sw},          {"in1_nslot", dbuf1},  {"w_experts", w.batch},
                                     {"sp_zero", sp.zero_fill ? 1u : 0u},     {"cb_in1", 1},
                                     {"cb_out", 4},       {"cb_sparsity", 7},   {"cb_zero", 8},
                                     {"cb_bias", 3}};
        k.named_compile_time_args.insert(k.named_compile_time_args.end(), sp_named.begin(), sp_named.end());
        k.config = dm(DataMovementProcessor::RISCV_0, NOC::NOC_0);
        pd.kernels.push_back(std::move(k));
    }
    {
        ComputeConfigDescriptor cc;
        cc.math_fidelity = fidelity(w.fidelity);
        cc.fp32_dest_acc_en = true;
        cc.dst_full_sync_en = false;
        cc.math_approx_mode = false;
        cc.unpack_to_dest_mode.assign(NUM_CBS, UnpackToDestMode::Default);
        cc.unpack_to_dest_mode[5] = UnpackToDestMode::UnpackToDestFp32;
        KernelDescriptor k;
        k.kernel_source = kdir + "/mm2d_compute.cpp";
        k.core_ranges = all;
        k.compile_time_args = comp_ct;
        k.defines = {{"FP32_DEST_ACC_EN", "1"}, {"AMM_SPARSE", "1"}, {"AMM_FASTBLK", "1"}};
        if (w.tr_tiles()) {  // SPM2: transposed-tile experts: matmul_block transposes each in1 tile (no row loop)
            k.defines.emplace_back("AMM_IN1_TR", "1");
        } else if (th == 32 && tw == 32) {  // the row loop (mm_fast.h) takes 32-row activation tiles only
            // (hw::fast_mm_defines), and 32x32 weight tiles (SPM7-T16: 32x16 runs matmul_block, the LLK's in1 32x16 MOP)
            k.defines.emplace_back("AMM_FAST_MM", "1");
        }
        if (bias) {  // SPM: the bias pass (scratch CB 9), its bias popped per phase (one bias row per item)
            k.defines.emplace_back("AMM_BIAS", "9");
            k.defines.emplace_back("AMM_BIAS_PH", "1");
        }
        if (l1acc_en) {
            k.defines.emplace_back("PACKER_L1_ACC", "1");
        }
        const auto ad = hw::act_defines(epi.act, 0, epi.odt);
        k.defines.insert(k.defines.end(), ad.begin(), ad.end());
        k.named_compile_time_args = {{"cb_in0", 0},       {"cb_in1", 1}, {"cb_bias", 3},         {"cb_out", 4},
                                     {"cb_intermed0", 5}, {"cb_in0_transposed", 10}, {"bias_ntiles", pcn}};
        k.config = cc;
        pd.kernels.push_back(std::move(k));
    }
    if (mc && !role) {  // SPM2: the receivers (kernel 3): the item list, then tt-metal's in0 receiver handshake per block
        KernelDescriptor k;
        k.kernel_source = kdir + "/amm_sp_in0r.cpp";
        k.core_ranges = hw::rects_crs(rcv_cores);
        k.compile_time_args = {pcm * ibw, nb, SEM_IN0_S, SEM_IN0_R};
        k.compile_time_args.insert(k.compile_time_args.end(), io.sp_accessor_ct.begin(), io.sp_accessor_ct.end());
        k.runtime_args = to_rt(rtr);
        k.defines = {{"AMM_SP_RD_MAX", sp_rd}};
        if (sp.res) {
            k.defines.emplace_back("AMM_SP_RES", "1");
        }
        if (LOCK_RD_SPLIT) {
            k.defines.emplace_back("AMM_RD1", "1");
        }
        k.named_compile_time_args = {{"cb_in0", 0}, {"cb_sparsity", 6}};
        k.named_compile_time_args.insert(k.named_compile_time_args.end(), sp_named.begin(), sp_named.end());
        k.config = dm(DataMovementProcessor::RISCV_1, NOC::NOC_1);
        pd.kernels.push_back(std::move(k));
    }
    if (mc) {
        for (uint32_t i = 0; i < 2; ++i) {  // SEM_IN0_S (0), SEM_IN0_R (1)
            SemaphoreDescriptor sd;
            sd.id = i;
            sd.core_ranges = all;
            sd.initial_value = 0;
            pd.semaphores.push_back(sd);
        }
    }
    pd.cbs.push_back(cb(pcm * ibw * dbuf0 * in0_tb, all, 0, hw::dt_format(epi.idt), in0_tb, tdesc));
    pd.cbs.push_back(cb(pcn * ibw * dbuf1 * in1_tb, all, 1, weight_format(w.wdtype), in1_tb, std::nullopt, tile_w));
    pd.cbs.push_back(cb(pcm * pcn * out_tb, all, 4, hw::dt_format(epi.odt), out_tb, tdesc, tile_w));
    pd.cbs.push_back(cb(pcm * pcn * part_tb, all, 5, tt::DataFormat::Float32, part_tb, tdesc, tile_w));
    pd.cbs.push_back(cb(sp_cb0, all, 6, tt::DataFormat::UInt32, sp_cb0));
    pd.cbs.push_back(cb(sp_cb1, all, 7, tt::DataFormat::UInt32, sp_cb1));
    if (sp.zero_fill) {
        pd.cbs.push_back(cb(out_tb, all, 8, hw::dt_format(epi.odt), out_tb, tdesc, tile_w));
    }
    if (bias) {  // SPM: two items' bias rows (the next item's read while this one's is in use), the pass's fp32 scratch
        // (SPM7-T16: in [32, tw] tiles, the bias tensor's, as NAT8's 2D bias)
        const uint32_t btb = hw::dt_tile_bytes(epi.bdt, 32) * tw / 32;
        pd.cbs.push_back(cb(2 * pcn * btb, all, 3, hw::dt_format(epi.bdt), btb, std::nullopt, tile_w));
        // (SPM4, F18: the bias pass's fp32 scratch in the partials' th x 32 tiles; the bias tiles stay 32 x 32 and
        // add_tiles_bcast_rows broadcasts their row 0 over the th rows, as tt-metal's sparse factory does)
        pd.cbs.push_back(cb(sh * sw * part_tb, all, 9, tt::DataFormat::Float32, part_tb, tdesc, tile_w));
    }
    for (const auto& c2 : pd.cbs) {
        out.cb_bytes += c2.total_size;
    }
    out.nbx = s;
    out.nby = G;
    return out;
}

Mm2dProgram build_mm2d_program(
    const WeightLayout& w,
    const Epilogue& epi,
    const CallIo& io,
    const std::vector<uint32_t>& w_accessor_ct,
    const Automatmul2DChunk& c,
    const Mm2dExtra& extra) {
    if (c.sparse.has_value()) {  // NWT R1: sparse_matmul
        return build_sparse_program(w, epi, io, w_accessor_ct, c);
    }
    if (c.bq) {  // NAT round 3: the batched mode
        return build_batched_program(w, epi, io, w_accessor_ct, c);
    }
    const uint32_t Mt = c.Mt, Kt = w.Kt, Nt = c.Nt, nt0 = c.nt0, mt0 = c.mt0, NF = w.Nt;
    const uint32_t ibw = c.ibw, sh = c.sub_h, sw = c.sub_w, pcm = c.pcm, pcn = c.pcn, rem = c.rem;
    TT_FATAL(
        Kt % ibw == 0 && pcm % sh == 0 && (rem ? (pcn % sw == rem && sh == 1) : pcn % sw == 0),
        "automatmul 2D: inconsistent blocking (Kt={}, ibw={}, pcm={}, sh={}, pcn={}, sw={}, rem={})", Kt, ibw, pcm, sh,
        pcn, sw, rem);
    const uint32_t nsw = cdiv(pcn, sw);
    // NAT: a sharded input is read only through the tt in0 sender's TensorAccessor (automatmul's sender walks the
    // interleaved banks); a sharded output only through the writers' TensorAccessor (all 2D writers)
    // (GCL4: a two-tensor input reads a sharded part through automatmul's sender's accessors, AMM_IN0_ACC)
    TT_FATAL(!io.in_sharded || !c.in0_amm || (epi.kspl && io.kspl_acc),
             "automatmul 2D: a sharded input needs the tt in0 sender");
    // NAT: a fused bias (tt-metal's FUSE_BIAS data movement in the in1 kernels: the sender reads the block's pcn bias
    // tiles after the K loop and multicasts them like an in1 block; mm2d_compute adds them per subblock of the last K
    // block). One output block per core, no SwiGLU. An in-place interleaved weight's permuted columns (AMM_OUT_PERM_WB)
    // read their bias tiles through the same permutation (the sender's bias page id).
    const bool bias = epi.bias;
    constexpr uint32_t CB_BIAS = 3, CB_BTMP = 8;
    const bool pair = hw::is_pair(epi.act);
    TT_FATAL(!pair || (pcn % 2 == 0 && sw % 2 == 0 && nt0 % 2 == 0 && Nt % 2 == 0 && NF % 2 == 0), "automatmul 2D: "
             "SwiGLU needs even blocks");
    const uint32_t q = pair ? 2 : 1;
    const bool tr = c.tr;
    const uint32_t nob = std::max<uint32_t>(1, c.nob);
    const uint32_t nobw = std::max<uint32_t>(1, c.nobw);
    const uint32_t nobt = nob * nobw;  // output blocks per core (M x N)
    const uint32_t nbx = cdiv(Nt, pcn * nobw), nby = cdiv(Mt, pcm * nob);
    TT_FATAL(tr ? (nby <= w.gx && nbx <= w.gy) : (nbx <= w.gx && nby <= w.gy), "automatmul 2D: grid {}x{} does not fit",
             nbx, nby);
    const uint32_t num_blocks = Kt / ibw;
    // (GCL4 F22: a bias with SwiGLU, added before the fold; debug hook SWIGLU_BIAS=0: refused)
    TT_FATAL(!bias || (nobt == 1 && (!pair || debug::get_or("SWIGLU_BIAS", "") != "0")),
             "automatmul 2D: a fused bias needs one output block per core and no SwiGLU");
    // GCL5 (C9, DESIGN.md 2.76): the fused addcmul (amm_tern.h): automatmul's in0 sender (its in0 RISC reads the
    // operands), one output block per core, no activation (tt-metal refuses one with the ternary), DRAM / L1 operands
    // through their accessors
    const bool tern = epi.tern;
    TT_FATAL(!tern || (nobt == 1 && !epi.act.has_value() && c.in0_amm && !epi.tra),
             "automatmul 2D: a fused addcmul needs one output block per core, no activation and automatmul's in0 "
             "sender");
    constexpr uint32_t CB_TA = 14, CB_TB = 15;
    const bool l1acc_en = c.l1acc && num_blocks > 2;
    TT_FATAL(nobt == 1 || (c.in0_amm && num_blocks >= 3 && (nby >= 2 || nob == 1) && l1acc_en),
             "automatmul 2D: nob {} / nobw {} need the amm in0 sender, >= 3 K blocks, >= 2 grid rows and L1 "
             "accumulation", nob, nobw);
    const bool d32 = hw::dst_fp32(w.dst_fp32, epi.fp32_out());  // ISR-7
    // NAT8 (DESIGN §2.73): a 32x16-tile weight (w.tw 16): its in1 CB pages are 32x16 tiles (DRAM-aligned, w.tb), the
    // output and partials CBs [32, 16] tiles (tt-metal's output / interm0 tile [in0 h, in1 w]); the compute runs
    // matmul_block (the LLK's in1 32x16 MOP; no mm_fast.h row loop), so whole subblocks; tile-by-tile reads only
    const uint32_t tw = w.tw;
    TT_FATAL(tw == 32 || (tw == 16 && w.il && !pair && !w.tr_tiles() && !rem && !c.natw && !c.read_ahead),
             "automatmul 2D: a 32x16-tile weight is read tile by tile, without SwiGLU, transposed tiles, a remainder "
             "subblock or the read-ahead sender");
    const std::optional<uint32_t> tile_w = tw == 32 ? std::nullopt : std::optional<uint32_t>(tw);
    const uint32_t in0_tb = hw::dt_tile_bytes(epi.idt, 32), out_tb = hw::out_tile_bytes(32, epi.odt, tw),
                   int_tb = hw::part_tile_bytes(32, d32) * tw / 32;
    const uint32_t in1_tb = w.tb;
    TT_FATAL(in1_tb % 64 == 0, "automatmul 2D: tile size not DRAM aligned");
    const uint32_t dbuf = num_blocks > 1 ? 2 : 1;
    const uint32_t nslot1 = c.read_ahead ? in1_slots(num_blocks) : dbuf;
    uint32_t nslot0 = c.in0_amm ? in1_slots(num_blocks) : dbuf;
    // (NAT: the bias and the bias pass's CBs; NAT8: in [32, tw] tiles)
    const uint32_t bias_cb_b = bias ? (pcn * hw::dt_tile_bytes(epi.bdt, 32) + sh * sw * 4096) * tw / 32 : 0;
    // GCL5 (C9): the operands' CBs (the whole block of a; b's block or row) and the scratch (shared with the bias pass)
    const uint32_t ta_tb = hw::dt_tile_bytes(epi.tadt, 32), tb_tb = hw::dt_tile_bytes(epi.tbdt, 32);
    const uint32_t tb_tiles = epi.tern_brow ? pcn : pcm * pcn;
    const uint32_t tern_cb_b = tern ? pcm * pcn * ta_tb + tb_tiles * tb_tb + (bias ? 0 : sh * sw * 4096) : 0;
    // NAT22-2 (DESIGN.md 2.99): a row-major output's CB 4 subblock row beside CB_RM (cost2d Cfg::rm_cb)
    const uint32_t rm_cb_b = epi.rm ? sh * (nsw * sw / q) * out_tb : 0;
    if (nslot0 > dbuf && (pcm * ibw * nslot0 * in0_tb + pcn * ibw * nslot1 * in1_tb + pcm * pcn * (out_tb / q + 4096 * tw / 32) +
                              pcm * (nsw * sw - pcn) * (out_tb / q) + bias_cb_b + tern_cb_b + rm_cb_b >
                          c.cb_budget)) {  // + the output CB's padded slots (VOC) (NAT8: cost2d out_l1's partials tile)
        nslot0 = dbuf;
    }
    auto noc0 = [&](uint32_t x, uint32_t y) {
        const auto& v = w.co.at({x, y});
        return std::array<uint32_t, 2>{v[0], v[1]};
    };

    const int64_t xe = nbx - 1, ye = nby - 1;
    const bool split_half = nbx > 2 && nby > 1;
    const int64_t half = split_half ? 0 : static_cast<int64_t>(nbx) - 1;
    const uint32_t sx = 0;
    // the physical core of block (x, y): transposed, (y, x)
    auto P = [&](uint32_t x, uint32_t y) { return tr ? Core{y, x} : Core{x, y}; };
    CoreRangeSet all_cores, in1_sender, in0_sender, in0_recv, in1_recv;
    std::optional<CoreRangeSet> other;
    if (tr) {
        all_cores = crs({{0, 0, ye, xe}});
        in0_sender = crs({{0, 0, ye, 0}});
        in1_sender = crs({{0, 0, 0, xe}});
        in1_recv = crs({{1, 0, ye, xe}});
        in0_recv = crs({{0, 1, ye, xe}});
    } else {
        all_cores = crs({{0, 0, xe, ye}});
        in1_sender = crs({{0, 0, xe, 0}});
        in0_sender = crs({{0, 0, 0, ye}});
        in0_recv = crs({{1, 0, xe, 0}, {1, 1, half, ye}});
        in1_recv = crs({{0, 1, 0, ye}, {1, 1, half, ye}});
        if (split_half) {
            other = crs({{half + 1, 1, xe, ye}});
        }
    }
    auto w0 = [&](int64_t x) { return tr || x <= half; };

    // rows of a last-grid-row core (nob blocks of pcm rows each, the last partial) and its blocks inside the tensor
    const uint32_t rows_last = Mt - (nby - 1) * nob * pcm;
    const uint32_t valid_last = cdiv(rows_last, pcm);
    const uint32_t last_pcm = rows_last - (valid_last - 1) * pcm;
    // columns of a last-grid-column core (nobw blocks of pcn, the last partial) and its blocks inside the tensor
    const uint32_t cols_last = Nt - (nbx - 1) * nobw * pcn;
    const uint32_t validw_last = cdiv(cols_last, pcn);
    const uint32_t last_pcn = cols_last - (validw_last - 1) * pcn;
    const uint32_t last_bh = last_pcm, last_bw = last_pcn;
    const uint32_t last_nz_sb_h = cdiv(last_bh, sh), last_nz_sb_w = cdiv(last_bw, sw);
    const uint32_t last_sb_h = last_bh % sh ? last_bh % sh : sh;
    const uint32_t last_sb_w = last_bw % sw ? last_bw % sw : sw;
    const uint32_t skip_sub_addr = out_tb * (sw - last_sb_w) / q;
    const uint32_t skip_w = (sw * sh) * (nsw - last_nz_sb_w) / q;
    const uint32_t skip_h = (pcm / sh - last_nz_sb_h) * (pcn * sh) / q;
    // GCL4 (C8): output chunks of och tiles, each its own tensor (io_of_chunk): one output block per
    // core no wider than a chunk, so it reaches at most two; the writers' row width is the chunk's, their output address
    // and start tile the block's first chunk's, the next chunk's address their last runtime arg (amm_och.h)
    const uint32_t och = epi.ochunk;
    TT_FATAL(!och || (!pair && !extra.out_nt0 && !extra.out_Nt_full && extra.w_runs.empty() && !c.bq &&
                      c.nob <= 1 && c.nobw <= 1 && pcn <= och && NF % och == 0 && NF / och <= kMaxOutChunks &&
                      (!w.out_perm || c.natw)),
             "automatmul 2D: output chunks of {} tiles need one output block per core no wider than a chunk (pcn {}), "
             "no SwiGLU, natural output columns", och, pcn);
    const uint32_t NFo = och ? och : extra.out_Nt_full.value_or(NF) / q, swo = sw / q, pcno = pcn / q;
    const uint32_t pcno_cb = nsw * sw / q;
    const std::array<uint32_t, 5> rem_wb = rem ? std::array<uint32_t, 5>{nsw, nsw, rem / q, out_tb * (sw - rem) / q, 0}
                                               : std::array<uint32_t, 5>{pcn / sw, pcn / sw, swo, 0, 0};
    const uint32_t ont0 = extra.out_nt0.value_or(nt0);

    std::vector<uint32_t> in0_s_ct{1, Kt, ibw, pcm * Kt, ibw, pcm, pcm * ibw, 0, 0, 0, 0, 0, num_blocks, 1,
                                   1, SEM_IN0_S, SEM_IN0_R, nbx - 1, nbx - 1, Mt * Kt, 1, 1, 0, 0, 0, 1, 0, 0};
    // NAT-4 transpose_a: the activation is [K, M] (MtF tile columns): tile (m, k) is page k MtF + m; the tt sender's
    // strides (along K, along M, next K block, next M block) swap, compute transposes the tiles (AMM_IN0_TR)
    const bool tra = epi.tra;
    const uint32_t MtF = cdiv(io.M, 32);
    TT_FATAL(!tra || (!c.in0_amm && !io.in_sharded), "automatmul 2D: transpose_a needs the tt in0 sender on an interleaved input");
    if (tra) {
        in0_s_ct[0] = MtF;
        in0_s_ct[1] = 1;
        in0_s_ct[2] = ibw * MtF;
        in0_s_ct[3] = pcm;
    }
    // NAT5 in0_column_offset: a is [.., M, ktf tiles]: tile (m, k) is page m ktf + koff + k (both in0 senders' row
    // stride, compile arg 1; the tt sender's next row block / batch stride; the start tile below)
    const uint32_t ktf = epi.ktf ? epi.ktf : Kt, koff = epi.ktf ? epi.koff : 0;
    TT_FATAL(!epi.ktf || (!io.in_sharded && !tra && koff + Kt <= ktf),
             "automatmul 2D: in0_column_offset needs an interleaved input");
    if (epi.ktf) {
        in0_s_ct[1] = ktf;
        in0_s_ct[3] = pcm * ktf;
        in0_s_ct[19] = Mt * ktf;
    }
    // GCL4 (two-tensor input): a is the K prefix [.., M, kspl tiles] and io kIoKspl the K suffix [.., M, Kt - kspl tiles]
    // (tt-metal's two-tensor reduce-scatter x): automatmul's in0 sender reads K block k from the prefix (row stride
    // kspl) or the suffix (row stride Kt - kspl), each block inside one tensor (AMM_IN0_KSPL; runtime args 8 / 9: the
    // suffix's address and the core's first row). Both interleaved in one buffer type: by bank; otherwise (a sharded
    // part, L1 or DRAM, or two buffer types: io.kspl_acc) each through its own TensorAccessor (AMM_IN0_ACC: the
    // prefix's args at ct 29, the suffix's after them)
    const uint32_t kspl = epi.kspl;
    TT_FATAL(!kspl || (c.in0_amm && (!io.in_sharded || io.kspl_acc) && !tra && !epi.ktf && kspl < Kt &&
                       kspl % ibw == 0 && !c.bq),
             "automatmul 2D: a two-tensor input needs automatmul's in0 sender on interleaved inputs, no transpose_a or "
             "in0_column_offset, and K blocks inside one tensor (kspl {}, ibw {}, Kt {})", kspl, ibw, Kt);
    std::vector<uint32_t> in0_s_ct_full = in0_s_ct;
    in0_s_ct_full.insert(in0_s_ct_full.end(), io.a_accessor_ct.begin(), io.a_accessor_ct.end());
    in0_s_ct_full.insert(in0_s_ct_full.end(), {0, 0, 0});
    std::vector<uint32_t> in1_s_ct{1,      NF,      ibw * NF, pcn,      pcn, ibw,  pcn * ibw, num_blocks, nobw,  nob,
                                   SEM_IN1_S, SEM_IN1_R, nby - 1, nby - 1, Kt * NF, 1, 1, 0, 0, 1,
                                   NFo,    swo,     sh * NFo, pcno,     pcm * NFo, swo, sh, swo * sh, Mt * NFo,
                                   0,      0,       0,        0};
    in1_s_ct.insert(in1_s_ct.end(), w_accessor_ct.begin(), w_accessor_ct.end());
    in1_s_ct.insert(in1_s_ct.end(), {0, 0});
    in1_s_ct.insert(in1_s_ct.end(), io.out_accessor_ct.begin(), io.out_accessor_ct.end());
    if (bias) {  // FUSE_BIAS: the bias tile stride along N (compile-time arg 29), then its accessor after the output's
        in1_s_ct[29] = 1;
        in1_s_ct.insert(in1_s_ct.end(), io.bias_accessor_ct.begin(), io.bias_accessor_ct.end());
    }
    const std::vector<uint32_t> in0_r_ct{ibw * pcm, num_blocks, nobw, nob, SEM_IN0_S, SEM_IN0_R, 1, 0};
    std::vector<uint32_t> in1_r_ct{pcn * ibw, num_blocks, nobw,   nob,  SEM_IN1_S, SEM_IN1_R, 1,        1,    NFo, swo,
                                   sh * NFo,  pcno,       pcm * NFo, swo, sh,  swo * sh,  Mt * NFo, 0,    0};
    if (bias) {
        in1_r_ct[17] = pcn;  // FUSE_BIAS: the bias block's tiles
    }
    in1_r_ct.insert(in1_r_ct.end(), io.out_accessor_ct.begin(), io.out_accessor_ct.end());
    std::vector<uint32_t> comp_ct{ibw, pcm / sh, pcm * ibw, sh * ibw, pcn / sw, pcn * ibw, pcn, num_blocks, 1,
                                  1,   sh,       sw,        sh * sw,  1,        pcm * pcn, 0,   0,   0};
    comp_ct[4] = nsw;

    hw::Defines in0_s_def;
    if (!in0_recv.num_cores()) {
        in0_s_def.emplace_back("SKIP_MCAST", "1");
    }
    hw::Defines in1_s_def;
    if (!in1_recv.num_cores()) {
        in1_s_def.emplace_back("SKIP_MCAST", "1");
    }
    // NAT: a weight read tile by tile (w.il: interleaved with ceil(N / 32) % 8 != 0, or [N, K]) takes the kernel's
    // stock TensorAccessor read (tt-metal's): no strips, natural column order; [N, K] with swapped tile strides.
    // R2D (DESIGN 2.49): c.natw reads an in-place interleaved weight (out_perm) the same way, so the output columns
    // are natural (no AMM_OUT_PERM_WB): the buffer is tt-metal's interleaved one, which the accessor addresses as is
    TT_FATAL(!c.natw || (w.out_perm && !w.il && !w.trb && !c.read_ahead && !c.bq),
             "automatmul 2D: natural-order reads need an in-place interleaved weight and no read-ahead");
    const bool natw = c.natw;
    const bool il = w.il || natw;
    if (!il) {
        in1_s_def.emplace_back("IN1_STRIPS", "1");
    } else if (w.trb) {
        in1_s_def.emplace_back("AMM_IN1_COLREAD", "1");  // [N, K]: column-major tile order (consecutive banks)
        in1_s_ct[0] = Kt;   // stride along N
        in1_s_ct[1] = 1;    // stride along K
        in1_s_ct[2] = ibw;  // next K block
    }
    // NAT28 ILS (DESIGN.md 2.112, cost2d.hpp ils_cols): the natural-order DRAM weight read split by block columns between
    // each in1 sender core's two RISCs (RISCV_0 [0, r) or on the corner [0, c); RISCV_1 the rest on the other NoC: the
    // grid-row-0 in0 receivers run in0r_ils.cpp, the corner's in0 sender mm2d_in0_sender.cpp AMM_ILS), ILNOC1's
    // handshake on semaphores SEM_SPLIT.. (go, slot address, done). The priced condition (cost2d ils_on): il, not [N, K],
    // a DRAM weight, one output block per core, automatmul's in0 sender, no fused addcmul, pcn >= 2, no fabric bit, a
    // posted program whose DRAM output is posted. Debug hook 2D_ILS=0: off (the head's program exactly)
    const bool ils = cost2d::ils_enabled() && il && !w.trb && w.l1_banks == 0 && nobt == 1 && c.in0_amm && !tern &&
                     pcn >= 2 && !fabric_bit() && extra.posted && !extra.collective && (io.out_l1 || out_posted());
    const cost2d::IlsCols ilc = ils ? cost2d::ils_cols(pcn, ibw, pcm, nbx) : cost2d::IlsCols{};
    CoreRangeSet in0_ri;  // ILS: the grid-row-0 in0 receivers (in0r_ils.cpp)
    if (ils) {
        in1_s_def.emplace_back("AMM_ILS", "1");
        in1_s_def.emplace_back("AMM_IL_SEM", std::to_string(SEM_SPLIT));
        if (tr) {
            in0_ri = crs({{0, 1, 0, xe}});
            in0_recv = crs({{1, 1, ye, xe}});
        } else {
            in0_ri = crs({{1, 0, xe, 0}});
            in0_recv = crs({{1, 1, half, ye}});
        }
    }
    if (bias) {
        in1_s_def.emplace_back("FUSE_BIAS", "1");
    }
    if (w.kt8) {
        in1_s_def.emplace_back("IN1_KPERM", std::to_string(w.kt8));
        in1_s_def.emplace_back("IN1_KPERM_R", std::to_string(w.kr));
    }
    hw::Defines comp_def;
    if (hw::dst_fp32(w.dst_fp32, epi.fp32_out())) {  // ISR-7: only with the fp32 Dst (as tt-metal's matmul defines it)
        comp_def.emplace_back("FP32_DEST_ACC_EN", "1");
    }
    if (l1acc_en) {
        comp_def.emplace_back("PACKER_L1_ACC", "1");
    }

    Mm2dProgram out;
    const uint32_t waddr = io.w_addr;
    // weight column segments of each in1 sender column (strips in column order)
    std::vector<Strip> by_c0 = w.strips;
    std::stable_sort(by_c0.begin(), by_c0.end(), [](const Strip& a, const Strip& b) { return a.c0 < b.c0; });
    std::vector<std::pair<uint32_t, uint32_t>> runs = extra.w_runs;
    if (runs.empty()) {
        runs.emplace_back(nt0, Nt);
    }
    {
        uint32_t tot = 0;
        for (const auto& r : runs) {
            tot += r.second;
        }
        TT_FATAL(tot == Nt, "automatmul 2D: weight runs cover {} columns, the program {}", tot, Nt);
    }
    auto segments = [&](uint32_t x) {
        std::vector<uint32_t> seg;
        if (il || x * pcn >= Nt) {  // (il: no segments) an N block wholly in the padding of the last grid column
            return std::vector<uint32_t>{0};
        }
        const uint32_t c0 = x * pcn, c1 = std::min(Nt, (x + 1) * pcn);
        // program columns [c0, c1) -> weight column ranges through the runs (default [(nt0, Nt)])
        std::vector<std::pair<uint32_t, uint32_t>> wc;
        uint32_t at = 0;
        for (const auto& [r0, rw] : runs) {
            const uint32_t lo = std::max(c0, at), hi = std::min(c1, at + rw);
            if (lo < hi) {
                wc.emplace_back(r0 + lo - at, r0 + hi - at);
            }
            at += rw;
        }
        uint32_t total = 0;
        for (const auto& [n0, n1] : wc) {
            for (const auto& s : by_c0) {
                const uint32_t lo = std::max(n0, s.c0), hi = std::min(n1, s.c0 + s.w);
                if (s.w && lo < hi) {
                    seg.insert(seg.end(), {s.bank, waddr + (s.off_tiles + lo - s.c0) * in1_tb,
                                           s.row_stride ? s.row_stride : s.w * in1_tb, hi - lo});
                    total += hi - lo;
                }
            }
        }
        TT_FATAL(total == c1 - c0, "automatmul 2D: strip segments do not cover the core's columns");
        std::vector<uint32_t> r{static_cast<uint32_t>(seg.size() / 4)};
        r.insert(r.end(), seg.begin(), seg.end());
        return r;
    };
    // one list per (core column, N block): segs[x][bw] = the columns of block x * nobw + bw
    std::vector<std::vector<std::vector<uint32_t>>> segs(nbx);
    uint32_t maxseg = 0;
    for (uint32_t x = 0; x < nbx; ++x) {
        for (uint32_t bw = 0; bw < nobw; ++bw) {
            segs[x].push_back(segments(x * nobw + bw));
            maxseg = std::max(maxseg, segs[x].back()[0]);
        }
    }
    if (!il) {
        in1_s_def.emplace_back("IN1_MAXSEG", std::to_string(maxseg));
        in1_s_def.emplace_back("IN1_NSLOT", std::to_string(nslot1));
    }
    // R2D6 (DESIGN.md 2.67): the strip readers' requests on per-door static VCs (AMM_IN1_VCMAP, the kernel's existing
    // 1D path) from cost::door_vcs over this program's (in1 sender, bank) request routes on the sender's NoC, so no
    // bank's requests queue behind another door's unaccepted requests on a shared VC (request head-of-line, §2.18 N9 /
    // N10). On the default read VC the transposed readers' requests to an east door (EP_NOC1 (9, y)) wait at the same
    // row's west door router (0, y) (dt_dn R block 0: the slow rows y 6-10). Default (2D_I1VC "4"): transposed programs
    // with an in-place weight (w.out_perm: bank-major columns, so every reader's requests cross the doors of each row
    // pair on NoC1), the measured mechanism (Galaxy 292363 / 293569, QB2 292220: none slower). Debug hook 2D_I1VC
    // (A / B): "0" off (the default read VC), "1" every transposed program, "2" every strip program, "3" every in-place
    // weight (untransposed in place measured up to 0.9 % slower: dt_up bf16 x bf16, NoC0's crossings differ), "4" the
    // default. Not for the collectives' programs (extra.posted false: their other streams' VCs are unchecked against the
    // map, §2.18 L1), nor with a segment over one NoC packet (the VC path issues one_packet reads: K17)
    // (the collectives' programs are built posted since KRN; Mm2dExtra::collective keeps them off the map)
    if (!il && extra.posted && !extra.collective) {
        const std::string vk = debug::get_or("2D_I1VC", "4");
        const bool inplace = w.out_perm != 0;
        if (vk == "2" || (vk == "1" && tr) || (vk == "3" && inplace) || (vk == "4" && tr && inplace)) {
            std::vector<std::pair<Core, uint32_t>> vc_readers;
            bool fits = true;
            for (uint32_t x = 0; x < nbx; ++x) {
                for (const auto& sg : segs[x]) {
                    for (uint32_t i = 0; i < sg[0]; ++i) {
                        vc_readers.emplace_back(P(x, 0), sg[1 + 4 * i]);
                        fits = fits && sg[4 + 4 * i] * in1_tb <= 16384;
                    }
                }
            }
            if (fits && !vc_readers.empty()) {
                const auto vcs = cost::door_vcs(w, vc_readers, tr ? 1 : 0);
                uint32_t vcmap = 0;
                for (const auto& [b, v] : vcs) {
                    vcmap |= (v & 3) << (2 * b);
                }
                in1_s_def.emplace_back("AMM_IN1_VCMAP", std::to_string(vcmap));
            }
        }
    }
    hw::Defines perm_def;
    if (w.out_perm && !natw) {
        perm_def.emplace_back("AMM_OUT_PERM_WB", std::to_string(w.out_perm));
    }
    if (!io.out_l1) {  // ISR-7: DRAM output pages of banks 4-7 on static VC 3 where a writer writes on NoC1 (DESIGN 2.24)
        perm_def.emplace_back("AMM_OUT_WVC", "1");
    }
    // KRN (DESIGN.md 2.41): a DRAM interleaved output's pages go posted, each writer fencing its own (amm_ow_fence.h);
    // not for the collectives' programs (extra.posted false: their XRS signals need acked writes)
    const bool posted = !io.out_l1 && !io.out_sharded && extra.posted && out_posted();
    if (posted) {
        perm_def.emplace_back("AMM_OUT_POSTED", "1");
        if (out_tb % 64 != 0 && debug::get_or("OW_A64", "1") != "0") {  // NAT15 (DESIGN.md 2.75): [32, 16] bf8 / bf4 pages: the fence's reads 64 B-aligned
            perm_def.emplace_back("AMM_OW_A64", "1");
        }
    }
    // NAT12b / NAT19: a row-major output: compute untilizes each subblock row into CB 11, the writers' row pages (amm_rm.h)
    const bool rm = epi.rm;
    TT_FATAL(!rm || (nobt == 1 && !pair && !rem && !io.out_sharded && io.out_rowb != 0),
             "automatmul 2D: a row-major output needs one interleaved output block per core, whole subblocks");
    constexpr uint32_t CB_RM = 11;
    if (rm) {
        perm_def.emplace_back("AMM_OUT_RM", std::to_string(CB_RM));
        perm_def.emplace_back("AMM_RM_M", std::to_string(io.M) + "u");
        perm_def.emplace_back("AMM_RM_N", std::to_string(io.out_n) + "u");
        perm_def.emplace_back("AMM_RM_E", epi.odt == Dt::FP32 ? "4u" : "2u");
        perm_def.emplace_back("AMM_RM_ROWB", std::to_string(io.out_rowb) + "u");
        perm_def.emplace_back("AMM_RM_DRAM", io.out_l1 ? "0" : "1");
        perm_def.emplace_back("AMM_RM_ROWS", std::to_string(pcm) + "u");
        perm_def.emplace_back("AMM_RM_W", std::to_string(pcno_cb) + "u");
        if (debug::get_or("RM_ROT", "1") == "0") {  // NAT19: the probe's A / B of the writer's bank rotation
            perm_def.emplace_back("AMM_RM_NOROT", "1");
        }
    }
    in1_s_def.insert(in1_s_def.end(), perm_def.begin(), perm_def.end());
    if (nslot1 > 2 && !il) {  // AMM_2D_IN1_EARLY default: block k + 1 issued before block k's barrier when its slot is free
        in1_s_def.emplace_back("AMM_IN1_EARLY", "1");
    }
    const std::string kdir = io.kernel_dir;
    // (KRN: posted writes need the automatmul copy; tt-metal's stays byte-identical to upstream)
    // (GCL4 C8: output chunks too: the automatmul copy carries the chunk writes, amm_och.h)
    std::string in1_r_src = kdir + (((w.out_perm && !natw) || posted || och || rm) ? "/mm2d_in1_receiver_writer.cpp"
                                                                               : "/tt_mm2d_in1_receiver_writer.cpp");
    hw::Defines nob_def;
    if (nobt > 1) {  // interleaved writers (amm_ob_wr.h)
        const uint32_t nsub = (pcm / sh) * nsw;
        nob_def = {{"AMM_NOB", std::to_string(nobt)}, {"AMM_NOBW", std::to_string(nobw)},
                   {"AMM_OB_NSUBH", std::to_string(pcm / sh)},
                   {"AMM_OB_Q", std::to_string(cdiv(nsub, num_blocks - 1))}};
        in1_r_src = kdir + "/mm2d_in1_rw_ob.cpp";
        in1_s_def.insert(in1_s_def.end(), nob_def.begin(), nob_def.end());
    }
    const hw::Defines nob_def1(nob_def.begin(), nob_def.begin() + std::min<size_t>(1, nob_def.size()));
    const hw::Defines nob_def2(nob_def.begin(), nob_def.begin() + std::min<size_t>(2, nob_def.size()));

    using RT = std::map<Core, std::vector<uint32_t>>;
    RT rt_in0_s, rt_in0_r, rt_in0_ro, rt_in1_s, rt_in1_r, rt_in1_ro, rt_in0_ri;
    struct Slot {
        std::string role;
        Core core;
        uint32_t index, io, offset;
    };
    std::vector<Slot> slots;
    // GCL5 (C9): the fused addcmul's runtime args of block (x, y) at index i0 of r (amm_tern.h: a, b addresses, first
    // row / column tile of the output block, valid rows / columns), and their io slots
    constexpr uint32_t TERN_RT_S = 16, TERN_RT_R = 2;
    auto add_tern = [&](std::vector<uint32_t>& r, uint32_t i0, const std::string& role, const Core& pc, uint32_t x,
                        uint32_t y) {
        r.resize(std::max<size_t>(r.size(), i0), 0);
        r.insert(r.end(), {io.ta_addr, io.tb_addr, mt0 + y * pcm, ont0 + x * pcn, y == ye ? rows_last : pcm,
                           x == xe ? cols_last : pcn});
        slots.push_back({role, pc, i0, io.ta_io, 0});
        slots.push_back({role, pc, i0 + 1, io.ta_io + 1, 0});
    };
    std::map<std::string, uint32_t> och_ix;  // GCL4 (C8): each writer kernel's next-chunk address arg
    size_t ils_arg = 0, ils_rt = 0;           // NAT28 ILS: the in1 sender's / in0 sender's ILS args' index
    for (uint32_t y = 0; y < nby; ++y) {
        for (uint32_t x = 0; x < nbx; ++x) {
            const Core pc = P(x, y);  // the physical core of block (x, y)
            if (x == sx) {
                // tr: down the sender's column on NoC0 (start = the top); else along the row on NoC1 (start = the east
                // end of the receivers)
                const auto st = tr ? noc0(y, std::min<int64_t>(1, xe)) : noc0(xe, y);
                const auto en = tr ? noc0(y, xe) : noc0(std::min<int64_t>(1, xe), y);
                slots.push_back({"in0_s", pc, 0, 0, 0});
                rt_in0_s[pc] = {io.a_addr, (mt0 + nob * pcm * y) * (tra ? 1 : ktf) + koff, st[0], st[1], en[0], en[1],
                                y == ye ? rows_last : nob * pcm, 0};
                if (kspl) {  // GCL4 (two-tensor input): the K suffix's address (io kIoKspl) and the core's first row
                    rt_in0_s[pc].insert(rt_in0_s[pc].end(), {io.a2_addr, mt0 + nob * pcm * y});
                    slots.push_back({"in0_s", pc, 8, kIoKspl, 0});
                }
                if (tern) {  // GCL5 (C9): the operands' args at TERN_RT_S
                    add_tern(rt_in0_s[pc], TERN_RT_S, "in0_s", pc, x, y);
                }
                if (ils) {  // NAT28 ILS: (on, w1, we, weight address, first weight tile) at AMM_ILS_RT; on: the corner
                    auto& a = rt_in0_s[pc];
                    TT_FATAL(ils_rt == 0 || ils_rt == a.size(), "automatmul 2D: in0 sender args of uneven length");
                    ils_rt = a.size();
                    a.insert(a.end(), {y == 0 ? 1u : 0u, ilc.c, xe == 0 ? last_bw : pcn, waddr, nt0});
                    if (y == 0) {
                        slots.push_back({"in0_s", pc, uint32_t(ils_rt + 3), 1, 0});
                    }
                }
            } else if (ils && y == 0) {
                // NAT28 ILS: in0r_ils.cpp: the sender, this RISC's columns [r, we), the weight address and first tile
                const Core sp = P(sx, y);
                const auto snd = noc0(sp.first, sp.second);
                rt_in0_ri[pc] = {snd[0], snd[1], ilc.r, x == xe ? last_bw : pcn, waddr, nt0 + pcn * nobw * x};
                slots.push_back({"in0_ri", pc, 4, 1, 0});
            } else {
                const Core sp = P(sx, y);
                const auto snd = noc0(sp.first, sp.second);
                auto& r = ((w0(x) || y == 0) ? rt_in0_r : rt_in0_ro)[pc];
                r = {snd[0], snd[1]};
                if (tern) {
                    add_tern(r, TERN_RT_R, (w0(x) || y == 0) ? "in0_r" : "in0_ro", pc, x, y);
                }
            }
            uint32_t out_start = (ont0 + x * nobw * pcn) / q + (mt0 + y * nob * pcm) * NFo;
            uint32_t out_io = 2, out_io2 = 2;
            if (och) {  // GCL4 (C8): the block's first chunk, its place in it, and the next chunk when it crosses
                const uint32_t col = nt0 + x * pcn, ck = col / och;
                out_start = (col - ck * och) + (mt0 + y * nob * pcm) * och;
                out_io = io_of_chunk(ck);
                out_io2 = (col - ck * och) + pcn > och ? io_of_chunk(ck + 1) : out_io;
            }
            // (amm_och.h: the next chunk's address, the last runtime arg of every writer)
            auto och_arg = [&](std::vector<uint32_t>& a, const std::string& role) {
                if (och) {
                    slots.push_back({role, pc, uint32_t(a.size()), out_io2, 0});
                    a.push_back(io.out_addr);
                    auto& ix = och_ix[role];
                    TT_FATAL(ix == 0 || ix == a.size() - 1, "automatmul 2D: writer args of uneven length");
                    ix = a.size() - 1;
                }
            };
            const uint32_t validw = x == xe ? validw_last : nobw;
            if (y == 0) {
                // tr: along the sender's row on NoC1 (start = the east end); else down the column from NoC0's start corner
                const auto st = tr ? noc0(ye, x) : noc0(x, std::min<int64_t>(1, ye));
                const auto en = tr ? noc0(std::min<int64_t>(1, ye), x) : noc0(x, ye);
                const uint32_t col0 = nt0 + pcn * nobw * x;
                std::vector<uint32_t> args{waddr, w.trb ? col0 * Kt : col0, st[0], st[1], en[0], en[1], 0, io.out_addr,
                                           out_start};
                if (x == xe) {
                    args.insert(args.end(), {last_bw, pcm / sh, sh, 0, nsw, last_nz_sb_w, last_sb_w / q,
                                             skip_sub_addr, skip_w});
                } else {
                    args.insert(args.end(), {pcn, pcm / sh, sh, 0});
                    args.insert(args.end(), rem_wb.begin(), rem_wb.end());
                }
                // bias addr, bias start tile (NAT: FUSE_BIAS), N blocks inside the tensor
                args.insert(args.end(), {bias ? io.bias_addr : 0u, bias ? nt0 + pcn * nobw * x : 0u, validw});
                std::vector<uint32_t> seg_bases;
                for (const auto& sg : segs[x]) {
                    seg_bases.push_back(args.size());
                    args.insert(args.end(), sg.begin(), sg.end());
                    args.resize(args.size() + 4 * maxseg - (sg.size() - 1), 0);
                }
                if (nobt > 1) {  // the full N blocks' last subblock column (amm_ob_wr.h)
                    args.insert(args.end(), rem_wb.begin() + 1, rem_wb.begin() + 4);
                }
                och_arg(args, "in1_s");
                if (ils) {  // NAT28 ILS: RISCV_0's columns (AMM_ILS_ARG: the last arg, the same index on every core)
                    TT_FATAL(ils_arg == 0 || ils_arg == args.size(), "automatmul 2D: in1 sender args of uneven length");
                    ils_arg = args.size();
                    args.push_back(x == sx ? ilc.c : ilc.r);
                }
                rt_in1_s[pc] = args;
                slots.push_back({"in1_s", pc, 7, out_io, 0});
                if (bias) {
                    slots.push_back({"in1_s", pc, 18, 3, 0});
                }
                // weight-address args (io 1): arg 0 and every segment's address
                slots.push_back({"in1_s", pc, 0, 1, 0});
                for (size_t b = 0; b < segs[x].size(); ++b) {
                    for (uint32_t s = 0; s < segs[x][b][0]; ++s) {
                        const uint32_t idx = seg_bases[b] + 1 + 4 * s + 1;
                        slots.push_back({"in1_s", pc, idx, 1, args[idx] - waddr});
                    }
                }
            } else {
                const Core sp = P(x, 0);
                const auto snd = noc0(sp.first, sp.second);
                std::vector<uint32_t> args{snd[0], snd[1], io.out_addr, out_start};
                if (y == ye) {
                    args.insert(args.end(), {pcm / sh, last_nz_sb_h, last_sb_h, skip_h});
                } else {
                    args.insert(args.end(), {pcm / sh, pcm / sh, sh, 0});
                }
                if (x == xe) {
                    args.insert(args.end(), {nsw, last_nz_sb_w, last_sb_w / q, skip_sub_addr, skip_w});
                } else {
                    args.insert(args.end(), rem_wb.begin(), rem_wb.end());
                }
                args.insert(args.end(), {y == ye ? valid_last : nob, validw});
                if (nobt > 1) {  // mm2d_in1_rw_ob.cpp: the full N blocks' last subblock column
                    args.insert(args.end(), rem_wb.begin() + 1, rem_wb.begin() + 4);
                }
                och_arg(args, w0(x) ? "in1_r" : "in1_ro");
                (w0(x) ? rt_in1_r : rt_in1_ro)[pc] = args;
                slots.push_back({w0(x) ? "in1_r" : "in1_ro", pc, 2, out_io, 0});
            }
        }
    }

    const NOC rd = NOC::NOC_0, wr = NOC::NOC_1;
    // NoC per kernel (in0 sender, in1 sender, in1 receiver-writers, in0 receivers): transposed, every physical position
    // keeps its NoC, so the operands swap NoCs
    const NOC n_in0s = tr ? rd : wr, n_in1s = tr ? wr : rd, n_in1r = tr ? wr : rd, n_in0r = tr ? rd : wr;
    auto dm = [](DataMovementProcessor p, NOC n) { return DataMovementConfigDescriptor{.processor = p, .noc = n}; };
    const auto R0 = DataMovementProcessor::RISCV_0, R1 = DataMovementProcessor::RISCV_1;
    auto to_rt = [](const RT& m) {
        KernelDescriptor::RuntimeArgs r;
        for (const auto& [c, v] : m) {
            r.emplace_back(CoreCoord{c.first, c.second}, v);
        }
        return r;
    };
    const KernelDescriptor::NamedCompileTimeArgs in1_names{{"cb_in1", 1}, {"cb_bias", 3}, {"cb_out", 4}};
    std::vector<std::string> roles{"in0_s", "in1_s"};
    // GCL5 (C9): an in0 kernel that reads the fused addcmul's operands (amm_tern.h): its defines and the operands'
    // accessor args after its own compile-time args
    auto tern_kernel = [&](KernelDescriptor& k, uint32_t rt0) {
        std::vector<uint32_t> ct(k.compile_time_args.begin(), k.compile_time_args.end());
        const uint32_t ct0 = ct.size();
        ct.insert(ct.end(), io.ta_accessor_ct.begin(), io.ta_accessor_ct.end());
        ct.insert(ct.end(), io.tb_accessor_ct.begin(), io.tb_accessor_ct.end());
        k.compile_time_args = ct;
        k.defines.insert(k.defines.end(), {{"AMM_TERN", epi.tern_brow ? "2" : "1"},
                                           {"AMM_TERN_CT", std::to_string(ct0)},
                                           {"AMM_TERN_RT", std::to_string(rt0)},
                                           {"AMM_TERN_PCM", std::to_string(pcm)},
                                           {"AMM_TERN_PCN", std::to_string(pcn)},
                                           {"AMM_TERN_NF", std::to_string(NFo)},
                                           {"AMM_TERN_NB", std::to_string(num_blocks)}});
        if (w.out_perm && !natw) {  // the writers' AMM_OUT_PERM_WB column map
            k.defines.emplace_back("AMM_TERN_PERM", std::to_string(w.out_perm));
        }
    };
    auto& pd = out.program;
    {
        KernelDescriptor k;
        k.kernel_source = kdir + (c.in0_amm ? "/mm2d_in0_sender.cpp" : "/tt_mm2d_in0_sender.cpp");
        k.core_ranges = in0_sender;
        if (c.in0_amm) {
            k.compile_time_args = in0_s_ct;
            k.compile_time_args.push_back(io.in_l1 ? 0 : 1);
        } else {
            k.compile_time_args = in0_s_ct_full;
        }
        k.runtime_args = to_rt(rt_in0_s);
        k.defines = in0_s_def;
        k.defines.emplace_back("IN0_NSLOT", std::to_string(nslot0));
        if (c.in0_amm) {  // in0_amm_defines(): AMM_IN0_PFCAP / PFMIN defaults
            k.defines.emplace_back("IN0_PFCAP", "32");
            k.defines.emplace_back("IN0_PFMIN", "48");
            // IN0_PFWAIT (DESIGN.md 2.37, default on since INT4: device A/B 272268, -2.7 to -3.2 % where the prefetch
            // was late, never slower): the prefetch polls the own slot through the read barrier and the receivers' wait
            // instead of one instant's check. Debug hook IN0_PFWAIT=0: the define absent (the earlier kernel, A / B only)
            if (nslot0 > 2 && debug::get_or("IN0_PFWAIT", "1") != "0") {
                k.defines.emplace_back("IN0_PFWAIT", "1");
            }
        }
        k.defines.insert(k.defines.end(), nob_def2.begin(), nob_def2.end());
        if (kspl) {  // GCL4 (two-tensor input): the prefix's K tiles
            k.defines.emplace_back("AMM_IN0_KSPL", std::to_string(kspl));
            if (io.kspl_acc) {  // both tensors through their accessors (ct 29: the prefix's, then the suffix's)
                TT_FATAL(k.compile_time_args.size() == 29 && !io.a_accessor_ct.empty() && !io.a2_accessor_ct.empty(),
                         "automatmul 2D: a two-tensor input's accessors");
                std::vector<uint32_t> ct(k.compile_time_args.begin(), k.compile_time_args.end());
                ct.insert(ct.end(), io.a_accessor_ct.begin(), io.a_accessor_ct.end());
                ct.insert(ct.end(), io.a2_accessor_ct.begin(), io.a2_accessor_ct.end());
                k.compile_time_args = ct;
                k.defines.emplace_back("AMM_IN0_ACC", "1");
            }
        }
        k.named_compile_time_args = {{"cb_in0", 0}, {"cb_in0_sharded", 2}, {"cb_sparsity", 6}, {"num_active", 0}};
        k.config = dm(R1, n_in0s);
        if (tern) {
            tern_kernel(k, TERN_RT_S);
        }
        if (ils) {  // NAT28 ILS: the corner's in1 columns (ct AMM_ILS_CT: strides, block, then the weight's accessor)
            std::vector<uint32_t> ct(k.compile_time_args.begin(), k.compile_time_args.end());
            const uint32_t ct0 = ct.size();
            ct.insert(ct.end(), {in1_s_ct[1], in1_s_ct[0], in1_s_ct[2], ibw, pcn, in1_tb, in1_tb});
            ct.insert(ct.end(), w_accessor_ct.begin(), w_accessor_ct.end());
            k.compile_time_args = ct;
            k.defines.insert(k.defines.end(), {{"AMM_ILS", "1"},
                                               {"AMM_IL_SEM", std::to_string(SEM_SPLIT)},
                                               {"AMM_ILS_CT", std::to_string(ct0)},
                                               {"AMM_ILS_RT", std::to_string(ils_rt)}});
        }
        pd.kernels.push_back(std::move(k));
    }
    {
        KernelDescriptor k;
        k.kernel_source = kdir + "/mm2d_in1_sender_writer.cpp";
        k.core_ranges = in1_sender;
        k.compile_time_args = in1_s_ct;
        k.runtime_args = to_rt(rt_in1_s);
        k.defines = in1_s_def;
        if (och) {
            k.defines.emplace_back("AMM_OCHUNK_ARG", std::to_string(och_ix["in1_s"]));
        }
        k.named_compile_time_args = in1_names;
        k.named_compile_time_args.emplace_back("cb_sparsity", 7);
        k.named_compile_time_args.emplace_back("num_active", 0);
        k.config = dm(R0, n_in1s);
        if (ils) {
            k.defines.emplace_back("AMM_ILS_ARG", std::to_string(ils_arg));
        }
        pd.kernels.push_back(std::move(k));
    }
    if (in1_recv.num_cores()) {
        KernelDescriptor k;
        k.kernel_source = in1_r_src;
        k.core_ranges = in1_recv;
        k.compile_time_args = in1_r_ct;
        k.runtime_args = to_rt(rt_in1_r);
        k.defines = perm_def;
        k.defines.insert(k.defines.end(), nob_def.begin(), nob_def.end());
        if (och) {
            k.defines.emplace_back("AMM_OCHUNK_ARG", std::to_string(och_ix["in1_r"]));
        }
        if (bias) {
            k.defines.emplace_back("FUSE_BIAS", "1");
        }
        k.named_compile_time_args = in1_names;
        k.config = dm(R0, n_in1r);
        pd.kernels.push_back(std::move(k));
        roles.push_back("in1_r");
    }
    if (in0_recv.num_cores()) {
        KernelDescriptor k;
        // GCL5 (C9): automatmul's receiver with the operand reads (tt-metal's otherwise)
        k.kernel_source = kdir + (tern ? "/amm_in0_rcv.cpp" : "/tt_mm2d_in0_receiver.cpp");
        k.core_ranges = in0_recv;
        k.compile_time_args = in0_r_ct;
        k.runtime_args = to_rt(rt_in0_r);
        k.named_compile_time_args = {{"cb_in0", 0}};
        k.config = dm(R1, n_in0r);
        if (tern) {
            tern_kernel(k, TERN_RT_R);
        }
        pd.kernels.push_back(std::move(k));
        roles.push_back("in0_r");
    }
    if (other.has_value()) {
        KernelDescriptor k;
        k.kernel_source = in1_r_src;
        k.core_ranges = *other;
        k.compile_time_args = in1_r_ct;
        k.runtime_args = to_rt(rt_in1_ro);
        k.defines = perm_def;
        k.defines.insert(k.defines.end(), nob_def.begin(), nob_def.end());
        if (och) {
            k.defines.emplace_back("AMM_OCHUNK_ARG", std::to_string(och_ix["in1_ro"]));
        }
        if (bias) {
            k.defines.emplace_back("FUSE_BIAS", "1");
        }
        k.named_compile_time_args = in1_names;
        k.config = dm(R0, wr);
        pd.kernels.push_back(std::move(k));
        roles.push_back("in1_ro");
        KernelDescriptor k2;
        k2.kernel_source = kdir + (tern ? "/amm_in0_rcv.cpp" : "/tt_mm2d_in0_receiver.cpp");  // (GCL5 C9)
        k2.core_ranges = *other;
        k2.compile_time_args = in0_r_ct;
        k2.runtime_args = to_rt(rt_in0_ro);
        k2.named_compile_time_args = {{"cb_in0", 0}};
        k2.config = dm(R1, rd);
        if (tern) {
            tern_kernel(k2, TERN_RT_R);
        }
        pd.kernels.push_back(std::move(k2));
        roles.push_back("in0_ro");
    }
    if (in0_ri.num_cores()) {  // NAT28 ILS: the grid-row-0 in0 receivers with their in1 columns
        KernelDescriptor k;
        k.kernel_source = kdir + "/in0r_ils.cpp";
        k.core_ranges = in0_ri;
        std::vector<uint32_t> ct(in0_r_ct.begin(), in0_r_ct.end());
        ct.insert(ct.end(), w_accessor_ct.begin(), w_accessor_ct.end());
        ct.insert(ct.end(), {in1_s_ct[1], in1_s_ct[0], in1_s_ct[2], ibw, pcn});
        k.compile_time_args = ct;
        k.runtime_args = to_rt(rt_in0_ri);
        k.named_compile_time_args = {{"cb_in0", 0}, {"cb_in1", 1}};
        k.defines = {{"AMM_IL_SEM", std::to_string(SEM_SPLIT)}};
        k.config = dm(R1, n_in0r);
        pd.kernels.push_back(std::move(k));
        roles.push_back("in0_ri");
    }
    {
        ComputeConfigDescriptor cc;
        cc.math_fidelity = fidelity(w.fidelity);
        cc.fp32_dest_acc_en = d32;
        cc.dst_full_sync_en = false;
        cc.math_approx_mode = false;
        cc.unpack_to_dest_mode.assign(NUM_CBS, UnpackToDestMode::Default);
        if (d32) {
            cc.unpack_to_dest_mode[5] = UnpackToDestMode::UnpackToDestFp32;
        }
        KernelDescriptor k;
        k.kernel_source = kdir + "/mm2d_compute.cpp";
        k.core_ranges = all_cores;
        k.compile_time_args = comp_ct;
        k.defines = comp_def;
        if (w.tr_tiles()) {  // NAT / NWT R2: transposed in1 tiles: matmul_block (no row loop, so no remainder subblock)
            TT_FATAL(!rem, "automatmul 2D: an [N, K] weight needs whole subblocks (no AMM_REM_W)");
            k.defines.emplace_back("AMM_IN1_TR", "1");
        } else if (tw == 32) {  // NAT8: mm_fast.h's row MOP is 32x32-only (hw::fast_mm_defines); 32x16: matmul_block
            k.defines.emplace_back("AMM_FAST_MM", "1");
        }
        if (tra) {
            k.defines.emplace_back("AMM_IN0_TR", "1");  // NAT-4: the in0 transpose pass (cb 0 -> cb 10)
            if (tw != 32 && debug::get_or("TR_TDIM", "1") != "0") {  // NAT15 (DESIGN.md 2.75): the pass packs 4-face in0 tiles between 2-face partials packs
                k.defines.emplace_back("AMM_TR_TDIM", "1");
            }
        }
        // NAT8: a [32, 16] output tile is Dst faces 0-1 (rows 0-31 of the tile's slot: the in1 32x16 MOP's DEST rows),
        // the region act_half's 16-row form covers (VectorMode::R, 16 SFPU rows per tile), so the bf16-grade forms run
        // on it alone; tt-metal's own forms (whole tile) run on all four faces, as tt-metal does (faces 2-3 unpacked)
        const auto ad = hw::act_defines(epi.act, tw == 32 ? 0 : hw::act_half_t16(epi.act), epi.odt);
        k.defines.insert(k.defines.end(), ad.begin(), ad.end());
        k.defines.insert(k.defines.end(), nob_def1.begin(), nob_def1.end());
        if (rm) {
            k.defines.emplace_back("AMM_OUT_RM", std::to_string(CB_RM));  // NAT12b / NAT19: the untilize per subblock row
            if (epi.odt == Dt::BF16) {
                k.defines.emplace_back("AMM_RM_FAST", "1");  // NAT19: tt-metal's fast untilize (bf16; contiguous rows)
            }
        }
        if (rem) {
            k.defines.emplace_back("AMM_REM_W", std::to_string(rem));
        }
        k.defines.emplace_back("AMM_FASTBLK", "1");  // AMM_2D_FASTBLK default
        if (bias) {
            k.defines.emplace_back("AMM_BIAS", std::to_string(CB_BTMP));  // the bias pass's fp32 scratch CB
        }
        if (tern) {  // GCL5 (C9): the addcmul pass (its scratch: the bias pass's CB)
            char sc[16];
            std::snprintf(sc, sizeof(sc), "0x%08xu", epi.tern_sc);
            k.defines.insert(k.defines.end(), {{"AMM_TERN", epi.tern_brow ? "2" : "1"},
                                               {"AMM_TERN_SC", sc},
                                               {"AMM_TERN_PCM", std::to_string(pcm)},
                                               {"AMM_TERN_PCN", std::to_string(pcn)},
                                               {"AMM_TERN_TMP", std::to_string(CB_BTMP)}});
        }
        k.named_compile_time_args = {{"cb_in0", 0},       {"cb_in1", 1}, {"cb_bias", 3},         {"cb_out", 4},
                                     {"cb_intermed0", 5}, {"cb_in0_transposed", 10}, {"bias_ntiles", pcn}};
        if (tern) {
            k.named_compile_time_args.emplace_back("cb_ta", CB_TA);
            k.named_compile_time_args.emplace_back("cb_tb", CB_TB);
        }
        k.config = cc;
        pd.kernels.push_back(std::move(k));
    }
    const tt::DataFormat out_fmt = hw::dt_format(epi.odt);
    pd.cbs.push_back(cb(pcm * ibw * nslot0 * in0_tb, all_cores, 0, hw::dt_format(epi.idt), in0_tb));
    pd.cbs.push_back(cb(pcn * ibw * nslot1 * in1_tb, all_cores, 1, weight_format(w.wdtype), in1_tb, std::nullopt, tile_w));
    // (NAT19: a row-major output: CB 4 holds one subblock row, untilized into CB_RM, the block, before the next one)
    pd.cbs.push_back(cb((rm ? sh * pcno_cb : pcm * pcno_cb) * out_tb, all_cores, 4, out_fmt, out_tb, std::nullopt, tile_w));
    if (tra) {  // NAT-4: the transposed in0 block (one block: the pass fills it before each block's matmul)
        pd.cbs.push_back(cb(pcm * ibw * in0_tb, all_cores, 10, hw::dt_format(epi.idt), in0_tb));
    }
    pd.cbs.push_back(cb(pcm * pcn * int_tb, all_cores, 5, d32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b, int_tb,
                        std::nullopt, tile_w));
    if (rm) {  // NAT19: the row-major block (each subblock row untilized into it as it completes; never refilled)
        pd.cbs.push_back(cb(pcm * pcno_cb * out_tb, all_cores, CB_RM, out_fmt, out_tb));
    }
    if (bias) {
        const uint32_t btb = hw::dt_tile_bytes(epi.bdt, 32) * tw / 32;  // NAT: the bias's dtype (NAT8: [32, tw] tiles)
        pd.cbs.push_back(cb(pcn * btb, all_cores, CB_BIAS, hw::dt_format(epi.bdt), btb, std::nullopt, tile_w));
        // INT: the scratch in the Dst's format (ISR-7's bf16 Dst packs bf16 tiles; int_tb follows d32)
        pd.cbs.push_back(cb(sh * sw * int_tb, all_cores, CB_BTMP, d32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b, int_tb,
                            std::nullopt, tile_w));
    }
    if (tern) {  // GCL5 (C9): a's block, b's block or row, and the scratch (the bias pass's when there is one)
        pd.cbs.push_back(cb(pcm * pcn * ta_tb, all_cores, CB_TA, hw::dt_format(epi.tadt), ta_tb));
        pd.cbs.push_back(cb(tb_tiles * tb_tb, all_cores, CB_TB, hw::dt_format(epi.tbdt), tb_tb));
        if (!bias) {
            pd.cbs.push_back(cb(sh * sw * int_tb, all_cores, CB_BTMP, d32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b, int_tb));
        }
    }
    for (uint32_t i = 0; i < (ils ? SEM_SPLIT + 3 : 4); ++i) {  // (NAT28 ILS: + go, slot address, done)
        SemaphoreDescriptor s;
        s.id = i;
        s.core_ranges = all_cores;
        s.initial_value = 0;
        pd.semaphores.push_back(s);
    }
    for (const auto& c2 : pd.cbs) {
        out.cb_bytes += c2.total_size;
    }
    out.nbx = nbx;
    out.nby = nby;
    for (const auto& s : slots) {
        const auto it = std::find(roles.begin(), roles.end(), s.role);
        out.io_slots.push_back(IoSlot{static_cast<uint32_t>(it - roles.begin()), s.core, s.index, s.io, s.offset});
    }
    return out;
}

}  // namespace ttnn::experimental::prim::automatmul::mm2d
