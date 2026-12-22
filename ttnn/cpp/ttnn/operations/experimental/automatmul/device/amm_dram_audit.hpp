// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// DRAM door audit and response-VC lock audit of a built program (KRN step 0, 2026-12-16; DESIGN.md §1.1 D1-D3 and
// "Response-VC lock"). Header-only, as amm_guard.hpp: the offline audit harness (fp_model/krn) and a debug launch check
// both include it.
//
// What it collects: every DRAM request every kernel of the program issues, as (issuing NoC, bank set, door, read or
// write, largest command after tt-metal's 16 KiB burst split, posted or acked, static VC). The per-kernel table below
// is the source of the facts (each entry names the kernel lines it reads); a data-movement kernel whose source can
// reach DRAM (bank-id addressing, a TensorAccessor, an InterleavedAddrGen) and is not in the table is refused, as
// amm_guard.hpp's broadcast table does.
//
// Door rules (AGENT_RULES "DRAM door rule (BH-76 / BH-100)"; DESIGN.md §1.1):
//   D1  at most one door per (bank, NoC) in the program;
//   D3  the NoC0 door is the bank's MRISC tile (EP_NOC0);
//   D4  the NoC1 door is tt-metal's dram_views[].worker_endpoint subchannel 1;
//   D2  NoC0 door != NoC1 door;
//   VC  every DRAM request on a static VC (no DM_DYNAMIC_NOC kernel).
// A request addressed by bank id through tt-metal's table for NoC a and issued on NoC b reaches the door of table a:
// a != b puts a second door on NoC b (D1) or the NoC0 door on NoC1 (D2). Explicit DRAM coordinates are taken as given.
//
// Response-VC lock (AGENT_RULES, GLM QB2 hang 2026-12-16; regens notes glm-qb2-hang.md §15): on one NoC at the same
// time, a DRAM read command > 1024 B (a reply can stop at any 1 KiB boundary) and an acked (non-posted) DRAM write.
// Every kernel of a program runs at once, so the check is per program and NoC, across cores. Safe by construction:
// (a) reads and acked writes on different NoCs, (b) posted writes with an own completion, (c) every read <= 1024 B.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#if __has_include(<tt-metalium/workload/legacy/program_descriptors.hpp>)
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#else
#include <tt-metalium/program_descriptors.hpp>
#endif

namespace ttnn::experimental::prim::automatmul::guard::dram {

using XY = std::pair<int, int>;

inline constexpr uint32_t BURST = 16384;      // Spec: NOC_MAX_BURST_SIZE (blackhole noc_parameters.h: 256 x 64 B)
inline constexpr uint32_t RVL_READ_MAX = 1024;  // Spec: AGENT_RULES "Response-VC lock" (c): the bridge's 1 KiB unit

// A bank's three DRAM tiles (NoC0 coordinates) and tt-metal's endpoints. Spec: tt_metal/soc_descriptors/
// blackhole_140_arch.yaml `dram` (subchannels) and `dram_views` (worker_endpoint [noc0, noc1]; relocated_* after the
// firmware relocation, SYS-4948 / tt-metal #56272).
inline constexpr std::array<std::array<XY, 3>, 8> DRAM_TILES{{{{{0, 0}, {0, 1}, {0, 11}}},
                                                               {{{0, 2}, {0, 10}, {0, 3}}},
                                                               {{{0, 9}, {0, 4}, {0, 8}}},
                                                               {{{0, 5}, {0, 7}, {0, 6}}},
                                                               {{{9, 0}, {9, 1}, {9, 11}}},
                                                               {{{9, 2}, {9, 10}, {9, 3}}},
                                                               {{{9, 9}, {9, 4}, {9, 8}}},
                                                               {{{9, 5}, {9, 7}, {9, 6}}}}};
inline constexpr std::array<std::array<int, 2>, 8> WORKER_EP{{{2, 1}, {0, 1}, {0, 1}, {0, 1}, {2, 1}, {2, 1}, {2, 1}, {2, 1}}};
inline constexpr std::array<std::array<int, 2>, 8> RELOC_EP{{{0, 2}, {1, 2}, {1, 2}, {1, 2}, {2, 0}, {2, 0}, {2, 0}, {2, 0}}};
// The MRISC tile of each bank (AGENT_RULES: physical EP_NOC0 for banks 0-7; = the pre-relocation NoC0 endpoints)
inline constexpr std::array<XY, 8> MRISC{{{0, 11}, {0, 2}, {0, 9}, {0, 5}, {9, 11}, {9, 3}, {9, 8}, {9, 6}}};

struct Doors {
    std::array<std::array<XY, 2>, 8> ep;  // [bank][noc]: the tile a bank-id address built for that NoC reaches
    std::array<XY, 8> mrisc;              // the bank's MRISC tile under this table's firmware
    std::string name;
};
inline Doors doors_of(const std::array<std::array<int, 2>, 8>& ep, const std::array<XY, 8>& mrisc, std::string name) {
    Doors d;
    for (size_t b = 0; b < 8; ++b) {
        d.ep[b] = {DRAM_TILES[b][ep[b][0]], DRAM_TILES[b][ep[b][1]]};
    }
    d.mrisc = mrisc;
    d.name = std::move(name);
    return d;
}
inline Doors legacy_doors() { return doors_of(WORKER_EP, MRISC, "legacy"); }
// after the relocation the firmware's MRISC sits on the relocated NoC0 endpoint (the loader picks the table whose port
// matches CMFW's GDDR_MRISC_NOC2AXI_PORT telemetry; blackhole_140_arch.yaml comment)
inline Doors relocated_doors() {
    std::array<XY, 8> m{};
    for (size_t b = 0; b < 8; ++b) {
        m[b] = DRAM_TILES[b][RELOC_EP[b][0]];
    }
    return doors_of(RELOC_EP, m, "relocated");
}

struct Op {
    int noc = 0;               // issuing NoC
    bool wr = false;
    bool posted = false;       // writes only
    uint32_t cmd = 0;          // largest command, bytes, after the 16 KiB split
    uint8_t banks = 0;         // bit b: bank b
    int addr_noc = -1;         // the NoC whose table built the address (bank-id addressing); -1: explicit coordinates
    std::optional<XY> xy;      // explicit DRAM coordinates (addr_noc == -1)
    bool vc_static = true;
    std::string what;          // kernel, role, source line
    size_t kernel = 0;         // index of the issuing kernel in the program
};

struct Finding {
    std::string rule, text;
};

// ------------------------------------------------------------------------------------------- descriptor helpers
inline std::string base_of(const std::string& p) { return std::filesystem::path(p).filename().string(); }
inline std::optional<std::string> def_of(const tt::tt_metal::KernelDescriptor& k, const std::string& n) {
    for (const auto& [a, b] : k.defines) {
        if (a == n) {
            return b;
        }
    }
    return std::nullopt;
}
inline bool has_def(const tt::tt_metal::KernelDescriptor& k, const std::string& n) { return def_of(k, n).has_value(); }
inline uint32_t def_u(const tt::tt_metal::KernelDescriptor& k, const std::string& n, uint32_t d) {
    const auto v = def_of(k, n);
    return v ? uint32_t(std::stoul(*v)) : d;
}
inline std::optional<uint32_t> named_ct(const tt::tt_metal::KernelDescriptor& k, const std::string& n) {
    for (const auto& [a, b] : k.named_compile_time_args) {
        if (a == n) {
            return b;
        }
    }
    return std::nullopt;
}
inline uint32_t ct_at(const tt::tt_metal::KernelDescriptor& k, size_t i) {
    if (i >= k.compile_time_args.size()) {
        throw std::runtime_error("automatmul DRAM audit: " + base_of(k.kernel_source) + " has no compile-time arg " +
                                 std::to_string(i));
    }
    return k.compile_time_args[i];
}
// the page size of CB index `idx` (the first CB descriptor holding it)
inline uint32_t cb_page(const tt::tt_metal::ProgramDescriptor& pd, uint32_t idx) {
    for (const auto& c : pd.cbs) {
        for (const auto& f : c.format_descriptors) {
            if (f.buffer_index == idx) {
                return f.page_size;
            }
        }
    }
    throw std::runtime_error("automatmul DRAM audit: no CB " + std::to_string(idx));
}

// TensorAccessorArgs compile-time words at `off` (tt_metal/impl/buffers/tensor_accessor_args.cpp; hostdevcommon
// tensor_accessor/arg_config.hpp): [config, aligned page size (unless RuntimePageSize, interleaved only)], then for a
// sharded buffer the compile-time ones of rank, num_banks, tensor shape, shard shape, bank coordinates (2 per word)
struct Acc {
    bool dram = false, sharded = false;
    uint32_t page = 0, len = 0;
};
inline Acc acc_at(const tt::tt_metal::KernelDescriptor& k, size_t off) {
    constexpr uint32_t SH = 1, DR = 2, RRANK = 4, RNB = 8, RTS = 16, RSS = 32, RBC = 64, RPS = 128;
    Acc a;
    const uint32_t cfg = ct_at(k, off);
    a.dram = cfg & DR;
    a.sharded = cfg & SH;
    if (!a.sharded) {
        a.page = (cfg & RPS) ? 0 : ct_at(k, off + 1);
        a.len = (cfg & RPS) ? 1 : 2;
        return a;
    }
    a.page = ct_at(k, off + 1);
    size_t i = off + 2;
    uint32_t rank = 0, nb = 0;
    if (!(cfg & RRANK)) {
        rank = ct_at(k, i++);
    }
    if (!(cfg & RNB)) {
        nb = ct_at(k, i++) & 0x7FFFFFFFu;
    }
    if (!(cfg & RTS)) {
        i += rank;
    }
    if (!(cfg & RSS)) {
        i += rank;
    }
    if (!(cfg & RBC)) {
        i += (nb + 1) / 2;
    }
    a.len = uint32_t(i - off);
    return a;
}

inline std::optional<int> dm_noc(const tt::tt_metal::KernelDescriptor& kd) {
    using namespace tt::tt_metal;
    if (std::holds_alternative<ReaderConfigDescriptor>(kd.config)) {
        return 0;
    }
    if (std::holds_alternative<WriterConfigDescriptor>(kd.config)) {
        return 1;
    }
    if (const auto* dm = std::get_if<DataMovementConfigDescriptor>(&kd.config)) {
        return int(dm->noc) & 1;
    }
    return std::nullopt;
}
inline bool dm_dynamic(const tt::tt_metal::KernelDescriptor& kd) {
    if (const auto* dm = std::get_if<tt::tt_metal::DataMovementConfigDescriptor>(&kd.config)) {
        return dm->noc_mode != tt::tt_metal::NOC_MODE::DM_DEDICATED_NOC;
    }
    return false;
}
inline uint32_t burst(uint32_t b) { return std::min(b, BURST); }
// amm_rd1.h amm_dram_read: a DRAM read of `bytes` in pieces of <= 1024 B on NoC1, whole on NoC0
inline uint32_t rd1(int noc, uint32_t bytes) { return noc == 1 ? std::min<uint32_t>(bytes, RVL_READ_MAX) : bytes; }
inline constexpr uint8_t ALL_BANKS = 0xFF;
// FAB (DESIGN.md 2.41 item 4): a kernel built with AMM_RD1 reads DRAM through amm_read / amm_dram_read (kernels/
// amm_rd1.h): <= 1024 B per command on NoC1, whole on NoC0
inline uint32_t rd1_if(const tt::tt_metal::KernelDescriptor& k, int noc, uint32_t bytes) {
    return has_def(k, "AMM_RD1") ? rd1(noc, bytes) : bytes;
}

// ------------------------------------------------------------------------------------------- per-kernel table
// Each entry: the DRAM requests of one kernel source, read from the source (lines cited). `rt` loops visit every core.
// Bank-id addresses: get_noc_addr_from_bank_id / TensorAccessor::get_noc_addr with the default noc = noc_index, issued
// by noc_async_read / noc_async_write / Noc::async_* with the default noc = noc_index: addr_noc = the kernel's NoC.
struct KCtx {
    const tt::tt_metal::ProgramDescriptor& pd;
    const tt::tt_metal::KernelDescriptor& k;
    int noc;
    std::string name;
    std::vector<Op>& out;
    void read(uint32_t cmd, uint8_t banks, const std::string& what, bool vc_static = true) const {
        Op o;
        o.noc = noc, o.wr = false, o.cmd = burst(cmd), o.banks = banks, o.addr_noc = noc, o.vc_static = vc_static;
        o.what = name + " " + what;
        out.push_back(std::move(o));
    }
    void write(uint32_t cmd, uint8_t banks, bool posted, const std::string& what) const {
        Op o;
        o.noc = noc, o.wr = true, o.posted = posted, o.cmd = burst(cmd), o.banks = banks, o.addr_noc = noc;
        o.what = name + " " + what;
        out.push_back(std::move(o));
    }
};

// amm_out_r1.h (included by in0s_wr / in0s_tt_wr / in0r_wr / in0r_il with AMM_OUT_R1): one acked noc_async_write per
// output tile (AMM_OW_TB bytes) to get_noc_addr_from_bank_id<AMM_OW_DRAM>(p % 8, ...), VC 3 / 1 static (amm_out_r1.h:59)
// PK (DESIGN.md 2.103, AMM_OW_PK): th-row pages of AMM_OW_PKPB bytes, one write each (16 rows) or two of half a page
// (8 rows: amm_ow_pk_tile)
inline void out_r1(const KCtx& c) {
    if (def_u(c.k, "AMM_OW_DRAM", 0) == 1) {
        const uint32_t pk = def_u(c.k, "AMM_OW_PK", 0);
        const uint32_t wb = pk ? def_u(c.k, "AMM_OW_PKPB", 0) / (pk == 4 ? 2 : 1) : def_u(c.k, "AMM_OW_TB", 0);
        c.write(wb, ALL_BANKS, has_def(c.k, "AMM_OUT_POSTED"), "output (amm_out_r1.h)");
    }
}

inline void k_in1_sender_writer(const KCtx& c) {  // mm2d_in1_sender_writer.cpp
    const auto& k = c.k;
    const uint32_t cb1 = named_ct(k, "cb_in1").value_or(1), cbo = named_ct(k, "cb_out").value_or(4);
    const uint32_t tb1 = cb_page(c.pd, cb1);
    const Acc a1 = acc_at(k, 33);
    const Acc asp = acc_at(k, 33 + a1.len);
    const Acc ao = acc_at(k, 33 + a1.len + asp.len);
    if (has_def(k, "IN1_STRIPS")) {
        // strips_read (lines 418-470): segment i = (bank, base, stride, tiles) at runtime arg 22 + 4 i, count at 21 (args
        // 0-20: in1 7, out 2, padding 9, bias 2, last_num_blocks_w_dim); one read of tiles x tile bytes per K row,
        // static VC (AMM_IN1_VCMAP) or the default read VC; AMM_NOBW lists of 1 + 4 IN1_MAXSEG words
        const uint32_t maxseg = def_u(k, "IN1_MAXSEG", 1), nobw = def_u(k, "AMM_NOBW", 1);
        uint32_t cmd = 0;
        uint8_t banks = 0;
        for (const auto& [cc, a] : k.runtime_args) {
            for (uint32_t l = 0; l < nobw; ++l) {
                const size_t b0 = 21 + l * (1 + 4 * maxseg);
                if (a.size() <= b0) {
                    continue;
                }
                for (uint32_t s = 0; s < a[b0] && b0 + 4 + 4 * s < a.size(); ++s) {
                    const uint32_t bank = a[b0 + 1 + 4 * s], tiles = a[b0 + 4 + 4 * s];
                    banks |= uint8_t(1u << (bank & 7));
                    cmd = std::max(cmd, tiles * tb1);
                }
            }
        }
        if (banks) {
            c.read(rd1_if(k, c.noc, cmd), banks, "in1 strips (lines 446-455; FAB: amm_read)");
        }
    } else if (a1.dram) {
        // tile by tile through the accessor (AMM_IN1_PIPE in1p_read lines 482-503, or the stock loop lines 640 / 962);
        // an L1 weight (NAT-4) is no DRAM traffic
        if (has_def(k, "AMM_IN1_TRB8")) {
            // BLK's TRB8 read (1D only): per column, 8 reads of q tiles each down the K strip; NoC0 (RISCV_0) at the
            // MRISC doors (addr_noc 0), static VC, <= 16 KB per command (host-gated)
            c.read(def_u(k, "AMM_IN1_TRB8", 1) * (a1.page ? a1.page : tb1), ALL_BANKS,
                   "in1 [N, K] K strips (AMM_IN1_TRB8: 8 reads of q tiles per column)");
        } else {
            c.read(rd1_if(k, c.noc, a1.page ? a1.page : tb1), ALL_BANKS, "in1 tiles (accessor; FAB: amm_read_acc)");
        }
    }
    size_t off = 33 + a1.len + asp.len + ao.len;
    if (has_def(k, "FUSE_BIAS")) {
        const Acc ab = acc_at(k, off);
        if (ab.dram) {
            c.read(rd1_if(k, c.noc, ab.page ? ab.page : cb_page(c.pd, named_ct(k, "cb_bias").value_or(3))), ALL_BANKS,
                   "bias tiles (FAB: amm_read_acc)");
        }
    }
    // output: AMM_2D_OWRITE / amm_obw (lines 66-77, 1056-1100, 1174), acked noc_async_write / Noc::async_write, skipped
    // with AMM_OUT_R1 (the in0 RISC writes) or a sharded output
    if (ao.dram && !has_def(k, "OUT_SHARDED") && !has_def(k, "AMM_OUT_R1")) {
        c.write(cb_page(c.pd, cbo), ALL_BANKS, has_def(k, "AMM_OUT_POSTED"), "output");
    }
}

inline void k_in1_receiver_writer(const KCtx& c) {  // mm2d_in1_receiver_writer / tt_mm2d_in1_receiver_writer / rw_ob
    // output accessor at compile-time arg 19 (mm2d_in1_receiver_writer.cpp:113); no DRAM reads (the bias comes by
    // multicast)
    const Acc ao = acc_at(c.k, 19);
    if (ao.dram && !has_def(c.k, "OUT_SHARDED")) {
        c.write(cb_page(c.pd, named_ct(c.k, "cb_out").value_or(4)), ALL_BANKS, has_def(c.k, "AMM_OUT_POSTED"),
                "output");
    }
}

// NWT R1: a sparse program's mask / index rows (amm_sparse.h read_rows): one command per page up to AMM_SP_RD_MAX
// (default the 16 KiB burst), <= 1024 B on NoC1 (amm_sparse.h RD_MAX)
inline void sp_rows(const KCtx& c, const Acc& a, const std::string& what) {
    if (!a.dram) {
        return;
    }
    const uint32_t mx = def_u(c.k, "AMM_SP_RD_MAX", BURST);
    uint32_t cmd = std::min(a.page ? a.page : mx, mx);
    if (c.noc == 1) {
        cmd = std::min<uint32_t>(cmd, RVL_READ_MAX);
    }
    c.read(cmd, ALL_BANKS, what);
}

// GCL5 (C9, DESIGN.md 2.76): amm_tern.h's reads of the fused addcmul's a and b (AMM_TERN: mm2d_in0_sender.cpp,
// xfu_in0_sender.cpp, amm_in0_rcv.cpp): one tile per read through each operand's TensorAccessor (compile-time args at
// AMM_TERN_CT, b's after a's), built for the kernel's NoC (addr_noc = the issuing NoC), DRAM through amm_dram_read
// (amm_tern.h rd: <= 1 KiB per command on NoC1, whole on NoC0); the CB pages of cb_ta (14) / cb_tb (15)
inline void x_tern(const KCtx& c) {
    if (!has_def(c.k, "AMM_TERN")) {
        return;
    }
    const size_t off = def_u(c.k, "AMM_TERN_CT", 0);
    const Acc aa = acc_at(c.k, off);
    const Acc ab = acc_at(c.k, off + aa.len);
    if (aa.dram) {
        c.read(rd1(c.noc, cb_page(c.pd, 14)), ALL_BANKS, "addcmul a tiles (amm_tern.h rd, amm_dram_read)");
    }
    if (ab.dram) {
        c.read(rd1(c.noc, cb_page(c.pd, 15)), ALL_BANKS, "addcmul b tiles (amm_tern.h rd, amm_dram_read)");
    }
}

inline void k_in0_sender_amm(const KCtx& c) {  // mm2d_in0_sender.cpp (and in0s_wr.cpp)
    // read_pages (lines 95-120): one tile (CB 0 page) per read, bank id or the accessor (AMM_IN0_ACC, ct 29). GCL4
    // (AMM_IN0_KSPL, a two-tensor input): the K suffix's tiles are read by the same loop (same command size and NoC):
    // by bank in the prefix's buffer type (both interleaved, one buffer type), or with AMM_IN0_ACC through the suffix's
    // own accessor (its args after the prefix's): DRAM when either tensor is
    // (PK, DESIGN.md 2.103: AMM_IN0_PK reads th-row pages of AMM_IN0_PKPB bytes into the 32-row CB pages)
    const uint32_t tb = has_def(c.k, "AMM_IN0_PK") ? def_u(c.k, "AMM_IN0_PKPB", 0)
                                                    : cb_page(c.pd, named_ct(c.k, "cb_in0").value_or(0));
    bool dram = ct_at(c.k, 28) == 1;
    if (has_def(c.k, "AMM_IN0_ACC")) {
        const Acc a0 = acc_at(c.k, 29);
        dram = a0.dram || (has_def(c.k, "AMM_IN0_KSPL") && acc_at(c.k, 29 + a0.len).dram);
    }
    if (dram) {  // AMM_RD1: amm_dram_read (<= 1 KiB pieces on NoC1)
        c.read(has_def(c.k, "AMM_RD1") ? rd1(c.noc, tb) : tb, ALL_BANKS, "in0 tiles (lines 109 / 115)");
    }
    if (has_def(c.k, "AMM_SPARSE")) {  // NWT R1: the mask / index rows (amm_sparse.h read_rows, accessor at AMM_SP_ACC_OFF)
        sp_rows(c, acc_at(c.k, def_u(c.k, "AMM_SP_ACC_OFF", 0)), "sparsity rows (amm_sparse.h read_page)");
    }
    x_tern(c);  // GCL5 (C9)
    if (has_def(c.k, "AMM_ILS")) {
        // NAT28 ILS (DESIGN.md 2.112): the corner's in1 columns (ils_poll): one weight tile per read through the weight's
        // accessor at ct AMM_ILS_CT + 7, built for this kernel's NoC; AMM_RD1: amm_dram_read (<= 1 KiB pieces on NoC1)
        const Acc aw = acc_at(c.k, def_u(c.k, "AMM_ILS_CT", 0) + 7);
        if (aw.dram) {
            const uint32_t pg = aw.page ? aw.page : cb_page(c.pd, 1);
            c.read(has_def(c.k, "AMM_RD1") ? rd1(c.noc, pg) : pg, ALL_BANKS, "in1 tiles, the corner's columns (AMM_ILS ils_poll)");
        }
    }
    out_r1(c);
}

// NAT28 ILS (DESIGN.md 2.112): in0r_ils.cpp, a grid-row-0 in0 receiver reading its in1 sender core's columns [w1, we):
// one weight tile per read through the weight's accessor (ct 8), built for this kernel's NoC; AMM_RD1: amm_dram_read
inline void k_in0r_ils(const KCtx& c) {
    const Acc a1 = acc_at(c.k, 8);
    if (a1.dram) {
        const uint32_t pg = a1.page ? a1.page : cb_page(c.pd, named_ct(c.k, "cb_in1").value_or(1));
        c.read(has_def(c.k, "AMM_RD1") ? rd1(c.noc, pg) : pg, ALL_BANKS, "in1 tiles, the receiver core's columns (in0r_ils.cpp)");
    }
}

// NWT R1 (DESIGN.md 2.43 R1): sparse_matmul's in1 reader-writer, amm_sp_in1rw.cpp (RISCV_0). Accessors from ct 0:
// weight, mask / index, output. Reads: weight tiles one per command (read_blk), the mask / index rows (amm_sparse.h
// read_rows: commands of <= AMM_SP_RD_MAX, NoC1 <= 1024 B). Writes: the output and zero tiles, one tile per command,
// posted through AmmOwFence with AMM_OUT_POSTED (owrite), else acked; static VCs (AMM_OWVC: NOC_UNICAST_WRITE_VC on NoC0).
inline void k_sp_in1rw(const KCtx& c) {
    const auto& k = c.k;
    const Acc aw = acc_at(k, 0);
    const Acc asp = acc_at(k, aw.len);
    const Acc ao = acc_at(k, aw.len + asp.len);
    if (aw.dram) {
        c.read(aw.page ? aw.page : cb_page(c.pd, named_ct(k, "cb_in1").value_or(1)), ALL_BANKS, "weight tiles (read_blk)");
    }
    sp_rows(c, asp, "sparsity rows (amm_sparse.h read_page)");
    if (ao.dram) {
        c.write(cb_page(c.pd, named_ct(k, "cb_out").value_or(4)), ALL_BANKS, has_def(k, "AMM_OUT_POSTED"),
                "output and zero tiles (owrite)");
    }
    if (has_def(k, "AMM_SP_BIAS")) {  // SPM: the per-group bias rows (read_bias: one tile per command)
        const Acc ab = acc_at(k, aw.len + asp.len + ao.len);
        if (ab.dram) {
            c.read(ab.page ? ab.page : cb_page(c.pd, named_ct(k, "cb_bias").value_or(3)), ALL_BANKS,
                   "bias rows (read_bias)");
        }
    }
}

inline void k_in0_sender_tt(const KCtx& c) {  // tt_mm2d_in0_sender.cpp (and in0s_tt_wr.cpp)
    // noc.async_read(s0, dfb_in0, in0_single_tile_size_bytes, page) per tile (lines 295-300); accessor at ct 28; the
    // sparsity read (line 212) needs batchB > 0 (ct 25 = 0 in every automatmul program)
    const Acc a0 = acc_at(c.k, 28);
    if (a0.dram) {  // FAB: AMM_RD1 reads it through amm_read_acc (<= 1 KiB pieces on NoC1)
        c.read(rd1_if(c.k, c.noc, a0.page ? a0.page : cb_page(c.pd, named_ct(c.k, "cb_in0").value_or(0))), ALL_BANKS,
               "in0 tiles (line 295)");
    }
    out_r1(c);
}

inline void k_in0r_il(const KCtx& c) {  // in0r_il.cpp
    // send_cross (lines 79-90): one in1 tile per read through the in1 accessor (ct 8), bank xbank (runtime arg
    // AMM_IL_ARG; >= 8 none)
    const uint32_t tb1 = cb_page(c.pd, named_ct(c.k, "cb_in1").value_or(1));
    const Acc a1 = acc_at(c.k, 8);
    const uint32_t ia = def_u(c.k, "AMM_IL_ARG", 0);
    uint8_t banks = 0;
    for (const auto& [cc, a] : c.k.runtime_args) {
        if (a.size() > ia && a[ia] < 8) {
            banks |= uint8_t(1u << a[ia]);
        }
    }
    if (banks && a1.dram) {
        // BLK: AMM_IL_TRB8 reads q tiles per command (the cross bank's K strips); AMM_RD1 splits NoC1 reads to 1 KiB
        const uint32_t pg = a1.page ? a1.page : tb1, rb = def_u(c.k, "AMM_IL_TRB8", 1) * pg;
        c.read(has_def(c.k, "AMM_RD1") ? rd1(c.noc, rb) : rb, banks,
               has_def(c.k, "AMM_IL_TRB8") ? "in1 cross-door K strips (AMM_IL_TRB8)" : "in1 cross-door tiles (line 89)");
    }
    if (has_def(c.k, "AMM_OUT_R1")) {
        out_r1(c);
    }
}

inline void k_wstream(const KCtx& c) {  // wstream.cpp (mlp_wstream.cpp: both phases)
    // reader (role 1): src_mode 0 = bank id (arg 4), 1 = explicit (x << 16 | y); 16 KiB pieces of the strip, or rows of
    // row_bytes (arg 19) when strided (arg 20) (lines 136-215); static VC arg 16 (set_state<true>(src, pkt, vc))
    auto one = [&](const std::vector<uint32_t>& a, size_t o, const std::string& ph) {
        const uint32_t tb = ct_at(c.k, 1 + (o ? def_u(c.k, "AMM_CT_B", 0) : 0));
        if (a.size() < o + 21 || a[o] != 1) {
            return;
        }
        const uint32_t nb = a[o + 1], blk = a[o + 2], rb = a[o + 19], rs = a[o + 20];
        const uint32_t cmd = rs ? std::min(rb, BURST) : std::min(BURST, nb * blk * tb);
        if (a[o + 3] == 0) {
            c.read(cmd, uint8_t(1u << (a[o + 4] & 7)), "strip" + ph + " (line 126)");
        } else {
            Op op;
            op.noc = c.noc, op.cmd = burst(cmd), op.addr_noc = -1, op.xy = XY{int(a[o + 4] >> 16), int(a[o + 4] & 0xFFFF)};
            op.what = c.name + " strip" + ph + " explicit endpoint (line 127)";
            c.out.push_back(op);
        }
    };
    const uint32_t ob = def_u(c.k, "AMM_RT_B", 0);
    for (const auto& [cc, a] : c.k.runtime_args) {
        one(a, 0, "");
        if (ob) {
            one(a, ob, " (phase B)");
        }
    }
    // AMM_OUT_NOCW (lines 30-55): the mailbox's writes go to L1 shard cores (l1s_astream OUT_MODE 1): no DRAM
}

inline void k_astream(const KCtx& c, uint32_t ct_off, uint32_t rt_off, const std::string& ph,
                      const char* posted_def = "AMM_OUT_POSTED") {  // astream_out.cpp
    const auto& k = c.k;
    const uint32_t cb_in = ct_at(k, ct_off + 0), cb_out = ct_at(k, ct_off + 1);
    const bool in_dram = ct_at(k, ct_off + 9) == 1;
    const uint32_t kt8 = ct_at(k, ct_off + 10), kr = ct_at(k, ct_off + 11);
    const Acc ai = acc_at(k, ct_off + 12);
    const Acc ao = acc_at(k, ct_off + 12 + ai.len);
    const uint32_t act_tb = has_def(k, "AMM_IN_DSTRIDE") ? def_u(k, "AMM_IN_DSTRIDE", 0) : cb_page(c.pd, cb_in);
    bool any = false, out = false;
    uint32_t kbmax = 0;
    for (const auto& [cc, a] : k.runtime_args) {
        if (a.size() > rt_off + 27 && a[rt_off] == 1) {
            any = true;
            kbmax = std::max(kbmax, a[rt_off + 4]);
            out = out || a[rt_off + 27] == 1;
        }
    }
    if (!any) {
        return;
    }
    if (in_dram) {
        // issue (lines 171-262): ROWS_HALF 1024 B per read; AMM_IN_PSTRIDE one page per read; KT8 > 0 a bank's run of
        // up to KR tiles in one read (line 206: nt x act_tb); else one tile per read
        uint32_t cmd = act_tb;
        if (has_def(k, "ROWS_HALF")) {
            cmd = 1024;
        } else if (kt8 > 0 && !has_def(k, "AMM_IN_PSTRIDE")) {
            cmd = std::min(kr, kbmax) * act_tb;
        }
        c.read(rd1_if(k, c.noc, cmd), ALL_BANKS, "activation" + ph + " (lines 196-259; FAB: amm_read)");
    }
    if (has_def(k, "AMM_BIAS")) {
        const Acc ab = acc_at(k, ct_off + 12 + ai.len + ao.len + 3);
        if (ab.dram) {
            c.read(rd1_if(k, c.noc, ab.page ? ab.page : cb_page(c.pd, def_u(k, "AMM_BIAS", 0))), ALL_BANKS,
                   "bias" + ph + " (line 135; FAB: amm_read_page)");
        }
    }
    if (out && ao.dram) {
        // output (lines 396-427): one acked write per tile (+ ROWS_HALF_ZERO's zero halves), static VC (AMM_WVC)
        const uint32_t otb = has_def(k, "AMM_OUT_DSTRIDE") ? def_u(k, "AMM_OUT_DSTRIDE", 0) : cb_page(c.pd, cb_out);
        c.write(otb, ALL_BANKS, has_def(k, posted_def), "output" + ph + " (lines 400-425)");
    }
}

inline void k_l1s_astream(const KCtx& c) {  // l1s_astream.cpp
    const auto& k = c.k;
    const uint32_t cb_in = ct_at(k, 0), cb_out = ct_at(k, 1), in_mode = ct_at(k, 7), out_mode = ct_at(k, 10);
    const uint32_t kt8 = ct_at(k, 8), kr = ct_at(k, 9);
    const Acc ai = acc_at(k, 22);
    const Acc ao = acc_at(k, 22 + ai.len);
    const uint32_t act_tb = cb_page(c.pd, cb_in);
    if (in_mode == 1) {  // DRAM interleaved (lines 181-240): KT8 runs (line 198) or one tile per read
        c.read(rd1_if(k, c.noc, kt8 > 0 ? kr * act_tb : act_tb), ALL_BANKS, "activation (lines 197-238; FAB: amm_read)");
    }
    if (has_def(k, "AMM_BIAS")) {
        const Acc ab = acc_at(k, 22 + ai.len + ao.len);
        if (ab.dram) {
            c.read(rd1_if(k, c.noc, ab.page), ALL_BANKS, "bias (line 115; FAB: amm_read_page)");
        }
    }
    if (out_mode == 0 && ao.dram) {  // interleaved output pages (line 376), acked
        c.write(cb_page(c.pd, cb_out), ALL_BANKS, has_def(k, "AMM_OUT_POSTED"), "output (line 376)");
    }
}

inline void k_wdist(const KCtx& c) {  // wdist.cpp
    // sender (arg 0 = 1): per strip j (args 7 + 5 j: bank, address, w, c0, row bytes) KB reads of w x TB bytes (line 67)
    const uint32_t tb = ct_at(c.k, 1), ns = ct_at(c.k, 6);
    for (const auto& [cc, a] : c.k.runtime_args) {
        if (a.empty() || a[0] != 1) {
            continue;
        }
        for (uint32_t j = 0; j < ns && 7 + 5 * j + 2 < a.size(); ++j) {
            c.read(rd1_if(c.k, c.noc, a[7 + 5 * j + 2] * tb), uint8_t(1u << (a[7 + 5 * j] & 7)),
                   "strip rows (line 67; FAB: amm_read)");
        }
        // NAT5 AMM_BIAS: the bias's NT pages through its TensorAccessor (compile-time args 9..), after the last block's
        // linked run (wdist.cpp AMM_BIAS block; FAB: amm_read_page)
        if (has_def(c.k, "AMM_BIAS")) {
            const Acc ab = acc_at(c.k, 9);
            if (ab.dram) {
                c.read(rd1_if(c.k, c.noc, ab.page ? ab.page : cb_page(c.pd, def_u(c.k, "AMM_BIAS", 0))), ALL_BANKS,
                       "bias (wdist.cpp AMM_BIAS block; FAB: amm_read_page)");
            }
        }
    }
}

// ------------------------------------------------------------------- the collectives' kernels (DESIGN.md 2.41)
// xrs_resid.h read_resid (included with XRS, line 70): residual tiles (TB = 2048) through amm_dram_read, bank id
inline void x_resid(const KCtx& c) {
    if (has_def(c.k, "XRS")) {
        c.read(rd1(c.noc, 2048), ALL_BANKS, "residual (xrs_resid.h:70, amm_dram_read)");
    }
}
inline void k_xag_rd(const KCtx& c) {  // xag_rd.cpp
    // two pages of TB (ct 8) per packet from X or G (lines 112-113, amm_dram_read, page_noc: bank page & 7, noc_index)
    c.read(rd1(c.noc, ct_at(c.k, 8)), ALL_BANKS, "X / G pages (lines 112-113, amm_dram_read)");
}
inline void k_xag_wr(const KCtx& c) {  // xag_wr.cpp
    // LOCAL_COPY (MODE ct 7 bit 0): two pages of TB (ct 8) into G block 0 per packet (lines 297-306), posted with the
    // fence under AMM_OUT_POSTED; the fabric sends are the neighbour's router's DRAM writes (check_program fabric)
    if (ct_at(c.k, 7) & 1u) {
        c.write(ct_at(c.k, 8), ALL_BANKS, has_def(c.k, "AMM_OUT_POSTED"), "local copy into G (lines 297-306)");
    }
}
inline void k_xfu_in0_sender(const KCtx& c) {  // xfu_in0_sender.cpp
    // IN0_DRAM (ct 28) == 1: activation tiles of cb_in0 (CB 0) by bank id (line 231, amm_dram_read); the stash moves are
    // L1 to L1 (lines 190 / 300)
    if (ct_at(c.k, 28) == 1) {
        c.read(rd1(c.noc, cb_page(c.pd, 0)), ALL_BANKS, "in0 tiles (line 231, amm_dram_read)");
    }
    x_resid(c);
    x_tern(c);  // GCL5 (C9)
}
inline void k_xrd_rd(const KCtx& c) {  // xrd_rd.cpp
    // per packet a bank's PKT = 2 TB (ct 15) of P and of R (lines 115 / 122, amm_dram_read)
    c.read(rd1(c.noc, 2 * ct_at(c.k, 15)), ALL_BANKS, "P / R packets (lines 115 / 122, amm_dram_read)");
}
inline void k_xrd_out(const KCtx& c, const std::string& where) {  // xrd_wr.cpp (last stage) / xrd_fin.cpp
    c.write(2 * ct_at(c.k, 15), ALL_BANKS, has_def(c.k, "AMM_OUT_POSTED"), "output pairs (" + where + ")");
}

// Kernels with no DRAM access (their sources call no bank-id, accessor or address-generator API on DRAM)
inline const std::set<std::string>& no_dram() {
    // GCB (DESIGN.md 2.64): gcb_in0.cpp reads the activation from the ring cores' L1, gcb_in1.cpp acks the prefetcher's
    // global CB pages to its senders' L1: neither touches DRAM
    static const std::set<std::string> s{"tt_mm2d_in0_receiver.cpp", "compute.cpp", "mm2d_compute.cpp",
                                         "mlp_compute.cpp", "in0d_mc.cpp", "gcb_in0.cpp", "gcb_in1.cpp"};
    return s;
}

inline std::vector<Op> program_ops(const tt::tt_metal::ProgramDescriptor& pd) {
    std::vector<Op> out;
    for (size_t ki = 0; ki < pd.kernels.size(); ++ki) {
        const auto& k = pd.kernels[ki];
        const auto noc = dm_noc(k);
        if (!noc) {
            continue;  // compute
        }
        const std::string b = base_of(k.kernel_source);
        const KCtx c{pd, k, *noc, b + "@k" + std::to_string(ki) + "/noc" + std::to_string(*noc), out};
        const size_t n0 = out.size();
        struct Tag {  // every op this kernel adds carries its index
            std::vector<Op>& o;
            size_t n0, ki;
            ~Tag() {
                for (size_t i = n0; i < o.size(); ++i) {
                    o[i].kernel = ki;
                }
            }
        } tag{out, n0, ki};
        if (b == "mm2d_in1_sender_writer.cpp") {
            k_in1_sender_writer(c);
        } else if (b == "mm2d_in1_receiver_writer.cpp" || b == "tt_mm2d_in1_receiver_writer.cpp" ||
                   b == "mm2d_in1_rw_ob.cpp" || b == "xrs_in1_receiver_writer.cpp") {
            k_in1_receiver_writer(c);
        } else if (b == "mm2d_in0_sender.cpp" || b == "in0s_wr.cpp") {
            k_in0_sender_amm(c);
        } else if (b == "amm_sp_in1rw.cpp") {
            k_sp_in1rw(c);
        } else if (b == "amm_sp_in0r.cpp") {  // SPM2: the multicast activation's receivers: only the mask rows (ct 4)
            sp_rows(c, acc_at(c.k, 4), "sparsity rows (amm_sparse.h read_page)");
        } else if (b == "tt_mm2d_in0_sender.cpp" || b == "in0s_tt_wr.cpp") {
            k_in0_sender_tt(c);
        } else if (b == "in0d_rd.cpp") {
            // FAB: the dedicated sender's reader (line 47): one in0 tile (CB 0 page) per read, bank id built for its NoC
            // (RISCV_0 / NoC0: the MRISC doors), whole
            if (ct_at(k, 28) == 1) {
                c.read(cb_page(pd, 0), ALL_BANKS, "in0 tiles (in0d_rd.cpp:47)");
            }
        } else if (b == "in0r_wr.cpp") {
            out_r1(c);
        } else if (b == "in0r_il.cpp") {
            k_in0r_il(c);
        } else if (b == "in0r_ils.cpp") {
            k_in0r_ils(c);  // NAT28 ILS
        } else if (b == "wstream.cpp" || b == "mlp_wstream.cpp") {
            k_wstream(c);
        } else if (b == "astream_out.cpp") {
            k_astream(c, 0, 0, "");
        } else if (b == "mlp_astream.cpp") {
            k_astream(c, 0, 0, " (phase A)");
            if (const auto rb = def_of(k, "AMM_RT_B")) {
                k_astream(c, def_u(k, "AMM_CT_B", 0), uint32_t(std::stoul(*rb)), " (phase B)", "AMMB_OUT_POSTED");
            }
        } else if (b == "l1s_astream.cpp") {
            k_l1s_astream(c);
        } else if (b == "wdist.cpp") {
            k_wdist(c);
        } else if (b == "xag_rd.cpp") {
            k_xag_rd(c);
        } else if (b == "xag_wr.cpp") {
            k_xag_wr(c);
        } else if (b == "xfu_in0_sender.cpp") {
            k_xfu_in0_sender(c);
        } else if (b == "xrs_in0_receiver.cpp") {
            x_resid(c);  // its stash writes go to L1 (line 49)
        } else if (b == "amm_in0_rcv.cpp") {
            x_tern(c);  // GCL5 (C9): the in0 handshake (semaphores only) and the addcmul operands' reads
        } else if (b == "xrd_rd.cpp") {
            k_xrd_rd(c);
        } else if (b == "xrd_wr.cpp") {
            k_xrd_out(c, "xrd_wr.cpp:137, the last stage");
        } else if (b == "xrd_fin.cpp") {
            k_xrd_out(c, "xrd_fin.cpp:34");
        } else if (b == "pipe_in0.cpp") {
            // GCB3 (DESIGN.md 2.74): MODE (ct 5) 1 with IN0_DRAM (ct 8): phase 1's activation tiles (its own blocks and block 0, GCB5) of ct 4 bytes by
            // bank id built for its NoC (amm_read under AMM_RD1); MODE 0 and phase 2 read L1 only
            if (ct_at(k, 5) == 1 && ct_at(k, 8) == 1) {
                c.read(rd1_if(k, *noc, ct_at(k, 4)), ALL_BANKS, "activation tiles (pipe_in0.cpp phase 1)");
            }
        } else if (b == "pipe_in1.cpp") {
            // GCB3 (DESIGN.md 2.74): the pipe's credits are atomics to the sender's L1; AMM_PIPE_OUT_IL with OUT_DRAM
            // (ct 6): one posted write of ct 8 bytes per output tile through amm_ow_fence.h (its 64 B fence reads)
            if (has_def(k, "AMM_PIPE_OUT_IL") && ct_at(k, 6) == 1) {
                if (has_def(k, "AMM_OUT_RM")) {  // GCB4 untilize_out: one write per row, W x 32 datums (<= W tiles' bytes / 32)
                    c.write(ct_at(k, 9) * ct_at(k, 8) / 32, ALL_BANKS, has_def(k, "AMM_OUT_POSTED"),
                            "output rows (pipe_in1.cpp P_OUT AMM_OUT_RM)");
                } else {
                    c.write(ct_at(k, 8), ALL_BANKS, has_def(k, "AMM_OUT_POSTED"), "output tiles (pipe_in1.cpp P_OUT)");
                }
            }
            // AMM_PIPE_BIAS with BIAS_DRAM (ct 11): the bias tiles (ct 12 bytes each) by bank id, before the stream
            if (has_def(k, "AMM_PIPE_BIAS") && ct_at(k, 11) == 1) {
                c.read(rd1_if(k, *noc, ct_at(k, 12)), ALL_BANKS, "bias tiles (pipe_in1.cpp AMM_PIPE_BIAS)");
            }
        } else if (!no_dram().contains(b)) {
            throw std::runtime_error("automatmul DRAM audit: kernel " + b +
                                     " is not in the audit's table (amm_dram_audit.hpp program_ops)");
        }
        if (dm_dynamic(k)) {
            for (size_t i = n0; i < out.size(); ++i) {
                out[i].vc_static = false;
            }
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------------- the rules
// door of a bank-id or explicit request
inline XY door_of(const Op& o, const Doors& d, int bank) {
    return o.addr_noc < 0 ? *o.xy : d.ep[bank][o.addr_noc];
}

// D1 / D2 / D3 / D4 / VC on one program under one door table; the (bank, NoC) -> doors set is returned in `set`
inline std::vector<Finding> door_findings(const std::vector<Op>& ops, const Doors& d,
                                          std::map<std::pair<int, int>, std::set<XY>>* set_out = nullptr) {
    std::vector<Finding> f;
    std::map<std::pair<int, int>, std::set<XY>> set;
    auto s = [](XY p) { return "(" + std::to_string(p.first) + "," + std::to_string(p.second) + ")"; };
    for (const auto& o : ops) {
        if (!o.vc_static) {
            f.push_back({"VC", o.what + ": DRAM request on a dynamic VC (DM_DYNAMIC_NOC)"});
        }
        if (o.addr_noc < 0) {  // explicit: which bank is the tile's?
            for (int b = 0; b < 8; ++b) {
                for (const auto& t : DRAM_TILES[b]) {
                    if (t == *o.xy) {
                        set[{b, o.noc}].insert(t);
                    }
                }
            }
            continue;
        }
        for (int b = 0; b < 8; ++b) {
            if (o.banks & (1u << b)) {
                set[{b, o.noc}].insert(door_of(o, d, b));
            }
        }
    }
    for (const auto& [bn, doors] : set) {
        const auto [b, n] = bn;
        if (doors.size() > 1) {
            std::string t;
            for (const auto& x : doors) {
                t += s(x);
            }
            f.push_back({"D1", "bank " + std::to_string(b) + " NoC" + std::to_string(n) + " through " +
                                   std::to_string(doors.size()) + " doors " + t});
        }
        for (const auto& x : doors) {
            if (n == 0 && x != d.mrisc[b]) {
                f.push_back({"D3", "bank " + std::to_string(b) + " NoC0 door " + s(x) + " is not the MRISC tile " +
                                       s(d.mrisc[b])});
            }
            if (n == 1 && x != d.ep[b][1]) {
                f.push_back({"D4", "bank " + std::to_string(b) + " NoC1 door " + s(x) +
                                       " is not tt-metal's subchannel-1 endpoint " + s(d.ep[b][1])});
            }
            if (n == 1 && x == d.mrisc[b]) {
                f.push_back({"D2", "bank " + std::to_string(b) + " NoC1 enters the NoC0 door " + s(x)});
            }
        }
    }
    // the table itself (per die: the loader's choice): NoC0 door = MRISC, NoC0 door != NoC1 door
    for (int b = 0; b < 8; ++b) {
        if (d.ep[b][0] != d.mrisc[b]) {
            f.push_back({"D3", d.name + " table: bank " + std::to_string(b) + " NoC0 endpoint " + s(d.ep[b][0]) +
                                   " is not the MRISC tile " + s(d.mrisc[b])});
        }
        if (d.ep[b][0] == d.ep[b][1]) {
            f.push_back({"D2", d.name + " table: bank " + std::to_string(b) + " one tile for both NoCs"});
        }
    }
    if (set_out) {
        *set_out = std::move(set);
    }
    return f;
}

// Response-VC lock exposure: per NoC, the largest DRAM read command and the acked DRAM writes
struct Rvl {
    int noc = 0;
    uint32_t max_read = 0;
    std::string reader, writer;
};
inline std::vector<Rvl> rvl_exposure(const std::vector<Op>& ops) {
    std::vector<Rvl> r;
    for (int n = 0; n < 2; ++n) {
        const Op* rd = nullptr;
        const Op* wr = nullptr;
        for (const auto& o : ops) {
            if (o.noc != n) {
                continue;
            }
            if (!o.wr && o.cmd > RVL_READ_MAX && (!rd || o.cmd > rd->cmd)) {
                rd = &o;
            }
            if (o.wr && !o.posted && !wr) {
                wr = &o;
            }
        }
        if (rd && wr) {
            r.push_back({n, rd->cmd, rd->what, wr->what});
        }
    }
    return r;
}

// The posted writes' fence (kernels/amm_ow_fence.h) reads, per bank, the last address one writer kernel wrote there
// through that kernel's door (its NoC's bank-id table: one door per bank) on that kernel's VC for the bank (each writer
// derives the VC from the bank alone). The argument needs every core's DRAM writes to a bank on one door and one VC:
// at most one DRAM-writing kernel per core, and posted writes only from kernels that carry the fence (AMM_OUT_POSTED).
inline std::vector<Finding> fence_findings(const tt::tt_metal::ProgramDescriptor& pd, const std::vector<Op>& ops) {
    std::vector<Finding> f;
    std::set<size_t> writers;
    for (const auto& o : ops) {
        if (o.wr) {
            writers.insert(o.kernel);
            if (o.posted && !has_def(pd.kernels[o.kernel], "AMM_OUT_POSTED") &&
                !has_def(pd.kernels[o.kernel], "AMMB_OUT_POSTED")) {
                f.push_back({"FENCE", o.what + ": posted DRAM writes without the fence"});
            }
        }
    }
    // XRS_SIG with posted writes: the writer fences each phase before its signal, into a dedicated scratch CB
    // (AMM_FENCE_CB; the out CB may hold the next phase's tiles), which the program must allocate
    for (const auto& k : pd.kernels) {
        if (has_def(k, "XRS_SIG") && has_def(k, "AMM_OUT_POSTED")) {
            const auto fcb = def_of(k, "AMM_FENCE_CB");
            bool have = false;
            if (fcb) {
                for (const auto& c : pd.cbs) {
                    for (const auto& fd : c.format_descriptors) {
                        have = have || (fd.buffer_index == std::stoul(*fcb) && c.total_size >= 128);
                    }
                }
            }
            if (!have) {
                f.push_back({"FENCE", base_of(k.kernel_source) + ": XRS_SIG with posted writes and no fence scratch CB"});
            }
        }
    }
    std::map<std::pair<size_t, size_t>, size_t> owner;  // core -> writer kernel
    for (size_t ki : writers) {
        for (const auto& r : pd.kernels[ki].core_ranges.ranges()) {
            for (auto y = r.start_coord.y; y <= r.end_coord.y; ++y) {
                for (auto x = r.start_coord.x; x <= r.end_coord.x; ++x) {
                    const auto [it, fresh] = owner.emplace(std::make_pair(size_t(x), size_t(y)), ki);
                    if (!fresh && it->second != ki) {
                        f.push_back({"FENCE", "core (" + std::to_string(x) + ", " + std::to_string(y) +
                                                  ") writes DRAM from two kernels (" +
                                                  base_of(pd.kernels[it->second].kernel_source) + ", " +
                                                  base_of(pd.kernels[ki].kernel_source) + "): two doors or VCs per bank"});
                    }
                }
            }
        }
    }
    return f;
}

// The launch check (native_create, when a program is built; never on a cached call): door rules D1-D4 and static VCs
// under the die's door table, no response-VC lock exposure, and the fence's single writer per core. Throws.
// fabric: the program runs with fabric enabled on a multi-device mesh (every collective; item 4's scoped rule): the
// routers (EDM) write incoming payloads to this die's DRAM acked on NoC1 at any time (edm_to_local_chip_noc = 1,
// tt_metal/fabric/hw/inc/edm_fabric/fabric_edm_packet_transmission.hpp:182-316), so the lock check counts an acked
// NoC1 DRAM write outside the program: every NoC1 DRAM read of the program must be <= 1024 B.
inline Op fabric_edm_write() {
    Op o;
    o.noc = 1, o.wr = true, o.posted = false, o.cmd = BURST, o.banks = ALL_BANKS, o.addr_noc = 1;
    o.what = "fabric router (EDM) payload writes to local DRAM, acked on NoC1";
    return o;
}
// FAB (DESIGN.md 2.41 item 4): a program built under the fabric bit: every NoC1 data-movement kernel gets AMM_RD1 (its
// DRAM reads through kernels/amm_rd1.h, <= 1 KiB per command; a kernel without DRAM reads ignores it). The launch
// check (check_program(..., fabric = true)) then proves the result, kernel by kernel through the table above.
inline void apply_fabric_bit(tt::tt_metal::ProgramDescriptor& pd) {
    for (auto& k : pd.kernels) {
        if (dm_noc(k) == std::optional<int>(1) && !has_def(k, "AMM_RD1")) {
            k.defines.emplace_back("AMM_RD1", "1");
        }
    }
}
inline void check_program(const tt::tt_metal::ProgramDescriptor& pd, const Doors& doors = legacy_doors(),
                          const std::string& what = "program", bool fabric = false) {
    const auto ops = program_ops(pd);
    auto fail = [&](const std::string& rule, const std::string& text) {
        throw std::runtime_error("automatmul " + what + ": " + rule + ": " + text +
                                 " (DESIGN.md 2.41; AGENT_RULES DRAM door rule / Response-VC lock)");
    };
    if (const auto d = door_findings(ops, doors); !d.empty()) {
        fail(d[0].rule, d[0].text);
    }
    auto rops = ops;
    if (fabric) {
        rops.push_back(fabric_edm_write());
    }
    if (const auto r = rvl_exposure(rops); !r.empty()) {
        fail("RVL", "NoC" + std::to_string(r[0].noc) + " carries a " + std::to_string(r[0].max_read) +
                        " B DRAM read [" + r[0].reader + "] and acked DRAM writes [" + r[0].writer + "]");
    }
    if (const auto fe = fence_findings(pd, ops); !fe.empty()) {
        fail(fe[0].rule, fe[0].text);
    }
}

// FAB (coordinator 2026-12-17): the launch check for every native program. The die's door table is the one of
// blackhole_140_arch.yaml's two views (legacy / firmware-relocated, SYS-4948) its loader picked; the op does not read
// which (no API returns a bank's endpoints), so the door rules are checked under both (a program clean under both is
// clean on any die; 1-10 us each, once per built program) and the lock / fence rules once with the fabric bit.
inline void check_program_all_tables(const tt::tt_metal::ProgramDescriptor& pd, const std::string& what, bool fabric) {
    check_program(pd, legacy_doors(), what, fabric);
    if (const auto d = door_findings(program_ops(pd), relocated_doors()); !d.empty()) {
        throw std::runtime_error("automatmul " + what + ": " + d[0].rule + " (relocated door table): " + d[0].text +
                                 " (DESIGN.md 2.41; AGENT_RULES DRAM door rule)");
    }
}

}  // namespace ttnn::experimental::prim::automatmul::guard::dram
